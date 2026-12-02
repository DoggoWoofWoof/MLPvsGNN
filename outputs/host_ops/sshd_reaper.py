"""Stops hung pre-login sshd children on the host (systems code; no science).

    python outputs/host_ops/sshd_reaper.py loop [--every-min 5] [--older-min 10] [--for-h 336]   # host, as an rx job named 'sshd-reaper'
    python outputs/host_ops/sshd_reaper.py once [--dry]                                         # host: one pass
    python outputs/host_ops/sshd_reaper.py selftest                                             # anywhere: a fake process table

Why (3 Dec 2026): 13 `sshd.exe -R` children of the OpenSSH service had hung since 2 Dec 10:08-11:01. They count as unfinished logins, and
past MaxStartups' 10 sshd refuses about a third of new connections at random ("kex_exchange_identification: read: Software caused connection
abort"), so rx said "no reply" although tailscale showed the host active. Stopping exactly those processes brought logins back to 20 of 20.
The user (3 Dec): "no do it that is fine" -- clear them automatically.

A process is stopped only when ALL hold: its image is sshd.exe; its parent is the sshd service's own process (the listener); its command line
ends in -R (a per-connection child); it has no child process (a logged-in session has an `sshd -z` child; a pre-login one has none); it is older
than --older-min (sshd's own LoginGraceTime is 120 s, so a pre-login child older than that is hung). The listener and every logged-in session
are never touched, and the service is never restarted. Right before each stop the process is read again by id and must still match (same
image, parent, command line and start time), so a reused id is not stopped. At most --cap stops a pass.

Records: a line per stop in the job log, and an hourly line (listener id, sshd children, stuck count). Windows only; stdlib + powershell.
Needs an elevated token (the rx agent's ssh login has one on this host).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

CHILD_RE = re.compile(r"\s-R\s*$")
LIST_PS = ("$s=(Get-CimInstance Win32_Service -Filter \"Name='sshd'\").ProcessId;"
           "$p=Get-CimInstance Win32_Process | ForEach-Object { [pscustomobject]@{pid=$_.ProcessId;ppid=$_.ParentProcessId;name=$_.Name;"
           "cl=[string]$_.CommandLine;t=$(if ($_.CreationDate) { [int64](($_.CreationDate.ToUniversalTime()) - [datetime]'1970-01-01').TotalSeconds } else { 0 })} };"
           "[pscustomobject]@{svc=$s;procs=@($p)} | ConvertTo-Json -Compress -Depth 4")


def now_s() -> str:
    return time.strftime("%H:%M:%S")


def log(msg: str) -> None:
    print(f"{now_s()} {msg}", flush=True)


def ps(cmd: str, timeout: int = 120) -> str:
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"powershell exit {r.returncode}: {r.stderr.strip()[-400:]}")
    return r.stdout


def snapshot() -> tuple[int, list[dict]]:
    d = json.loads(ps(LIST_PS))
    return int(d.get("svc") or 0), list(d.get("procs") or [])


def stuck(svc: int, procs: list[dict], now: float, older_s: float) -> list[dict]:
    """The hung pre-login children: sshd.exe, parent = the listener, command line ends in -R, no child, older than older_s."""
    if not svc or not any(int(p["pid"]) == svc for p in procs):
        return []
    parents = {int(p["ppid"]) for p in procs}
    out = []
    for p in procs:
        pid = int(p["pid"])
        if (str(p.get("name", "")).lower() == "sshd.exe" and int(p["ppid"]) == svc and pid != svc and CHILD_RE.search(str(p.get("cl") or ""))
                and pid not in parents and int(p.get("t") or 0) > 0 and now - int(p["t"]) > older_s):
            out.append(p)
    return sorted(out, key=lambda p: int(p["t"]))


def stop(svc: int, p: dict) -> str:
    """Stop one process after reading it again by id: it must still be the same sshd -R child of the listener, started at the same second."""
    pid, t = int(p["pid"]), int(p["t"])
    cmd = (f"$x=Get-CimInstance Win32_Process -Filter 'ProcessId={pid}';"
           f"if (-not $x) {{ 'gone' }} else {{ $t=[int64](($x.CreationDate.ToUniversalTime()) - [datetime]'1970-01-01').TotalSeconds;"
           f"if ($x.Name -eq 'sshd.exe' -and $x.ParentProcessId -eq {svc} -and ([string]$x.CommandLine) -match '\\s-R\\s*$' -and [math]::Abs($t - {t}) -le 2) "
           f"{{ Stop-Process -Id {pid} -Force -ErrorAction Stop; 'stopped' }} else {{ 'changed' }} }}")
    return ps(cmd).strip()


def one_pass(older_s: float, cap: int, dry: bool) -> tuple[int, int, int]:
    svc, procs = snapshot()
    kids = sum(1 for p in procs if str(p.get("name", "")).lower() == "sshd.exe" and int(p["ppid"]) == svc)
    hit = stuck(svc, procs, time.time(), older_s)
    done = 0
    for p in hit[:cap]:
        age = (time.time() - int(p["t"])) / 60
        if dry:
            log(f"would stop sshd {p['pid']} (pre-login child, {age:.0f} min old, no child)")
            continue
        try:
            r = stop(svc, p)
        except Exception as e:  # noqa: BLE001 -- one failed stop must not end the loop
            r = f"failed: {e}"
        log(f"sshd {p['pid']} (pre-login child, {age:.0f} min old): {r}")
        done += r == "stopped"
    return svc, kids, len(hit) if dry else done


def other_instance(procs: list[dict]) -> int:
    me, parent = os.getpid(), os.getppid()
    mine = {me, parent} | {int(p["pid"]) for p in procs if int(p["ppid"]) == me}
    for p in procs:
        cl = str(p.get("cl") or "")
        if int(p["pid"]) not in mine and "sshd_reaper.py" in cl and " loop" in cl and int(p["ppid"]) not in mine:
            return int(p["pid"])
    return 0


def cmd_loop(a) -> int:
    _, procs = snapshot()
    o = other_instance(procs)
    if o:
        log(f"another sshd_reaper loop runs (pid {o}): exiting")
        return 0
    end = time.time() + a.for_h * 3600
    last_hour = 0.0
    log(f"start: every {a.every_min:g} min, stop pre-login children older than {a.older_min:g} min, for {a.for_h:g} h")
    while time.time() < end:
        try:
            svc, kids, n = one_pass(a.older_min * 60, a.cap, False)
            if time.time() - last_hour >= 3600:
                log(f"hourly: listener {svc}, sshd children {kids}, stopped this pass {n}")
                last_hour = time.time()
        except Exception as e:  # noqa: BLE001 -- a failed pass (busy host) is retried next time
            log(f"pass failed: {str(e)[:300]}")
        time.sleep(a.every_min * 60)
    log("for-h reached: exiting")
    return 0


def cmd_once(a) -> int:
    svc, kids, n = one_pass(a.older_min * 60, a.cap, a.dry)
    log(f"listener {svc}, sshd children {kids}, {'would stop' if a.dry else 'stopped'} {n}")
    return 0


def selftest() -> int:
    now = 1_800_000_000
    old, young = now - 3600, now - 60
    P = lambda pid, ppid, name, cl, t: {"pid": pid, "ppid": ppid, "name": name, "cl": cl, "t": t}  # noqa: E731
    procs = [
        P(1, 0, "services.exe", "", old),
        P(100, 1, "sshd.exe", r"C:\Windows\System32\OpenSSH\sshd.exe", old),                 # the listener: never
        P(101, 100, "sshd.exe", r'"C:\Windows\System32\OpenSSH\sshd.exe" -R', old),            # hung pre-login: stop
        P(102, 100, "sshd.exe", r'"C:\Windows\System32\OpenSSH\sshd.exe" -R', old),            # logged-in (has a -z child): never
        P(103, 102, "sshd.exe", r'"C:\Windows\System32\OpenSSH\sshd.exe" -z', old),
        P(104, 100, "sshd.exe", r'"C:\Windows\System32\OpenSSH\sshd.exe" -R', young),          # a login in progress: never
        P(105, 7, "sshd.exe", r'"C:\Windows\System32\OpenSSH\sshd.exe" -R', old),              # parent is not the listener: never
        P(106, 100, "notepad.exe", "notepad -R", old),                                         # not sshd: never
        P(107, 100, "SSHD.EXE", r'"C:\Windows\System32\OpenSSH\sshd.exe" -R ', old - 10),      # case and trailing space: stop, first
        P(108, 100, "sshd.exe", r'"C:\Windows\System32\OpenSSH\sshd.exe" -Rx', old),           # not exactly -R: never
        P(109, 100, "sshd.exe", r'"C:\Windows\System32\OpenSSH\sshd.exe" -R', 0),              # unknown start time: never
    ]
    got = [p["pid"] for p in stuck(100, procs, now, 600)]
    assert got == [107, 101], got
    assert stuck(0, procs, now, 600) == [], "no listener: nothing"
    assert stuck(999, procs, now, 600) == [], "listener id not in the table: nothing"
    assert [p["pid"] for p in stuck(100, procs, now, 30)] == [107, 101, 104], "a shorter age takes the young child too"
    assert not CHILD_RE.search("sshd.exe -R -d") and CHILD_RE.search("sshd.exe -R")
    print("sshd_reaper selftest PASS (6 checks)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("loop", "once", "selftest"))
    ap.add_argument("--every-min", type=float, default=5.0)
    ap.add_argument("--older-min", type=float, default=10.0)
    ap.add_argument("--for-h", type=float, default=336.0)
    ap.add_argument("--cap", type=int, default=50)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if os.name != "nt":
        sys.exit("sshd_reaper: Windows only")
    if a.older_min < 3:
        sys.exit("sshd_reaper: --older-min below 3 could stop a login in progress (LoginGraceTime is 2 min)")
    return cmd_loop(a) if a.cmd == "loop" else cmd_once(a)


if __name__ == "__main__":
    sys.exit(main())
