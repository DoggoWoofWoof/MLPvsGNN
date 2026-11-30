"""Bit-identical fast versions of zuni3.expand and zuni3.scores, and a runner that swaps them in for a run of a declared
UNI module (zuni6, zuni7, zuni8 call zuni3.expand and zuni3.scores by attribute, so the swap reaches every call).

Why: on the host, 4 MuSiQue questions of `zuni7.py screen` took 107.8 s, 90.3 s of them in zuni3.expand, and 65 s of
that in np.unique (a sort of the concatenated frontier, 260 argsort calls 48.4 s). The sums do not need the sort.
np.unique(c, return_inverse=True) followed by np.bincount(inverse, weights) adds the entries of each node in the order
they appear in c; a loop over the same entries in the same order (family by family, node by node, row order), adding
into an array indexed by node id, does the same additions in the same order, so every mass is the same float, bit for
bit, and the nodes that occur, read in increasing id, are the same sorted array. `scores` gets the same treatment with
np.bincount over node ids. Nothing about the rule changes: the cut test, the share, the weights and the order of the
additions are zuni3's own.

    python -E -B outputs/mp_unified/zfastx.py selftest
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py check --ds musique --host [--nq 40]
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zuni7.py screen ... --host

`run` also runs zuni3's own functions beside the fast ones on the first CHECK_CALLS calls of each process and stops on
any difference (array_equal on nodes and masses, and the cut flag); the declared gates of the module run (G-R1, G-R3:
rows equal to the filed ones question by question) check the end result again.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
for _p in (ROOT / "scripts", ROOT / "src", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import argparse  # noqa: E402
import runpy  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

try:
    import numba as nb  # noqa: E402
except ImportError:      # the laptop has numba; on the host pylib_run.py puts it on the path
    nb = None

CHECK_CALLS = 24


def _rows_add_py(indptr, col, xn, share, acc, cnt):
    for i in range(xn.size):
        v = xn[i]
        s = share[i]
        for e in range(indptr[v], indptr[v + 1]):
            c = col[e]
            acc[c] += s
            cnt[c] += 1


_rows_add = nb.njit(cache=False, nogil=True)(_rows_add_py) if nb is not None else _rows_add_py


def expand(seeds, fams, plen, steps=None, cap=None):
    """zuni3.expand, same arguments, same result, bit for bit (see the module text)."""
    import zuni3 as U3
    steps = U3.STEPS_MAX if steps is None else steps
    cap = U3.CAP if cap is None else cap
    xn = np.unique(np.asarray(seeds, dtype=np.int64))
    xm = np.full(xn.size, 1.0 / xn.size)
    layers, cut = [(xn, xm)], False
    n = int(np.asarray(fams[0].indptr).size - 1) if fams else 0
    acc = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.int64)
    for _t in range(steps):
        ips = [np.asarray(f.indptr) for f in fams]
        lens = [(ip[xn].astype(np.int64), ip[xn + 1].astype(np.int64)) for ip in ips]
        if sum(int((e - s).sum()) for s, e in lens) > cap:
            cut = True
            break
        share = xm / np.maximum(plen[xn], 1)
        any_rows = False
        for f, ip, (st, en) in zip(fams, ips, lens):
            if int((en - st).sum()) == 0:
                continue
            any_rows = True
            _rows_add(ip, np.asarray(f.col), xn, share, acc, cnt)
        if not any_rows:
            break
        u = np.flatnonzero(cnt).astype(np.int64)
        xn, xm = u, acc[u].copy()
        acc[u] = 0.0
        cnt[u] = 0
        layers.append((xn, xm))
    return layers, cut


def scores(layers, steps, alpha):
    """zuni3.scores, same result bit for bit: np.bincount over node ids adds in the order of the concatenation, as bincount over the inverse does."""
    use = layers[:steps + 1]
    nodes = np.concatenate([n for n, _ in use])
    w = np.concatenate([alpha * (1.0 - alpha) ** t * m for t, (_, m) in enumerate(use)])
    if nodes.size == 0:
        return nodes.astype(np.int64), np.zeros(0)
    cnt = np.bincount(nodes)
    acc = np.bincount(nodes, weights=w)
    u = np.flatnonzero(cnt).astype(np.int64)
    return u, acc[u]


def same_layers(a, b):
    (la, ca), (lb, cb) = a, b
    if ca != cb or len(la) != len(lb):
        return False
    return all(np.array_equal(x1, x2) and x1.dtype == x2.dtype and np.array_equal(m1, m2) for (x1, m1), (x2, m2) in zip(la, lb))


def install(check_calls=CHECK_CALLS):
    """Swap zuni3.expand / zuni3.scores for the fast ones; the first `check_calls` calls of each also run zuni3's own and stop on a difference."""
    import zuni3 as U3
    if getattr(U3, "_fastx", False):
        return U3
    orig_e, orig_s = U3.expand, U3.scores
    seen = {"e": 0, "s": 0, "t_fast": 0.0, "t_orig": 0.0}

    def expand_c(seeds, fams, plen, steps=U3.STEPS_MAX, cap=U3.CAP):
        t0 = time.time()
        r = expand(seeds, fams, plen, steps, cap)
        seen["t_fast"] += time.time() - t0
        if seen["e"] < check_calls:
            t1 = time.time()
            r0 = orig_e(seeds, fams, plen, steps, cap)
            seen["t_orig"] += time.time() - t1
            if not same_layers(r, r0):
                raise SystemExit("zfastx: expand differs from zuni3.expand")
            seen["e"] += 1
            if seen["e"] == check_calls:
                print(f"zfastx: {check_calls} expand calls equal to zuni3.expand bit for bit; {seen['t_orig']:.1f} s theirs, {seen['t_fast']:.1f} s fast", flush=True)
        return r

    def scores_c(layers, steps, alpha):
        r = scores(layers, steps, alpha)
        if seen["s"] < check_calls:
            r0 = orig_s(layers, steps, alpha)
            if not (np.array_equal(r[0], r0[0]) and r[0].dtype == r0[0].dtype and np.array_equal(r[1], r0[1]) and r[1].dtype == r0[1].dtype):
                raise SystemExit("zfastx: scores differs from zuni3.scores")
            seen["s"] += 1
        return r

    U3.expand, U3.scores, U3._fastx = expand_c, scores_c, True
    return U3


def cmd_run(rest):
    script = rest[0]
    install()
    sys.argv = list(rest)
    sys.path.insert(0, str(Path(script).resolve().parent))
    print(f"zfastx: running {Path(script).name} with the fast expand/scores (numba {'yes' if nb is not None else 'no'})", flush=True)
    runpy.run_path(script, run_name="__main__")
    return 0


def cmd_check(a):
    """Load a set as the UNI modules do and compare on its first questions: seeds = dense top 5, 10, 20 and 50 (UNI7's E seedings)."""
    import zbrg1 as B
    import zdrp1 as D1
    import zgst1 as G
    import zpl5g as Z5
    import zuni3 as U3
    t0 = time.time()
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    print(f"{name}: loaded in {time.time() - t0:.1f} s, n {d.n}", flush=True)
    to = tf = 0.0
    calls = 0
    for q in range(a.nq):
        dn = np.asarray(d.dense[q], dtype=np.int64)
        for m in (5, 10, 20, 50):
            t1 = time.time()
            r0 = U3.expand(dn[:m], fams, plen)
            t2 = time.time()
            r1 = expand(dn[:m], fams, plen)
            t3 = time.time()
            to, tf = to + t2 - t1, tf + t3 - t2
            calls += 1
            if not same_layers(r1, r0):
                print(f"{name}: q {q} seeds {m}: expand DIFFERS")
                return 1
            for alpha in (0.15, 0.05):
                s0, s1 = U3.scores(r0[0], 3, alpha), scores(r1[0], 3, alpha)
                if not (np.array_equal(s0[0], s1[0]) and np.array_equal(s0[1], s1[1]) and s0[1].dtype == s1[1].dtype):
                    print(f"{name}: q {q} seeds {m} alpha {alpha}: scores DIFFERS")
                    return 1
    print(f"{name}: {calls} expand calls and {2 * calls} scores calls equal bit for bit; zuni3 {to:.1f} s, fast {tf:.1f} s ({to / max(tf, 1e-9):.1f}x)", flush=True)
    return 0


class _F:
    def __init__(self, indptr, col):
        self.indptr, self.col = np.asarray(indptr), np.asarray(col)


def cmd_selftest(_a):
    import zuni3 as U3
    rng = np.random.default_rng(7)
    ok = 0
    for trial in range(60):
        n = int(rng.integers(5, 400))
        fams = []
        for _k in range(int(rng.integers(1, 4))):
            deg = rng.integers(0, 12, size=n)
            deg[rng.random(n) < 0.2] = 0
            ip = np.concatenate([[0], np.cumsum(deg)]).astype(np.int64 if trial % 2 else np.int32)
            col = rng.integers(0, n, size=int(ip[-1])).astype(np.int32 if trial % 3 else np.int64)
            fams.append(_F(ip, col))
        plen = np.zeros(n, dtype=np.int64)
        for f in fams:
            plen += np.diff(np.asarray(f.indptr)).astype(np.int64)
        seeds = rng.integers(0, n, size=int(rng.integers(1, 9)))
        cap = int(rng.choice([10 ** 9, 50, 200]))
        r0, r1 = U3.expand(seeds, fams, plen, 3, cap), expand(seeds, fams, plen, 3, cap)
        assert same_layers(r0, r1), f"trial {trial}: expand differs"
        for st in (1, 2, 3):
            for al in (0.15, 0.05, 0.5):
                s0, s1 = U3.scores(r0[0], st, al), scores(r1[0], st, al)
                assert np.array_equal(s0[0], s1[0]) and np.array_equal(s0[1], s1[1]), f"trial {trial}: scores differ"
        ok += 1
    print(f"zfastx selftest PASS ({ok} random graphs, cut and uncut, int32/int64 stores; numba {'yes' if nb is not None else 'no'})")
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        return cmd_run(sys.argv[2:])
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--ds")
    c.add_argument("--kb")
    c.add_argument("--host", action="store_true")
    c.add_argument("--nq", type=int, default=12)
    sub.add_parser("selftest")
    a = ap.parse_args()
    return {"check": cmd_check, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
