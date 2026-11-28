"""UNI2 (docs/UNI2_GRAPH_RELATIVE_ROW_RULE.md): the row-length rule with the length taken from the graph itself, one function of the graph for all ten datasets.

UNI1 found that the fixed rule (rows of at most 50 entries whole, longer ones cut at 3) takes MetaQA from 81.5 to 95.8 and WebQSP from 87.0 to 52.3 on the same cell: a fixed number of entries means a hub on one graph and an ordinary row on another.
Here L is the p-th percentile of the lengths of the non-empty rows of the graph's own walk stores (structural and ner), the same p on every set, and a longer row is cut at H.
Imports zuni1.py, zbrg1.py, zbrg9.py (none edited); nothing here names a dataset.

    python -E -P -B outputs/mp_unified/zuni2.py selftest
    python -E -P -B outputs/mp_unified/zuni2.py rowstats --ds D | --kb K [--host]
    python -E -P -B outputs/mp_unified/zuni2.py screen   --ds D | --kb K [--chunks N] [--shard I/K] [--only VARIANT] [--host]     # N = 0: every chunk outside the development ones when --only is given
    python -E -P -B outputs/mp_unified/zuni2.py read     --ds D | --kb K
    python -E -P -B outputs/mp_unified/zuni2.py choose

Run from the workspace root.
"""
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
for _p in (ROOT / "scripts", ROOT / "src", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import argparse  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import zbrg1 as B  # noqa: E402
import zbrg9 as Z9  # noqa: E402
import zdrp1 as D1  # noqa: E402
import zpl2g as P2  # noqa: E402
import zpl3g as Z3  # noqa: E402
import zpl5g as Z5  # noqa: E402
import zuni1 as U1  # noqa: E402

DOC = "docs/UNI2_GRAPH_RELATIVE_ROW_RULE.md"
OUT = ROOT / "outputs" / "uni2"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
CELL = "dense_top200+FULL:h3_bf_v2000~cs-fu"          # UNI1's choice (bfh3fu), the cell the rule is added to
PCTS = (95.0, 99.0, 99.9)
HS = (3, 10)
VARIANTS = (("base", None, None),) + tuple((f"p{p:g}h{h}", p, h) for p in PCTS for h in HS)
VN = tuple(v[0] for v in VARIANTS)


def row_lengths(d):
    """Lengths of the non-empty rows of the walk stores of the graph (every family of the regime FULL, once each)."""
    h1, h2 = Z5.REG3["FULL"]
    out = []
    for f in sorted(set(h1) | set(h2)):
        ip = np.asarray(d.fams[f].indptr)
        ln = np.diff(ip).astype(np.int64)
        out.append(ln[ln > 0])
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def pct_len(lens, p):
    """The smallest length such that at least p percent of the rows are at most that long."""
    x = np.sort(np.asarray(lens, dtype=np.int64))
    if x.size == 0:
        return 0
    k = int(np.ceil(p * x.size / 100.0 - 1e-9)) - 1
    return int(x[min(max(k, 0), x.size - 1)])


def eval_range(op, d, lo, hi, names, Ls, limit=None):
    """Per question: golds and, for every wanted variant, the golds in the pool and the pool size. One pass per variant (each has its own rule)."""
    want = [v for v in VARIANTS if v[0] in names]
    plan = Z5.Plan5([CELL])
    cols = []
    for nm, p, h in want:
        ctx = Z9.Rule(Ls[p], h) if p is not None else None
        if ctx is not None:
            ctx.__enter__()
        try:
            rows = []
            for q, st, _s, _qv in B.states(op, d, plan, lo, hi, limit):
                P = np.zeros(1, dtype=np.int16)
                S = np.zeros(1, dtype=np.int32)
                Z3.grade3(plan, st, d.golds[q], P, S)
                rows.append((q, int(np.unique(d.golds[q]).size), int(P[0]), int(S[0])))
        finally:
            if ctx is not None:
                ctx.__exit__()
        cols.append(rows)
    nq = len(cols[0])
    Q = np.zeros((nq, 2 + 2 * len(want)), dtype=np.int64)
    for k, rows in enumerate(cols):
        if len(rows) != nq or any(rows[i][0] != cols[0][i][0] for i in range(nq)):
            raise RuntimeError("a pass did not give the same questions")
        for i, r in enumerate(rows):
            Q[i, 0], Q[i, 1] = r[0], r[1]
            Q[i, 2 + k], Q[i, 2 + len(want) + k] = r[2], r[3]
    return Q, [v[0] for v in want]


def cmd_rowstats(a):
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    h1, h2 = Z5.REG3["FULL"]
    rec = {"stage": "UNI2 rowstats", "declared_in": DOC, "set": name, "utc": utc(), "families": {}}
    allv = []
    for f in sorted(set(h1) | set(h2)) + ["pooled"]:
        ln = row_lengths(d) if f == "pooled" else None
        if ln is None:
            ip = np.asarray(d.fams[f].indptr)
            ln = np.diff(ip).astype(np.int64)
            ln = ln[ln > 0]
        if f != "pooled":
            allv.append(ln)
        if ln.size == 0:
            rec["families"][f] = {"rows": 0}
            continue
        tot = int(ln.sum())
        rec["families"][f] = {"rows": int(ln.size), "entries": tot, "max": int(ln.max()), "mean": float(ln.mean()),
                              "percentile_len": {f"p{p:g}": pct_len(ln, p) for p in (50, 90, 95, 99, 99.9)},
                              "share_rows_over_50": float((ln > 50).mean()), "share_entries_over_50": float(ln[ln > 50].sum() / tot),
                              "share_rows_over_25": float((ln > 25).mean()), "share_entries_over_25": float(ln[ln > 25].sum() / tot)}
    rec["L"] = {f"p{p:g}": pct_len(row_lengths(d), p) for p in PCTS}
    OUT.mkdir(parents=True, exist_ok=True)
    wjson(OUT / f"rowstats_{name}.json", rec)
    f = rec["families"]["pooled"]
    log(f"{name}: rows {f['rows']}, max {f['max']}, percentile lengths {f['percentile_len']}, rows over 50 {100 * f['share_rows_over_50']:.3f}%, entries in them {100 * f['share_entries_over_50']:.1f}%; L = {rec['L']}")
    return 0


def cmd_screen(a):
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    lens = row_lengths(d)
    Ls = {None: None}
    for p in PCTS:
        Ls[p] = pct_len(lens, p)
    names = [a.only] if a.only else list(VN)
    if any(n not in VN for n in names):
        stop(f"unknown variant {names}")
    npos = nch if int(a.chunks) == 0 else min(int(a.chunks), nch)
    pos_list = list(range(DEV, nch)) if (a.only and int(a.chunks) == 0) else list(range(npos))
    shard = U1.parse_shard(getattr(a, "shard", None))
    pos_list = [p for p in pos_list if p % shard[1] == shard[0]]
    outd = OUT / name
    outd.mkdir(parents=True, exist_ok=True)
    tag = "dev" if not a.only else a.only
    gate_p = outd / f"gate_{tag}_{shard[0]}of{shard[1]}.json"
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI2 gates", "declared_in": DOC, "set": name, "variants": names, "L": {f"p{p:g}": Ls[p] for p in PCTS}, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_{tag}_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, od = eval_range(op, d, lo, hi, names, Ls)
        bad = U1.g_u0(Q, od)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0": bad, "seconds": round(time.time() - t1, 1)}
        done = len(gates["chunks"]) == len(pos_list)
        gates["verdict"] = "FAIL" if any(v["G-U0"] for v in gates["chunks"].values()) else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad:
            stop(f"{name}: chunk {c}: G-U0 failed for {bad}")
        U1.atomic_savez(path, quest=Q, qcols=np.asarray(U1.qcols(od)), variants=np.asarray(od), pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}): G-U0 PASS, {Q.shape[0]} questions, {time.time() - t1:.0f} s; {len(gates['chunks'])}/{len(pos_list)} chunks")
    return 0


def load_screen(name):
    out = {}
    for p in sorted((OUT / name).glob("scr_*_c*.npz")):
        z = np.load(p, allow_pickle=False)
        try:
            Q, vn, pos = z["quest"], [str(x) for x in z["variants"]], int(z["pos"])
        finally:
            z.close()
        n = len(vn)
        for k, v in enumerate(vn):
            out.setdefault(v, []).append((Q[:, 0], Q[:, 1], Q[:, 2 + k], Q[:, 2 + n + k], np.full(Q.shape[0], pos)))
    return {v: tuple(np.concatenate([x[i] for x in lst]) for i in range(5)) for v, lst in out.items()}


def cmd_read(a):
    name = a.ds or a.kb
    data = load_screen(name)
    if not data:
        stop(f"{name}: no screen files")
    rec = {"stage": "UNI2 read", "declared_in": DOC, "set": name, "utc": utc(), "variants": {}}
    for v in VN:
        if v in data:
            rec["variants"][v] = {"dev": U1.summarize(data[v], lambda x: x < DEV), "heldout": U1.summarize(data[v], lambda x: x >= DEV), "all": U1.summarize(data[v], lambda x: x >= 0)}
    wjson(OUT / f"read_{name}.json", rec)
    for v, r in rec["variants"].items():
        dv, ho = r["dev"], r["heldout"]
        log(f"{name}: {v}: dev " + (f"{100 * dv['ALL']:.1f} @{dv['mean_nodes']:.0f}" if dv else "-") + "; held-out " + (f"{100 * ho['ALL']:.1f} @{ho['mean_nodes']:.0f} ({ho['questions']} q)" if ho else "-"))
    return 0


def choose_rule(table, names):
    """Section 4 of docs/UNI2_GRAPH_RELATIVE_ROW_RULE.md: eligible = mean pool at most POOL_MAX on every set; the largest macro mean of ALL over the ten sets; ties to the smaller macro mean pool, then to the earlier variant of `names`.
    (Amendment 1: zuni1.choose_rule takes its last tie-break from UNI1's own tuple and fails on `base`.)"""
    best, rows = None, {}
    for v in names:
        if not all(table.get(s, {}).get(v) for s in SETS):
            continue
        x = [table[s][v] for s in SETS]
        ok = all(t["mean_nodes"] <= U1.POOL_MAX for t in x)
        mall = float(np.mean([t["ALL"] for t in x]))
        mn = float(np.mean([t["mean_nodes"] for t in x]))
        rows[v] = {"eligible": ok, "macro_ALL": mall, "macro_nodes": mn, "min_ALL": float(min(t["ALL"] for t in x)), "at_floor": int(sum(t["ALL"] >= U1.FLOOR for t in x)), "max_nodes": float(max(t["mean_nodes"] for t in x))}
        if ok:
            key = (mall, -mn, -names.index(v))
            if best is None or key > best[0]:
                best = (key, v)
    return (best[1] if best else None), rows


def cmd_choose(_a):
    table = {}
    for s in SETS:
        p = OUT / f"read_{s}.json"
        if not p.is_file():
            stop(f"{s}: no read file")
        table[s] = {v: r["dev"] for v, r in rjson(p)["variants"].items() if r.get("dev")}
    v, rows = choose_rule(table, VN)
    wjson(OUT / "choice.json", {"stage": "UNI2 choice", "declared_in": DOC, "utc": utc(), "choice": v, "variants": rows, "dev": table})
    for k, r in rows.items():
        log(f"{k}: eligible {r['eligible']}, macro ALL {100 * r['macro_ALL']:.2f}, macro nodes {r['macro_nodes']:.0f}, max nodes {r['max_nodes']:.0f}, min ALL {100 * r['min_ALL']:.1f}, at 0.95 on {r['at_floor']}")
    log(f"choice: {v}")
    return 0


def cmd_selftest(_a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)
    check(len(VARIANTS) == 7 and len(set(VN)) == 7 and VN[0] == "base", "7 distinct variants, the first is the cell itself")
    check(Z5.parse5(CELL)[0] == "G", "the cell parses")
    x = np.arange(1, 1001)
    check(pct_len(x, 50) == 500 and pct_len(x, 99) == 990 and pct_len(x, 99.9) == 999 and pct_len(x, 100) == 1000, "percentile length: the smallest length with at least p percent of the rows at most as long")
    check(pct_len(np.array([5]), 99) == 5 and pct_len(np.empty(0), 99) == 0, "percentile length: one row and no rows")

    class Fam:
        def __init__(self, ln):
            self.indptr = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64)

    class G:
        fams = {"structural": Fam([0, 3, 5, 0, 1]), "ner": Fam([2, 0, 0, 7, 0]), "knn": Fam([0, 0, 0, 0, 0])}
    lens = row_lengths(G)
    check(sorted(lens.tolist()) == [1, 2, 3, 5, 7], "row lengths: the non-empty rows of every family of the regime")
    o4, o5 = Z9.Z4.capped_parts, Z9.Z5.capped_parts5
    with Z9.Rule(5, 3):
        pass
    check(Z9.Z4.capped_parts is o4 and Z9.Z5.capped_parts5 is o5, "the length rule is restored after a block")
    check(not any(s in " ".join((CELL,) + VN) for s in SETS), "no variant or cell names a set")

    def tab(spec):
        return {s: {v: {"ALL": a, "mean_nodes": n} for v, (a, n) in spec.items()} for s in SETS}
    c1, _ = choose_rule(tab({VN[0]: (0.8, 2000.0), VN[1]: (0.9, 1900.0), VN[2]: (0.9, 1900.0), VN[3]: (0.9, 1950.0)}), VN)
    check(c1 == VN[1], "choice: a tie on ALL and on the pool goes to the earlier variant, a larger pool loses the tie")
    t2 = tab({VN[0]: (0.8, 2000.0), VN[1]: (0.99, 2000.0)})
    t2[SETS[0]][VN[1]]["mean_nodes"] = 2600.0
    c2, r2 = choose_rule(t2, VN)
    check(c2 == VN[0] and not r2[VN[1]]["eligible"] and r2[VN[0]]["eligible"], "choice: a set over 2,500 nodes makes a variant ineligible however high its ALL")
    check(choose_rule(tab({VN[0]: (0.8, 3000.0)}), VN)[0] is None, "choice: none eligible gives no choice")
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("choose")
    for c in ("rowstats", "screen", "read"):
        p = sub.add_parser(c)
        p.add_argument("--ds", choices=tuple(s for s in SETS if s not in KBS))
        p.add_argument("--kb", choices=KBS)
        p.add_argument("--host", action="store_true")
        if c == "screen":
            p.add_argument("--chunks", type=int, default=3)
            p.add_argument("--shard", default=None)
            p.add_argument("--only", default=None)
    a = ap.parse_args()
    if a.cmd in ("rowstats", "screen", "read") and bool(a.ds) == bool(a.kb):
        stop("give exactly one of --ds and --kb")
    return {"selftest": cmd_selftest, "choose": cmd_choose, "rowstats": cmd_rowstats, "screen": cmd_screen, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
