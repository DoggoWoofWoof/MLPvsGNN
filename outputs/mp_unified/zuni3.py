"""UNI3 (docs/UNI3_PPR_POOLS.md): the pool as the top of a truncated personalised PageRank from the dense seeds, one function of the question and the graph for all ten datasets.

GST1 found the PPR top 2,000 (from the five dense seeds, three steps) holds more golds than the dense walk's pool on several graphs (gold-level shares on one chunk of 128 questions) and BRG2 found PPR a worse ORDER for a walk;
a pool is not an order, so UNI3 measures the question-level ALL of pools built from PPR scores at about the walk's size. Nothing here names a dataset; every constant is the same on all ten.
Imports zbrg1.py, zdrp1.py, zpl2g.py, zpl5g.py, zuni1.py and zgst1.py (none edited).

    python -E -P -B outputs/mp_unified/zuni3.py selftest
    python -E -P -B outputs/mp_unified/zuni3.py screen --ds D | --kb K [--chunks N] [--shard I/K] [--only VARIANT] [--host]     # N = 0 with --only: every chunk outside the development ones
    python -E -P -B outputs/mp_unified/zuni3.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zuni3.py choose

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
import zdrp1 as D1  # noqa: E402
import zgst1 as G  # noqa: E402
import zpl2g as P2  # noqa: E402
import zpl5g as Z5  # noqa: E402
import zuni1 as U1  # noqa: E402

DOC = "docs/UNI3_PPR_POOLS.md"
OUT = ROOT / "outputs" / "uni3"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS, HEAD = U1.SEEDS, U1.HEAD
N_POOL = 2100                      # distinct nodes in a pool (UNI1's pools average 2,036 to 2,126 on the sets that fill them)
STEPS_MAX = 3
CAP = G.PPR_CAP                    # a step that would gather more entries than this stops the search for that question (GST1's value)
# name, dense head first, steps, alpha
VARIANTS = (("base", None, None, None), ("pprA", False, 3, 0.15), ("dA", True, 3, 0.15), ("dB", True, 2, 0.15), ("dC", True, 3, 0.5), ("dD", True, 3, 0.05))
VN = tuple(v[0] for v in VARIANTS)
RUN = VN[1:]                       # `base` is UNI1's bfh3fu, read from outputs/uni1, never re-run here


def expand(seeds, fams, plen, steps=STEPS_MAX, cap=CAP):
    """The mass of the walk at steps 0..steps: x_0 uniform on the distinct seeds, x_(t+1)(v) = sum over u of x_t(u) * (entries u->v) / plen(u). Returns ([(nodes, mass) per step], cut);
    cut = a step would gather more than `cap` entries (the steps done are kept). Same walk as zgst1.ppr_scores, the per-step masses kept so every (steps, alpha) is a re-weighting."""
    xn = np.unique(np.asarray(seeds, dtype=np.int64))
    xm = np.full(xn.size, 1.0 / xn.size)
    layers, cut = [(xn, xm)], False
    for _t in range(steps):
        lens = [(np.asarray(f.indptr)[xn].astype(np.int64), np.asarray(f.indptr)[xn + 1].astype(np.int64)) for f in fams]
        if sum(int((e - s).sum()) for s, e in lens) > cap:
            cut = True
            break
        cols, ms = [], []
        share = xm / np.maximum(plen[xn], 1)
        for f, (st, en) in zip(fams, lens):
            ln = en - st
            tot = int(ln.sum())
            if tot == 0:
                continue
            off = np.cumsum(ln) - ln
            idx = np.arange(tot, dtype=np.int64) - np.repeat(off, ln) + np.repeat(st, ln)
            cols.append(np.asarray(f.col)[idx].astype(np.int64))
            ms.append(np.repeat(share, ln))
        if not cols:
            break
        u, inv = np.unique(np.concatenate(cols), return_inverse=True)
        xn, xm = u, np.bincount(inv, weights=np.concatenate(ms), minlength=u.size)
        layers.append((xn, xm))
    return layers, cut


def scores(layers, steps, alpha):
    """score = sum over t = 0..steps of alpha * (1 - alpha)^t * x_t, over the steps that were done. Returns (sorted nodes, scores)."""
    use = layers[:steps + 1]
    nodes = np.concatenate([n for n, _ in use])
    w = np.concatenate([alpha * (1.0 - alpha) ** t * m for t, (_, m) in enumerate(use)])
    u, inv = np.unique(nodes, return_inverse=True)
    return u, np.bincount(inv, weights=w, minlength=u.size)


def ranked(u, s):
    """Nodes by score, highest first; ties to the lower node id."""
    return u[np.lexsort((u, -s))]


def pool_of(dn, order, head, n=N_POOL):
    """The pool: the dense top-HEAD first when `head`, then the nodes in `order` (not already in it) until `n` distinct nodes or the scored nodes run out."""
    hs = np.unique(np.asarray(dn[:HEAD], dtype=np.int64)) if head else np.empty(0, dtype=np.int64)
    if hs.size >= n:
        return hs[:n]
    rest = order[~np.isin(order, hs)][:n - hs.size]
    return np.concatenate([hs, rest])


def eval_range(d, fams, plen, lo, hi, names):
    """Per question: golds and, for every wanted variant, the golds in the pool and the pool size. Returns (Q, names, head hits, cut questions)."""
    want = [v for v in VARIANTS[1:] if v[0] in names]
    rows, heads, cuts = [], [], 0
    for q in range(lo, hi):
        g = np.unique(np.asarray(d.golds[q], dtype=np.int64))
        dn = np.asarray(d.dense[q], dtype=np.int64)
        layers, cut = expand(dn[:SEEDS], fams, plen)
        cuts += int(cut)
        heads.append(int(np.isin(g, dn[:HEAD]).sum()))
        cache, ps, ss = {}, [], []
        for _nm, head, steps, alpha in want:
            if (steps, alpha) not in cache:
                u, s = scores(layers, steps, alpha)
                cache[(steps, alpha)] = ranked(u, s)
            pool = pool_of(dn, cache[(steps, alpha)], head)
            ps.append(int(np.isin(g, pool).sum()))
            ss.append(int(pool.size))
        rows.append([q, int(g.size)] + ps + ss)
    return np.asarray(rows, dtype=np.int64), [v[0] for v in want], np.asarray(heads, dtype=np.int64), cuts


def g_v1(Q, order, heads):
    """G-V1: a variant that starts from the dense head holds every gold of the head."""
    n = len(order)
    bad = []
    for k, nm in enumerate(order):
        if dict((v[0], v[1]) for v in VARIANTS)[nm] and np.any(Q[:, 2 + k] < heads):
            bad.append(nm)
    return bad


def cmd_screen(a):
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    names = [a.only] if a.only else list(RUN)
    if any(n not in RUN for n in names):
        stop(f"unknown variant {names}")
    npos = nch if int(a.chunks) == 0 else min(int(a.chunks), nch)
    pos_list = list(range(DEV, nch)) if (a.only and int(a.chunks) == 0) else list(range(npos))
    shard = U1.parse_shard(getattr(a, "shard", None))
    pos_list = [p for p in pos_list if p % shard[1] == shard[0]]
    outd = OUT / name
    outd.mkdir(parents=True, exist_ok=True)
    tag = "dev" if not a.only else a.only
    gate_p = outd / f"gate_{tag}_{shard[0]}of{shard[1]}.json"
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI3 gates", "declared_in": DOC, "set": name, "variants": names, "n_pool": N_POOL, "seeds": SEEDS, "head": HEAD, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_{tag}_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, od, heads, cuts = eval_range(d, fams, plen, lo, hi, names)
        bad, bad1 = U1.g_u0(Q, od), g_v1(Q, od, heads)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0": bad, "G-V1": bad1, "cut_questions": int(cuts), "seconds": round(time.time() - t1, 1)}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["G-U0"] or v["G-V1"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or bad1:
            stop(f"{name}: chunk {c}: G-U0 failed for {bad}, G-V1 for {bad1}")
        U1.atomic_savez(path, quest=Q, qcols=np.asarray(U1.qcols(od)), variants=np.asarray(od), head=heads, pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}): G-U0 and G-V1 PASS, {Q.shape[0]} questions, {cuts} cut, {time.time() - t1:.0f} s; {len(gates['chunks'])}/{len(pos_list)} chunks")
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
    rec = {"stage": "UNI3 read", "declared_in": DOC, "set": name, "utc": utc(), "variants": {}}
    for v in RUN:
        if v in data:
            rec["variants"][v] = {"dev": U1.summarize(data[v], lambda x: x < DEV), "heldout": U1.summarize(data[v], lambda x: x >= DEV), "all": U1.summarize(data[v], lambda x: x >= 0)}
    wjson(OUT / f"read_{name}.json", rec)
    for v, r in rec["variants"].items():
        dv, ho = r["dev"], r["heldout"]
        log(f"{name}: {v}: dev " + (f"{100 * dv['ALL']:.1f} @{dv['mean_nodes']:.0f}" if dv else "-") + "; held-out " + (f"{100 * ho['ALL']:.1f} @{ho['mean_nodes']:.0f} ({ho['questions']} q)" if ho else "-"))
    return 0


def choose_rule(table, names):
    """Section 4 of docs/UNI3_PPR_POOLS.md (UNI1's rule): eligible = mean pool at most POOL_MAX on every set; the largest macro mean of ALL over the ten sets; ties to the smaller macro mean pool, then to the earlier variant of `names`."""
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


def dev_ids(path_dir, pattern):
    ids = []
    for p in sorted(Path(path_dir).glob(pattern)):
        z = np.load(p, allow_pickle=False)
        try:
            if int(z["pos"]) < DEV:
                ids.append(np.asarray(z["quest"])[:, 0].astype(np.int64))
        finally:
            z.close()
    return np.sort(np.concatenate(ids)) if ids else np.empty(0, dtype=np.int64)


def cmd_choose(_a):
    table, g3 = {}, {}
    for s in SETS:
        p, p1 = OUT / f"read_{s}.json", ROOT / "outputs" / "uni1" / f"read_{s}.json"
        if not p.is_file() or not p1.is_file():
            stop(f"{s}: no read file (UNI3 or UNI1)")
        table[s] = {v: r["dev"] for v, r in rjson(p)["variants"].items() if r.get("dev")}
        table[s]["base"] = rjson(p1)["variants"]["bfh3fu"]["dev"]
        a3, a1 = dev_ids(OUT / s, "scr_dev_c*.npz"), dev_ids(ROOT / "outputs" / "uni1" / s, "scr_dev_c*.npz")
        g3[s] = bool(a3.size and a3.size == a1.size and np.array_equal(a3, a1))
    if not all(g3.values()):
        stop(f"G-V3 failed (the development questions of UNI3 and UNI1 differ): {g3}")
    v, rows = choose_rule(table, VN)
    wjson(OUT / "choice.json", {"stage": "UNI3 choice", "declared_in": DOC, "utc": utc(), "choice": v, "variants": rows, "dev": table, "G-V3": g3})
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

    class Fam:
        def __init__(self, rows, n):
            ip = [0]
            col = []
            for r in range(n):
                col += rows.get(r, [])
                ip.append(len(col))
            self.indptr = np.asarray(ip, dtype=np.int64)
            self.col = np.asarray(col, dtype=np.int64)
    n = 8
    fa = Fam({0: [1, 2], 1: [3], 2: [3, 4], 5: [6, 7]}, n)
    fams = [fa]
    plen = np.diff(fa.indptr).astype(np.int64)
    check(len(VARIANTS) == 6 and len(set(VN)) == 6 and VN[0] == "base" and RUN == VN[1:], "six distinct names, the first is UNI1's cell, five are run")
    check(not any(s in " ".join(VN) for s in SETS), "no variant names a set")
    lay, cut = expand([0], fams, plen)
    check(len(lay) == 3 and not cut, "the walk stops when no row is left (rows of nodes 3 and 4 are empty): three layers")
    check(np.array_equal(lay[1][0], [1, 2]) and np.allclose(lay[1][1], [0.5, 0.5]), "step 1: the mass splits over the row")
    check(np.array_equal(lay[2][0], [3, 4]) and np.allclose(lay[2][1], [0.75, 0.25]), "step 2: node 3 gets 0.5 from node 1 and 0.25 from node 2, node 4 gets 0.25")
    u, s = scores(lay, 3, 0.15)
    u0, s0, cut0 = G.ppr_scores([0], fams, plen)
    check(np.array_equal(u, u0) and np.allclose(s, s0), "scores(steps 3, alpha 0.15) equal zgst1.ppr_scores on the same graph")
    u2, s2 = scores(lay, 2, 0.15)
    check(np.array_equal(u2, u0) and np.allclose(s2, s0), "steps 2 equal steps 3 when the walk ended after step 2")
    ua, sa = scores(lay, 1, 0.5)
    check(np.array_equal(ua, [0, 1, 2]) and np.allclose(sa, [0.5, 0.125, 0.125]), "alpha 0.5, steps 1: 0.5 on the seed, 0.5 * 0.5 * 0.5 on each neighbour")
    lay2, cut2 = expand([0], fams, plen, cap=1)
    check(cut2 and len(lay2) == 1, "a step over the cap stops the search and keeps the steps done")
    o = ranked(np.array([2, 3, 5, 9]), np.array([0.1, 0.3, 0.3, 0.2]))
    check(o.tolist() == [3, 5, 9, 2], "ties in score go to the lower node id")
    dn = np.array([7, 6, 0, 1], dtype=np.int64)
    order = ranked(u, s)
    p_head = pool_of(dn, order, True, n=6)
    check(p_head.size == 6 and set(p_head.tolist()) >= {7, 6, 0, 1}, "a head pool of six nodes: the four head nodes and the two best others")
    check(set(np.unique(dn[:HEAD]).tolist()) <= set(p_head.tolist()) and len(set(p_head.tolist())) == p_head.size, "a head variant holds the whole dense head and no node twice")
    p_no = pool_of(dn, order, False, n=3)
    check(p_no.tolist() == order[:3].tolist(), "a variant without the head is the top of the order")
    p_short = pool_of(dn, order, False, n=100)
    check(p_short.size == order.size, "fewer scored nodes than the pool size: the pool is every scored node")
    Q = np.array([[0, 2, 2, 1, 5, 5]], dtype=np.int64)
    check(g_v1(Q, ["dA", "pprA"], np.array([2])) == [], "g_v1 only looks at head variants (pprA holds one of the two head golds and is not flagged)")
    check(g_v1(np.array([[0, 2, 1, 5]], dtype=np.int64), ["dA"], np.array([2])) == ["dA"], "g_v1: a head variant with fewer golds than the head holds fails")

    def tab(spec):
        return {s: {v: {"ALL": a, "mean_nodes": nn} for v, (a, nn) in spec.items()} for s in SETS}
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
    for c in ("screen", "read"):
        p = sub.add_parser(c)
        p.add_argument("--ds", choices=tuple(s for s in SETS if s not in KBS))
        p.add_argument("--kb", choices=KBS)
        p.add_argument("--host", action="store_true")
        if c == "screen":
            p.add_argument("--chunks", type=int, default=3)
            p.add_argument("--shard", default=None)
            p.add_argument("--only", default=None)
    a = ap.parse_args()
    if a.cmd in ("screen", "read") and bool(a.ds) == bool(a.kb):
        stop("give exactly one of --ds and --kb")
    return {"selftest": cmd_selftest, "choose": cmd_choose, "screen": cmd_screen, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
