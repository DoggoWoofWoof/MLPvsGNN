"""UNI6 (docs/UNI6_FUSION_COST_CURVE.md): the fusion of three orders (the walk's, the PPR's and the dense list), its cost curve over the pool size and a few variations, one function of the question and the graph for all ten datasets.

UNI5 found that a fixed budget spent on the walk's order and the PPR order (and, best, the dense list as a third voter) holds more golds than the walk's pool at the same size. UNI6 reads where that goes: the pool size (1,000 to 5,000), the fusion constant, the dense list's weight and one more PPR order.
The lists (the same as UNI5's, each cut to its first 5,000 nodes):
  A = the walk's order (dense top 200, then UNI1's `bfh3fu` expansion in descending cosine to the question; its set is the walk's pool, checked per question, G-F0);
  B = UNI3's `dA` PPR order (3 steps, alpha 0.15, five dense seeds, structural + ner stores);
  C = the dense list;
  D = the same walk's mass re-weighted with alpha 0.05 (UNI3's `dD`).
A variant is reciprocal rank fusion (score = sum over the fused lists of 1 / (k + rank), a repeated list counts again) of some of the lists, the best N nodes, ties to the lower node id.
The pools are explicit node sets. Nothing here names a dataset; every constant is the same on all ten.
Imports zbrg1.py, zdrp1.py, zgst1.py, zpl2g.py, zpl3g.py, zpl5g.py, zuni1.py, zuni3.py and zuni4.py (none edited).

    python -E -P -B outputs/mp_unified/zuni6.py selftest
    python -E -P -B outputs/mp_unified/zuni6.py screen --ds D | --kb K [--chunks N] [--shard I/K] [--only VARIANT] [--host]     # N = 0 with --only: every chunk outside the development ones
    python -E -P -B outputs/mp_unified/zuni6.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zuni6.py choose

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
import zpl3g as Z3  # noqa: E402
import zpl5g as Z5  # noqa: E402
import zuni1 as U1  # noqa: E402
import zuni3 as U3  # noqa: E402
import zuni4 as U4  # noqa: E402

DOC = "docs/UNI6_FUSION_COST_CURVE.md"
OUT = ROOT / "outputs" / "uni6"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS, HEAD = U1.SEEDS, U1.HEAD
CELL = U4.CELL
KCELL = CELL + "+top2000"                       # the same walk with a question-cosine order of its expansion (the engine builds `ro['q']` for it)
STEPS, ALPHA = U4.STEPS, U4.ALPHA
LIST_B = 5000                                   # the PPR list is cut to its first 5,000 nodes
ALPHA_D = 0.05                                  # list D: the same walk's mass with this alpha
# name, how, k, N, lists
VARIANTS = (("base", None, None, None, None), ("r3x", "rrf", 60, 2500, "ABC"), ("r3k20", "rrf", 20, 2500, "ABC"), ("r3k600", "rrf", 600, 2500, "ABC"), ("r4c", "rrf", 60, 2500, "ABCC"), ("r4d", "rrf", 60, 2500, "ABCD"),
            ("r3n1000", "rrf", 60, 1000, "ABC"), ("r3n1500", "rrf", 60, 1500, "ABC"), ("r3n3500", "rrf", 60, 3500, "ABC"), ("r3n5000", "rrf", 60, 5000, "ABC"))
VN = tuple(v[0] for v in VARIANTS)
RUN = VN[1:]


def rrf_pool(lists, k, n):
    """Reciprocal rank fusion: score(v) = sum over lists of 1 / (k + rank), rank from 1, absent = 0; the n best, ties to the lower node id."""
    nodes = np.concatenate([np.asarray(x, dtype=np.int64) for x in lists])
    w = np.concatenate([1.0 / (k + 1.0 + np.arange(len(x))) for x in lists])
    u, inv = np.unique(nodes, return_inverse=True)
    s = np.bincount(inv, weights=w, minlength=u.size)
    return u[np.lexsort((u, -s))][:n]


def walk_order(dn, exp, ro):
    """A: the dense top 200 in dense rank, then the expansion nodes not in it in the cosine order `ro`."""
    d200 = np.asarray(dn[:HEAD], dtype=np.int64)
    ex = np.asarray(exp, dtype=np.int64)[np.asarray(ro, dtype=np.int64)]
    return np.concatenate([d200, ex[~np.isin(ex, d200)]])


def pool_for(spec, a, b, c, d):
    _nm, how, k, n, lists = spec
    ls = {"A": a, "B": b, "C": c, "D": d}
    return rrf_pool([ls[x] for x in lists], k, n)


def eval_range(op, d, plan, fams, plen, lo, hi, names):
    """Per question: golds and, for the walk alone and every wanted variant, the golds in the pool and the pool size. Returns (Q, names, cut questions, questions where A differs from the engine's walk pool)."""
    want = [v for v in VARIANTS if v[0] in names or v[0] == "base"]
    (wkey,) = list(plan.walks)
    rows, cuts, a_bad = [], 0, 0
    for q, st, _seeds, _qv in B.states(op, d, plan, lo, hi):
        g = np.unique(np.asarray(d.golds[q], dtype=np.int64))
        P = np.zeros(plan.C, dtype=np.int16)
        S = np.zeros(plan.C, dtype=np.int32)
        Z3.grade3(plan, st, g, P, S)
        p0, s0 = int(P[0]), int(S[0])
        dn = np.asarray(d.dense[q], dtype=np.int64)
        wk = st.W[wkey]
        a = walk_order(dn, wk.exp, wk.ro["q"])
        a_bad += int(a.size != s0 or int(np.isin(g, a).sum()) != p0 or np.unique(a).size != a.size)
        layers, cut = U3.expand(dn[:SEEDS], fams, plen)
        cuts += int(cut)
        u, s = U3.scores(layers, STEPS, ALPHA)
        b = U3.ranked(u, s)[:LIST_B]
        c = dn[:LIST_B]
        du, ds = U3.scores(layers, STEPS, ALPHA_D)
        dl = U3.ranked(du, ds)[:LIST_B]
        ps, ss = [], []
        for spec in want:
            if spec[1] is None:
                p, sz = p0, s0
            else:
                pool = pool_for(spec, a, b, c, dl)
                p, sz = int(np.isin(g, pool).sum()), int(pool.size)
            ps.append(p)
            ss.append(sz)
        rows.append([q, int(g.size)] + ps + ss)
    return np.asarray(rows, dtype=np.int64), [v[0] for v in want], cuts, a_bad


def g_f1(Q, order):
    """G-F1: a fused pool has at most N nodes and at least min(N, the walk's nodes) (the walk's own list is one of the lists fused)."""
    n = len(order)
    ix = {nm: k for k, nm in enumerate(order)}
    sb = Q[:, 2 + n + ix["base"]]
    bad = []
    for spec in VARIANTS[1:]:
        nm = spec[0]
        if nm not in ix:
            continue
        s = Q[:, 2 + n + ix[nm]]
        if np.any(s > spec[3]) or np.any(s < np.minimum(spec[3], sb)):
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
    plan = Z5.Plan5([CELL, KCELL])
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
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI6 gates", "declared_in": DOC, "set": name, "variants": ["base"] + names, "cell": CELL, "list_b": LIST_B, "steps": STEPS, "alpha": ALPHA, "seeds": SEEDS, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_{tag}_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, od, cuts, a_bad = eval_range(op, d, plan, fams, plen, lo, hi, names)
        bad, bad1 = U1.g_u0(Q, od), g_f1(Q, od)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0": bad, "G-F1": bad1, "G-F0_questions_differing": int(a_bad), "cut_questions": int(cuts), "seconds": round(time.time() - t1, 1)}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["G-U0"] or v["G-F1"] or v["G-F0_questions_differing"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or bad1 or a_bad:
            stop(f"{name}: chunk {c}: G-U0 failed for {bad}, G-F1 for {bad1}, G-F0 on {a_bad} questions")
        U1.atomic_savez(path, quest=Q, qcols=np.asarray(U1.qcols(od)), variants=np.asarray(od), pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}): G-U0, G-F0 and G-F1 PASS, {Q.shape[0]} questions, {cuts} cut, {time.time() - t1:.0f} s; {len(gates['chunks'])}/{len(pos_list)} chunks")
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
    rec = {"stage": "UNI6 read", "declared_in": DOC, "set": name, "utc": utc(), "G-W1": U4.w1_check(name, data), "variants": {}}
    for v in VN:
        if v in data:
            rec["variants"][v] = {"dev": U1.summarize(data[v], lambda x: x < DEV), "heldout": U1.summarize(data[v], lambda x: x >= DEV), "all": U1.summarize(data[v], lambda x: x >= 0)}
    wjson(OUT / f"read_{name}.json", rec)
    log(f"{name}: G-W1 {rec['G-W1']}")
    for v, r in rec["variants"].items():
        dv, ho = r["dev"], r["heldout"]
        log(f"{name}: {v}: dev " + (f"{100 * dv['ALL']:.1f} @{dv['mean_nodes']:.0f}" if dv else "-") + "; held-out " + (f"{100 * ho['ALL']:.1f} @{ho['mean_nodes']:.0f} ({ho['questions']} q)" if ho else "-"))
    return 0


def cmd_choose(_a):
    table, g3, w1 = {}, {}, {}
    for s in SETS:
        p = OUT / f"read_{s}.json"
        if not p.is_file():
            stop(f"{s}: no read file")
        rec = rjson(p)
        table[s] = {v: r["dev"] for v, r in rec["variants"].items() if r.get("dev")}
        w1[s] = bool(rec["G-W1"]["equal"] and rec["G-W1"]["questions"] > 0)
        a5, a1 = U3.dev_ids(OUT / s, "scr_dev_c*.npz"), U3.dev_ids(ROOT / "outputs" / "uni1" / s, "scr_dev_c*.npz")
        g3[s] = bool(a5.size and a5.size == a1.size and np.array_equal(a5, a1))
    if not all(g3.values()):
        stop(f"G-V3 failed (the development questions of UNI6 and UNI1 differ): {g3}")
    if not all(w1.values()):
        stop(f"G-W1 failed (the recomputed walk differs from UNI1's bfh3fu): {w1}")
    v, rows = U3.choose_rule(table, VN)
    refs = {}
    for k in ("uni3", "uni4"):
        p = ROOT / "outputs" / k / "choice.json"
        refs[k] = rjson(p).get("choice") if p.is_file() else None
    wjson(OUT / "choice.json", {"stage": "UNI6 choice", "declared_in": DOC, "utc": utc(), "choice": v, "variants": rows, "dev": table, "G-V3": g3, "G-W1": w1, "reference_choices": refs})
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

    plan = Z5.Plan5([CELL, KCELL])
    (wkey,) = list(plan.walks)
    check(plan.walk_rvs[wkey] == ["q"] and plan.C == 2, "the two cells share one walk and the engine builds the question-cosine order for it")
    check(len(VN) == 10 and len(set(VN)) == 10 and VN[0] == "base", "ten distinct names, the first is the walk alone")
    check(not any(s in " ".join(VN) for s in SETS), "no variant names a set")
    check(all(set(v[4]) <= set("ABCD") for v in VARIANTS[1:]) and all(v[1] == "rrf" for v in VARIANTS[1:]), "every variant fuses the lists A, B, C, D by reciprocal rank fusion")
    check(sorted(v[3] for v in VARIANTS[1:] if v[3] > U1.POOL_MAX) == [3500, 5000], "two variants are over the 2,500 ceiling (the cost curve's upper end)")
    a = np.array([5, 6, 7, 8, 9], dtype=np.int64)
    rng = np.random.default_rng(3)
    good = True
    for _ in range(30):
        ls = [rng.permutation(60)[:int(rng.integers(5, 60))].astype(np.int64) for _k in range(int(rng.integers(2, 5)))]
        k = int(rng.choice([1, 20, 60, 600]))
        n = int(rng.integers(1, 80))
        sc = {}
        for x in ls:
            for r, v in enumerate(x.tolist(), 1):
                sc[v] = sc.get(v, 0.0) + 1.0 / (k + r)
        ref = sorted(sc, key=lambda v: (-sc[v], v))[:n]
        good = good and rrf_pool(ls, k, n).tolist() == ref
    check(good, "rrf_pool equals a brute-force reciprocal rank fusion (30 random list sets of two to four lists, k = 1, 20, 60, 600; ties to the lower node id)")
    check(rrf_pool([a], 60, 3).tolist() == [5, 6, 7], "rrf: one list keeps its order")
    check(rrf_pool([a, a], 60, 5).tolist() == a.tolist(), "rrf: a repeated list keeps its order (its weight doubles)")
    a3, b2 = np.array([1, 2, 3], dtype=np.int64), np.array([3, 4], dtype=np.int64)
    check(rrf_pool([a3, b2], 60, 2).tolist() == [3, 1] and rrf_pool([a3, b2, b2], 60, 2).tolist() == [3, 4], "rrf: a list repeated moves its nodes up (node 4, rank 2 of the repeated list, passes node 1)")
    spec = ("x", "rrf", 60, 3, "ABCD")
    A_, B_, C_, D_ = a, a[::-1].copy(), a, a[::-1].copy()
    check(pool_for(spec, A_, B_, C_, D_).tolist() == rrf_pool([A_, B_, C_, D_], 60, 3).tolist() and pool_for(("x", "rrf", 60, 3, "ACC"), A_, B_, C_, D_).tolist() == rrf_pool([A_, C_, C_], 60, 3).tolist(), "pool_for takes the lists by their letters, a letter repeated is a list repeated")
    dn = np.arange(1000, 1300, dtype=np.int64)
    exp = np.array([1005, 50, 51, 52, 53], dtype=np.int64)
    ro = np.array([2, 0, 4, 1, 3])
    w = walk_order(dn, exp, ro)
    check(w[:200].tolist() == dn[:200].tolist() and w[200:].tolist() == [51, 53, 50, 52], "walk order: dense top 200 then the expansion by the cosine order, nodes already in the head dropped")
    check(np.unique(w).size == w.size, "walk order has no node twice")

    def mk(sizes):
        Q = np.zeros((2, 2 + 2 * len(VN)), dtype=np.int64)
        Q[:, 1] = 3
        Q[:, 2:2 + len(VN)] = 1
        for k, nm in enumerate(VN):
            Q[:, 2 + len(VN) + k] = sizes.get(nm, [v[3] for v in VARIANTS if v[0] == nm][0] or 2000)
        return Q
    full = {"base": 2000}
    check(g_f1(mk(full), list(VN)) == [], "g_f1 passes pools of exactly N when the walk holds fewer than N")
    full2 = dict(full)
    full2["r3x"] = 2501
    check(g_f1(mk(full2), list(VN)) == ["r3x"], "g_f1 flags a pool over N")
    full3 = dict(full)
    full3["r3n1000"] = 900
    check(g_f1(mk(full3), list(VN)) == ["r3n1000"], "g_f1 flags a pool smaller than min(N, the walk's nodes)")
    c1, _ = U3.choose_rule({s: {"base": {"ALL": 0.8, "mean_nodes": 2000.0}, "r3x": {"ALL": 0.85, "mean_nodes": 2500.0}, "r3k20": {"ALL": 0.85, "mean_nodes": 2500.0}} for s in SETS}, VN)
    check(c1 == "r3x", "choice: a tie goes to the earlier variant")
    c2, r2 = U3.choose_rule({s: {"base": {"ALL": 0.8, "mean_nodes": 2000.0}, "r3n5000": {"ALL": 0.99, "mean_nodes": 5000.0}} for s in SETS}, VN)
    check(c2 == "base" and not r2["r3n5000"]["eligible"], "choice: a pool over 2,500 nodes is never eligible")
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
