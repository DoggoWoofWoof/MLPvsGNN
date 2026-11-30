"""UNI7 (docs/UNI7_COMPLETION_AND_FEEDBACK_SEEDS.md): the completion curve of the four orders and of their fusions (the node budget each set needs), the membership of every gold in the four orders, and one more PPR order seeded from the head of the fused order, one function of the question and the graph for all ten datasets.

The lists (the same as UNI6's, each cut to its first 5,000 nodes):
  A = the walk's order (dense top 200, then UNI1's `bfh3fu` expansion in descending cosine to the question; its set is the walk's pool, checked per question, G-F0);
  B = UNI3's `dA` PPR order from the five dense seeds (three steps, alpha 0.15, structural + ner stores);
  C = the dense list;
  D = the same walk's mass with alpha 0.05 (UNI3's `dD`).
The fused orders (reciprocal rank fusion, k = 60, over every node in any list; ties to the lower node id):
  F3 = A, B, C (UNI6's `r3x` and `r3n*` are its heads); F = A, B, C, D (UNI6's `r4d` is its first 2,500 nodes).
One more PPR order E from other seeds, the same walk (three steps, alpha 0.15, uniform on the distinct seeds), cut to 5,000 nodes, fused with A, B, C, D:
  F10, F20, F50: E seeded with the first 10, 20 or 50 nodes of F (the feedback of the fused order);
  Fd20: E seeded with the dense top 20 (the control: more seeds without the feedback).
Per question the completion position of an order is the smallest N for which its first N nodes hold every gold (NBIG when a gold is in none of it): one pass gives the question-level ALL at every pool size.
Per gold its membership in A, B, C, D (sixteen patterns) is counted.
Pools are explicit node sets, the first N nodes of a fused order. Nothing here names a dataset; every constant is the same on all ten.
Imports zbrg1.py, zdrp1.py, zgst1.py, zpl2g.py, zpl3g.py, zpl5g.py, zuni1.py, zuni3.py, zuni4.py and zuni6.py (none edited).

    python -E -P -B outputs/mp_unified/zuni7.py selftest
    python -E -P -B outputs/mp_unified/zuni7.py screen --ds D | --kb K [--chunks N] [--shard I/K] [--only VARIANT] [--host]     # N = 0 with --only: every chunk outside the development ones
    python -E -P -B outputs/mp_unified/zuni7.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zuni7.py choose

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
from types import SimpleNamespace  # noqa: E402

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
import zuni6 as U6  # noqa: E402

DOC = "docs/UNI7_COMPLETION_AND_FEEDBACK_SEEDS.md"
OUT = ROOT / "outputs" / "uni7"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS, HEAD = U1.SEEDS, U1.HEAD
CELL, KCELL = U6.CELL, U6.KCELL
STEPS, ALPHA, ALPHA_D, LIST_B = U6.STEPS, U6.ALPHA, U6.ALPHA_D, U6.LIST_B
K_RRF = 60
NBIG = 10 ** 9                                   # "none": a gold is not in the order
GRID = (500, 1000, 1500, 2000, 2500, 3500, 5000, 7500, 10000, 15000)
ORDERS = ("A", "B", "C", "D", "F3", "F", "Fd20", "F10", "F20", "F50")
NPAT = 16                                        # membership of a gold in A, B, C, D: bit 0 A, bit 1 B, bit 2 C, bit 3 D
# order key -> how E is seeded: (source, number of seeds)
SEEDING = {"Fd20": ("dense", 20), "F10": ("fused", 10), "F20": ("fused", 20), "F50": ("fused", 50)}
# name, the fused order the pool is the head of, N
VARIANTS = (("base", None, None), ("r4d", "F", 2500), ("dm20", "Fd20", 2500), ("fm10", "F10", 2500), ("fm20", "F20", 2500), ("fm50", "F50", 2500), ("fm20n2100", "F20", 2100))
VN = tuple(v[0] for v in VARIANTS)
RUN = VN[1:]
SIZES_6 = {"r3n1000": 1000, "r3n1500": 1500, "r3x": 2500, "r3n3500": 3500, "r3n5000": 5000}   # UNI6's three-list pools, read back against the completion position of F3 (G-R2)


def need(order, g):
    """The completion position: the smallest N such that the first N nodes of `order` hold every node of `g` (0 for no gold; NBIG when one is not in the order)."""
    g = np.asarray(g, dtype=np.int64)
    if g.size == 0:
        return 0
    x = np.asarray(order, dtype=np.int64)
    first = {}
    for i in np.flatnonzero(np.isin(x, g)).tolist():
        first.setdefault(int(x[i]), i + 1)
    return int(max(first.get(int(v), NBIG) for v in g.tolist()))


def e_list(kind, m, dn, f, fams, plen):
    """E: the PPR order (three steps, alpha 0.15) from the first m nodes of the dense list (kind 'dense') or of the fused order f (kind 'fused'); cut to LIST_B. Returns (order, cut)."""
    seeds = np.asarray(dn[:m] if kind == "dense" else f[:m], dtype=np.int64)
    layers, cut = U3.expand(seeds, fams, plen)
    u, s = U3.scores(layers, STEPS, ALPHA)
    return U3.ranked(u, s)[:LIST_B], bool(cut)


def eval_range(op, d, plan, fams, plen, lo, hi, names, with_curve):
    """Per question: golds and, for the walk alone and every wanted variant, the golds in the pool and the pool size; with `with_curve` also the completion positions of the ten orders and the gold counts of the sixteen patterns.
    Returns (Q, curve or None, names, questions where the first PPR search was cut, questions where an E search was cut, questions where A differs from the engine's walk pool)."""
    want = [v for v in VARIANTS if v[0] in names or v[0] == "base"]
    keys = {v[1] for v in want if v[1]} | (set(ORDERS) if with_curve else set())
    (wkey,) = list(plan.walks)
    rows, crows, cuts, ecuts, a_bad = [], [], 0, 0, 0
    for q, st, _seeds, _qv in B.states(op, d, plan, lo, hi):
        g = np.unique(np.asarray(d.golds[q], dtype=np.int64))
        P = np.zeros(plan.C, dtype=np.int16)
        S = np.zeros(plan.C, dtype=np.int32)
        Z3.grade3(plan, st, g, P, S)
        p0, s0 = int(P[0]), int(S[0])
        dn = np.asarray(d.dense[q], dtype=np.int64)
        wk = st.W[wkey]
        a = U6.walk_order(dn, wk.exp, wk.ro["q"])
        a_bad += int(a.size != s0 or int(np.isin(g, a).sum()) != p0 or np.unique(a).size != a.size)
        layers, cut = U3.expand(dn[:SEEDS], fams, plen)
        cuts += int(cut)
        u, s = U3.scores(layers, STEPS, ALPHA)
        b = U3.ranked(u, s)[:LIST_B]
        c = dn[:LIST_B]
        du, ds = U3.scores(layers, STEPS, ALPHA_D)
        dl = U3.ranked(du, ds)[:LIST_B]
        ords = {"A": a, "B": b, "C": c, "D": dl}
        if keys & {"F3"}:
            ords["F3"] = U6.rrf_pool([a, b, c], K_RRF, NBIG)
        if keys - {"A", "B", "C", "D", "F3"}:
            f = U6.rrf_pool([a, b, c, dl], K_RRF, NBIG)
            ords["F"] = f
            ec = False
            for key in sorted(keys & set(SEEDING)):
                kind, m = SEEDING[key]
                e, ct = e_list(kind, m, dn, f, fams, plen)
                ec = ec or ct
                ords[key] = U6.rrf_pool([a, b, c, dl, e], K_RRF, NBIG)
            ecuts += int(ec)
        ps, ss = [], []
        for _nm, key, n in want:
            if key is None:
                p, sz = p0, s0
            else:
                pool = ords[key][:n]
                p, sz = int(np.isin(g, pool).sum()), int(pool.size)
            ps.append(p)
            ss.append(sz)
        rows.append([q, int(g.size)] + ps + ss)
        if with_curve:
            pat = np.isin(g, a).astype(np.int64) + 2 * np.isin(g, b) + 4 * np.isin(g, c) + 8 * np.isin(g, dl)
            crows.append([q] + [need(ords[k], g) for k in ORDERS] + np.bincount(pat, minlength=NPAT).tolist())
    curve = np.asarray(crows, dtype=np.int64) if with_curve else None
    return np.asarray(rows, dtype=np.int64), curve, [v[0] for v in want], cuts, ecuts, a_bad


def g_f1(Q, order):
    """G-F1: a pool has at most N nodes and at least min(N, the walk's nodes) (the walk's own list is one of the lists fused)."""
    n = len(order)
    ix = {nm: k for k, nm in enumerate(order)}
    sb = Q[:, 2 + n + ix["base"]]
    bad = []
    for nm, _key, cap in VARIANTS[1:]:
        if nm not in ix:
            continue
        s = Q[:, 2 + n + ix[nm]]
        if np.any(s > cap) or np.any(s < np.minimum(cap, sb)):
            bad.append(nm)
    return bad


def g_c1(Q, order, C):
    """G-C1: on every question a pool holds every gold exactly when the completion position of its order is at most N."""
    if C is None:
        return []
    if C.shape[0] != Q.shape[0] or not np.array_equal(C[:, 0], Q[:, 0]):
        return ["rows"]
    ix = {nm: k for k, nm in enumerate(order)}
    bad = []
    for nm, key, cap in VARIANTS[1:]:
        if nm in ix and not np.array_equal(Q[:, 2 + ix[nm]] == Q[:, 1], C[:, 1 + ORDERS.index(key)] <= cap):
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
    with_curve = not a.only
    gate_p = outd / f"gate_{tag}_{shard[0]}of{shard[1]}.json"
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI7 gates", "declared_in": DOC, "set": name, "variants": ["base"] + names, "cell": CELL, "list_b": LIST_B, "steps": STEPS, "alpha": ALPHA, "alpha_d": ALPHA_D, "seeds": SEEDS, "k_rrf": K_RRF, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_{tag}_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, curve, od, cuts, ecuts, a_bad = eval_range(op, d, plan, fams, plen, lo, hi, names, with_curve)
        bad, bad1, bad2 = U1.g_u0(Q, od), g_f1(Q, od), g_c1(Q, od, curve)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0": bad, "G-F1": bad1, "G-C1": bad2, "G-F0_questions_differing": int(a_bad), "cut_questions": int(cuts), "e_cut_questions": int(ecuts), "seconds": round(time.time() - t1, 1)}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["G-U0"] or v["G-F1"] or v["G-C1"] or v["G-F0_questions_differing"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or bad1 or bad2 or a_bad:
            stop(f"{name}: chunk {c}: G-U0 failed for {bad}, G-F1 for {bad1}, G-C1 for {bad2}, G-F0 on {a_bad} questions")
        arrs = {"quest": Q, "qcols": np.asarray(U1.qcols(od)), "variants": np.asarray(od), "pos": np.asarray(pos), "chunk": np.asarray(c)}
        if curve is not None:
            arrs["curve"] = curve
            arrs["orders"] = np.asarray(ORDERS)
        U1.atomic_savez(path, **arrs)
        log(f"{name}: chunk {c} (position {pos}): G-U0, G-F0, G-F1 and G-C1 PASS, {Q.shape[0]} questions, {cuts} cut, {ecuts} E cut, {time.time() - t1:.0f} s; {len(gates['chunks'])}/{len(pos_list)} chunks")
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


def load_curve(name):
    rows = []
    for p in sorted((OUT / name).glob("scr_dev_c*.npz")):
        z = np.load(p, allow_pickle=False)
        try:
            if "curve" in z.files:
                rows.append(z["curve"])
        finally:
            z.close()
    return np.concatenate(rows) if rows else None


def curve_summary(C):
    """Per order: the share of questions complete at each N of GRID, the ceiling (every gold somewhere in the order), the median and the 90th percentile of the completion position among the questions that complete; the gold counts of the sixteen patterns."""
    out = {"questions": int(C.shape[0]), "grid": list(GRID), "orders": {}}
    for j, k in enumerate(ORDERS):
        x = C[:, 1 + j]
        fin = x < NBIG
        out["orders"][k] = {"ceiling": float(fin.mean()), "ALL_at": {str(n): float((x <= n).mean()) for n in GRID},
                            "median_need": float(np.median(x[fin])) if fin.any() else None, "p90_need": float(np.quantile(x[fin], 0.9)) if fin.any() else None}
    pc = C[:, 1 + len(ORDERS):1 + len(ORDERS) + NPAT].sum(axis=0)
    out["patterns"] = {"bits": "1 A, 2 B, 4 C, 8 D", "golds": int(pc.sum()), "counts": [int(x) for x in pc]}
    return out


def cross_check(name, data, C):
    """G-R1: UNI6's recorded `r4d` (golds in the pool, pool size) equals this page's `r4d` on every question both hold.
    G-R2: UNI6's three-list pools (`r3n1000`, `r3n1500`, `r3x`, `r3n3500`, `r3n5000`) hold every gold exactly when this page's completion position of F3 is at most that size, on every question both hold."""
    ref = U6.load_screen(name)
    res = {"G-R1": {"questions": 0, "equal": None}, "G-R2": {"questions": 0, "equal": None}}
    if "r4d" in ref and "r4d" in data:
        q6, _n6, p6, s6, _x6 = ref["r4d"]
        q7, _n7, p7, s7, _x7 = data["r4d"]
        i6 = {int(q): k for k, q in enumerate(q6)}
        com = [(i6[int(q)], k) for k, q in enumerate(q7) if int(q) in i6]
        if com:
            x, y = np.asarray([t[0] for t in com]), np.asarray([t[1] for t in com])
            res["G-R1"] = {"questions": int(len(com)), "equal": bool(np.array_equal(p6[x], p7[y]) and np.array_equal(s6[x], s7[y]))}
    if C is not None and all(v in ref for v in SIZES_6):
        need3 = {int(q): int(v) for q, v in zip(C[:, 0], C[:, 1 + ORDERS.index("F3")])}
        ok, tot = True, 0
        for v, n in SIZES_6.items():
            qv, ngv, pv, _sv, _xv = ref[v]
            sel = [k for k, q in enumerate(qv) if int(q) in need3]
            tot = max(tot, len(sel))
            ok = ok and bool(sel) and all((pv[k] == ngv[k]) == (need3[int(qv[k])] <= n) for k in sel)
        res["G-R2"] = {"questions": int(tot), "equal": bool(ok)}
    return res


def cmd_read(a):
    name = a.ds or a.kb
    data = load_screen(name)
    if not data:
        stop(f"{name}: no screen files")
    C = load_curve(name)
    rec = {"stage": "UNI7 read", "declared_in": DOC, "set": name, "utc": utc(), "G-W1": U4.w1_check(name, data), "variants": {}}
    rec.update(cross_check(name, data, C))
    for v in VN:
        if v in data:
            rec["variants"][v] = {"dev": U1.summarize(data[v], lambda x: x < DEV), "heldout": U1.summarize(data[v], lambda x: x >= DEV), "all": U1.summarize(data[v], lambda x: x >= 0)}
    if C is not None:
        rec["curve"] = curve_summary(C)
    wjson(OUT / f"read_{name}.json", rec)
    log(f"{name}: G-W1 {rec['G-W1']}, G-R1 {rec['G-R1']}, G-R2 {rec['G-R2']}")
    for v, r in rec["variants"].items():
        dv, ho = r["dev"], r["heldout"]
        log(f"{name}: {v}: dev " + (f"{100 * dv['ALL']:.1f} @{dv['mean_nodes']:.0f}" if dv else "-") + "; held-out " + (f"{100 * ho['ALL']:.1f} @{ho['mean_nodes']:.0f} ({ho['questions']} q)" if ho else "-"))
    if C is not None:
        for k, r in rec["curve"]["orders"].items():
            log(f"{name}: order {k}: ceiling {100 * r['ceiling']:.1f}, ALL at 2,500 {100 * r['ALL_at']['2500']:.1f}, at 5,000 {100 * r['ALL_at']['5000']:.1f}, median {r['median_need']}, p90 {r['p90_need']}")
    return 0


def cmd_choose(_a):
    table, g3, w1, r1, r2 = {}, {}, {}, {}, {}
    for s in SETS:
        p = OUT / f"read_{s}.json"
        if not p.is_file():
            stop(f"{s}: no read file")
        rec = rjson(p)
        table[s] = {v: r["dev"] for v, r in rec["variants"].items() if r.get("dev")}
        w1[s] = bool(rec["G-W1"]["equal"] and rec["G-W1"]["questions"] > 0)
        r1[s] = bool(rec["G-R1"]["equal"] and rec["G-R1"]["questions"] > 0)
        r2[s] = bool(rec["G-R2"]["equal"] and rec["G-R2"]["questions"] > 0)
        a7, a1 = U3.dev_ids(OUT / s, "scr_dev_c*.npz"), U3.dev_ids(ROOT / "outputs" / "uni1" / s, "scr_dev_c*.npz")
        g3[s] = bool(a7.size and a7.size == a1.size and np.array_equal(a7, a1))
    if not all(g3.values()):
        stop(f"G-V3 failed (the development questions of UNI7 and of UNI1 differ): {g3}")
    for nm, gv in (("G-W1", w1), ("G-R1", r1), ("G-R2", r2)):
        if not all(gv.values()):
            stop(f"{nm} failed: {gv}")
    v, rows = U3.choose_rule(table, VN)
    refs = {}
    for k in ("uni3", "uni4", "uni5", "uni6"):
        p = ROOT / "outputs" / k / "choice.json"
        refs[k] = rjson(p).get("choice") if p.is_file() else None
    wjson(OUT / "choice.json", {"stage": "UNI7 choice", "declared_in": DOC, "utc": utc(), "choice": v, "variants": rows, "dev": table, "G-V3": g3, "G-W1": w1, "G-R1": r1, "G-R2": r2, "reference_choices": refs})
    for k, r in rows.items():
        log(f"{k}: eligible {r['eligible']}, macro ALL {100 * r['macro_ALL']:.2f}, macro nodes {r['macro_nodes']:.0f}, max nodes {r['max_nodes']:.0f}, min ALL {100 * r['min_ALL']:.1f}, at 0.95 on {r['at_floor']}")
    log(f"choice: {v}")
    return 0


def summary_check():
    C = np.zeros((4, 1 + len(ORDERS) + NPAT), dtype=np.int64)
    C[:, 0] = np.arange(4)
    C[:, 1:1 + len(ORDERS)] = np.array([100, 600, 2600, 5100])[:, None]
    C[3, 1:1 + len(ORDERS)] = NBIG
    C[:, 1 + len(ORDERS)] = 1
    r = curve_summary(C)
    o = r["orders"]["F"]
    return (o["ceiling"] == 0.75 and o["ALL_at"]["500"] == 0.25 and o["ALL_at"]["2500"] == 0.5 and o["ALL_at"]["10000"] == 0.75 and o["median_need"] == 600.0
            and r["patterns"]["golds"] == 4 and r["patterns"]["counts"][0] == 4 and len(r["patterns"]["counts"]) == NPAT)


def cross_check_test():
    """cross_check on constructed UNI6 records in a temporary directory (U6.OUT is pointed there and restored)."""
    import tempfile
    q = np.array([11, 12, 13])
    ng = np.array([2, 2, 1])
    need3 = np.array([900, 3000, NBIG])                  # completion positions of F3 per question
    names6 = ["base", "r4d"] + list(SIZES_6)
    old = U6.OUT
    res = []
    try:
        with tempfile.TemporaryDirectory() as tdir:
            U6.OUT = Path(tdir)
            (U6.OUT / "x").mkdir()
            P6 = np.zeros((3, len(names6)), dtype=np.int64)
            S6 = np.full((3, len(names6)), 2500, dtype=np.int64)
            P6[:, 1] = [2, 1, 0]
            for k, v in enumerate(names6[2:], 2):
                P6[:, k] = np.where(need3 <= SIZES_6[v], ng, ng - 1)
            Q6 = np.column_stack([q, ng, P6, S6])
            np.savez(U6.OUT / "x" / "scr_dev_c0000.npz", quest=Q6, variants=np.asarray(names6), pos=np.asarray(0))
            C = np.zeros((3, 1 + len(ORDERS) + NPAT), dtype=np.int64)
            C[:, 0] = q
            C[:, 1 + ORDERS.index("F3")] = need3
            good7 = {"r4d": (q, ng, np.array([2, 1, 0]), np.full(3, 2500), np.zeros(3, dtype=np.int64))}
            bad7 = {"r4d": (q, ng, np.array([2, 2, 0]), np.full(3, 2500), np.zeros(3, dtype=np.int64))}
            r = cross_check("x", good7, C)
            res.append(r["G-R1"] == {"questions": 3, "equal": True} and r["G-R2"] == {"questions": 3, "equal": True})
            rb = cross_check("x", bad7, C)
            Cb = C.copy()
            Cb[0, 1 + ORDERS.index("F3")] = 1200      # question 11 now needs 1,200 nodes: r3n1000 holding every gold disagrees
            rc = cross_check("x", good7, Cb)
            res.append(rb["G-R1"]["equal"] is False and rb["G-R2"]["equal"] is True and rc["G-R2"]["equal"] is False)
    finally:
        U6.OUT = old
    return res[0], res[1]


def cmd_selftest(_a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)

    plan = Z5.Plan5([CELL, KCELL])
    (wkey,) = list(plan.walks)
    check(plan.walk_rvs[wkey] == ["q"] and plan.C == 2, "the two cells share one walk and the engine builds the question-cosine order for it")
    check(len(VN) == 7 and len(set(VN)) == 7 and VN[0] == "base", "seven distinct names, the first is the walk alone")
    check(not any(s in " ".join(VN) + " ".join(ORDERS) for s in SETS), "no variant or order names a set")
    check(all(v[1] in ("F",) + tuple(SEEDING) for v in VARIANTS[1:]), "every variant's order is F or one of the four orders with E")
    check(all(v[2] <= U1.POOL_MAX for v in VARIANTS[1:]) and len(ORDERS) == 10 and set(SEEDING) | {"A", "B", "C", "D", "F3", "F"} == set(ORDERS), "every pool is within the 2,500 ceiling; ten orders")
    check(U6.LIST_B == 5000 and U6.STEPS == 3 and abs(U6.ALPHA - 0.15) < 1e-12 and abs(U6.ALPHA_D - 0.05) < 1e-12 and K_RRF == 60, "the PPR walks and the fusion constant are UNI6's (3 steps, alpha 0.15 and 0.05, k = 60, lists of 5,000)")
    check([v for v in U6.VARIANTS if v[0] == "r4d"][0][1:] == ("rrf", 60, 2500, "ABCD") and [v for v in U6.VARIANTS if v[0] == "r3x"][0][1:] == ("rrf", 60, 2500, "ABC"), "UNI6's r4d is the first 2,500 nodes of F and its r3x of F3")
    rng = np.random.default_rng(7)
    good = True
    for _ in range(60):
        x = rng.permutation(80)[:int(rng.integers(5, 80))].astype(np.int64)
        g = np.unique(rng.integers(0, 80, int(rng.integers(1, 5))).astype(np.int64))
        ref = next((n for n in range(0, x.size + 1) if np.isin(g, x[:n]).all()), NBIG)
        good = good and need(x, g) == ref
    check(good, "need() equals a brute-force search of the smallest prefix holding every gold (60 random orders and gold sets; NBIG when a gold is missing)")
    check(need(np.array([4, 5, 6]), np.array([6, 4])) == 3 and need(np.array([4, 5, 6]), np.array([7])) == NBIG and need(np.array([4, 5, 6]), np.array([], dtype=np.int64)) == 0, "need(): a gold last gives its position, a missing gold NBIG, no gold 0")
    good = True
    for _ in range(30):
        ls = [rng.permutation(60)[:int(rng.integers(5, 60))].astype(np.int64) for _k in range(int(rng.integers(2, 5)))]
        n = int(rng.integers(1, 80))
        good = good and U6.rrf_pool(ls, 60, n).tolist() == U6.rrf_pool(ls, 60, NBIG)[:n].tolist()
    check(good, "the pool of size n is exactly the first n nodes of the full fused order (30 random list sets), so the completion position reads every pool size")
    fam = SimpleNamespace(indptr=np.array([0, 1, 2, 3, 4, 5, 5]), col=np.array([1, 2, 3, 4, 5]))
    plen = np.array([1, 1, 1, 1, 1, 0])
    e1, c1 = e_list("fused", 1, np.array([3, 4, 5]), np.array([0, 2, 4]), [fam], plen)
    e2, c2 = e_list("dense", 1, np.array([3, 4, 5]), np.array([0, 2, 4]), [fam], plen)
    e3, _c3 = e_list("fused", 2, np.array([3, 4, 5]), np.array([0, 2, 4]), [fam], plen)
    check(e1[:3].tolist() == [0, 1, 2] and e2[:3].tolist() == [3, 4, 5] and not c1 and not c2, "e_list: seeded from the fused order's first node it ranks that node first, seeded from the dense list's it ranks the dense node first")
    check(e3[:3].tolist() == [2, 3, 0], "e_list: two seeds share the mass (uniform on the distinct seeds): node 2, a seed and two steps from the other seed, ranks first")
    e4, _c4 = e_list("fused", 1, np.array([3]), np.array([0]), [fam], plen)
    check(e4.size <= LIST_B and np.unique(e4).size == e4.size, "e_list: no node twice, at most 5,000 nodes")

    def mk(sizes, hit=None):
        Q = np.zeros((2, 2 + 2 * len(VN)), dtype=np.int64)
        Q[:, 1] = 3
        Q[:, 2:2 + len(VN)] = 1
        for k, nm in enumerate(VN):
            Q[:, 2 + len(VN) + k] = sizes.get(nm, [v[2] for v in VARIANTS if v[0] == nm][0] or 2000)
        for nm, v in (hit or {}).items():
            Q[:, 2 + VN.index(nm)] = v
        return Q
    check(g_f1(mk({"base": 2000}), list(VN)) == [], "g_f1 passes pools of exactly N when the walk holds fewer than N")
    check(g_f1(mk({"base": 2000, "fm10": 2501}), list(VN)) == ["fm10"], "g_f1 flags a pool over N")
    check(g_f1(mk({"base": 2000, "fm20n2100": 1999}), list(VN)) == ["fm20n2100"], "g_f1 flags a pool smaller than min(N, the walk's nodes)")
    Q = mk({"base": 2000}, {"fm10": 3})
    C = np.zeros((2, 1 + len(ORDERS) + NPAT), dtype=np.int64)
    C[:, 0] = Q[:, 0]
    C[:, 1:1 + len(ORDERS)] = NBIG
    C[:, 1 + ORDERS.index("F10")] = 2000
    C[:, 1 + ORDERS.index("F20")] = 2400
    check(g_c1(Q, list(VN), C) == ["fm20"], "g_c1 flags a pool that misses a gold while its completion position is within N (fm20: 2,400 <= 2,500) and passes the others")
    Q2 = mk({"base": 2000}, {"r4d": 3, "dm20": 3, "fm10": 3, "fm20": 3, "fm50": 3, "fm20n2100": 3})
    C2 = np.zeros((2, 1 + len(ORDERS) + NPAT), dtype=np.int64)
    C2[:, 0] = Q2[:, 0]
    for key, n in (("F", 2500), ("Fd20", 2500), ("F10", 2500), ("F20", 2000), ("F50", 100)):
        C2[:, 1 + ORDERS.index(key)] = n
    check(g_c1(Q2, list(VN), C2) == [], "g_c1 passes when every pool that holds all golds has a completion position within N")
    C3 = C2.copy()
    C3[:, 1 + ORDERS.index("F20")] = 2450
    check(g_c1(Q2, list(VN), C3) == ["fm20n2100"], "g_c1 flags a pool that holds every gold when the completion position is above N (fm20n2100: 2,450 > 2,100)")
    c1_, _ = U3.choose_rule({s: {"base": {"ALL": 0.8, "mean_nodes": 2000.0}, "r4d": {"ALL": 0.85, "mean_nodes": 2500.0}, "dm20": {"ALL": 0.85, "mean_nodes": 2500.0}} for s in SETS}, VN)
    check(c1_ == "r4d", "choice: a tie goes to the earlier variant")
    check(summary_check(), "curve_summary: shares, ceiling, quantiles and sixteen pattern counts on a constructed table")
    r_ok, r_bad = cross_check_test()
    check(r_ok, "cross_check: G-R1 and G-R2 pass on agreeing constructed UNI6 records over three questions")
    check(r_bad, "cross_check: G-R1 fails when UNI6's r4d differs on one question, G-R2 when a three-list pool disagrees with the completion position of F3")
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
