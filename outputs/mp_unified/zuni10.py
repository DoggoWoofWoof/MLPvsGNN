"""UNI10 (docs/UNI10_UNION_OF_ORDERS.md): one pool that fuses the even PPR orders, the question-weighted (rank split) PPR orders
and the fed-back PPR order, one function of the question and the graph for all ten datasets.

UNI7's `fm50` (93.48) and UNI9's `qrank` (93.46) reach the same development macro by different routes: `fm50` lifts 2Wiki,
WebQSP and MAG, `qrank` lifts MuSiQue, Prime and Amazon, and MetaQA keeps its best only with the even PPR orders. UNI10 fuses all
of them in one reciprocal rank fusion, with no switch and nothing fitted.

The lists (each cut to its first 5,000 nodes): A = the walk's order; B, D = the even PPR orders (alpha 0.15, 0.05; UNI3/UNI6);
C = the dense list; Br, Dr = the rank-split PPR orders (UNI9: each row's mass split by 1 / the target's rank by cosine to the
question); E = the even PPR order seeded from the first 50 nodes of F = RRF(A, B, C, D) (UNI7's F50 list).
Variants (RRF, k = 60, first 2,500 nodes): r4d = A B C D; fm50 = A B C D E; qrank = A Br C Dr (the three earlier choices, recomputed
and checked against their own pages' files, G-R1, G-R2, G-R3); u6 = A B Br C D Dr; u7 = A B Br C D Dr E; qf50 = A Br C Dr E.
The choice is among r4d, fm50, qrank, u6, u7, qf50 by UNI1's rule (ties to the earlier name). Nothing here names a dataset.
Imports zbrg1.py, zdrp1.py, zgst1.py, zpl2g.py, zpl3g.py, zpl5g.py, zuni1.py, zuni3.py, zuni4.py, zuni6.py, zuni7.py and zuni9.py (none edited).

    python -E -P -B outputs/mp_unified/zuni10.py selftest
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zuni10.py screen --ds D | --kb K [--chunks N] [--shard I/K] [--only VARIANT] --host
    python -E -P -B outputs/mp_unified/zuni10.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zuni10.py choose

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
import zuni6 as U6  # noqa: E402
import zuni7 as U7  # noqa: E402
import zuni9 as U9  # noqa: E402

DOC = "docs/UNI10_UNION_OF_ORDERS.md"
OUT = ROOT / "outputs" / "uni10"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS = U1.SEEDS
CELL, KCELL = U6.CELL, U6.KCELL
STEPS, ALPHA, ALPHA_D, LIST_B = U6.STEPS, U6.ALPHA, U6.ALPHA_D, U6.LIST_B
K_RRF = 60
N_POOL = 2500
FEED = 50                                           # E's seeds: the first FEED nodes of F = RRF(A, B, C, D) (UNI7's F50)
NBIG = 10 ** 9
# name, the fused lists (in this order; the three earlier choices keep their own pages' order)
VARIANTS = (("base", None), ("r4d", ("A", "B", "C", "D")), ("fm50", ("A", "B", "C", "D", "E")), ("qrank", ("A", "Br", "C", "Dr")),
            ("u6", ("A", "B", "Br", "C", "D", "Dr")), ("u7", ("A", "B", "Br", "C", "D", "Dr", "E")), ("qf50", ("A", "Br", "C", "Dr", "E")))
VN = tuple(v[0] for v in VARIANTS)
RUN = VN[1:]
CHOICE = RUN


def pool_of(lists, L):
    return U6.rrf_pool([L[x] for x in lists], K_RRF, N_POOL)


def eval_range(op, d, plan, fams, plen, st, lo, hi, names):
    """Per question: golds and, for the walk alone and every wanted variant, the golds in the pool and the pool size.
    Returns (Q, names, questions with the first search cut, questions with the E search cut, questions where A differs from the engine's walk pool, [G-Q0 checked, differing], seconds of node scores, seconds of the rank walk, seconds of E)."""
    want = [v for v in VARIANTS if v[0] in names or v[0] == "base"]
    need = set().union(*[set(v[1]) for v in want if v[1]])
    (wkey,) = list(plan.walks)
    ns = U9.NodeScores(d, lo, hi) if need & {"Br", "Dr"} else None
    rows, cuts, ecuts, a_bad, q0, t_w, t_e = [], 0, 0, 0, [0, 0], 0.0, 0.0
    z1 = np.zeros(1, dtype=np.float32)
    for q, stt, _seeds, _qv in B.states(op, d, plan, lo, hi):
        g = np.unique(np.asarray(d.golds[q], dtype=np.int64))
        P = np.zeros(plan.C, dtype=np.int16)
        S = np.zeros(plan.C, dtype=np.int32)
        Z3.grade3(plan, stt, g, P, S)
        p0, s0 = int(P[0]), int(S[0])
        dn = np.asarray(d.dense[q], dtype=np.int64)
        wk = stt.W[wkey]
        a = U6.walk_order(dn, wk.exp, wk.ro["q"])
        a_bad += int(a.size != s0 or int(np.isin(g, a).sum()) != p0 or np.unique(a).size != a.size)
        layers, cut = U3.expand(dn[:SEEDS], fams, plen)
        cuts += int(cut)
        u, s = U3.scores(layers, STEPS, ALPHA)
        du, ds = U3.scores(layers, STEPS, ALPHA_D)
        L = {"A": a, "B": U3.ranked(u, s)[:LIST_B], "C": dn[:LIST_B], "D": U3.ranked(du, ds)[:LIST_B]}
        if q0[0] < 4:                                  # G-Q0: the kernel's even split is the engine's walk
            lu = U9.wlayers(layers, st, z1, "uni")
            q0[1] += int(not all(np.array_equal(n1, n2) and np.allclose(m1, m2, rtol=1e-9, atol=1e-15) for (n1, m1), (n2, m2) in zip(layers, lu)))
            q0[0] += 1
        if need & {"Br", "Dr"}:
            cosv = ns.row(q)
            t1 = time.time()
            lw = U9.wlayers(layers, st, cosv, "rank")
            L["Br"], L["Dr"] = U9.worder(lw, ALPHA), U9.worder(lw, ALPHA_D)
            t_w += time.time() - t1
        if "E" in need:
            t1 = time.time()
            f = U6.rrf_pool([L["A"], L["B"], L["C"], L["D"]], K_RRF, NBIG)
            L["E"], ec = U7.e_list("fused", FEED, dn, f, fams, plen)
            ecuts += int(ec)
            t_e += time.time() - t1
        ps, ss = [], []
        for _nm, lists in want:
            if lists is None:
                p, sz = p0, s0
            else:
                pool = pool_of(lists, L)
                p, sz = int(np.isin(g, pool).sum()), int(pool.size)
            ps.append(p)
            ss.append(sz)
        rows.append([q, int(g.size)] + ps + ss)
    return np.asarray(rows, dtype=np.int64), [v[0] for v in want], cuts, ecuts, a_bad, q0, (ns.seconds if ns else 0.0), t_w, t_e


def g_f1(Q, order):
    """G-F1: a pool has at most N_POOL nodes and at least min(N_POOL, the walk's nodes) (A is one of the lists fused)."""
    n = len(order)
    ix = {nm: k for k, nm in enumerate(order)}
    sb = Q[:, 2 + n + ix["base"]]
    return [nm for nm in order if nm != "base" and (np.any(Q[:, 2 + n + ix[nm]] > N_POOL) or np.any(Q[:, 2 + n + ix[nm]] < np.minimum(N_POOL, sb)))]


def cmd_screen(a):
    if U9.nb is None:
        stop("numba is not importable: run through zfastx/pylib_run.py on the host")
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    st = U9.Stores(fams, int(d.n))
    if not np.array_equal(st.plen, plen):
        stop("the kernel's row lengths differ from zgst1.store_lengths")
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
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI10 gates", "declared_in": DOC, "set": name, "variants": ["base"] + names, "cell": CELL, "list_b": LIST_B, "steps": STEPS,
                                                    "alpha": ALPHA, "alpha_d": ALPHA_D, "seeds": SEEDS, "feed": FEED, "k_rrf": K_RRF, "n_pool": N_POOL, "stores": pool_f, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_{tag}_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, od, cuts, ecuts, a_bad, q0, t_s, t_w, t_e = eval_range(op, d, plan, fams, plen, st, lo, hi, names)
        bad, bad1 = U1.g_u0(Q, od), g_f1(Q, od)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0": bad, "G-F1": bad1, "G-F0_questions_differing": int(a_bad), "G-Q0_checked": int(q0[0]),
                                   "G-Q0_differing": int(q0[1]), "G-Q1": "PASS", "cut_questions": int(cuts), "e_cut_questions": int(ecuts), "seconds": round(time.time() - t1, 1),
                                   "seconds_node_scores": round(t_s, 1), "seconds_rank_walk": round(t_w, 1), "seconds_e": round(t_e, 1)}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["G-U0"] or v["G-F1"] or v["G-F0_questions_differing"] or v["G-Q0_differing"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or bad1 or a_bad or q0[1]:
            stop(f"{name}: chunk {c}: G-U0 failed for {bad}, G-F1 for {bad1}, G-F0 on {a_bad} questions, G-Q0 on {q0[1]} questions")
        U1.atomic_savez(path, quest=Q, qcols=np.asarray(U1.qcols(od)), variants=np.asarray(od), pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}): G-U0, G-F0, G-F1, G-Q0 and G-Q1 PASS, {Q.shape[0]} questions, {cuts} cut, {ecuts} E cut, {time.time() - t1:.0f} s "
            f"(node scores {t_s:.0f} s, rank walk {t_w:.0f} s, E {t_e:.0f} s); {len(gates['chunks'])}/{len(pos_list)} chunks")
    return 0


# ── read and choice ──────────────────────────────────────────────────────────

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


def same(ref, var, data):
    """The recorded variant `var` of an earlier page (golds in the pool, pool size) equals this page's on every question both hold."""
    if var not in ref or var not in data:
        return {"questions": 0, "equal": None}
    qa, _na, pa, sa, _xa = ref[var]
    qb, _nb, pb, sb, _xb = data[var]
    ia = {int(q): k for k, q in enumerate(qa)}
    com = [(ia[int(q)], k) for k, q in enumerate(qb) if int(q) in ia]
    if not com:
        return {"questions": 0, "equal": None}
    x, y = np.asarray([t[0] for t in com]), np.asarray([t[1] for t in com])
    return {"questions": int(len(com)), "equal": bool(np.array_equal(pa[x], pb[y]) and np.array_equal(sa[x], sb[y]))}


def cmd_read(a):
    name = a.ds or a.kb
    data = load_screen(name)
    if not data:
        stop(f"{name}: no screen files")
    rec = {"stage": "UNI10 read", "declared_in": DOC, "set": name, "utc": utc(), "G-W1": U4.w1_check(name, data), "G-R1": same(U6.load_screen(name), "r4d", data),
           "G-R2": same(U7.load_screen(name), "fm50", data), "G-R3": same(U9.load_screen(name), "qrank", data), "variants": {}}
    for v in VN:
        if v in data:
            rec["variants"][v] = {"dev": U1.summarize(data[v], lambda x: x < DEV), "heldout": U1.summarize(data[v], lambda x: x >= DEV), "all": U1.summarize(data[v], lambda x: x >= 0)}
    wjson(OUT / f"read_{name}.json", rec)
    log(f"{name}: G-W1 {rec['G-W1']}, G-R1 {rec['G-R1']}, G-R2 {rec['G-R2']}, G-R3 {rec['G-R3']}")
    for v, r in rec["variants"].items():
        dv, ho = r["dev"], r["heldout"]
        log(f"{name}: {v}: dev " + (f"{100 * dv['ALL']:.1f} @{dv['mean_nodes']:.0f}" if dv else "-") + "; held-out " + (f"{100 * ho['ALL']:.1f} @{ho['mean_nodes']:.0f} ({ho['questions']} q)" if ho else "-"))
    return 0


def cmd_choose(_a):
    table, g3, gates = {}, {}, {k: {} for k in ("G-W1", "G-R1", "G-R2", "G-R3")}
    for s in SETS:
        p = OUT / f"read_{s}.json"
        if not p.is_file():
            stop(f"{s}: no read file")
        rec = rjson(p)
        table[s] = {v: r["dev"] for v, r in rec["variants"].items() if r.get("dev")}
        for k in gates:
            gates[k][s] = bool(rec[k]["equal"] and rec[k]["questions"] > 0)
        a10, a1 = U3.dev_ids(OUT / s, "scr_dev_c*.npz"), U3.dev_ids(ROOT / "outputs" / "uni1" / s, "scr_dev_c*.npz")
        g3[s] = bool(a10.size and a10.size == a1.size and np.array_equal(a10, a1))
    if not all(g3.values()):
        stop(f"G-V3 failed (the development questions of UNI10 and of UNI1 differ): {g3}")
    for k, gv in gates.items():
        if not all(gv.values()):
            stop(f"{k} failed: {gv}")
    v, rows = U3.choose_rule(table, list(CHOICE))
    diffs = {w: {s: round(100 * (table[s][w]["ALL"] - table[s]["r4d"]["ALL"]), 2) for s in SETS} for w in CHOICE if w != "r4d"}
    wjson(OUT / "choice.json", {"stage": "UNI10 choice", "declared_in": DOC, "utc": utc(), "choice": v, "variants": rows, "minus_r4d_points": diffs, "dev": table, "G-V3": g3, **gates})
    for k, r in rows.items():
        log(f"{k}: eligible {r['eligible']}, macro ALL {100 * r['macro_ALL']:.2f}, macro nodes {r['macro_nodes']:.0f}, max nodes {r['max_nodes']:.0f}, min ALL {100 * r['min_ALL']:.1f}, at 0.95 on {r['at_floor']}")
    log(f"choice: {v}")
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

def cmd_selftest(_a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)

    rng = np.random.default_rng(10)
    L = {k: rng.permutation(6000)[:5000].astype(np.int64) for k in ("A", "B", "C", "D", "Br", "Dr", "E")}
    lv = dict(VARIANTS)
    check(pool_of(lv["r4d"], L).tolist() == U6.rrf_pool([L["A"], L["B"], L["C"], L["D"]], K_RRF, N_POOL).tolist(), "r4d is UNI6's fusion of A, B, C, D in UNI6's order")
    f = U6.rrf_pool([L["A"], L["B"], L["C"], L["D"]], K_RRF, NBIG)
    check(pool_of(lv["fm50"], L).tolist() == U6.rrf_pool([L["A"], L["B"], L["C"], L["D"], L["E"]], K_RRF, NBIG)[:N_POOL].tolist(), "fm50 is UNI7's F50 cut to 2,500 (A, B, C, D, E in UNI7's order)")
    check(pool_of(lv["qrank"], L).tolist() == U9.pool_of(("qrank", "rank", "ABCD"), L["A"], {"rank": (L["Br"], L["Dr"])}, L["C"]).tolist(), "qrank is UNI9's pool (A, Br, C, Dr in UNI9's order)")
    check(f.size == np.unique(np.concatenate([L[k] for k in "ABCD"])).size, "F holds every node of A, B, C, D (E's seeds are its head)")
    check(all(len(set(v)) == len(v) and "A" in v for _n, v in VARIANTS[1:]), "every fused variant holds A once (G-F1's lower bound applies)")
    check(VN[0] == "base" and len(set(VN)) == len(VN) and CHOICE[0] == "r4d" and not any(s in " ".join(VN) for s in SETS), "names distinct, no set named, the choice starts with r4d (a tie goes to r4d)")
    c1, _ = U3.choose_rule({s: {v: {"ALL": 0.9, "mean_nodes": 2500.0} for v in CHOICE} for s in SETS}, list(CHOICE))
    check(c1 == "r4d", "choice: a tie goes to r4d")
    c2, _ = U3.choose_rule({s: {v: {"ALL": 0.9 + 0.01 * (v == "u7"), "mean_nodes": 2500.0} for v in CHOICE} for s in SETS}, list(CHOICE))
    check(c2 == "u7", "choice: a higher macro ALL wins")
    Qx = np.zeros((2, 2 + 2 * len(VN)), dtype=np.int64)
    Qx[:, 1] = 2
    Qx[:, 2 + len(VN):] = 2500
    Qx[:, 2 + len(VN)] = 2000
    check(g_f1(Qx, list(VN)) == [], "g_f1 passes pools of 2,500 nodes")
    Qx[0, 2 + len(VN) + VN.index("u6")] = 1999
    check(g_f1(Qx, list(VN)) == ["u6"], "g_f1 flags a pool below the walk's nodes")
    ref = {"r4d": (np.array([5, 6, 7]), np.array([2, 2, 2]), np.array([1, 2, 2]), np.array([2500, 2500, 2400]), np.zeros(3))}
    dat = {"r4d": (np.array([7, 5, 9]), np.array([2, 2, 2]), np.array([2, 1, 0]), np.array([2400, 2500, 2500]), np.zeros(3))}
    check(same(ref, "r4d", dat) == {"questions": 2, "equal": True}, "same(): matched by question id, in any order")
    dat["r4d"][2][0] = 1
    check(same(ref, "r4d", dat)["equal"] is False, "same(): a differing question fails")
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
