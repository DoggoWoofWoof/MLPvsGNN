"""LRN0 L0 (docs/LRN0_L0_CENSUS.md): the census of u7n's missed golds and the candidate set's ceiling, measured before the learned stage trains anything.
No weight is fitted and no link is added or removed; the page's section 1 says what the learned stage needs from it.

Per development question (the three screen chunks of every set, positions 0 to 2) it builds the lists of UNI10 and UNI13 exactly as their pages
do (each cut to its first 5,000 nodes): A, B, C, D, Br, Dr, E, and on a set whose structural vocabulary has two or more relation names
Bn, Dn, Bnq, Dnq. A set with at most one name (G-L1) has Bn = B, Dn = D, Bnq = Br, Dnq = Dr by construction, so it holds seven distinct lists.
It then reads, for every gold:
  - its rank in each of the 11 lists (1-based; 10**9 = not in the list), and in the fusion of the set's own distinct lists (RRF, k = 60, uncut);
  - whether u7n's pool holds it (u7n = A Bn Bnq C Dn Dnq E, first 2,500 of the RRF; on a one-type set u7 = A B Br C D Dr E, G-L1);
  - for a gold the pool misses, LNK1's walk class under THAT pool (zlnk1.Walker.best and zlnk1.classify, imported and not edited): LNK1 hard-codes r4d's
    pool, and the class depends on the pool through the golds the pool holds;
  - whether the first search reaches it (three steps from the first SEEDS dense nodes), and whether the candidate set holds it: the union of the lists
    plus the first 20,000 and the first 50,000 nodes of the even walk's order (alpha 0.15, all scored nodes) as the cap on the expansion.
Output per chunk: scr_dev_cNNNN.npz in UNI13's format (quest, qcols, variants = base, u7n, pos, chunk) so the recorded gates read it unchanged, plus the
question table qw and the gold table gw of this page, and LNK1-shaped tables of the missed golds (cen_*) that LNK1's own gate G-N2 checks.
Imports zbrg1.py, zdrp1.py, zgst1.py, zlnk1.py, zpl2g.py, zpl3g.py, zpl5g.py, zuni1.py, zuni3.py, zuni4.py, zuni6.py, zuni7.py, zuni9.py, zuni10.py and
zuni13.py (none edited). Nothing here names a dataset.

    python -E -P -B outputs/mp_unified/zlrn0.py selftest
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zlrn0.py screen --ds D | --kb K [--chunks 3] [--shard I/K] --host
    python -E -P -B outputs/mp_unified/zlrn0.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zlrn0.py table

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
import zlnk1 as LK  # noqa: E402
import zpl2g as P2  # noqa: E402
import zpl3g as Z3  # noqa: E402
import zpl5g as Z5  # noqa: E402
import zuni1 as U1  # noqa: E402
import zuni3 as U3  # noqa: E402
import zuni4 as U4  # noqa: E402
import zuni6 as U6  # noqa: E402
import zuni7 as U7  # noqa: E402
import zuni9 as U9  # noqa: E402
import zuni10 as U10  # noqa: E402
import zuni13 as U13  # noqa: E402

nb = U9.nb

DOC = "docs/LRN0_L0_CENSUS.md"
OUT = Path(os.environ["LRN0_OUT"]) if os.environ.get("LRN0_OUT") else ROOT / "outputs" / "lrn0"      # the override is for a trial run outside the record
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS = U1.SEEDS
CELL, KCELL = U6.CELL, U6.KCELL
STEPS, ALPHA, ALPHA_D, LIST_B = U6.STEPS, U6.ALPHA, U6.ALPHA_D, U6.LIST_B
K_RRF, N_POOL = U13.K_RRF, U13.N_POOL
FEED, NBIG = U10.FEED, U10.NBIG
REL_STORE = U13.REL_STORE
Z1 = np.zeros(1, dtype=np.float32)
LISTS = ("A", "B", "C", "D", "Br", "Dr", "Bn", "Dn", "Bnq", "Dnq", "E")            # the 11 lists of UNI10 and UNI13
PLAIN = ("A", "B", "C", "D", "Br", "Dr", "E")                                      # a one-type set's distinct lists (G-L1)
U7N = dict(U13.VARIANTS)["u7n"]                                                    # A Bn Bnq C Dn Dnq E
U7P = dict(U13.VARIANTS)["u7"]                                                     # A B Br C D Dr E: what u7n is on a one-type set
FUSE_N = (2500, 5000, 10000, 20000)                                                # the fusion's cuts read for coverage
X_N = (20000, 50000)                                                               # the expansion's caps (nodes of the even walk's order added to the union)
VARIANTS = ("base", "u7n")                                                         # the columns of scr_dev (G-W1 and G-R1 read them)
QWCOLS = ("q", "ng", "pool_golds", "pool_size", "union_size", "need_fall", "reach_golds", "union_golds", "x20k_golds", "x50k_golds", "x20k_size", "x50k_size",
          "cut", "e_cut", "walk_nodes", "scored_nodes")
GWCOLS = ("q", "g", "in_pool", "r_u7n", "r_fall", "reach", "x20k", "x50k", "cls") + tuple("r_" + x for x in LISTS)
CEN_QCOLS, CEN_GCOLS, CEN_GFCOLS = LK.QCOLS, LK.GCOLS, LK.GFCOLS


def rank_in(order, g):
    """1-based position of each node of `g` in `order` (the first one if it repeats), NBIG when absent."""
    order = np.asarray(order, dtype=np.int64)
    g = np.asarray(g, dtype=np.int64)
    out = np.full(g.size, NBIG, dtype=np.int64)
    if order.size == 0 or g.size == 0:
        return out
    pos = {}
    for i in np.flatnonzero(np.isin(order, g))[::-1].tolist():
        pos[int(order[i])] = i + 1
    for k, v in enumerate(g.tolist()):
        out[k] = pos.get(int(v), NBIG)
    return out


def lists_of(one_type):
    """(the lists u7n fuses, the set's distinct lists): one-type sets read u7's seven and have seven (G-L1)."""
    return (U7P, PLAIN) if one_type else (U7N, LISTS)


def question_record(L, g, dn, u, s, one_type, n_walk):
    """The pure part of one question. L: the lists by name (all 11 present; a one-type set's relation lists are its base lists); g: the golds; dn: the dense
    order; (u, s): the first search's nodes and scores (alpha 0.15). Returns (u7n's pool, its full order, the union's full order, per-gold dict)."""
    lu, la = lists_of(one_type)
    full_u = U6.rrf_pool([L[x] for x in lu], K_RRF, NBIG)
    pool = full_u[:N_POOL]
    fall = U6.rrf_pool([L[x] for x in la], K_RRF, NBIG)
    xr = U3.ranked(u, s)
    r_u7n = rank_in(full_u, g)
    r_fall = rank_in(fall, g)
    reach = np.isin(g, u) | np.isin(g, np.asarray(dn[:SEEDS], dtype=np.int64))
    inx = {n: (r_fall < NBIG) | np.isin(g, xr[:n]) for n in X_N}
    sx = {n: int(np.union1d(fall, xr[:n]).size) for n in X_N}
    ranks = {x: rank_in(L[x], g) for x in LISTS}
    return pool, full_u, fall, {"r_u7n": r_u7n, "r_fall": r_fall, "reach": reach, "inx": inx, "sx": sx, "ranks": ranks, "xr_size": int(xr.size), "n_walk": n_walk}


def one_type_of(name):
    """G-L1: UNI13's names record says whether the structural vocabulary has at most one name; the package's own vocabulary when the record is absent here."""
    p = U13.OUT / name / "names.json"
    if p.is_file():
        return bool(rjson(p).get("one_type"))
    return len(U13.set_names(name)[1]) <= 1


# ── one range of questions ───────────────────────────────────────────────────

def census_range(op, d, plan, fams, plen, st9, rst, RV, walker, lo, hi, one_type):
    """Per question the lists, the pool, the ranks, the ceilings and the missed golds' classes. Returns (scr rows, qw rows, gw rows, cen Q, cen G int, cen G float,
    questions where A differs from the engine's walk pool, [G-Q0 checked, differing], seconds of node scores, seconds per list family, cut questions, E-cut questions)."""
    (wkey,) = list(plan.walks)
    qs = list(range(lo, hi))
    golds_all = np.unique(np.concatenate([np.asarray(d.golds[q], dtype=np.int64) for q in qs])) if qs else np.empty(0, np.int64)
    ie_f = [B.in_edges(d.fams[f], golds_all, d.n) for f in LK.SLOTS]
    ns = U9.NodeScores(d, lo, hi)
    rows, qw, gw, cQ, cG, cF = [], [], [], [], [], []
    a_bad, cuts, ecuts, q0 = 0, 0, 0, [0, 0]
    t_w = {"rank": 0.0, "rel": 0.0, "relq": 0.0, "E": 0.0, "walker": 0.0, "ranks": 0.0}
    for q, stt, _seeds, qv in B.states(op, d, plan, lo, hi):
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
        cosv = ns.row(q)
        t1 = time.time()
        lr = U9.wlayers(layers, st9, cosv, "rank")
        L["Br"], L["Dr"] = U9.worder(lr, ALPHA), U9.worder(lr, ALPHA_D)
        t_w["rank"] += time.time() - t1
        if one_type:
            L["Bn"], L["Dn"], L["Bnq"], L["Dnq"] = L["B"], L["D"], L["Br"], L["Dr"]
        else:
            rs = (RV @ np.asarray(qv, dtype=np.float32)).astype(np.float64)
            t1 = time.time()
            lw = U13.rlayers(layers, rst, Z1, rs, "uni", True)
            L["Bn"], L["Dn"] = U9.worder(lw, ALPHA), U9.worder(lw, ALPHA_D)
            t_w["rel"] += time.time() - t1
            t1 = time.time()
            lw = U13.rlayers(layers, rst, cosv, rs, "rank", True)
            L["Bnq"], L["Dnq"] = U9.worder(lw, ALPHA), U9.worder(lw, ALPHA_D)
            t_w["relq"] += time.time() - t1
            if q0[0] < 4:                              # G-Q0: without the relation split the kernel is the even walk and UNI9's rank walk
                ok = U13._same_layers(layers, U13.rlayers(layers, rst, Z1, rs, "uni", False)) and U13._same_layers(lr, U13.rlayers(layers, rst, cosv, rs, "rank", False))
                q0[1] += int(not ok)
                q0[0] += 1
        t1 = time.time()
        f = U6.rrf_pool([L["A"], L["B"], L["C"], L["D"]], K_RRF, NBIG)
        L["E"], ec = U7.e_list("fused", FEED, dn, f, fams, plen)
        ecuts += int(ec)
        t_w["E"] += time.time() - t1
        t1 = time.time()
        pool, full_u, fall, R = question_record(L, g, dn, u, s, one_type, int(a.size))
        t_w["ranks"] += time.time() - t1
        inp = np.isin(g, pool)
        missed, ingold = g[~inp], g[inp]
        cls_of = {}
        t1 = time.time()
        cut_s = cut_g = False
        if missed.size:
            ie = {int(x): [ief.get(int(x), (np.empty(0, np.int64), np.empty(0, np.int64))) for ief in ie_f] for x in missed.tolist()}
            ps, dsd, cut_s = walker.best(dn[:SEEDS], missed, ie)
            if ingold.size:
                pg, dg, cut_g = walker.best(ingold, missed, ie)
            else:
                pg, dg = np.zeros(missed.size), np.full(missed.size, 255, dtype=np.int64)
            bits = np.isin(missed, L["A"]).astype(np.int64) + 2 * np.isin(missed, L["B"]) + 4 * np.isin(missed, L["C"]) + 8 * np.isin(missed, L["D"])
            posu = rank_in(full_u, missed)
            for i, x in enumerate(missed.tolist()):
                k = LK.classify(ps[i], pg[i], cut_s or cut_g)
                cls_of[int(x)] = k
                cG.append([q, x, int(bits[i]), int(posu[i]), int(dsd[i]), int(dg[i]), k])
                cF.append([float(ps[i]), float(pg[i])])
        t_w["walker"] += time.time() - t1
        for k, x in enumerate(g.tolist()):
            gw.append([q, x, int(inp[k]), int(R["r_u7n"][k]), int(R["r_fall"][k]), int(R["reach"][k]), int(R["inx"][X_N[0]][k]), int(R["inx"][X_N[1]][k]), cls_of.get(int(x), -1)]
                      + [int(R["ranks"][y][k]) for y in LISTS])
        cQ.append([q, int(g.size), int(inp.sum()), int(pool.size), U7.need(full_u, g), int(missed.size), int(ingold.size), int(cut_s), int(cut_g), LK.qclass(list(cls_of.values()))])
        qw.append([q, int(g.size), int(inp.sum()), int(pool.size), int(fall.size), U7.need(fall, g), int(R["reach"].sum()), int((R["r_fall"] < NBIG).sum()),
                   int(R["inx"][X_N[0]].sum()), int(R["inx"][X_N[1]].sum()), R["sx"][X_N[0]], R["sx"][X_N[1]], int(cut), int(ec), int(a.size), int(R["xr_size"])])
        rows.append([q, int(g.size), p0, int(inp.sum()), s0, int(pool.size)])
    z = lambda x, w: np.asarray(x, dtype=np.int64).reshape(-1, w)  # noqa: E731
    return (np.asarray(rows, dtype=np.int64), z(qw, len(QWCOLS)), z(gw, len(GWCOLS)), z(cQ, len(CEN_QCOLS)), z(cG, len(CEN_GCOLS)),
            np.asarray(cF, dtype=np.float64).reshape(-1, len(CEN_GFCOLS)), a_bad, q0, ns.seconds, t_w, cuts, ecuts)


def g_chunk(Qs, QW, GW, cQ, cG, cF, a_bad, q0, a_len):
    """The chunk's gates: G-U0, G-F0, G-F1, G-N2 (LNK1's, on the missed golds' tables), G-C1 (the ceilings nest), G-C2 (one gold row per gold)."""
    bad = {}
    ng, pg, ps = Qs[:, 1], Qs[:, 3], Qs[:, 5]
    if np.any(pg < 0) or np.any(pg > ng) or np.any(ps < 1):
        bad["G-U0"] = "golds in the pool outside [0, golds], or an empty pool"
    if a_bad:
        bad["G-F0"] = f"{a_bad} questions where A differs from the engine's walk pool"
    if np.any(ps > N_POOL) or np.any(ps < np.minimum(N_POOL, QW[:, QWCOLS.index("walk_nodes")])):
        bad["G-F1"] = "a pool above 2,500 nodes, or below min(2,500, the walk's nodes)"
    n2 = LK.g_n2(cQ, cG, cF)
    if n2:
        bad["G-N2"] = n2
    j = {c: QW[:, QWCOLS.index(c)] for c in QWCOLS}
    if not (np.all(j["pool_golds"] <= j["union_golds"]) and np.all(j["union_golds"] <= j["x20k_golds"]) and np.all(j["x20k_golds"] <= j["x50k_golds"])
            and np.all(j["x50k_golds"] <= j["ng"]) and np.all(j["x20k_size"] <= j["x50k_size"]) and np.all(j["union_size"] <= j["x20k_size"])):
        bad["G-C1"] = "the pool, the union, the 20,000 and the 50,000 candidate sets do not nest"
    if GW.shape[0] != int(Qs[:, 1].sum()) or int(GW[:, GWCOLS.index("in_pool")].sum()) != int(Qs[:, 3].sum()):
        bad["G-C2"] = "gold rows != golds, or gold rows in the pool != the pools' golds"
    if q0[1]:
        bad["G-Q0"] = f"{q0[1]} of {q0[0]} questions"
    return bad


def cmd_screen(a):
    if nb is None:
        stop("numba is not importable: run through zfastx/pylib_run.py on the host")
    name, op, src, order, crange, nch = B.load(a)
    one_type = one_type_of(name)
    nrec, RV = (None, None) if one_type else U13.wait_names(name)
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    if pool_f.index(REL_STORE) != 2:
        stop(f"the {REL_STORE} store is not the kernel's third store ({pool_f})")
    if tuple(sorted(LK.SLOTS)) != tuple(pool_f):
        stop(f"the walk stores are {pool_f}, LNK1 reads {LK.SLOTS}")
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    st9 = U9.Stores(fams, int(d.n))
    if not np.array_equal(st9.plen, plen):
        stop("the kernel's row lengths differ from zgst1.store_lengths")
    rst, rrec = None, None
    if not one_type:
        rdir = U13.OUT / name
        if not (rdir / "rels.json").is_file():
            stop(f"{name}: UNI13's relation record is missing ({rdir.name}/rels.json); nothing is rebuilt here")
        eptr, erel, rrec = U13.load_rels(name, fams[2], rdir)
        if int(rrec["relations"]) != RV.shape[0]:
            stop(f"{name}: {rrec['relations']} relation ids, {RV.shape[0]} name vectors")
        rst = U13.RelStores(st9, eptr, erel)
        del eptr, erel
        log(f"{name}: UNI13's relation arrays loaded; G-L0 PASS; {RV.shape[0]} relation names")
    else:
        log(f"{name}: one relation type at most (G-L1): the relation lists are the base lists, u7n is u7")
    walker = LK.Walker([d.fams[f] for f in LK.SLOTS], plen, d.n)
    outd = OUT / name
    outd.mkdir(parents=True, exist_ok=True)
    plan = Z5.Plan5([CELL, KCELL])
    npos = min(int(a.chunks), nch)
    shard = U1.parse_shard(getattr(a, "shard", None))
    pos_list = [p for p in range(npos) if p % shard[1] == shard[0]]
    gate_p = outd / f"gate_{shard[0]}of{shard[1]}.json"
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "LRN0 L0 gates", "declared_in": DOC, "set": name, "one_type": one_type, "lists": list(LISTS), "u7n": list(lists_of(one_type)[0]),
                                                    "list_b": LIST_B, "steps": STEPS, "alpha": ALPHA, "alpha_d": ALPHA_D, "seeds": SEEDS, "feed": FEED, "k_rrf": K_RRF, "n_pool": N_POOL,
                                                    "fuse_n": list(FUSE_N), "x_n": list(X_N), "stores": pool_f, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    if nrec is not None:
        gates.setdefault("relations", []).append({"utc": utc(), "names_sha256": nrec["sha256"], "rels_sha256": rrec["sha256"], "G-L0": "PASS", "types": int(nrec["types"])})
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_dev_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Qs, QW, GW, cQ, cG, cF, a_bad, q0, t_s, t_w, cuts, ecuts = census_range(op, d, plan, fams, plen, st9, rst, RV, walker, lo, hi, one_type)
        bad = g_chunk(Qs, QW, GW, cQ, cG, cF, a_bad, q0, None)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Qs.shape[0]), "missed_golds": int(cG.shape[0]), "gates": bad or "PASS", "G-F0_questions_differing": int(a_bad),
                                   "G-Q0_checked": int(q0[0]), "cut_questions": int(cuts), "e_cut_questions": int(ecuts), "seconds": round(time.time() - t1, 1),
                                   "seconds_node_scores": round(t_s, 1), "seconds_lists": {m: round(x, 1) for m, x in t_w.items()}}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["gates"] != "PASS" for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad:
            stop(f"{name}: chunk {c}: {bad}")
        Qr = np.stack([Qs[:, 0], Qs[:, 1], Qs[:, 2], Qs[:, 3], Qs[:, 4], Qs[:, 5]], axis=1)         # q, ng, p_base, p_u7n, s_base, s_u7n
        U1.atomic_savez(path, quest=Qr, qcols=np.asarray(U1.qcols(list(VARIANTS))), variants=np.asarray(VARIANTS), pos=np.asarray(pos), chunk=np.asarray(c),
                        qw=QW, qwcols=np.asarray(QWCOLS), gw=GW, gwcols=np.asarray(GWCOLS), cen_q=cQ, cen_qcols=np.asarray(CEN_QCOLS), cen_g=cG, cen_gcols=np.asarray(CEN_GCOLS),
                        cen_gf=cF, cen_gfcols=np.asarray(CEN_GFCOLS))
        log(f"{name}: chunk {c} (position {pos}): G-U0, G-F0, G-F1, G-N2, G-C1, G-C2 PASS, {Qs.shape[0]} questions, {cG.shape[0]} missed golds, {cuts} cut, {ecuts} E cut, "
            f"{time.time() - t1:.0f} s (node scores {t_s:.0f} s, {', '.join(f'{m} {x:.0f} s' for m, x in t_w.items())}); {len(gates['chunks'])}/{len(pos_list)} chunks")
    return 0


# ── read ─────────────────────────────────────────────────────────────────────

def load_tables(name):
    """The chunk files of a set, concatenated: (scr data in UNI13's form, qw, gw, cen_q, cen_g, cen_gf)."""
    Qs, QW, GW, cQ, cG, cF, pos = [], [], [], [], [], [], []
    for p in sorted((OUT / name).glob("scr_dev_c*.npz")):
        z = np.load(p, allow_pickle=False)
        try:
            Qs.append(z["quest"])
            QW.append(z["qw"])
            GW.append(z["gw"])
            cQ.append(z["cen_q"])
            cG.append(z["cen_g"])
            cF.append(z["cen_gf"])
            pos.append(np.full(z["quest"].shape[0], int(z["pos"])))
        finally:
            z.close()
    if not Qs:
        return None
    cat = np.concatenate
    return cat(Qs), cat(QW), cat(GW), cat(cQ), cat(cG), cat(cF), cat(pos)


def shares(x):
    x = np.asarray(x, dtype=bool)
    return float(x.mean()) if x.size else None


def summary(name, one_type, Qs, QW, GW, cQ, cG, cF, pos):
    nq = int(Qs.shape[0])
    wi = {c: k for k, c in enumerate(GWCOLS)}
    qi = {c: k for k, c in enumerate(QWCOLS)}
    ng_all = int(GW.shape[0])
    miss = GW[:, wi["in_pool"]] == 0
    nm = int(miss.sum())
    out = {"set": name, "one_type": bool(one_type), "questions": nq, "golds": ng_all, "ALL_u7n": float((Qs[:, 3] == Qs[:, 1]).mean()), "ALL_walk": float((Qs[:, 2] == Qs[:, 1]).mean()),
           "mean_pool": float(Qs[:, 5].mean()), "missed_golds": nm, "incomplete_questions": int((Qs[:, 3] < Qs[:, 1]).sum())}
    lists = PLAIN if one_type else LISTS
    rk = {x: GW[:, wi["r_" + x]] for x in LISTS}
    out["gold_in_list_share"] = {x: {"all_golds_5000": shares(rk[x] <= LIST_B), "missed_golds_5000": shares(rk[x][miss] <= LIST_B) if nm else None,
                                     "missed_golds_2500": shares(rk[x][miss] <= N_POOL) if nm else None} for x in lists}
    if nm:
        anyl = np.zeros(GW.shape[0], dtype=bool)
        for x in lists:
            anyl |= rk[x] <= LIST_B
        out["missed_in_some_list"] = shares(anyl[miss])
        out["missed_in_no_list"] = 1.0 - out["missed_in_some_list"]
        cl = GW[miss, wi["cls"]]
        out["class_golds"] = {c: float((cl == i).mean()) for i, c in enumerate(LK.CLASSES)}
        out["class_golds_in_no_list"] = {c: float(((cl == i) & ~anyl[miss]).sum() / nm) for i, c in enumerate(LK.CLASSES)}
        out["class_golds_in_some_list"] = {c: float(((cl == i) & anyl[miss]).sum() / nm) for i, c in enumerate(LK.CLASSES)}
        mi = {int(q): int(m) for q, m in zip(cQ[:, 0], cQ[:, LK.QCOLS.index("missed")])}
        w = np.asarray([1.0 / mi[int(q)] for q in GW[miss, wi["q"]]])
        out["class_weighted"] = {c: float(w[cl == i].sum() / w.sum()) for i, c in enumerate(LK.CLASSES)}
        qc = cQ[cQ[:, LK.QCOLS.index("missed")] > 0, LK.QCOLS.index("qclass")]
        out["class_questions"] = {c: float((qc == i).mean()) for i, c in enumerate(LK.CLASSES)}
        out["reach_missed"] = shares(GW[miss, wi["reach"]])
        out["missed_best_rank_quantiles"] = {str(p): float(np.percentile(np.minimum.reduce([rk[x][miss] for x in lists]), p)) for p in (10, 25, 50, 75, 90)}
    out["fused_union"] = {str(n): {"gold_coverage": shares(GW[:, wi["r_fall"]] <= n), "missed_coverage": shares(GW[miss, wi["r_fall"]] <= n) if nm else None,
                                   "ALL": float((QW[:, qi["need_fall"]] <= n).mean())} for n in FUSE_N}
    out["union"] = {"gold_coverage": shares(GW[:, wi["r_fall"]] < NBIG), "missed_coverage": shares(GW[miss, wi["r_fall"]] < NBIG) if nm else None,
                    "size_mean": float(QW[:, qi["union_size"]].mean()), "size_p50": float(np.percentile(QW[:, qi["union_size"]], 50)), "size_p90": float(np.percentile(QW[:, qi["union_size"]], 90)),
                    "size_max": int(QW[:, qi["union_size"]].max()), "ALL": float((QW[:, qi["union_golds"]] == QW[:, qi["ng"]]).mean())}
    out["expansion"] = {str(n): {"gold_coverage": shares(GW[:, wi["x20k" if n == X_N[0] else "x50k"]]), "missed_coverage": shares(GW[miss, wi["x20k" if n == X_N[0] else "x50k"]]) if nm else None,
                                 "ALL": float((QW[:, qi["x20k_golds" if n == X_N[0] else "x50k_golds"]] == QW[:, qi["ng"]]).mean()),
                                 "size_mean": float(QW[:, qi["x20k_size" if n == X_N[0] else "x50k_size"]].mean()), "size_max": int(QW[:, qi["x20k_size" if n == X_N[0] else "x50k_size"]].max())} for n in X_N}
    out["reach"] = {"gold_coverage": shares(GW[:, wi["reach"]]), "ALL": float((QW[:, qi["reach_golds"]] == QW[:, qi["ng"]]).mean()), "scored_nodes_mean": float(QW[:, qi["scored_nodes"]].mean())}
    out["cut_questions"] = int(QW[:, qi["cut"]].sum())
    out["e_cut_questions"] = int(QW[:, qi["e_cut"]].sum())
    return out


def cmd_read(a):
    name = a.ds or a.kb
    t = load_tables(name)
    if t is None:
        stop(f"{name}: no screen files")
    Qs, QW, GW, cQ, cG, cF, pos = t
    one_type = one_type_of(name)
    data = {}
    for k, v in enumerate(VARIANTS):
        data[v] = (Qs[:, 0], Qs[:, 1], Qs[:, 2 + k], Qs[:, 4 + k], pos)
    if one_type:
        ref = {"u7n": U10.load_screen(name).get("u7")}
        refname = "uni10 u7"
    else:
        ref = {"u7n": U13.load_screen(name).get("u7n")}
        refname = "uni13 u7n"
    rec = {"stage": "LRN0 L0 read", "declared_in": DOC, "utc": utc(), "reference": refname, "G-W1": U4.w1_check(name, data),
           "G-R1": U10.same({k: v for k, v in ref.items() if v is not None}, "u7n", data), "G-N2": LK.g_n2(cQ, cG, cF),
           "summary": summary(name, one_type, Qs, QW, GW, cQ, cG, cF, pos)}
    bys = {}
    for p in sorted((OUT / name).glob("gate_*.json")):
        gj = rjson(p)
        for c, v in gj.get("chunks", {}).items():
            bys[c] = {"position": v["position"], "seconds": v["seconds"], "seconds_lists": v["seconds_lists"], "seconds_node_scores": v["seconds_node_scores"]}
    rec["seconds_by_chunk"] = bys
    wjson(OUT / f"read_{name}.json", rec)
    s = rec["summary"]
    log(f"{name}: G-W1 {rec['G-W1']}, G-R1 {rec['G-R1']}, G-N2 {rec['G-N2'] or 'PASS'}; ALL u7n {100 * s['ALL_u7n']:.1f}, {s['missed_golds']} missed golds, "
        + (f"in some list {100 * s['missed_in_some_list']:.0f}%, classes {{{', '.join(f'{c} {100 * x:.0f}' for c, x in s['class_golds'].items())}}}; " if s["missed_golds"] else "")
        + f"union ALL {100 * s['union']['ALL']:.1f}, 20k {100 * s['expansion']['20000']['ALL']:.1f}, 50k {100 * s['expansion']['50000']['ALL']:.1f}")
    return 0


def cmd_table(_a):
    recs = {s: rjson(OUT / f"read_{s}.json") for s in SETS if (OUT / f"read_{s}.json").is_file()}
    bad = {s: {k: r[k] for k in ("G-W1", "G-R1", "G-N2")} for s, r in recs.items() if not (r["G-W1"]["equal"] and r["G-R1"]["equal"] and not r["G-N2"])}
    if bad:
        stop(f"a gate failed: {bad}")
    rows = {}
    for s, r in recs.items():
        x = r["summary"]
        rows[s] = {"ALL_u7n": x["ALL_u7n"], "missed_golds": x["missed_golds"], "missed_in_no_list": x.get("missed_in_no_list"),
                   "union_ALL": x["union"]["ALL"], "ALL_2500": x["fused_union"]["2500"]["ALL"], "ALL_5000": x["fused_union"]["5000"]["ALL"], "ALL_10000": x["fused_union"]["10000"]["ALL"],
                   "ALL_20000": x["fused_union"]["20000"]["ALL"], "x20k_ALL": x["expansion"]["20000"]["ALL"], "x50k_ALL": x["expansion"]["50000"]["ALL"],
                   "reach_ALL": x["reach"]["ALL"], "class_golds": x.get("class_golds")}
    macro = {k: float(np.mean([r[k] for r in rows.values()])) for k in ("ALL_u7n", "union_ALL", "ALL_2500", "ALL_5000", "ALL_10000", "ALL_20000", "x20k_ALL", "x50k_ALL", "reach_ALL")}
    wjson(OUT / "l0_table.json", {"stage": "LRN0 L0 table", "declared_in": DOC, "utc": utc(), "sets": list(recs), "rows": rows, "macro": macro})
    for s, r in rows.items():
        log(f"{s}: u7n {100 * r['ALL_u7n']:.1f}; union {100 * r['union_ALL']:.1f}; fused@5k {100 * r['ALL_5000']:.1f}, @20k {100 * r['ALL_20000']:.1f}; 20k set {100 * r['x20k_ALL']:.1f}, 50k set {100 * r['x50k_ALL']:.1f}")
    log("macro: " + ", ".join(f"{k} {100 * v:.2f}" for k, v in macro.items()))
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

def cmd_selftest(_a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)

    print("-- zuni13 self-test (imported) --")
    r13 = U13.cmd_selftest(None)
    print("-- zlnk1 self-test (imported) --")
    r1 = LK.cmd_selftest(None)
    print("-- zlrn0 --")
    check(r13 == 0 and r1 == 0, "zuni13's and zlnk1's self-tests pass (the lists, the relation split, the walk and its classes)")
    rng = np.random.default_rng(20261201)
    # rank_in against a brute-force scan, with repeats and absent nodes
    good = True
    for _ in range(200):
        order = rng.integers(0, 60, size=int(rng.integers(0, 80))).astype(np.int64)
        g = rng.integers(0, 70, size=int(rng.integers(0, 10))).astype(np.int64)
        want = [next((i + 1 for i, x in enumerate(order.tolist()) if x == v), NBIG) for v in g.tolist()]
        good = good and rank_in(order, g).tolist() == want
    check(good, "rank_in is the first 1-based position, NBIG when absent (200 random lists with repeats)")
    # the pure per-question record on random lists
    n = 400
    L = {x: rng.permutation(n)[: int(rng.integers(60, 200))].astype(np.int64) for x in LISTS}
    g = np.unique(rng.integers(0, n, size=6)).astype(np.int64)
    u = np.arange(n, dtype=np.int64)
    s = rng.random(n)
    dn = rng.permutation(n).astype(np.int64)
    goodq = goodn = goodp = goodx = True
    for one in (False, True):
        Lx = dict(L)
        if one:
            Lx["Bn"], Lx["Dn"], Lx["Bnq"], Lx["Dnq"] = Lx["B"], Lx["D"], Lx["Br"], Lx["Dr"]
        pool, full_u, fall, R = question_record(Lx, g, dn, u, s, one, 7)
        lu, la = lists_of(one)
        goodp = goodp and np.array_equal(pool, full_u[:N_POOL]) and np.array_equal(full_u, U6.rrf_pool([Lx[x] for x in lu], K_RRF, NBIG))
        goodp = goodp and np.array_equal(fall, U6.rrf_pool([Lx[x] for x in la], K_RRF, NBIG)) and set(fall.tolist()) == set(np.concatenate([Lx[x] for x in la]).tolist())
        for k, v in enumerate(g.tolist()):
            goodq = goodq and int(R["r_fall"][k]) == next((i + 1 for i, x in enumerate(fall.tolist()) if x == v), NBIG)
            goodq = goodq and int(R["r_u7n"][k]) == next((i + 1 for i, x in enumerate(full_u.tolist()) if x == v), NBIG)
            for x in LISTS:
                goodq = goodq and int(R["ranks"][x][k]) == next((i + 1 for i, y in enumerate(Lx[x].tolist()) if y == v), NBIG)
        xr = U3.ranked(u, s)
        goodx = goodx and all(np.array_equal(R["inx"][m], np.isin(g, np.union1d(fall, xr[:m]))) and R["sx"][m] == np.union1d(fall, xr[:m]).size for m in X_N)
        goodx = goodx and np.all(R["inx"][X_N[0]] <= R["inx"][X_N[1]]) and R["sx"][X_N[0]] <= R["sx"][X_N[1]]
        goodn = goodn and (lu == (U7P if one else U7N)) and (len(set(la)) == (7 if one else 11))
    check(goodp, "the pool is the first 2,500 of u7n's RRF (u7 on a one-type set); the union's order is the RRF of the set's distinct lists")
    check(goodq, "every gold's ranks (the 11 lists, the union, u7n's order) equal a brute-force scan")
    check(goodx, "the 20,000 and 50,000 candidate sets are the union plus the first nodes of the even walk's order, and nest")
    check(goodn, "u7n is A Bn Bnq C Dn Dnq E on a typed set and u7 = A B Br C D Dr E on a one-type set; 11 and 7 distinct lists")
    # chunk gates: a consistent toy chunk passes, a broken one is flagged
    Qs = np.asarray([[0, 2, 2, 1, 5, 5], [1, 1, 1, 1, 5, 5]], dtype=np.int64)
    QW = np.zeros((2, len(QWCOLS)), dtype=np.int64)
    QW[:, QWCOLS.index("ng")] = [2, 1]
    QW[:, QWCOLS.index("pool_golds")] = [1, 1]
    QW[:, QWCOLS.index("union_golds")] = [2, 1]
    QW[:, QWCOLS.index("x20k_golds")] = [2, 1]
    QW[:, QWCOLS.index("x50k_golds")] = [2, 1]
    QW[:, QWCOLS.index("union_size")] = [30, 30]
    QW[:, QWCOLS.index("x20k_size")] = [40, 40]
    QW[:, QWCOLS.index("x50k_size")] = [50, 50]
    QW[:, QWCOLS.index("walk_nodes")] = [5, 5]
    Qs[0, 3] = 1
    Qs[0, 5] = 5
    GW = np.zeros((3, len(GWCOLS)), dtype=np.int64)
    GW[:, GWCOLS.index("in_pool")] = [1, 0, 1]
    cQ = np.zeros((2, len(LK.QCOLS)), dtype=np.int64)
    cQ[:, 0] = [0, 1]
    cQ[:, 1] = [2, 1]
    cQ[:, 2] = [1, 1]
    cQ[:, LK.QCOLS.index("missed")] = [1, 0]
    cQ[0, LK.QCOLS.index("qclass")] = LK.CROWDED_C
    cQ[1, LK.QCOLS.index("qclass")] = -1
    cG = np.asarray([[0, 7, 0, 99, 2, 255, LK.CROWDED_C]], dtype=np.int64)
    cF = np.asarray([[1e-5, 0.0]])
    check(g_chunk(Qs, QW, GW, cQ, cG, cF, 0, [0, 0], None) == {}, "g_chunk passes a consistent toy chunk (G-U0, G-F1, G-N2, G-C1, G-C2)")
    QW2 = QW.copy()
    QW2[0, QWCOLS.index("x50k_golds")] = 1
    check("G-C1" in g_chunk(Qs, QW2, GW, cQ, cG, cF, 0, [0, 0], None), "g_chunk flags candidate sets that do not nest")
    check("G-F0" in g_chunk(Qs, QW, GW, cQ, cG, cF, 3, [0, 0], None) and "G-Q0" in g_chunk(Qs, QW, GW, cQ, cG, cF, 0, [4, 1], None), "g_chunk flags G-F0 and G-Q0")
    check(VARIANTS == ("base", "u7n") and len(LISTS) == 11 and len(set(LISTS)) == 11 and set(PLAIN) <= set(LISTS) and not any(s_ in " ".join(LISTS + VARIANTS + GWCOLS + QWCOLS) for s_ in SETS),
          "names distinct, no set named anywhere in the columns or lists")
    print("numba: " + ("yes" if nb is not None else "no (pure Python kernel)"))
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("table")
    for c in ("screen", "read"):
        p = sub.add_parser(c)
        p.add_argument("--ds", choices=tuple(s for s in SETS if s not in KBS))
        p.add_argument("--kb", choices=KBS)
        p.add_argument("--host", action="store_true")
        p.add_argument("--out", default=None, help="a trial run's folder outside the record (default outputs/lrn0)")
        if c == "screen":
            p.add_argument("--chunks", type=int, default=3)
            p.add_argument("--shard", default=None)
    a = ap.parse_args()
    if getattr(a, "out", None):
        global OUT
        OUT = ROOT / a.out if not os.path.isabs(a.out) else Path(a.out)
    if a.cmd == "selftest":
        return cmd_selftest(a)
    if a.cmd == "table":
        return cmd_table(a)
    if bool(a.ds) == bool(a.kb):
        stop("give exactly one of --ds and --kb")
    return {"screen": cmd_screen, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
