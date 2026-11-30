"""UNI14 (docs/UNI14_RELATION_SPLIT_IN_FEEDBACK.md): UNI13's relation split carried into the fed-back list E, one function of the question
and the graph for all ten datasets. No link is added or removed.

UNI13's u7n replaced each split order of u7 by its relation split and kept E as UNI10 built it: the even walk (alpha 0.15) from the first
FEED = 50 nodes of F = RRF(A, B, C, D), the fusion of the base orders. UNI14 asks whether E should follow the same change, in two steps:
  Ef = the even walk from the first FEED nodes of Fn = RRF(A, Bn, C, Dn), the same fusion with the relation split orders
       (E's construction, zuni7.e_list, with Fn in place of F);
  En = the relation split of that walk (UNI13's step as amended in its section 7, on the even base), over the same steps and the same cut.
Each list is cut to its first 5,000 nodes; En leaves out nodes of score 0 as UNI13's relation split lists do.
Variants (RRF k = 60, first 2,500 nodes): u7n = A Bn Bnq C Dn Dnq E (recomputed, G-R1 against UNI13's recorded pools); u7nf = A Bn Bnq C Dn
Dnq Ef; u7nE = A Bn Bnq C Dn Dnq En; walk-alone reads pE, pEf, pEn (the first 2,500 nodes of one list).
The choice is among u7n, u7nf and u7nE (UNI1's rule, ties to the earlier of the three). A set whose structural vocabulary has at most one
name has Bn = B, Dn = D, Bnq = Br, Dnq = Dr, so Fn = F and Ef = En = E by construction (G-L1): no row runs there and all three variants read
UNI13's development row for it (UNI10's u7). Nothing here names a dataset.
The relation names and the relation arrays are UNI13's records (outputs/uni13/<set>/names.json and rels.json), checked against their files
and against the structural store as loaded (G-L0); nothing is rebuilt here.
Imports zbrg1.py, zdrp1.py, zgst1.py, zpl2g.py, zpl3g.py, zpl5g.py, zuni1.py, zuni3.py, zuni4.py, zuni6.py, zuni7.py, zuni9.py, zuni10.py
and zuni13.py (none edited).

    python -E -P -B outputs/mp_unified/zuni14.py selftest
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zuni14.py screen --ds D | --kb K [--chunks N] [--shard I/K] [--only VARIANT] --host
    python -E -P -B outputs/mp_unified/zuni14.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zuni14.py choose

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
import zuni10 as U10  # noqa: E402
import zuni13 as U13  # noqa: E402

nb = U9.nb

DOC = "docs/UNI14_RELATION_SPLIT_IN_FEEDBACK.md"
OUT = ROOT / "outputs" / "uni14"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS = U1.SEEDS
CELL, KCELL = U6.CELL, U6.KCELL
STEPS, ALPHA, ALPHA_D, LIST_B = U6.STEPS, U6.ALPHA, U6.ALPHA_D, U6.LIST_B
K_RRF, N_POOL = U13.K_RRF, U13.N_POOL
FEED, NBIG = U10.FEED, U10.NBIG
REL_STORE = U13.REL_STORE
Z1 = np.zeros(1, dtype=np.float32)
_U7N = dict(U13.VARIANTS)["u7n"]                    # A Bn Bnq C Dn Dnq E
# name, the fused lists (RRF does not depend on the order; ties go to the lower node id); one list = its first N_POOL nodes
VARIANTS = (("base", None), ("u7n", _U7N), ("u7nf", tuple("Ef" if x == "E" else x for x in _U7N)), ("u7nE", tuple("En" if x == "E" else x for x in _U7N)),
            ("pE", ("E",)), ("pEf", ("Ef",)), ("pEn", ("En",)))
VN = tuple(v[0] for v in VARIANTS)
RUN = VN[1:]
CHOICE = ("u7n", "u7nf", "u7nE")
REF13 = ("u7n",)                                    # G-R1: UNI13's recorded pools


def pool_of(lists, L):
    if len(lists) == 1:
        return np.asarray(L[lists[0]][:N_POOL], dtype=np.int64)
    return U6.rrf_pool([L[x] for x in lists], K_RRF, N_POOL)


def e_lists(fn, fams, plen, rst, rs, split=True):
    """(Ef, En or None, the walk's layers, cut): the even walk from the first FEED nodes of the fused order `fn` (zuni7.e_list's walk) and its
    relation split (UNI13's step on the even base) over the same node sets."""
    lf, cut = U3.expand(np.asarray(fn[:FEED], dtype=np.int64), fams, plen)
    ef = U3.ranked(*U3.scores(lf, STEPS, ALPHA))[:LIST_B]
    en = U9.worder(U13.rlayers(lf, rst, Z1, rs, "uni", True), ALPHA) if split else None
    return ef, en, lf, bool(cut)


# ── one range of questions ───────────────────────────────────────────────────

def eval_range(op, d, plan, fams, plen, rst, RV, lo, hi, names):
    """Per question: golds and, for the walk alone and every wanted variant, the golds in the pool and the pool size.
    Returns (Q, names, first search cut, E search cut, Ef search cut, questions where A differs from the engine's walk pool, [G-Q0 checked,
    differing], seconds of node scores, seconds per list family, [questions where Bn differs from B, Ef from E, En from Ef])."""
    want = [v for v in VARIANTS if v[0] in names or v[0] == "base"]
    need = set().union(*[set(v[1]) for v in want if v[1]])
    if need & {"Ef", "En"}:
        need |= {"A", "Bn", "C", "Dn"}
    (wkey,) = list(plan.walks)
    ns = U9.NodeScores(d, lo, hi) if need & {"Bnq", "Dnq"} else None
    rows, cuts, ecuts, fcuts, a_bad, q0, moved = [], 0, 0, 0, 0, [0, 0], [0, 0, 0]
    t_w = {"rel": 0.0, "relq": 0.0, "E": 0.0, "Ef": 0.0, "En": 0.0}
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
        cosv = ns.row(q) if ns is not None else Z1
        rs = (RV @ np.asarray(qv, dtype=np.float32)).astype(np.float64)
        if need & {"Bn", "Dn"}:
            t1 = time.time()
            lw = U13.rlayers(layers, rst, Z1, rs, "uni", True)
            L["Bn"], L["Dn"] = U9.worder(lw, ALPHA), U9.worder(lw, ALPHA_D)
            moved[0] += int(not np.array_equal(L["Bn"], L["B"]))
            t_w["rel"] += time.time() - t1
        if need & {"Bnq", "Dnq"}:
            t1 = time.time()
            lw = U13.rlayers(layers, rst, cosv, rs, "rank", True)
            L["Bnq"], L["Dnq"] = U9.worder(lw, ALPHA), U9.worder(lw, ALPHA_D)
            t_w["relq"] += time.time() - t1
        if "E" in need:
            t1 = time.time()
            f = U6.rrf_pool([L["A"], L["B"], L["C"], L["D"]], K_RRF, NBIG)
            L["E"], ec = U7.e_list("fused", FEED, dn, f, fams, plen)
            ecuts += int(ec)
            t_w["E"] += time.time() - t1
        if need & {"Ef", "En"}:
            t1 = time.time()
            fn = U6.rrf_pool([L["A"], L["Bn"], L["C"], L["Dn"]], K_RRF, NBIG)
            L["Ef"], _en, lf, fc = e_lists(fn, fams, plen, rst, rs, split=False)
            fcuts += int(fc)
            t_w["Ef"] += time.time() - t1
            if "En" in need:
                t1 = time.time()
                L["En"] = U9.worder(U13.rlayers(lf, rst, Z1, rs, "uni", True), ALPHA)
                moved[2] += int(not np.array_equal(L["En"], L["Ef"]))
                t_w["En"] += time.time() - t1
            if "E" in L:
                moved[1] += int(not np.array_equal(L["Ef"], L["E"]))
            if q0[0] < 4:                              # G-Q0: without the relation split the kernel is the even walk, on both seedings; Ef is zuni7's E from Fn
                ok = U13._same_layers(layers, U13.rlayers(layers, rst, Z1, rs, "uni", False))
                ok = ok and U13._same_layers(lf, U13.rlayers(lf, rst, Z1, rs, "uni", False))
                ok = ok and np.array_equal(L["Ef"], U7.e_list("fused", FEED, dn, fn, fams, plen)[0])
                q0[1] += int(not ok)
                q0[0] += 1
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
    return np.asarray(rows, dtype=np.int64), [v[0] for v in want], cuts, ecuts, fcuts, a_bad, q0, (ns.seconds if ns else 0.0), t_w, moved


def g_f1(Q, order):
    """G-F1: every pool has at most N_POOL nodes; a fused pool (A among its lists) at least min(N_POOL, the walk's nodes)."""
    n = len(order)
    ix = {nm: k for k, nm in enumerate(order)}
    lv = dict(VARIANTS)
    sb = Q[:, 2 + n + ix["base"]]
    bad = []
    for nm in order:
        if nm == "base":
            continue
        s = Q[:, 2 + n + ix[nm]]
        if np.any(s > N_POOL) or (len(lv[nm]) > 1 and np.any(s < np.minimum(N_POOL, sb))):
            bad.append(nm)
    return bad


def cmd_screen(a):
    if nb is None:
        stop("numba is not importable: run through zfastx/pylib_run.py on the host")
    name, op, src, order, crange, nch = B.load(a)
    rdir = U13.OUT / name
    if not (rdir / "names.json").is_file():
        stop(f"{name}: UNI13's names record is missing ({rdir.name}/names.json)")
    nrec, RV = U13.load_names(name)
    if nrec.get("one_type"):
        stop(f"{name}: {nrec['types']} relation name(s): Ef and En are E by construction (G-L1); no row runs here")
    if not (rdir / "rels.json").is_file():
        stop(f"{name}: UNI13's relation record is missing ({rdir.name}/rels.json); nothing is rebuilt here")
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    if pool_f.index(REL_STORE) != 2:
        stop(f"the {REL_STORE} store is not the kernel's third store ({pool_f})")
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    st9 = U9.Stores(fams, int(d.n))
    if not np.array_equal(st9.plen, plen):
        stop("the kernel's row lengths differ from zgst1.store_lengths")
    t0 = time.time()
    eptr, erel, rrec = U13.load_rels(name, fams[2], rdir)
    if int(rrec["relations"]) != RV.shape[0]:
        stop(f"{name}: {rrec['relations']} relation ids, {RV.shape[0]} name vectors")
    rst = U13.RelStores(st9, eptr, erel)
    del eptr, erel
    log(f"{name}: UNI13's relation arrays loaded in {time.time() - t0:.0f} s; G-L0 PASS; {RV.shape[0]} relation names")
    outd = OUT / name
    outd.mkdir(parents=True, exist_ok=True)
    plan = Z5.Plan5([CELL, KCELL])
    names = [a.only] if a.only else list(RUN)
    if any(n not in RUN for n in names):
        stop(f"unknown variant {names}")
    npos = nch if int(a.chunks) == 0 else min(int(a.chunks), nch)
    pos_list = list(range(DEV, nch)) if (a.only and int(a.chunks) == 0) else list(range(npos))
    shard = U1.parse_shard(getattr(a, "shard", None))
    pos_list = [p for p in pos_list if p % shard[1] == shard[0]]
    tag = "dev" if not a.only else a.only
    gate_p = outd / f"gate_{tag}_{shard[0]}of{shard[1]}.json"
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI14 gates", "declared_in": DOC, "set": name, "variants": ["base"] + names, "cell": CELL, "list_b": LIST_B, "steps": STEPS,
                                                    "alpha": ALPHA, "alpha_d": ALPHA_D, "seeds": SEEDS, "feed": FEED, "k_rrf": K_RRF, "n_pool": N_POOL, "stores": pool_f, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    gates.setdefault("relations", []).append({"utc": utc(), "source": "uni13", "names_sha256": nrec["sha256"], "rels_sha256": rrec["sha256"], "G-L0": "PASS",
                                              "types": int(nrec["types"]), "rows_with_several_types": rrec.get("rows_with_several_types")})
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_{tag}_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, od, cuts, ecuts, fcuts, a_bad, q0, t_s, t_w, moved = eval_range(op, d, plan, fams, plen, rst, RV, lo, hi, names)
        bad, bad1 = U1.g_u0(Q, od), g_f1(Q, od)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0": bad, "G-F1": bad1, "G-F0_questions_differing": int(a_bad), "G-Q0_checked": int(q0[0]),
                                   "G-Q0_differing": int(q0[1]), "G-Q1": "PASS", "cut_questions": int(cuts), "e_cut_questions": int(ecuts), "ef_cut_questions": int(fcuts),
                                   "questions_Bn_not_B": int(moved[0]), "questions_Ef_not_E": int(moved[1]), "questions_En_not_Ef": int(moved[2]),
                                   "seconds": round(time.time() - t1, 1), "seconds_node_scores": round(t_s, 1), "seconds_lists": {m: round(x, 1) for m, x in t_w.items()}}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["G-U0"] or v["G-F1"] or v["G-F0_questions_differing"] or v["G-Q0_differing"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or bad1 or a_bad or q0[1]:
            stop(f"{name}: chunk {c}: G-U0 failed for {bad}, G-F1 for {bad1}, G-F0 on {a_bad} questions, G-Q0 on {q0[1]} questions")
        U1.atomic_savez(path, quest=Q, qcols=np.asarray(U1.qcols(od)), variants=np.asarray(od), pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}): G-U0, G-F0, G-F1, G-Q0 and G-Q1 PASS, {Q.shape[0]} questions, {cuts} cut, {ecuts} E cut, {fcuts} Ef cut, Bn moved on {moved[0]}, "
            f"Ef on {moved[1]}, En on {moved[2]}, {time.time() - t1:.0f} s (node scores {t_s:.0f} s, {', '.join(f'{m} {x:.0f} s' for m, x in t_w.items())}); {len(gates['chunks'])}/{len(pos_list)} chunks")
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


same = U10.same


def cmd_read(a):
    name = a.ds or a.kb
    data = load_screen(name)
    if not data:
        stop(f"{name}: no screen files")
    r13 = U13.load_screen(name)
    rec = {"stage": "UNI14 read", "declared_in": DOC, "set": name, "utc": utc(), "G-W1": U4.w1_check(name, data), "G-R1": {v: same(r13, v, data) for v in REF13}, "variants": {}}
    for v in VN:
        if v in data:
            rec["variants"][v] = {"dev": U1.summarize(data[v], lambda x: x < DEV), "heldout": U1.summarize(data[v], lambda x: x >= DEV), "all": U1.summarize(data[v], lambda x: x >= 0)}
    wjson(OUT / f"read_{name}.json", rec)
    log(f"{name}: G-W1 {rec['G-W1']}, G-R1 {rec['G-R1']}")
    for v, r in rec["variants"].items():
        dv, ho = r["dev"], r["heldout"]
        log(f"{name}: {v}: dev " + (f"{100 * dv['ALL']:.1f} @{dv['mean_nodes']:.0f}" if dv else "-") + "; held-out " + (f"{100 * ho['ALL']:.1f} @{ho['mean_nodes']:.0f} ({ho['questions']} q)" if ho else "-"))
    return 0


def _ok(g):
    return bool(g["equal"] and g["questions"] > 0)


def table_row(s):
    """(the set's development row over the three variants, its gate record): UNI14's read for a set with several relation types; for a set with
    one (G-L1) UNI13's row (UNI10's u7) for all three."""
    nrec = rjson(U13.OUT / s / "names.json")
    if nrec.get("one_type"):
        r13, g13 = U13.table_row(s)
        return {v: r13["u7n"] for v in CHOICE}, dict(g13, source="uni13 (" + g13["source"] + ")")
    rec = rjson(OUT / f"read_{s}.json")
    a14, a1 = U3.dev_ids(OUT / s, "scr_dev_c*.npz"), U3.dev_ids(ROOT / "outputs" / "uni1" / s, "scr_dev_c*.npz")
    g = {"source": "uni14", "types": nrec["types"], "G-W1": _ok(rec["G-W1"]), "G-R1": all(_ok(x) for x in rec["G-R1"].values()),
         "G-V3": bool(a14.size and a14.size == a1.size and np.array_equal(a14, a1))}
    return {v: r["dev"] for v, r in rec["variants"].items() if r.get("dev")}, g


def cmd_choose(_a):
    table, gates = {}, {}
    for s in SETS:
        table[s], gates[s] = table_row(s)
    bad = {s: g for s, g in gates.items() if not all(v for k, v in g.items() if k.startswith("G-"))}
    if bad:
        stop(f"a gate failed (G-W1, G-R1 or G-V3): {bad}")
    v, rows = U3.choose_rule({s: {k: x for k, x in t.items() if k in CHOICE} for s, t in table.items()}, list(CHOICE))
    pairs = (("u7nf", "u7n"), ("u7nE", "u7n"), ("u7nE", "u7nf"))
    diffs = {f"{w}-{b}": {s: round(100 * (table[s][w]["ALL"] - table[s][b]["ALL"]), 2) for s in SETS} for w, b in pairs}
    wjson(OUT / "choice.json", {"stage": "UNI14 choice", "declared_in": DOC, "utc": utc(), "choice": v, "variants": rows, "differences_points": diffs, "dev": table, "gates": gates})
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

    print("-- zuni13 self-test (imported) --")
    r13 = U13.cmd_selftest(None)
    print("-- zuni14 --")
    check(r13 == 0, "zuni13's self-test passes (UNI10's lists and fusions, the relation arrays, the relation split step as amended)")
    rng = np.random.default_rng(14)
    good_e = good_q0 = good_one = good_diff = True
    moved = trials = 0
    for trial in range(60):
        n = int(rng.integers(40, 260))
        fams = []
        for _k in range(3):
            deg = rng.integers(0, 9, size=n)
            deg[rng.random(n) < 0.25] = 0
            ip_ = np.concatenate([[0], np.cumsum(deg)]).astype(np.int64 if trial % 2 else np.int32)
            col = rng.integers(0, n, size=int(ip_[-1])).astype(np.int32 if trial % 3 else np.int64)
            fams.append(U13._F(ip_, col))
        R = int(rng.integers(2, 6))
        nst = int(np.asarray(fams[2].col).size)
        nrel = rng.integers(0 if trial % 2 else 1, 3, size=nst)
        ents = [sorted(set(rng.integers(0, R, size=int(c)).tolist())) for c in nrel]
        eptr = np.concatenate([[0], np.cumsum([len(x) for x in ents])]).astype(np.int64)
        erel = np.asarray([r for x in ents for r in x], dtype=np.int64)
        plen = G.store_lengths(type("D", (), {"fams": {str(i): f for i, f in enumerate(fams)}})(), [str(i) for i in range(3)])
        rs = rng.uniform(-0.2, 0.8, size=R)
        if trial % 5 == 0:
            rs = np.round(rs, 1)
        fn = rng.permutation(n).astype(np.int64)        # a fused order
        st9 = U9.Stores(fams, n)
        rst = U13.RelStores(st9, eptr, erel)
        ef, en, lf, cut = e_lists(fn, fams, plen, rst, rs)
        e7, c7 = U7.e_list("fused", FEED, None, fn, fams, plen)
        good_e = good_e and np.array_equal(ef, e7) and cut == bool(c7)
        good_q0 = good_q0 and U13._same_layers(lf, U13.rlayers(lf, rst, Z1, rs, "uni", False))
        good_q0 = good_q0 and np.array_equal(U9.worder(U13.rlayers(lf, rst, Z1, rs, "uni", False), ALPHA), ef)
        r1 = U13.RelStores(st9, eptr, np.zeros(erel.size, dtype=np.int64))       # one relation everywhere
        good_one = good_one and np.array_equal(e_lists(fn, fams, plen, r1, rs)[1], ef)
        lw = U13.rlayers(lf, rst, Z1, rs, "uni", True)
        good_diff = good_diff and np.array_equal(en, U9.worder(lw, ALPHA))
        moved += int(not np.array_equal(en, ef))
        trials += 1
    check(good_e, f"Ef is zuni7.e_list's E with the fused order in place of F: same seeds, walk, cut and order ({trials} random graphs)")
    check(good_q0, "G-Q0: without the relation split the kernel on Ef's walk is the even walk, layer for layer, and its order is Ef")
    check(good_one, "one relation type in every entry: En is Ef")
    check(good_diff and moved > 0, f"En is the relation split walk over Ef's node sets (UNI13's step on the even base); it moves the order on {moved} of {trials} graphs")
    # variants
    L = {k: rng.permutation(6000)[:5000].astype(np.int64) for k in ("A", "Bn", "Bnq", "C", "Dn", "Dnq", "E", "Ef", "En")}
    lv = dict(VARIANTS)
    check(lv["u7n"] == dict(U13.VARIANTS)["u7n"] and pool_of(lv["u7n"], L).tolist() == U13.pool_of(dict(U13.VARIANTS)["u7n"], L).tolist(), "u7n is UNI13's (same lists, same fusion)")
    check(sorted(x if x != "Ef" else "E" for x in lv["u7nf"]) == sorted(lv["u7n"]) and sorted(x if x != "En" else "E" for x in lv["u7nE"]) == sorted(lv["u7n"]),
          "u7nf and u7nE are u7n with E replaced by Ef and by En, nothing else")
    Ls = dict(L, Ef=L["E"], En=L["E"])
    check(pool_of(lv["u7nf"], Ls).tolist() == pool_of(lv["u7n"], Ls).tolist() == pool_of(lv["u7nE"], Ls).tolist(), "with Ef = En = E (one relation type) the three pools are equal")
    check(all(pool_of(lv[p], L).tolist() == L[p[1:]][:N_POOL].tolist() for p in ("pE", "pEf", "pEn")), "a walk-alone read is the first 2,500 nodes of its list")
    check(VN[0] == "base" and len(set(VN)) == len(VN) and CHOICE == ("u7n", "u7nf", "u7nE") and not any(s in " ".join(VN) for s in SETS), "names distinct, no set named, the choice is u7n, u7nf, u7nE")
    c1, _ = U3.choose_rule({s: {v: {"ALL": 0.9, "mean_nodes": 2500.0} for v in CHOICE} for s in SETS}, list(CHOICE))
    c2, _ = U3.choose_rule({s: {v: {"ALL": 0.9 + 0.01 * (v == "u7nE"), "mean_nodes": 2500.0} for v in CHOICE} for s in SETS}, list(CHOICE))
    c3, _ = U3.choose_rule({s: {v: {"ALL": 0.9 + 0.01 * (v != "u7n"), "mean_nodes": 2500.0} for v in CHOICE} for s in SETS}, list(CHOICE))
    check(c1 == "u7n" and c2 == "u7nE" and c3 == "u7nf", "choice: a three-way tie goes to u7n, a higher macro ALL wins, a tie between u7nf and u7nE goes to u7nf")
    Qx = np.zeros((2, 2 + 2 * len(VN)), dtype=np.int64)
    Qx[:, 1] = 2
    Qx[:, 2 + len(VN):] = 2500
    Qx[:, 2 + len(VN)] = 2000
    Qx[:, 2 + len(VN) + VN.index("pEn")] = 1800
    check(g_f1(Qx, list(VN)) == [], "g_f1 passes fused pools of 2,500 nodes and a short walk-alone pool")
    Qx[0, 2 + len(VN) + VN.index("u7nE")] = 1999
    check(g_f1(Qx, list(VN)) == ["u7nE"], "g_f1 flags a fused pool below the walk's nodes")
    print("numba: " + ("yes" if nb is not None else "no (pure Python kernel)"))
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
