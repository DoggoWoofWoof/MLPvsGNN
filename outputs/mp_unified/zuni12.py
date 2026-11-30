"""UNI12 (docs/UNI12_UNION_WITH_LINK_PRECISION.md): UNI10's `u7` with UNI11's pair-and-question split orders fused beside it,
one function of the question and the graph for all ten datasets. No link is added or removed.

UNI11 found the pair-and-question split (`pqrank` = A Bpq C Dpq) the best fusion of the UNI line on MuSiQue and below UNI9's `qrank`
on the macro, with WebQSP, Prime, MAG and MetaQA falling. UNI10 found that an order fused beside the even ones keeps what the even
orders hold (MetaQA kept under `u7`, where `qrank` alone lost it). UNI12 asks whether the same holds for the pair orders: whether
MuSiQue's gain carries into the union without the losses the pair orders bring alone.

The lists (each cut to its first 5,000 nodes): A, B, C, D, Br, Dr and E as UNI10 (zuni10.py: E = the even PPR order seeded from the
first 50 nodes of F = RRF(A, B, C, D)); Bpq, Dpq as UNI11 (zuni11.py: each row's mass split by 1 / the entry's rank by the pair cosine
p(u, t) plus the tail's cosine to the question). The pair cosines are read from UNI11's files (outputs/uni11/<set>, G-P0 at load);
this page computes no pair cosine and writes nothing under outputs/uni11.
Variants (RRF k = 60, first 2,500 nodes): `u7` = A B Br C D Dr E (G-R1 against UNI10); `pqrank` = A Bpq C Dpq (G-R2 against UNI11,
a reference, not a candidate); `u9` = A B Br Bpq C D Dr Dpq E. The choice is between `u7` and `u9` (UNI1's rule, a tie to `u7`).
Nothing here names a dataset.
Imports zbrg1.py, zdrp1.py, zgst1.py, zpl2g.py, zpl3g.py, zpl5g.py, zuni1.py, zuni3.py, zuni4.py, zuni6.py, zuni7.py, zuni9.py,
zuni10.py and zuni11.py (none edited).

    python -E -P -B outputs/mp_unified/zuni12.py selftest
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zuni12.py screen --ds D | --kb K [--chunks N] [--shard I/K] [--only VARIANT] --host
    python -E -P -B outputs/mp_unified/zuni12.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zuni12.py choose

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
import zuni11 as U11  # noqa: E402

DOC = "docs/UNI12_UNION_WITH_LINK_PRECISION.md"
OUT = ROOT / "outputs" / "uni12"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS = U1.SEEDS
CELL, KCELL = U6.CELL, U6.KCELL
STEPS, ALPHA, ALPHA_D, LIST_B = U6.STEPS, U6.ALPHA, U6.ALPHA_D, U6.LIST_B
K_RRF = 60
N_POOL = 2500
FEED, NBIG = U10.FEED, U10.NBIG
# name, the fused lists (in this order; RRF does not depend on the order, ties go to the lower node id)
VARIANTS = (("base", None), ("u7", ("A", "B", "Br", "C", "D", "Dr", "E")), ("pqrank", ("A", "Bpq", "C", "Dpq")),
            ("u9", ("A", "B", "Br", "Bpq", "C", "D", "Dr", "Dpq", "E")))
VN = tuple(v[0] for v in VARIANTS)
RUN = VN[1:]
CHOICE = ("u7", "u9")


def pool_of(lists, L):
    return U6.rrf_pool([L[x] for x in lists], K_RRF, N_POOL)


def _same_layers(a, b):
    return len(a) == len(b) and all(np.array_equal(n1, n2) and np.allclose(m1, m2, rtol=1e-9, atol=1e-15) for (n1, m1), (n2, m2) in zip(a, b))


def eval_range(op, d, plan, fams, plen, pst, lo, hi, names):
    """Per question: golds and, for the walk alone and every wanted variant, the golds in the pool and the pool size.
    Returns (Q, names, questions with the first search cut, questions with the E search cut, questions where A differs from the engine's
    walk pool, [G-Q0 checked, differing], seconds of node scores, seconds per list family)."""
    want = [v for v in VARIANTS if v[0] in names or v[0] == "base"]
    need = set().union(*[set(v[1]) for v in want if v[1]])
    (wkey,) = list(plan.walks)
    st = pst.st
    ns = U9.NodeScores(d, lo, hi) if need & {"Br", "Dr", "Bpq", "Dpq"} else None
    rows, cuts, ecuts, a_bad, q0 = [], 0, 0, 0, [0, 0]
    t_w = {"rank": 0.0, "pqrank": 0.0, "E": 0.0}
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
        if q0[0] < 4:                                  # G-Q0: both kernels' even splits are the engine's walk
            ok = _same_layers(layers, U9.wlayers(layers, st, z1, "uni")) and _same_layers(layers, U11.pwlayers(layers, pst, z1, "uni"))
            q0[1] += int(not ok)
            q0[0] += 1
        cosv = ns.row(q) if ns is not None else z1
        if need & {"Br", "Dr"}:
            t1 = time.time()
            lw = U9.wlayers(layers, st, cosv, "rank")
            L["Br"], L["Dr"] = U9.worder(lw, ALPHA), U9.worder(lw, ALPHA_D)
            t_w["rank"] += time.time() - t1
        if need & {"Bpq", "Dpq"}:
            t1 = time.time()
            lw = U11.pwlayers(layers, pst, cosv, "pqrank")
            L["Bpq"], L["Dpq"] = U9.worder(lw, ALPHA), U9.worder(lw, ALPHA_D)
            t_w["pqrank"] += time.time() - t1
        if "E" in need:
            t1 = time.time()
            f = U6.rrf_pool([L["A"], L["B"], L["C"], L["D"]], K_RRF, NBIG)
            L["E"], ec = U7.e_list("fused", FEED, dn, f, fams, plen)
            ecuts += int(ec)
            t_w["E"] += time.time() - t1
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
    return np.asarray(rows, dtype=np.int64), [v[0] for v in want], cuts, ecuts, a_bad, q0, (ns.seconds if ns else 0.0), t_w


def g_f1(Q, order):
    """G-F1: a pool has at most N_POOL nodes and at least min(N_POOL, the walk's nodes) (A is one of the lists fused)."""
    n = len(order)
    ix = {nm: k for k, nm in enumerate(order)}
    sb = Q[:, 2 + n + ix["base"]]
    return [nm for nm in order if nm != "base" and (np.any(Q[:, 2 + n + ix[nm]] > N_POOL) or np.any(Q[:, 2 + n + ix[nm]] < np.minimum(N_POOL, sb)))]


def cmd_screen(a):
    if U9.nb is None or U11.nb is None:
        stop("numba is not importable: run through zfastx/pylib_run.py on the host")
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    st9 = U9.Stores(fams, int(d.n))
    if not np.array_equal(st9.plen, plen):
        stop("the kernel's row lengths differ from zgst1.store_lengths")
    pdir = U11.OUT / name
    if not (pdir / "pairs.json").is_file():
        stop(f"{name}: UNI11's pair record is missing; this page reads it and computes no pair cosine")
    t0 = time.time()
    pw, prec, chk = U11.load_pairs(name, d, pool_f, fams, pdir)
    t_p = time.time() - t0
    pst = U11.PairStores(st9, pw)
    log(f"{name}: UNI11's pair cosines loaded in {t_p:.0f} s; G-P0 PASS at load on {sorted(chk)}")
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
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI12 gates", "declared_in": DOC, "set": name, "variants": ["base"] + names, "cell": CELL, "list_b": LIST_B, "steps": STEPS,
                                                    "alpha": ALPHA, "alpha_d": ALPHA_D, "seeds": SEEDS, "feed": FEED, "k_rrf": K_RRF, "n_pool": N_POOL, "stores": pool_f, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    gates.setdefault("pairs", []).append({"utc": utc(), "record_seconds": prec["seconds"], "seconds_load": round(t_p, 1), "G-P0_load": chk,
                                          "files": {f: r.get("sha256") for f, r in prec["stores"].items()}})
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_{tag}_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, od, cuts, ecuts, a_bad, q0, t_s, t_w = eval_range(op, d, plan, fams, plen, pst, lo, hi, names)
        bad, bad1 = U1.g_u0(Q, od), g_f1(Q, od)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0": bad, "G-F1": bad1, "G-F0_questions_differing": int(a_bad), "G-Q0_checked": int(q0[0]),
                                   "G-Q0_differing": int(q0[1]), "G-Q1": "PASS", "G-P0": "PASS", "cut_questions": int(cuts), "e_cut_questions": int(ecuts),
                                   "seconds": round(time.time() - t1, 1), "seconds_node_scores": round(t_s, 1), "seconds_lists": {m: round(x, 1) for m, x in t_w.items()}}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["G-U0"] or v["G-F1"] or v["G-F0_questions_differing"] or v["G-Q0_differing"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or bad1 or a_bad or q0[1]:
            stop(f"{name}: chunk {c}: G-U0 failed for {bad}, G-F1 for {bad1}, G-F0 on {a_bad} questions, G-Q0 on {q0[1]} questions")
        U1.atomic_savez(path, quest=Q, qcols=np.asarray(U1.qcols(od)), variants=np.asarray(od), pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}): G-U0, G-F0, G-F1, G-Q0 and G-Q1 PASS, {Q.shape[0]} questions, {cuts} cut, {ecuts} E cut, {time.time() - t1:.0f} s "
            f"(node scores {t_s:.0f} s, {', '.join(f'{m} {x:.0f} s' for m, x in t_w.items())}); {len(gates['chunks'])}/{len(pos_list)} chunks")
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
    rec = {"stage": "UNI12 read", "declared_in": DOC, "set": name, "utc": utc(), "G-W1": U4.w1_check(name, data), "G-R1": same(U10.load_screen(name), "u7", data),
           "G-R2": same(U11.load_screen(name), "pqrank", data), "variants": {}}
    for v in VN:
        if v in data:
            rec["variants"][v] = {"dev": U1.summarize(data[v], lambda x: x < DEV), "heldout": U1.summarize(data[v], lambda x: x >= DEV), "all": U1.summarize(data[v], lambda x: x >= 0)}
    wjson(OUT / f"read_{name}.json", rec)
    log(f"{name}: G-W1 {rec['G-W1']}, G-R1 {rec['G-R1']}, G-R2 {rec['G-R2']}")
    for v, r in rec["variants"].items():
        dv, ho = r["dev"], r["heldout"]
        log(f"{name}: {v}: dev " + (f"{100 * dv['ALL']:.1f} @{dv['mean_nodes']:.0f}" if dv else "-") + "; held-out " + (f"{100 * ho['ALL']:.1f} @{ho['mean_nodes']:.0f} ({ho['questions']} q)" if ho else "-"))
    return 0


def cmd_choose(_a):
    table, g3, gates = {}, {}, {k: {} for k in ("G-W1", "G-R1", "G-R2")}
    for s in SETS:
        p = OUT / f"read_{s}.json"
        if not p.is_file():
            stop(f"{s}: no read file")
        rec = rjson(p)
        table[s] = {v: r["dev"] for v, r in rec["variants"].items() if r.get("dev")}
        for k in gates:
            gates[k][s] = bool(rec[k]["equal"] and rec[k]["questions"] > 0)
        a12, a1 = U3.dev_ids(OUT / s, "scr_dev_c*.npz"), U3.dev_ids(ROOT / "outputs" / "uni1" / s, "scr_dev_c*.npz")
        g3[s] = bool(a12.size and a12.size == a1.size and np.array_equal(a12, a1))
    if not all(g3.values()):
        stop(f"G-V3 failed (the development questions of UNI12 and of UNI1 differ): {g3}")
    for k, gv in gates.items():
        if not all(gv.values()):
            stop(f"{k} failed: {gv}")
    v, rows = U3.choose_rule({s: {k: x for k, x in t.items() if k in CHOICE} for s, t in table.items()}, list(CHOICE))
    diffs = {w: {s: round(100 * (table[s][w]["ALL"] - table[s]["u7"]["ALL"]), 2) for s in SETS} for w in ("pqrank", "u9")}
    wjson(OUT / "choice.json", {"stage": "UNI12 choice", "declared_in": DOC, "utc": utc(), "choice": v, "variants": rows, "minus_u7_points": diffs, "dev": table, "G-V3": g3, **gates})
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

    print("-- zuni10 self-test (imported) --")
    r10 = U10.cmd_selftest(None)
    print("-- zuni11 self-test (imported) --")
    r11 = U11.cmd_selftest(None)
    print("-- zuni12 --")
    check(r10 == 0, "zuni10's self-test passes (the lists A, B, C, D, Br, Dr, E and the fusions u7 is built from)")
    check(r11 == 0, "zuni11's self-test passes (the pair cosines, G-P0 and the pqrank split kernel)")
    rng = np.random.default_rng(12)
    L = {k: rng.permutation(6000)[:5000].astype(np.int64) for k in ("A", "B", "C", "D", "Br", "Dr", "E", "Bpq", "Dpq")}
    lv = dict(VARIANTS)
    l10 = dict(U10.VARIANTS)
    check(lv["u7"] == l10["u7"] and pool_of(lv["u7"], L).tolist() == U10.pool_of(l10["u7"], L).tolist(), "u7 is UNI10's u7 (same lists, same fusion)")
    check(pool_of(lv["pqrank"], L).tolist() == U9.pool_of(("pqrank", "pqrank", "ABCD"), L["A"], {"pqrank": (L["Bpq"], L["Dpq"])}, L["C"]).tolist(),
          "pqrank is UNI11's pool (A, Bpq, C, Dpq)")
    check(set(lv["u9"]) == set(lv["u7"]) | {"Bpq", "Dpq"} and len(lv["u9"]) == 9, "u9 is u7's seven lists plus Bpq and Dpq")
    perm = list(lv["u9"])[::-1]
    check(pool_of(lv["u9"], L).tolist() == pool_of(tuple(perm), L).tolist(), "the fusion does not depend on the order of the lists")
    check(all(len(set(v)) == len(v) and "A" in v for _n, v in VARIANTS[1:]), "every fused variant holds A once (G-F1's lower bound applies)")
    check(VN[0] == "base" and len(set(VN)) == len(VN) and CHOICE == ("u7", "u9") and not any(s in " ".join(VN) for s in SETS),
          "names distinct, no set named, the choice is u7 then u9 (a tie goes to u7)")
    c1, _ = U3.choose_rule({s: {v: {"ALL": 0.9, "mean_nodes": 2500.0} for v in CHOICE} for s in SETS}, list(CHOICE))
    check(c1 == "u7", "choice: a tie goes to u7")
    c2, _ = U3.choose_rule({s: {v: {"ALL": 0.9 + 0.01 * (v == "u9"), "mean_nodes": 2500.0} for v in CHOICE} for s in SETS}, list(CHOICE))
    check(c2 == "u9", "choice: a higher macro ALL wins")
    Qx = np.zeros((2, 2 + 2 * len(VN)), dtype=np.int64)
    Qx[:, 1] = 2
    Qx[:, 2 + len(VN):] = 2500
    Qx[:, 2 + len(VN)] = 2000
    check(g_f1(Qx, list(VN)) == [], "g_f1 passes pools of 2,500 nodes")
    Qx[0, 2 + len(VN) + VN.index("u9")] = 1999
    check(g_f1(Qx, list(VN)) == ["u9"], "g_f1 flags a pool below the walk's nodes")
    lay = [(np.array([1, 2]), np.array([0.5, 0.5])), (np.array([3]), np.array([1.0]))]
    check(_same_layers(lay, [(x.copy(), m.copy()) for x, m in lay]) and not _same_layers(lay, lay[:1]) and not _same_layers(lay, [lay[0], (np.array([4]), np.array([1.0]))]),
          "G-Q0's comparison: equal layers pass, a missing or different step fails")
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
