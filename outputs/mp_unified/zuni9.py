"""UNI9 (docs/UNI9_QUESTION_WEIGHTED_WALK.md): the PPR lists of UNI6's `r4d` with the walk's mass split by the question instead of evenly,
one function of the question and the graph for all ten datasets.

LNK1 found that the missed golds of the weakest sets have a path from the dense seeds, but the best single path carries 5 to 200 times
less than 1/2,500 of the walk's mass (CROWDED): the walk splits a node's mass evenly over its row, so a gold behind long rows starves.
LNK2 found that no gold-free family of added edges lifts the pool: more entries spread the mass further. UNI9 keeps the links as they
are and changes only how a row's mass is split: in proportion to a weight of each entry's target that depends on the question.

The lists (UNI6's, each cut to its first 5,000 nodes): A = the walk's order; B = the PPR order (five dense seeds, three steps, alpha
0.15, structural + ner stores, the knn slot empty); C = the dense list; D = the same walk with alpha 0.05. `r4d` = reciprocal rank
fusion (k = 60) of A, B, C, D, the first 2,500 nodes (UNI6's choice, recomputed here and checked against UNI6's files, G-R1).

The question-weighted walk (mode m): the same seeds, steps, stores and cut as B's walk; at every step a node u with mass x(u) gives
each entry e of its row (all stores, in store order, then row order; an entry repeated is counted again, as the uniform walk does)
the share x(u) * w_m(e) / sum over the row of w_m, where s(v) = the inner product of the unit question vector with the unit node
vector of the entry's target v (float32), and
    lin:  w = max(s(v), 0) (a row whose weights are all 0 is split evenly);
    exp:  w = exp((s(v) - the row's largest s) / TAU), TAU = 0.05 (SEM2 R1's temperature, not tuned here);
    rank: w = 1 / r, r = the entry's rank in its row by s, highest first, ties to the earlier entry.
The nodes that hold mass after each step are the uniform walk's (G-Q1, checked on every step of every question); a node whose
weighted score is 0 is left out of the weighted order. B_m and D_m are the weighted walk's scores with alpha 0.15 and 0.05.
Variants: `q<m>` = RRF(A, B_m, C, D_m), first 2,500 nodes; `pB`, `pB<m>` = the first 2,500 nodes of B and B_m (reads of the walk alone).
The choice is among r4d, qlin, qexp, qrank (UNI3's rule, ties to the earlier name, so to r4d). Nothing here names a dataset.
Imports zbrg1.py, zdrp1.py, zgst1.py, zpl2g.py, zpl3g.py, zpl5g.py, zuni1.py, zuni3.py, zuni4.py and zuni6.py (none edited).

    python -E -P -B outputs/mp_unified/zuni9.py selftest
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zuni9.py screen --ds D | --kb K [--chunks N] [--shard I/K] [--only VARIANT] --host
    python -E -P -B outputs/mp_unified/zuni9.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zuni9.py choose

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

try:
    import numba as nb  # noqa: E402
except ImportError:      # the laptop has numba; on the host pylib_run.py puts it on the path
    nb = None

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

DOC = "docs/UNI9_QUESTION_WEIGHTED_WALK.md"
OUT = ROOT / "outputs" / "uni9"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS, HEAD = U1.SEEDS, U1.HEAD
CELL, KCELL = U6.CELL, U6.KCELL
STEPS, ALPHA, ALPHA_D, LIST_B = U6.STEPS, U6.ALPHA, U6.ALPHA_D, U6.LIST_B
K_RRF = 60
N_POOL = 2500
TAU = 0.05
MODES = ("uni", "lin", "exp", "rank")              # kernel mode ids 0..3; "uni" (the even split) is for the self-test only
GROUP = 32                                          # questions whose node scores are computed in one pass over the node vectors
BLOCK = 65536                                       # node rows per block of that pass
# name, mode, lists ("ABCD": RRF of A, B_m, C, D_m; "B": the first N_POOL of B_m)
VARIANTS = (("base", None, None), ("r4d", "uni", "ABCD"), ("qlin", "lin", "ABCD"), ("qexp", "exp", "ABCD"), ("qrank", "rank", "ABCD"),
            ("pB", "uni", "B"), ("pBlin", "lin", "B"), ("pBexp", "exp", "B"), ("pBrank", "rank", "B"))
VN = tuple(v[0] for v in VARIANTS)
RUN = VN[1:]
CHOICE = ("r4d", "qlin", "qexp", "qrank")


# ── the weighted step ────────────────────────────────────────────────────────

def _wstep_py(ipa, ca, ipb, cb, ipc, cc, xn, xm, cosv, mode, tau, acc, cnt, bt, bw, bc):
    for i in range(xn.shape[0]):
        u = xn[i]
        L = 0
        for e in range(ipa[u], ipa[u + 1]):
            bt[L] = ca[e]
            L += 1
        for e in range(ipb[u], ipb[u + 1]):
            bt[L] = cb[e]
            L += 1
        for e in range(ipc[u], ipc[u + 1]):
            bt[L] = cc[e]
            L += 1
        if L == 0:
            continue
        W = 0.0
        if mode == 0:
            for k in range(L):
                bw[k] = 1.0
            W = float(L)
        elif mode == 1:
            for k in range(L):
                c = np.float64(cosv[bt[k]])
                w = c if c > 0.0 else 0.0
                bw[k] = w
                W += w
            if W <= 0.0:
                for k in range(L):
                    bw[k] = 1.0
                W = float(L)
        elif mode == 2:
            cm = -1e300
            for k in range(L):
                c = np.float64(cosv[bt[k]])
                if c > cm:
                    cm = c
            for k in range(L):
                w = np.exp((np.float64(cosv[bt[k]]) - cm) / tau)
                bw[k] = w
                W += w
        else:
            for k in range(L):
                bc[k] = -np.float64(cosv[bt[k]])
            o = np.argsort(bc[:L], kind="mergesort")
            for r in range(L):
                bw[o[r]] = 1.0 / (r + 1.0)
            for k in range(L):
                W += bw[k]
        s = xm[i] / W
        for k in range(L):
            t = bt[k]
            acc[t] += s * bw[k]
            cnt[t] += 1


_wstep = nb.njit(cache=False, nogil=True)(_wstep_py) if nb is not None else _wstep_py


class Stores:
    """The walk's stores as three (indptr, col) pairs in the walk's order (the order of `fams`), padded with empty stores; buffers sized to the longest row."""

    def __init__(self, fams, n):
        if len(fams) > 3:
            stop(f"the walk reads {len(fams)} stores; the kernel takes at most 3")
        pairs = [(np.asarray(f.indptr), np.asarray(f.col)) for f in fams]
        while len(pairs) < 3:
            pairs.append((np.zeros(n + 1, dtype=np.int64), np.zeros(0, dtype=np.int64)))
        self.pairs = pairs
        tot = np.zeros(n, dtype=np.int64)
        for ip, _c in pairs:
            tot += np.diff(ip).astype(np.int64)
        self.plen = tot
        m = int(tot.max()) if tot.size else 0
        self.bt = np.zeros(max(m, 1), dtype=np.int64)
        self.bw = np.zeros(max(m, 1), dtype=np.float64)
        self.bc = np.zeros(max(m, 1), dtype=np.float64)
        self.acc = np.zeros(n, dtype=np.float64)
        self.cnt = np.zeros(n, dtype=np.int64)


def wlayers(layers, st, cosv, mode):
    """The weighted walk over the node sets of the uniform walk's `layers` (zuni3.expand's): same steps, same cut. Stops (G-Q1) when the nodes reached differ."""
    md = MODES.index(mode)
    (pa, ca), (pb, cb), (pc, cc) = st.pairs
    xn, xm = layers[0]
    out = [(xn, np.asarray(xm, dtype=np.float64).copy())]
    xm = out[0][1]
    for t in range(len(layers) - 1):
        _wstep(pa, ca, pb, cb, pc, cc, xn, xm, cosv, md, TAU, st.acc, st.cnt, st.bt, st.bw, st.bc)
        u = np.flatnonzero(st.cnt).astype(np.int64)
        nxt = layers[t + 1][0]
        if not np.array_equal(u, nxt):
            st.acc[u] = 0.0
            st.cnt[u] = 0
            stop(f"G-Q1 failed: step {t + 1} of the {mode} walk reaches {u.size} nodes, the uniform walk {nxt.size}")
        xn, xm = u, st.acc[u].copy()
        st.acc[u] = 0.0
        st.cnt[u] = 0
        out.append((xn, xm))
    return out


def worder(layers_w, alpha):
    """The weighted walk's order with this alpha, nodes with score 0 left out, cut to LIST_B."""
    u, s = U3.scores(layers_w, STEPS, alpha)
    keep = s > 0.0
    return U3.ranked(u[keep], s[keep])[:LIST_B]


# ── node scores of a question ────────────────────────────────────────────────

class NodeScores:
    """s(v) for every node v of the questions lo..hi, computed GROUP questions at a time in one float32 pass over the node vectors."""

    def __init__(self, d, lo, hi):
        self.d, self.lo, self.hi, self.g0, self.S = d, lo, hi, None, None
        self.seconds = 0.0

    def row(self, q):
        g0 = self.lo + ((q - self.lo) // GROUP) * GROUP
        if g0 != self.g0:
            t0 = time.time()
            g1 = min(g0 + GROUP, self.hi)
            Qm = np.asarray(self.d.qvec(g0, g1), dtype=np.float32)
            n = int(self.d.n)
            self.S = None
            S = np.empty((g1 - g0, n), dtype=np.float32)
            for a in range(0, n, BLOCK):
                b = min(a + BLOCK, n)
                V = np.asarray(self.d.dvec(np.arange(a, b, dtype=np.int64)), dtype=np.float32)
                S[:, a:b] = (V @ Qm.T).T
            self.S, self.g0 = S, g0
            self.seconds += time.time() - t0
        return self.S[q - self.g0]


# ── one range of questions ───────────────────────────────────────────────────

def pool_of(spec, a, lists_m, c):
    _nm, mode, how = spec
    b, dl = lists_m[mode]
    if how == "B":
        return b[:N_POOL]
    return U6.rrf_pool([a, b, c, dl], K_RRF, N_POOL)


def eval_range(op, d, plan, fams, plen, st, lo, hi, names):
    """Per question: golds and, for the walk alone and every wanted variant, the golds in the pool and the pool size.
    Returns (Q, names, cut questions, questions where A differs from the engine's walk pool, seconds of node scores, seconds of the weighted walks)."""
    want = [v for v in VARIANTS if v[0] in names or v[0] == "base"]
    modes = sorted({v[1] for v in want if v[1] and v[1] != "uni"}, key=MODES.index)
    (wkey,) = list(plan.walks)
    ns = NodeScores(d, lo, hi) if modes else None
    rows, cuts, a_bad, t_w, q0 = [], 0, 0, 0.0, [0, 0]
    z1 = np.zeros(1, dtype=np.float32)                 # the even split reads no node score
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
        lists_m = {"uni": (U3.ranked(u, s)[:LIST_B], U3.ranked(du, ds)[:LIST_B])}
        if q0[0] < 4:                                  # G-Q0 on the first four questions of the range: the kernel's even split is the engine's walk
            lu = wlayers(layers, st, z1, "uni")
            q0[1] += int(not all(np.array_equal(n1, n2) and np.allclose(m1, m2, rtol=1e-9, atol=1e-15) for (n1, m1), (n2, m2) in zip(layers, lu)))
            q0[0] += 1
        if modes:
            cosv = ns.row(q)
            t1 = time.time()
            for m in modes:
                lw = wlayers(layers, st, cosv, m)
                lists_m[m] = (worder(lw, ALPHA), worder(lw, ALPHA_D))
            t_w += time.time() - t1
        c = dn[:LIST_B]
        ps, ss = [], []
        for spec in want:
            if spec[1] is None:
                p, sz = p0, s0
            else:
                pool = pool_of(spec, a, lists_m, c)
                p, sz = int(np.isin(g, pool).sum()), int(pool.size)
            ps.append(p)
            ss.append(sz)
        rows.append([q, int(g.size)] + ps + ss)
    return np.asarray(rows, dtype=np.int64), [v[0] for v in want], cuts, a_bad, (ns.seconds if ns else 0.0), t_w, q0


def g_f1(Q, order):
    """G-F1: a fused pool has at most N_POOL nodes and at least min(N_POOL, the walk's nodes); a walk-alone pool has at most N_POOL nodes."""
    n = len(order)
    ix = {nm: k for k, nm in enumerate(order)}
    sb = Q[:, 2 + n + ix["base"]]
    bad = []
    for nm, _m, how in VARIANTS[1:]:
        if nm not in ix:
            continue
        s = Q[:, 2 + n + ix[nm]]
        if np.any(s > N_POOL) or (how == "ABCD" and np.any(s < np.minimum(N_POOL, sb))):
            bad.append(nm)
    return bad


def cmd_screen(a):
    if nb is None and not a.allow_python:
        stop("numba is not importable: the weighted walk would run in pure Python (run through zfastx/pylib_run.py on the host)")
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    st = Stores(fams, int(d.n))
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
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI9 gates", "declared_in": DOC, "set": name, "variants": ["base"] + names, "cell": CELL, "list_b": LIST_B, "steps": STEPS,
                                                    "alpha": ALPHA, "alpha_d": ALPHA_D, "tau": TAU, "seeds": SEEDS, "k_rrf": K_RRF, "n_pool": N_POOL, "stores": pool_f, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_{tag}_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, od, cuts, a_bad, t_s, t_w, q0 = eval_range(op, d, plan, fams, plen, st, lo, hi, names)
        bad, bad1 = U1.g_u0(Q, od), g_f1(Q, od)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0": bad, "G-F1": bad1, "G-F0_questions_differing": int(a_bad), "G-Q0_checked": int(q0[0]),
                                   "G-Q0_differing": int(q0[1]), "G-Q1": "PASS", "cut_questions": int(cuts),
                                   "seconds": round(time.time() - t1, 1), "seconds_node_scores": round(t_s, 1), "seconds_weighted_walks": round(t_w, 1)}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["G-U0"] or v["G-F1"] or v["G-F0_questions_differing"] or v["G-Q0_differing"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or bad1 or a_bad or q0[1]:
            stop(f"{name}: chunk {c}: G-U0 failed for {bad}, G-F1 for {bad1}, G-F0 on {a_bad} questions, G-Q0 on {q0[1]} questions")
        U1.atomic_savez(path, quest=Q, qcols=np.asarray(U1.qcols(od)), variants=np.asarray(od), pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}): G-U0, G-F0, G-F1, G-Q0 and G-Q1 PASS, {Q.shape[0]} questions, {cuts} cut, {time.time() - t1:.0f} s "
            f"(node scores {t_s:.0f} s, weighted walks {t_w:.0f} s); {len(gates['chunks'])}/{len(pos_list)} chunks")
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


def r1_check(name, data):
    """G-R1: UNI6's recorded `r4d` (golds in the pool, pool size) equals this page's `r4d` on every question both hold."""
    ref = U6.load_screen(name)
    if "r4d" not in ref or "r4d" not in data:
        return {"questions": 0, "equal": None}
    q6, _n6, p6, s6, _x6 = ref["r4d"]
    q9, _n9, p9, s9, _x9 = data["r4d"]
    i6 = {int(q): k for k, q in enumerate(q6)}
    com = [(i6[int(q)], k) for k, q in enumerate(q9) if int(q) in i6]
    if not com:
        return {"questions": 0, "equal": None}
    x, y = np.asarray([t[0] for t in com]), np.asarray([t[1] for t in com])
    return {"questions": int(len(com)), "equal": bool(np.array_equal(p6[x], p9[y]) and np.array_equal(s6[x], s9[y]))}


def cmd_read(a):
    name = a.ds or a.kb
    data = load_screen(name)
    if not data:
        stop(f"{name}: no screen files")
    rec = {"stage": "UNI9 read", "declared_in": DOC, "set": name, "utc": utc(), "G-W1": U4.w1_check(name, data), "G-R1": r1_check(name, data), "variants": {}}
    for v in VN:
        if v in data:
            rec["variants"][v] = {"dev": U1.summarize(data[v], lambda x: x < DEV), "heldout": U1.summarize(data[v], lambda x: x >= DEV), "all": U1.summarize(data[v], lambda x: x >= 0)}
    wjson(OUT / f"read_{name}.json", rec)
    log(f"{name}: G-W1 {rec['G-W1']}, G-R1 {rec['G-R1']}")
    for v, r in rec["variants"].items():
        dv, ho = r["dev"], r["heldout"]
        log(f"{name}: {v}: dev " + (f"{100 * dv['ALL']:.1f} @{dv['mean_nodes']:.0f}" if dv else "-") + "; held-out " + (f"{100 * ho['ALL']:.1f} @{ho['mean_nodes']:.0f} ({ho['questions']} q)" if ho else "-"))
    return 0


def cmd_choose(_a):
    table, g3, w1, r1, ref7 = {}, {}, {}, {}, {}
    for s in SETS:
        p = OUT / f"read_{s}.json"
        if not p.is_file():
            stop(f"{s}: no read file")
        rec = rjson(p)
        table[s] = {v: r["dev"] for v, r in rec["variants"].items() if r.get("dev")}
        w1[s] = bool(rec["G-W1"]["equal"] and rec["G-W1"]["questions"] > 0)
        r1[s] = bool(rec["G-R1"]["equal"] and rec["G-R1"]["questions"] > 0)
        a9, a1 = U3.dev_ids(OUT / s, "scr_dev_c*.npz"), U3.dev_ids(ROOT / "outputs" / "uni1" / s, "scr_dev_c*.npz")
        g3[s] = bool(a9.size and a9.size == a1.size and np.array_equal(a9, a1))
        p7 = ROOT / "outputs" / "uni7" / f"read_{s}.json"
        ref7[s] = (rjson(p7)["variants"].get("fm50", {}).get("dev") if p7.is_file() else None)
    if not all(g3.values()):
        stop(f"G-V3 failed (the development questions of UNI9 and of UNI1 differ): {g3}")
    for nm, gv in (("G-W1", w1), ("G-R1", r1)):
        if not all(gv.values()):
            stop(f"{nm} failed: {gv}")
    v, rows = U3.choose_rule({s: {k: x for k, x in t.items() if k in CHOICE} for s, t in table.items()}, list(CHOICE))
    _vb, rows_b = U3.choose_rule({s: {k: x for k, x in t.items() if k.startswith("pB")} for s, t in table.items()}, [k for k in VN if k.startswith("pB")])
    diffs = {}
    if v and v != "r4d":
        diffs = {s: round(100 * (table[s][v]["ALL"] - table[s]["r4d"]["ALL"]), 2) for s in SETS}
    wjson(OUT / "choice.json", {"stage": "UNI9 choice", "declared_in": DOC, "utc": utc(), "choice": v, "variants": rows, "walk_alone_reads": rows_b, "choice_minus_r4d_points": diffs,
                                "dev": table, "G-V3": g3, "G-W1": w1, "G-R1": r1, "reference_uni7_fm50_dev": ref7})
    for k, r in list(rows.items()) + list(rows_b.items()):
        log(f"{k}: eligible {r['eligible']}, macro ALL {100 * r['macro_ALL']:.2f}, macro nodes {r['macro_nodes']:.0f}, max nodes {r['max_nodes']:.0f}, min ALL {100 * r['min_ALL']:.1f}, at 0.95 on {r['at_floor']}")
    log(f"choice: {v}")
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

class _F:
    def __init__(self, indptr, col):
        self.indptr, self.col = np.asarray(indptr), np.asarray(col)


def _brute_step(fams, n, xn, xm, cosv, mode):
    """A plain reference of one weighted step (lists, no kernel)."""
    acc = {}
    for u, m in zip(xn.tolist(), xm.tolist()):
        ent = []
        for f in fams:
            ip, col = np.asarray(f.indptr), np.asarray(f.col)
            ent += [int(x) for x in col[int(ip[u]):int(ip[u + 1])]]
        if not ent:
            continue
        s = [float(cosv[t]) for t in ent]
        if mode == "uni":
            w = [1.0] * len(ent)
        elif mode == "lin":
            w = [x if x > 0 else 0.0 for x in s]
            if sum(w) <= 0:
                w = [1.0] * len(ent)
        elif mode == "exp":
            cm = max(s)
            w = [float(np.exp((x - cm) / TAU)) for x in s]
        else:
            order = sorted(range(len(ent)), key=lambda k: (-s[k], k))
            w = [0.0] * len(ent)
            for r, k in enumerate(order):
                w[k] = 1.0 / (r + 1)
        W = sum(w)
        for t, wk in zip(ent, w):
            acc[t] = acc.get(t, 0.0) + m * wk / W
    nodes = np.asarray(sorted(acc), dtype=np.int64)
    return nodes, np.asarray([acc[int(t)] for t in nodes])


class _FakeD:
    def __init__(self, V, Qv):
        self.V, self.Qv, self.n = V, Qv, V.shape[0]

    def qvec(self, c0, c1):
        return self.Qv[c0:c1]

    def dvec(self, nodes):
        return self.V[np.asarray(nodes, dtype=np.int64)]


def cmd_selftest(_a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)

    import zfastx as FX
    rng = np.random.default_rng(11)
    good_uni = good_brute = good_mass = good_sets = True
    trials = 0
    for trial in range(80):
        n = int(rng.integers(5, 300))
        fams = []
        for _k in range(int(rng.integers(1, 4))):
            deg = rng.integers(0, 10, size=n)
            deg[rng.random(n) < 0.25] = 0
            ip = np.concatenate([[0], np.cumsum(deg)]).astype(np.int64 if trial % 2 else np.int32)
            col = rng.integers(0, n, size=int(ip[-1])).astype(np.int32 if trial % 3 else np.int64)
            fams.append(_F(ip, col))
        plen = G.store_lengths(type("D", (), {"fams": {str(i): f for i, f in enumerate(fams)}})(), [str(i) for i in range(len(fams))])
        cosv = rng.uniform(-0.3, 0.9, size=n).astype(np.float32)
        if trial % 7 == 0:
            cosv[:] = -0.1                      # every lin weight 0: the even split
        if trial % 11 == 0:
            cosv = np.round(cosv, 1)            # ties in s
        seeds = rng.integers(0, n, size=int(rng.integers(1, 6)))
        cap = int(rng.choice([10 ** 9, 60, 300]))
        layers, _cut = FX.expand(seeds, fams, plen, 3, cap)
        st = Stores(fams, n)
        good_sets = good_sets and np.array_equal(st.plen, plen)
        lu = wlayers(layers, st, cosv, "uni")
        for (n1, m1), (n2, m2) in zip(layers, lu):
            good_uni = good_uni and np.array_equal(n1, n2) and np.allclose(m1, m2, rtol=1e-12, atol=1e-15)
        for mode in ("lin", "exp", "rank"):
            lw = wlayers(layers, st, cosv, mode)
            for t in range(len(layers) - 1):
                bn, bm = _brute_step(fams, n, lw[t][0], lw[t][1], cosv, mode)
                keep = bm > 0
                good_brute = good_brute and np.array_equal(bn, lw[t + 1][0]) and np.allclose(bm, lw[t + 1][1], rtol=1e-10, atol=1e-14) and bool(np.all(lw[t + 1][1][~keep] == 0))
            if mode == "lin" and trial % 7 == 0:
                for (n1, m1), (n2, m2) in zip(lu, lw):
                    good_uni = good_uni and np.array_equal(n1, n2) and np.allclose(m1, m2, rtol=1e-12, atol=1e-15)
            # mass: a step keeps the mass of the nodes that have rows (each row's weights sum to its node's mass)
            for t in range(len(layers) - 1):
                xn, xm = lw[t]
                has = st.plen[xn] > 0
                good_mass = good_mass and np.isclose(lw[t + 1][1].sum(), xm[has].sum(), rtol=1e-10, atol=1e-14)
        trials += 1
    check(good_sets, "the kernel's row lengths equal zgst1.store_lengths (1 to 3 stores, int32/int64)")
    check(good_uni, f"the even split equals zfastx.expand (so zuni3.expand) node for node, masses within 1e-12, on {trials} random graphs, cut and uncut; lin with every s <= 0 is the even split")
    check(good_brute, "lin, exp and rank steps equal a plain reference (lists, sorted ranks with ties to the earlier entry) on every step")
    check(good_mass, "every weighted step keeps the mass of the nodes that have rows")
    # rank ties go to the earlier entry; exp of equal scores is the even split
    f1 = [_F(np.array([0, 3, 3, 3, 3], dtype=np.int64), np.array([1, 2, 3], dtype=np.int64))]
    st1 = Stores(f1, 4)
    lay = FX.expand(np.array([0]), f1, st1.plen, 1, 10 ** 9)[0]
    cv = np.array([0.0, 0.5, 0.5, 0.2], dtype=np.float32)
    lr = wlayers(lay, st1, cv, "rank")
    check(np.allclose(lr[1][1], np.array([1.0, 0.5, 1 / 3]) / (1 + 0.5 + 1 / 3)), "rank: entries with equal s ranked in entry order (node 1 before node 2)")
    cv2 = np.array([0.0, 0.4, 0.4, 0.4], dtype=np.float32)
    le = wlayers(lay, st1, cv2, "exp")
    check(np.allclose(le[1][1], [1 / 3] * 3), "exp: equal scores split evenly")
    lw0 = [(np.array([5, 6, 7], dtype=np.int64), np.array([0.0, 0.2, 0.1]))]
    check(worder(lw0, ALPHA).tolist() == [6, 7], "the weighted order leaves out nodes whose score is 0")
    # node scores: one float32 pass equals the inner products
    V = rng.normal(size=(1000, 16)).astype(np.float16)
    Qv = rng.normal(size=(70, 16)).astype(np.float16)
    fd = _FakeD(V, Qv)
    global BLOCK
    old = BLOCK
    BLOCK = 128
    try:
        ns = NodeScores(fd, 3, 70)
        good = all(np.allclose(ns.row(q), V.astype(np.float64) @ Qv[q].astype(np.float64), rtol=1e-3, atol=1e-3) for q in (3, 4, 34, 35, 69))
    finally:
        BLOCK = old
    check(good, "node scores: the blocked float32 pass equals the float64 inner products (groups of 32 questions, blocks of 128 rows)")
    # variants and choice
    check(VN[0] == "base" and len(set(VN)) == len(VN) and set(CHOICE) <= set(VN) and CHOICE[0] == "r4d", "names distinct; the choice set starts with r4d (a tie goes to r4d)")
    check(not any(s in " ".join(VN) for s in SETS), "no variant names a set")
    c1, _ = U3.choose_rule({s: {"r4d": {"ALL": 0.9, "mean_nodes": 2500.0}, "qexp": {"ALL": 0.9, "mean_nodes": 2500.0}} for s in SETS}, list(CHOICE))
    check(c1 == "r4d", "choice: a tie goes to r4d")
    c2, _ = U3.choose_rule({s: {"r4d": {"ALL": 0.9, "mean_nodes": 2500.0}, "qexp": {"ALL": 0.91, "mean_nodes": 2500.0}} for s in SETS}, list(CHOICE))
    check(c2 == "qexp", "choice: a higher macro ALL wins")
    a_ = np.arange(10, 20, dtype=np.int64)
    lm = {"uni": (a_[::-1].copy(), a_), "exp": (a_, a_[::-1].copy())}
    check(pool_of(("x", "exp", "ABCD"), a_, lm, a_).tolist() == U6.rrf_pool([a_, a_, a_, a_[::-1].copy()], K_RRF, N_POOL).tolist() and pool_of(("x", "uni", "B"), a_, lm, a_).tolist() == a_[::-1].tolist(),
          "pool_of: RRF of A, B_m, C, D_m, or the head of B_m")
    Qx = np.zeros((2, 2 + 2 * len(VN)), dtype=np.int64)
    Qx[:, 1] = 2
    Qx[:, 2 + len(VN):] = 2500
    Qx[:, 2 + len(VN)] = 2000
    check(g_f1(Qx, list(VN)) == [], "g_f1 passes pools of N_POOL nodes")
    Qy = Qx.copy()
    Qy[0, 2 + len(VN) + VN.index("qexp")] = 1500
    Qy[0, 2 + len(VN) + VN.index("pBexp")] = 1500
    check(g_f1(Qy, list(VN)) == ["qexp"], "g_f1 flags a fused pool below min(N, the walk's nodes), not a short walk-alone pool")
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
            p.add_argument("--allow-python", action="store_true")
    a = ap.parse_args()
    if a.cmd in ("screen", "read") and bool(a.ds) == bool(a.kb):
        stop("give exactly one of --ds and --kb")
    return {"selftest": cmd_selftest, "choose": cmd_choose, "screen": cmd_screen, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
