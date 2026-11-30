"""UNI8 (docs/UNI8_GRAPH_NEEDS_AND_SWITCH.md): what each graph needs, which gold-free numbers tell it, and one rule for all ten
that picks per question the order the pool is taken from and where it stops, under a cap of 2,500 nodes per question.

The lists (UNI6's and UNI7's, each cut to its first 5,000 nodes):
  A = the walk's order (dense top 200, then UNI1's `bfh3fu` expansion in descending cosine to the question; its set is the walk's pool, G-F0);
  B = UNI3's `dA` PPR order from the five dense seeds (three steps, alpha 0.15, structural + ner stores);
  C = the dense list;
  D = the same walk's mass with alpha 0.05.
The fused orders (reciprocal rank fusion, k = 60, over every node of the fused lists; ties to the lower node id):
  F = A, B, C, D (UNI6's `r4d` is its first 2,500 nodes); F3 = A, B, C; FABD = A, B, D; FAB = A, B; FBD = B, D.
Per question and order: the completion position (the smallest N whose first N nodes hold every gold; NBIG when a gold is in none of it),
the order's length and, for the orders with a score (B and D: the PPR mass; the fused orders: the fused score), the stop positions
(the number of nodes whose score is at least rho times the first node's, for each rho of RHO).

The numbers that may decide (FEATS), none reading a gold:
  per question (QSIG):
    q_top1      the inner product of the question vector with the dense top 1's vector;
    q_gap       q_top1 minus the same at dense rank 200 (how far the dense list falls);
    b_top100    the share of B's mass on its first 100 nodes (how concentrated the PPR walk is);
    d_top100    the same for D;
    walk_n      log10(1 + the walk's pool size);
    cb_overlap  the share of the dense top 200 in B's first 200 (do the dense list and the PPR walk agree);
    seed_row    log10(1 + the mean pooled row length of the distinct dense top-5 seeds);
    seed_rel    seed_row minus log10(1 + the graph's mean pooled row length) (are the seeds hubs);
    reach1..3   log10(1 + the number of nodes the walk touches after 1, 2, 3 steps; 0 after a cut);
    cut         1 when the PPR search stopped at the 40-million-entry cap;
  per graph (GFEAT, GST1's record, the gold-free ones): nodes, words per node, words per question, mean row, p99 row, hub mass,
    row Gini, relation types (log10 of 1 + the relation types in use; 0 without a typed store), seed row over mean row.
A rule gives each question one order and one stop: fixed (one order for every question) or a switch on one number
(order X when it is at least tau, Y otherwise). tau: for a question number, one of the nine deciles over the pooled development
questions of the sets the rule is chosen on; for a graph number, a midpoint between two neighbouring values of those sets.
The pool is the first min(2,500, the stop at rho when given, the order's length) nodes of the picked order.
Grading (the user, 30 Nov): the cap of 2,500 per question, then the largest macro ALL, then the smallest macro mean pool.
Leave one graph out: for each set, the rule chosen on the other nine is read on it; the transfer to a graph the choice never saw.
Pools are explicit node sets. Nothing here names a dataset; every constant is the same on all ten.
Imports zbrg1.py, zdrp1.py, zdrp2.py, zgst1.py, zpl2g.py, zpl3g.py, zpl5g.py, zuni1.py, zuni3.py, zuni6.py and zuni7.py (none edited).

    python -E -P -B outputs/mp_unified/zuni8.py selftest
    python -E -P -B outputs/mp_unified/zuni8.py screen  --ds D | --kb K [--chunks N] [--shard I/K] [--host]     # N = 0: every chunk
    python -E -P -B outputs/mp_unified/zuni8.py read    --ds D | --kb K
    python -E -P -B outputs/mp_unified/zuni8.py choose            # development rows only: choice, leave-one-graph-out, needs and numbers
    python -E -P -B outputs/mp_unified/zuni8.py heldout           # the chosen rules on every other chunk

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
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import zbrg1 as B  # noqa: E402
import zdrp1 as D1  # noqa: E402
import zdrp2 as D2  # noqa: E402
import zgst1 as G  # noqa: E402
import zpl2g as P2  # noqa: E402
import zpl3g as Z3  # noqa: E402
import zpl5g as Z5  # noqa: E402
import zuni1 as U1  # noqa: E402
import zuni3 as U3  # noqa: E402
import zuni6 as U6  # noqa: E402
import zuni7 as U7  # noqa: E402

DOC = "docs/UNI8_GRAPH_NEEDS_AND_SWITCH.md"
OUT = ROOT / "outputs" / "uni8"
GST1 = ROOT / "outputs" / "gst1" / "buckets.json"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS, HEAD = U1.SEEDS, U1.HEAD
CELL, KCELL = U6.CELL, U6.KCELL
STEPS, ALPHA, ALPHA_D, LIST_B = U6.STEPS, U6.ALPHA, U6.ALPHA_D, U6.LIST_B
K_RRF = 60
NBIG = U7.NBIG
CAP = 2500                                        # nodes per question, every rule
LEAN = 1000                                       # the lean choice: mean pool at most this on every set
FUSE = {"F": "ABCD", "F3": "ABC", "FABD": "ABD", "FAB": "AB", "FBD": "BD"}
ORDERS = ("A", "B", "C", "D") + tuple(FUSE)
SCORED = ("B", "D") + tuple(FUSE)
RHO = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01)
QSIG = ("q_top1", "q_gap", "b_top100", "d_top100", "walk_n", "cb_overlap", "seed_row", "seed_rel", "reach1", "reach2", "reach3", "cut")
GFEAT = (("nodes", "N_nodes_log10"), ("words_per_node", "T_words_mean_log10"), ("question_words", "Q_words_per_question"), ("mean_row", "G_pool_row_mean_log10"),
         ("p99_row", "G_pool_p99_log10"), ("hub_mass", "G_pool_hub50"), ("row_gini", "G_pool_gini"), ("rel_types", "G_struct_rel_in_use_log10"),
         ("seed_row_ratio", "D_seed_row_ratio_log10"))
GSIG = tuple(g[0] for g in GFEAT)
FEATS = QSIG + GSIG
SWITCH = ("F", "F3", "FABD", "FAB", "FBD", "B", "A")
TAU_Q = tuple(k / 10 for k in range(1, 10))
WANT = ("head", "walk", "ppr", "dense", "tie", "fused", "none")
MIN_CLASS = 15                                    # a within-set AUC needs at least this many questions of each class
BOOT_N, BOOT_SEED, LINE = 2000, 20261130, D2.LINE
NO, NS, NR = len(ORDERS), len(SCORED), len(RHO)
# columns of the integer rows
C_Q, C_NG, C_P0, C_S0 = 0, 1, 2, 3
C_NEED = 4
C_LEN = C_NEED + NO
C_STOP = C_LEN + NO
NCOL = C_STOP + NS * NR


def rrf_scored(lists, k):
    """Reciprocal rank fusion over every node of the lists: (nodes best first, their scores); ties to the lower node id. Same order as zuni6.rrf_pool."""
    nodes = np.concatenate([np.asarray(x, dtype=np.int64) for x in lists])
    w = np.concatenate([1.0 / (k + 1.0 + np.arange(len(x))) for x in lists])
    u, inv = np.unique(nodes, return_inverse=True)
    s = np.bincount(inv, weights=w, minlength=u.size)
    o = np.lexsort((u, -s))
    return u[o], s[o]


def ranked_scored(u, s, n):
    """Nodes by score, highest first, ties to the lower node id (zuni3.ranked), cut to n: (nodes, scores)."""
    o = np.lexsort((u, -s))[:n]
    return u[o], s[o]


def stops(sc):
    """For descending scores: per rho, the number of nodes whose score is at least rho times the first's (0 when there is none)."""
    if sc.size == 0 or sc[0] <= 0:
        return [0] * NR
    return [int((sc >= r * sc[0]).sum()) for r in RHO]


def lg1(x):
    return float(np.log10(1.0 + float(x)))


def signals(qv, dvec, dn, bn, bs_all, ds_all, a, plen, g_row, layers, cut):
    """The twelve question numbers of QSIG (none reads a gold)."""
    h = np.asarray(dn[:HEAD], dtype=np.int64)
    cs = P2.dot64(dvec(h), qv) if h.size else np.zeros(1)
    tb, td = float(bs_all.sum()), float(ds_all.sum())
    seeds = np.unique(np.asarray(dn[:SEEDS], dtype=np.int64))
    sr = lg1(plen[seeds].mean()) if seeds.size else 0.0
    reach = [lg1(layers[t][0].size) if t < len(layers) else 0.0 for t in (1, 2, 3)]
    return [float(cs[0]), float(cs[0] - cs[-1]), float(bs_all[:100].sum() / tb) if tb > 0 else 0.0, float(ds_all[:100].sum() / td) if td > 0 else 0.0,
            lg1(len(a)), float(np.isin(h, bn[:HEAD]).sum() / max(1, h.size)), sr, sr - g_row] + reach + [float(cut)]


def eval_range(op, d, plan, fams, plen, lo, hi):
    """Per question: the integer row (question, golds, the walk's golds and size, completion position and length of every order, stop positions) and the question numbers.
    Returns (rows, numbers, questions where the PPR search was cut, questions where A differs from the engine's walk pool)."""
    (wkey,) = list(plan.walks)
    g_row = lg1(plen.mean())
    rows, sig, cuts, a_bad = [], [], 0, 0
    for q, st, _seeds, qv in B.states(op, d, plan, lo, hi):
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
        b_all, bs_all = ranked_scored(u, s, u.size)
        du, ds = U3.scores(layers, STEPS, ALPHA_D)
        d_all, ds_all = ranked_scored(du, ds, du.size)
        lists = {"A": a, "B": b_all[:LIST_B], "C": dn[:LIST_B], "D": d_all[:LIST_B]}
        ords, scs = dict(lists), {"B": bs_all[:LIST_B], "D": ds_all[:LIST_B]}
        for k, spec in FUSE.items():
            ords[k], scs[k] = rrf_scored([lists[x] for x in spec], K_RRF)
        row = [q, int(g.size), p0, s0] + [U7.need(ords[k], g) for k in ORDERS] + [int(len(ords[k])) for k in ORDERS]
        for k in SCORED:
            row += stops(scs[k])
        rows.append(row)
        sig.append(signals(qv, d.dvec, dn, b_all, bs_all, ds_all, a, plen, g_row, layers, cut))
    return np.asarray(rows, dtype=np.int64).reshape(-1, NCOL), np.asarray(sig, dtype=np.float64).reshape(-1, len(QSIG)), cuts, a_bad


def g_rows(R):
    """G-U1: completion positions are 0 exactly on questions without a gold, else NBIG or within the order's length; stops do not fall as rho falls, are at most the length and at least 1 on a non-empty order."""
    bad = []
    need, ln = R[:, C_NEED:C_NEED + NO], R[:, C_LEN:C_LEN + NO]
    if np.any((need != NBIG) & ((need < 0) | (need > ln))):
        bad.append("need")
    if np.any((R[:, C_NG] == 0) != (need == 0).all(axis=1)) or np.any((R[:, C_NG] > 0)[:, None] & (need == 0)):
        bad.append("need0")
    for j, k in enumerate(SCORED):
        st = R[:, C_STOP + j * NR:C_STOP + (j + 1) * NR]
        lk = ln[:, ORDERS.index(k)]
        if np.any(np.diff(st, axis=1) < 0) or np.any(st > lk[:, None]) or np.any((lk > 0) & (st[:, 0] < 1)):
            bad.append(f"stop {k}")
    return bad


def cmd_screen(a):
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    for x in D1.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    plan = Z5.Plan5([CELL, KCELL])
    npos = nch if int(a.chunks) == 0 else min(int(a.chunks), nch)
    shard = U1.parse_shard(getattr(a, "shard", None))
    pos_list = [p for p in range(npos) if p % shard[1] == shard[0]]
    outd = OUT / name
    outd.mkdir(parents=True, exist_ok=True)
    gate_p = outd / f"gate_{shard[0]}of{shard[1]}.json"
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI8 gates", "declared_in": DOC, "set": name, "cell": CELL, "list_b": LIST_B, "steps": STEPS, "alpha": ALPHA, "alpha_d": ALPHA_D,
                                                     "seeds": SEEDS, "k_rrf": K_RRF, "orders": list(ORDERS), "rho": list(RHO), "numbers": list(QSIG), "shard": list(shard), "chunks": {}}
    gates["positions"] = sorted(set(gates.get("positions", [])) | set(pos_list))
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        R, Sg, cuts, a_bad = eval_range(op, d, plan, fams, plen, lo, hi)
        bad = g_rows(R)
        nonfin = int((~np.isfinite(Sg)).sum())
        gates["chunks"][str(c)] = {"position": pos, "questions": int(R.shape[0]), "G-U1": bad, "G-F0_questions_differing": int(a_bad), "G-S0_nonfinite": nonfin,
                                   "cut_questions": int(cuts), "seconds": round(time.time() - t1, 1)}
        done = all(str(order[p]) in gates["chunks"] for p in gates["positions"])
        failed = any(v["G-U1"] or v["G-F0_questions_differing"] or v["G-S0_nonfinite"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or a_bad or nonfin:
            stop(f"{name}: chunk {c}: G-U1 failed for {bad}, G-F0 on {a_bad} questions, {nonfin} non-finite numbers")
        U1.atomic_savez(path, rows=R, sig=Sg, orders=np.asarray(ORDERS), numbers=np.asarray(QSIG), rho=np.asarray(RHO), pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}): G-U1, G-F0 and G-S0 PASS, {R.shape[0]} questions, {cuts} cut, {time.time() - t1:.0f} s")
    return 0


def load_rows(name):
    """(rows, question numbers, positions) over every chunk file of the set, or None."""
    R, S, P = [], [], []
    for p in sorted((OUT / name).glob("scr_c*.npz")):
        z = np.load(p, allow_pickle=False)
        try:
            assert [str(x) for x in z["orders"]] == list(ORDERS) and [str(x) for x in z["numbers"]] == list(QSIG), p
            R.append(z["rows"])
            S.append(z["sig"])
            P.append(np.full(z["rows"].shape[0], int(z["pos"])))
        finally:
            z.close()
    if not R:
        return None
    return np.concatenate(R), np.concatenate(S), np.concatenate(P)


def graph_values(rec=None):
    """{set: the GFEAT values} from GST1's record; relation types = log10(1 + the relation types in use), 0 for a set without a typed store."""
    v = (rec or rjson(GST1))["values"]
    out = {}
    for s in SETS:
        row = []
        for nm, key in GFEAT:
            x = v[s].get(key, float("nan"))
            if nm == "rel_types":
                x = lg1(10.0 ** x) if x is not None and math.isfinite(x) else 0.0
            if x is None or not math.isfinite(x):
                stop(f"{s}: GST1 value {key} is missing")
            row.append(float(x))
        out[s] = row
    return out


def features(Sq, gv):
    """The question numbers beside the graph numbers (the same on every question of the set)."""
    return np.hstack([Sq, np.tile(np.asarray(gv, dtype=np.float64), (Sq.shape[0], 1))])


# ── rules ──────────────────────────────────────────────────────────────────

def tables(R):
    """{(order, rho or None): (complete, pool size)} per question: the pool is the first min(CAP, the stop at rho, the order's length) nodes."""
    out = {}
    for j, o in enumerate(ORDERS):
        need = R[:, C_NEED + j]
        ln = np.minimum(R[:, C_LEN + j], CAP)
        out[(o, None)] = (need <= ln, ln)
        if o in SCORED:
            k = SCORED.index(o)
            for ri, r in enumerate(RHO):
                n = np.minimum(ln, R[:, C_STOP + k * NR + ri])
                out[(o, r)] = (need <= n, n)
    return out


def rule_pool(T, X, rule):
    """(complete, pool size) per question under the rule (number, tau, X, Y, rho): order X where the number is at least tau (every question for a fixed rule), Y elsewhere."""
    sgn, tau, x, y, rho = rule
    cx, nx = T[(x, rho)]
    if sgn is None:
        return cx, nx
    m = X[:, FEATS.index(sgn)] >= tau
    cy, ny = T[(y, rho)]
    return np.where(m, cx, cy), np.where(m, nx, ny)


def rule_name(rule):
    sgn, tau, x, y, rho = rule
    base = x if sgn is None else f"{sgn}>={tau!r}?{x}:{y}"
    return base + ("" if rho is None else f"@{rho!r}")


def parse_rule(txt):
    rho = None
    if "@" in txt:
        txt, r = txt.split("@")
        rho = [x for x in RHO if x == float(r)][0]
    if "?" not in txt:
        return (None, None, txt, None, rho)
    cond, xy = txt.split("?")
    sgn, tau = cond.split(">=")
    x, y = xy.split(":")
    return (sgn, float(tau), x, y, rho)


def thresholds(X_by_set):
    """tau per number from the sets given: the nine deciles of a question number over their pooled questions (distinct values); the midpoints between neighbouring distinct values of a graph number."""
    allx = np.concatenate(list(X_by_set.values()))
    taus = {}
    for j, f in enumerate(FEATS):
        if f in GSIG:
            v = np.unique(np.asarray([X[0, j] for X in X_by_set.values() if X.shape[0]]))
            taus[f] = [float((v[i] + v[i + 1]) / 2.0) for i in range(v.size - 1)]
        else:
            taus[f] = [float(t) for t in np.unique(np.quantile(allx[:, j], TAU_Q))]
    return taus


def family(taus):
    """Every rule, in the order ties go to: fixed orders (no stop, then the stops), then the switches (number, tau ascending, X, Y; no stop, then the stops when X and Y both have a score)."""
    out = []
    for o in ORDERS:
        out.append((None, None, o, None, None))
        if o in SCORED:
            out += [(None, None, o, None, r) for r in RHO]
    for sgn in FEATS:
        for t in taus[sgn]:
            for x in SWITCH:
                for y in SWITCH:
                    if x == y:
                        continue
                    out.append((sgn, t, x, y, None))
                    if x in SCORED and y in SCORED:
                        out += [(sgn, t, x, y, r) for r in RHO]
    return out


def evaluate(data, rules):
    """data: [(tables, features)] per set. Returns (ALL, mean pool), each rules x sets."""
    A = np.zeros((len(rules), len(data)))
    N = np.zeros((len(rules), len(data)))
    masks = {}
    for i, (sgn, tau, x, y, rho) in enumerate(rules):
        for k, (T, X) in enumerate(data):
            cx, nx = T[(x, rho)]
            if sgn is None:
                A[i, k], N[i, k] = cx.mean(), nx.mean()
                continue
            key = (k, sgn, tau)
            if key not in masks:
                masks[key] = X[:, FEATS.index(sgn)] >= tau
            m = masks[key]
            cy, ny = T[(y, rho)]
            A[i, k] = np.where(m, cx, cy).mean()
            N[i, k] = np.where(m, nx, ny).mean()
    return A, N


def pick(A, N, max_nodes=None, among=None):
    """The largest macro ALL (among rules whose mean pool is at most max_nodes on every set, when given; among the listed rules, when given); ties to the smaller macro mean pool, then the earlier rule."""
    ma, mn, mx = A.mean(axis=1), N.mean(axis=1), N.max(axis=1)
    idx = np.arange(A.shape[0]) if among is None else np.asarray(among)
    if max_nodes is not None:
        idx = idx[mx[idx] <= max_nodes]
    if idx.size == 0:
        return None
    return int(min(idx.tolist(), key=lambda i: (-round(float(ma[i]), 12), round(float(mn[i]), 9), i)))


def pareto(A, N):
    """The rules no other rule beats on both macro ALL (higher) and macro mean pool (lower), by mean pool ascending."""
    ma, mn = A.mean(axis=1), N.mean(axis=1)
    srt = sorted(range(A.shape[0]), key=lambda i: (round(float(mn[i]), 9), -round(float(ma[i]), 12), i))
    out, best = [], -1.0
    for i in srt:
        if ma[i] > best + 1e-12:
            out.append(i)
            best = float(ma[i])
    return out


def paired(new, old, rng):
    """The resampling of zpl2g.paired (100 resamples at a time), BOOT_N resamples: the ALL difference and its 95 percent interval, the nodes ratio and its interval."""
    an, sn = new
    ao, so = old
    q = an.size
    dd, rr = [], []
    for _ in range(BOOT_N // 100):
        idx = rng.integers(0, q, size=(100, q))
        dd.append(an[idx].mean(axis=1) - ao[idx].mean(axis=1))
        rr.append(sn[idx].mean(axis=1) / np.maximum(so[idx].mean(axis=1), 1e-12))
    dd, rr = np.concatenate(dd), np.concatenate(rr)
    return {"all_diff": float(an.mean() - ao.mean()), "all_diff_ci": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
            "nodes_ratio": float(sn.mean() / max(so.mean(), 1e-12)), "nodes_ratio_ci": [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))]}


# ── what each graph needs, and which numbers tell it ─────────────────────────

def want_class(R):
    """Per question, what it needs (WANT index; -1 without a gold): head = every gold in the dense top 200; walk, ppr, dense = that list alone holds every gold
    earliest (A, B or C) and within the cap; tie = two lists share the earliest; fused = no single list within the cap but F is; none = not even F."""
    nA, nB, nC, nF = (R[:, C_NEED + ORDERS.index(o)] for o in ("A", "B", "C", "F"))
    m3 = np.minimum(np.minimum(nA, nB), nC)
    out = np.full(R.shape[0], -1, dtype=np.int64)
    has = R[:, C_NG] > 0
    out[has & (m3 > CAP) & (nF <= CAP)] = WANT.index("fused")
    out[has & (m3 > CAP) & (nF > CAP)] = WANT.index("none")
    win = has & (m3 <= CAP)
    nwin = (nA == m3).astype(int) + (nB == m3) + (nC == m3)
    out[win & (nwin > 1)] = WANT.index("tie")
    out[win & (nwin == 1) & (nA == m3)] = WANT.index("walk")
    out[win & (nwin == 1) & (nB == m3)] = WANT.index("ppr")
    out[win & (nwin == 1) & (nC == m3)] = WANT.index("dense")
    out[has & (nC <= HEAD)] = WANT.index("head")
    return out


def auc(x, y):
    """The probability that a question with y true has a larger x than one with y false (ties count half); None without both classes."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    o = np.argsort(x, kind="mergesort")
    xs = x[o]
    r = np.empty(x.size)
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def explain(dev):
    """dev: {set: (rows, features)}. Per set the share of each WANT class and the mean of every number; per number the AUC of two targets
    (ppr_first: among questions one list alone wins, B is the one; complete_F: F holds every gold within the cap), pooled over the ten sets and within each set."""
    out = {"want": {}, "means": {}, "targets": {}}
    Y = {}
    for s, (R, X) in dev.items():
        w = want_class(R)
        h = w >= 0
        out["want"][s] = {c: float((w[h] == k).mean()) for k, c in enumerate(WANT)}
        out["want"][s]["questions_with_golds"] = int(h.sum())
        out["means"][s] = {f: float(X[:, j].mean()) for j, f in enumerate(FEATS)}
        single = np.isin(w, [WANT.index("walk"), WANT.index("ppr"), WANT.index("dense")])
        Y[s] = {"ppr_first": (single, w == WANT.index("ppr")), "complete_F": (h, R[:, C_NEED + ORDERS.index("F")] <= CAP)}
    for tgt in ("ppr_first", "complete_F"):
        res = {}
        for j, f in enumerate(FEATS):
            xs = np.concatenate([dev[s][1][Y[s][tgt][0], j] for s in dev])
            ys = np.concatenate([Y[s][tgt][1][Y[s][tgt][0]] for s in dev])
            within = {}
            if f in QSIG:
                for s in dev:
                    m, yy = Y[s][tgt]
                    if int(yy[m].sum()) >= MIN_CLASS and int((~yy[m]).sum()) >= MIN_CLASS:
                        within[s] = auc(dev[s][1][m, j], yy[m])
            res[f] = {"pooled": auc(xs, ys), "within": within, "within_mean": float(np.mean(list(within.values()))) if within else None}
        out["targets"][tgt] = {"questions": int(sum(int(Y[s][tgt][0].sum()) for s in dev)), "positive": int(sum(int(Y[s][tgt][1][Y[s][tgt][0]].sum()) for s in dev)), "numbers": res}
    return out


# ── read, choose, held-out ───────────────────────────────────────────────────

def cmd_read(a):
    name = a.ds or a.kb
    x = load_rows(name)
    if x is None:
        stop(f"{name}: no screen files")
    R, Sg, P = x
    if np.unique(R[:, C_Q]).size != R.shape[0]:
        stop(f"{name}: a question twice")
    rec = {"stage": "UNI8 read", "declared_in": DOC, "set": name, "utc": utc(), "questions": int(R.shape[0]), "dev_questions": int((P < DEV).sum())}
    # G-W1: the walk's golds and size equal UNI1's recorded bfh3fu on every question both hold
    ref = U1.load_screen(name).get("bfh3fu")
    i1 = {int(q): k for k, q in enumerate(ref[0])} if ref else {}
    com = [(i1[int(q)], k) for k, q in enumerate(R[:, C_Q]) if int(q) in i1]
    rec["G-W1"] = {"questions": len(com), "equal": bool(com) and all(int(ref[2][i]) == int(R[k, C_P0]) and int(ref[3][i]) == int(R[k, C_S0]) for i, k in com)}
    # G-R1: UNI6's recorded r4d holds every gold exactly when F completes within 2,500, and its size is min(2,500, F's length)
    r6 = U6.load_screen(name).get("r4d")
    jF = ORDERS.index("F")
    if r6:
        i6 = {int(q): k for k, q in enumerate(r6[0])}
        com6 = [(i6[int(q)], k) for k, q in enumerate(R[:, C_Q]) if int(q) in i6]
        rec["G-R1"] = {"questions": len(com6), "equal": bool(com6) and all(bool(r6[2][i] == r6[1][i]) == bool(R[k, C_NEED + jF] <= CAP) and int(r6[3][i]) == int(min(CAP, R[k, C_LEN + jF])) for i, k in com6)}
    else:
        rec["G-R1"] = {"questions": 0, "equal": False}
    # G-R3: UNI7's completion positions of A, B, C, D, F3 and F equal this page's on every development question both hold
    C7 = U7.load_curve(name)
    if C7 is not None:
        i7 = {int(q): k for k, q in enumerate(C7[:, 0])}
        com7 = [(i7[int(q)], k) for k, q in enumerate(R[:, C_Q]) if int(q) in i7]
        ok = bool(com7)
        for o in ("A", "B", "C", "D", "F3", "F"):
            j7, j8 = 1 + U7.ORDERS.index(o), C_NEED + ORDERS.index(o)
            ok = ok and all(int(C7[i, j7]) == int(R[k, j8]) for i, k in com7)
        rec["G-R3"] = {"questions": len(com7), "equal": ok}
    else:
        rec["G-R3"] = {"questions": 0, "equal": False}
    T = tables(R)
    rec["fixed"] = {}
    for o in ORDERS:
        c, n = T[(o, None)]
        rec["fixed"][o] = {part: {"ALL": float(c[m].mean()), "mean_nodes": float(n[m].mean())} for part, m in (("dev", P < DEV), ("heldout", P >= DEV)) if m.any()}
    wjson(OUT / f"read_{name}.json", rec)
    log(f"{name}: {R.shape[0]} questions ({rec['dev_questions']} development); G-W1 {rec['G-W1']}, G-R1 {rec['G-R1']}, G-R3 {rec['G-R3']}")
    return 0


def gates_ok(name, R, P):
    rd = OUT / f"read_{name}.json"
    if not rd.is_file():
        stop(f"{name}: no read file")
    r = rjson(rd)
    g = {k: bool(r[k]["equal"] and r[k]["questions"] > 0) for k in ("G-W1", "G-R1", "G-R3")}
    a8, a1 = np.sort(R[P < DEV, C_Q]), U3.dev_ids(ROOT / "outputs" / "uni1" / name, "scr_dev_c*.npz")
    g["G-V3"] = bool(a8.size and a8.size == a1.size and np.array_equal(a8, a1))
    return g


def cmd_choose(_a):
    gv = graph_values()
    dev, g = {}, {}
    for s in SETS:
        x = load_rows(s)
        if x is None:
            stop(f"{s}: no screen files")
        R, Sq, P = x
        g[s] = gates_ok(s, R, P)
        m = P < DEV
        dev[s] = (R[m], features(Sq[m], gv[s]))
    bad = {s: [k for k, v in x.items() if not v] for s, x in g.items() if not all(x.values())}
    if bad:
        stop(f"gates failed: {bad}")
    T = {s: tables(dev[s][0]) for s in SETS}
    # the choice on all ten
    taus = thresholds({s: dev[s][1] for s in SETS})
    rules = family(taus)
    A, N = evaluate([(T[s], dev[s][1]) for s in SETS], rules)
    fixed = [i for i, r in enumerate(rules) if r[0] is None]
    full, lean, best_fixed = pick(A, N), pick(A, N, LEAN), pick(A, N, among=fixed)
    front = pareto(A, N)
    ma, mn = A.mean(axis=1), N.mean(axis=1)
    top = sorted(range(len(rules)), key=lambda i: (-round(float(ma[i]), 12), round(float(mn[i]), 9), i))[:40]
    keep = sorted(set(top) | set(front) | set(fixed) | {full, best_fixed} | ({lean} if lean is not None else set()))
    per = lambda i: {s: {"ALL": float(A[i, k]), "mean_nodes": float(N[i, k])} for k, s in enumerate(SETS)}  # noqa: E731
    # the best rule per number (which numbers carry the choice)
    by_num = {}
    for f in FEATS:
        ids = [i for i, r in enumerate(rules) if r[0] == f]
        b = pick(A, N, among=ids)
        by_num[f] = {"rule": rule_name(rules[b]), "macro_ALL": float(ma[b]), "macro_nodes": float(mn[b])}
    wjson(OUT / "choice.json", {"stage": "UNI8 choice", "declared_in": DOC, "utc": utc(), "rules": len(rules), "taus": taus, "gates": g, "graph_values": gv,
                                "full": rule_name(rules[full]), "lean": rule_name(rules[lean]) if lean is not None else None, "best_fixed": rule_name(rules[best_fixed]),
                                "pareto": [rule_name(rules[i]) for i in front], "top40": [rule_name(rules[i]) for i in top], "best_by_number": by_num,
                                "results": {rule_name(rules[i]): {"macro_ALL": float(ma[i]), "macro_nodes": float(mn[i]), "max_nodes": float(N[i].max()),
                                                                  "at_floor": int((A[i] >= 0.95 - 1e-12).sum()), "per_set": per(i)} for i in keep}})
    log(f"{len(rules)} rules; full {rule_name(rules[full])} {100 * ma[full]:.2f} at {mn[full]:.0f}; best fixed {rule_name(rules[best_fixed])} {100 * ma[best_fixed]:.2f}; lean {rule_name(rules[lean]) if lean is not None else None}")
    # leave one graph out
    lo = {"stage": "UNI8 leave one graph out", "declared_in": DOC, "utc": utc(), "sets": {}}
    for s in SETS:
        tr = [x for x in SETS if x != s]
        t2 = thresholds({x: dev[x][1] for x in tr})
        r2 = family(t2)
        A2, N2 = evaluate([(T[x], dev[x][1]) for x in tr], r2)
        f2 = [i for i, r in enumerate(r2) if r[0] is None]
        out = {}
        for k, i in (("full", pick(A2, N2)), ("fixed", pick(A2, N2, among=f2)), ("lean", pick(A2, N2, LEAN))):
            if i is None:
                out[k] = None
                continue
            c, n = rule_pool(T[s], dev[s][1], r2[i])
            out[k] = {"rule": rule_name(r2[i]), "ALL": float(c.mean()), "mean_nodes": float(n.mean()), "train_macro_ALL": float(A2[i].mean())}
        lo["sets"][s] = out
        log(f"leave out {s}: full {out['full']['rule']} {100 * out['full']['ALL']:.2f} at {out['full']['mean_nodes']:.0f}; fixed {out['fixed']['rule']} {100 * out['fixed']['ALL']:.2f}")
    for k in ("full", "fixed", "lean"):
        if all(lo["sets"][s][k] for s in SETS):
            lo[f"macro_{k}"] = {"ALL": float(np.mean([lo["sets"][s][k]["ALL"] for s in SETS])), "mean_nodes": float(np.mean([lo["sets"][s][k]["mean_nodes"] for s in SETS]))}
    wjson(OUT / "logo.json", lo)
    ex = explain(dev)
    ex.update({"stage": "UNI8 needs and numbers", "declared_in": DOC, "utc": utc()})
    wjson(OUT / "explain.json", ex)
    return 0


def cmd_heldout(_a):
    C = rjson(OUT / "choice.json")
    gv = graph_values()
    named = {"full": C["full"], "lean": C["lean"], "best_fixed": C["best_fixed"], "r4d": "F"}
    out = {"stage": "UNI8 held-out", "declared_in": DOC, "utc": utc(), "rules": named, "sets": {}}
    for s in SETS:
        R, Sq, P = load_rows(s)
        g = gates_ok(s, R, P)
        if not all(g.values()):
            stop(f"{s}: a gate failed: {g}")
        m = P >= DEV
        if not m.any():
            stop(f"{s}: no held-out rows")
        nq_ref = U1.load_screen(s)["bfh3fu"][0].size
        if R.shape[0] != nq_ref:
            stop(f"{s}: {R.shape[0]} questions here, {nq_ref} in UNI1's whole split")
        T, X = tables(R), features(Sq, gv[s])
        per = {"walk": {"heldout": {"ALL": float((R[m, C_P0] == R[m, C_NG]).mean()), "mean_nodes": float(R[m, C_S0].mean())}}}
        ev = {}
        for k, txt in named.items():
            if txt is None:
                continue
            c, n = rule_pool(T, X, parse_rule(txt))
            ev[k] = (c, n)
            per[k] = {part: {"ALL": float(c[mm].mean()), "mean_nodes": float(n[mm].mean())} for part, mm in (("dev", P < DEV), ("heldout", m), ("all", P >= 0))}
        rng = np.random.default_rng(BOOT_SEED)
        for k in ("full", "lean", "best_fixed"):
            if k in ev:
                pr = paired((ev[k][0][m], ev[k][1][m].astype(float)), (ev["r4d"][0][m], ev["r4d"][1][m].astype(float)), rng)
                pr["call"] = D2.gain_call(pr["all_diff_ci"])
                per[k]["against_r4d"] = pr
        out["sets"][s] = per
    for k, txt in named.items():
        if txt is None:
            continue
        out[f"macro_{k}"] = {part: float(np.mean([out["sets"][s][k][part]["ALL"] for s in SETS])) for part in ("dev", "heldout", "all")}
        out[f"macro_nodes_{k}"] = {part: float(np.mean([out["sets"][s][k][part]["mean_nodes"] for s in SETS])) for part in ("dev", "heldout", "all")}
        log(f"{k} ({txt}): held-out macro ALL {100 * out[f'macro_{k}']['heldout']:.2f} at {out[f'macro_nodes_{k}']['heldout']:.0f} nodes; development {100 * out[f'macro_{k}']['dev']:.2f}")
    wjson(OUT / "heldout.json", out)
    return 0


# ── self-test ───────────────────────────────────────────────────────────────

def cmd_selftest(_a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)

    plan = Z5.Plan5([CELL, KCELL])
    (wkey,) = list(plan.walks)
    check(plan.walk_rvs[wkey] == ["q"] and plan.C == 2, "the two cells share one walk and the engine builds the question-cosine order for it (UNI6's)")
    names = " ".join(ORDERS + FEATS + SWITCH + WANT).lower()
    check(not any(s in names for s in SETS), "no order, number, switch or class names a set")
    check(U6.LIST_B == 5000 and U6.STEPS == 3 and abs(U6.ALPHA - 0.15) < 1e-12 and abs(U6.ALPHA_D - 0.05) < 1e-12 and K_RRF == 60 and CAP == 2500, "UNI6's walks and fusion constant; the cap is 2,500")
    check(set(SCORED) <= set(ORDERS) and set(SWITCH) <= set(ORDERS) and FUSE["F"] == "ABCD" and FUSE["F3"] == "ABC" and len(set(FEATS)) == len(FEATS) == 21, "F and F3 are UNI6's and UNI7's; 21 distinct numbers")
    rec = rjson(GST1)
    gv = graph_values(rec)
    check(set(gv) == set(SETS) and all(len(v) == len(GSIG) for v in gv.values()), "GST1's record gives every graph number on all ten sets")
    gold_keys = ("R_", "QG_", "D_rank", "D_p1", "D_all", "D_seed_gold", "P_", "Q_gold", "Q_multi", "Q_lexical")
    check(not any(key.startswith(w) for _n, key in GFEAT for w in gold_keys), "no graph number is one GST1 computes from golds")
    rng = np.random.default_rng(11)
    good = True
    for _ in range(40):
        ls = [rng.permutation(70)[:int(rng.integers(3, 70))].astype(np.int64) for _k in range(int(rng.integers(1, 5)))]
        o, sc = rrf_scored(ls, 60)
        good = good and o.tolist() == U6.rrf_pool(ls, 60, U7.NBIG).tolist() and bool(np.all(np.diff(sc) <= 1e-15))
    check(good, "rrf_scored gives zuni6.rrf_pool's full order with non-increasing scores (40 random list sets)")
    good = True
    for _ in range(40):
        u = np.unique(rng.integers(0, 500, 60)).astype(np.int64)
        s = rng.integers(1, 6, u.size).astype(np.float64)
        n = int(rng.integers(1, 80))
        x, xs = ranked_scored(u, s, n)
        good = good and x.tolist() == U3.ranked(u, s)[:n].tolist() and bool(np.all(np.diff(xs) <= 0))
    check(good, "ranked_scored gives zuni3.ranked's order with ties to the lower id (40 random score sets with ties)")
    check(stops(np.array([1.0, 0.6, 0.3, 0.15, 0.04, 0.019, 0.005])) == [2, 3, 4, 4, 5, 6] and stops(np.array([])) == [0] * 6, "stops: per rho the count of scores at least rho times the first")
    # a constructed table: four questions
    R = np.zeros((4, NCOL), dtype=np.int64)
    R[:, C_Q] = [1, 2, 3, 4]
    R[:, C_NG] = [1, 2, 1, 0]
    R[:, C_LEN:C_LEN + NO] = 5000
    need = np.full((4, NO), NBIG, dtype=np.int64)
    need[:, ORDERS.index("F")] = [100, 3000, 2400, 0]
    need[:, ORDERS.index("B")] = [4000, 200, 50, 0]
    need[:, ORDERS.index("A")] = [150, 2600, 2400, 0]
    need[:, ORDERS.index("C")] = [90, 4000, NBIG, 0]
    need[3, :] = 0
    R[:, C_NEED:C_NEED + NO] = need
    jb, jf = SCORED.index("B"), SCORED.index("F")
    for j in range(NS):
        R[:, C_STOP + j * NR:C_STOP + (j + 1) * NR] = np.array([1, 2, 3, 4, 5, 6])
    R[:, C_STOP + jb * NR:C_STOP + (jb + 1) * NR] = np.array([10, 40, 100, 300, 900, 2000])
    R[:, C_STOP + jf * NR:C_STOP + (jf + 1) * NR] = np.array([20, 60, 150, 500, 1200, 3000])
    X = np.zeros((4, len(FEATS)))
    X[:, 0] = [0.9, 0.2, 0.3, 0.5]
    T = tables(R)
    c, n = rule_pool(T, X, (None, None, "F", None, None))
    check(c.tolist() == [True, False, True, True] and n.tolist() == [2500] * 4, "a fixed order: complete when the completion position is within 2,500; the pool is 2,500 when the order is longer")
    c, n = rule_pool(T, X, ("q_top1", 0.4, "F", "B", None))
    check(c.tolist() == [True, True, True, True] and n.tolist() == [2500] * 4, "a switch: F where q_top1 >= 0.4 (questions 1 and 4), B elsewhere (questions 2 and 3)")
    c, n = rule_pool(T, X, ("q_top1", 0.4, "F", "B", 0.05))
    check(c.tolist() == [True, True, True, True] and n.tolist() == [500, 300, 300, 500], "a switch with a stop: the pool is the stop at rho 0.05 of the picked order")
    c, n = rule_pool(T, X, ("q_top1", 0.4, "F", "B", 0.5))
    check(c.tolist() == [False, False, False, True] and n.tolist() == [20, 10, 10, 20], "a switch with a tight stop: the golds past the stop are lost")
    c, n = rule_pool(T, X, (None, None, "F", None, 0.01))
    check(n.tolist() == [2500] * 4, "the cap binds when the stop is above 2,500")
    R2 = R.copy()
    R2[:, C_LEN + ORDERS.index("F")] = 600
    R2[1, C_NEED + ORDERS.index("F")] = NBIG
    c, n = rule_pool(tables(R2), X, (None, None, "F", None, None))
    check(n.tolist() == [600] * 4, "an order shorter than the cap gives its length")
    check(g_rows(R) == [], "G-U1 passes the constructed table")
    R3 = R.copy()
    R3[0, C_STOP + jb * NR + 2] = 5
    check(g_rows(R3) == ["stop B"], "G-U1 flags a stop that falls as rho falls")
    R4 = R.copy()
    R4[1, C_NEED] = 6000
    check("need" in g_rows(R4), "G-U1 flags a completion position beyond the order's length")
    check(want_class(R).tolist() == [WANT.index("head"), WANT.index("ppr"), WANT.index("ppr"), -1], "want: question 1 head (C at 90), 2 and 3 PPR first, 4 has no gold")
    R5 = R.copy()
    R5[0, C_NEED + ORDERS.index("C")] = 300
    R5[0, C_NEED + ORDERS.index("A")] = 300
    R5[1, C_NEED + ORDERS.index("B")] = 2700
    R5[1, C_NEED + ORDERS.index("F")] = 2400
    w5 = want_class(R5).tolist()
    check(w5[:3] == [WANT.index("tie"), WANT.index("fused"), WANT.index("ppr")], "want: a shared earliest position is a tie; no list within the cap but F is fused")
    R6 = R5.copy()
    R6[1, C_NEED + ORDERS.index("F")] = 2600
    check(want_class(R6).tolist()[1] == WANT.index("none"), "want: not even F within the cap is none")
    t = {f: [0.5] for f in FEATS}
    fam = family(t)
    n_sw = len(SWITCH) * (len(SWITCH) - 1)
    n_sc = sum(1 for x in SWITCH for y in SWITCH if x != y and x in SCORED and y in SCORED)
    check(len(fam) == NO + NS * NR + len(FEATS) * (n_sw + n_sc * NR) and fam[0] == (None, None, "A", None, None), "the family: fixed orders and their stops, then per number and tau every ordered pair, with the stops when both have a score")
    check(all(parse_rule(rule_name(r)) == r for r in fam[:80] + fam[-30:]) and parse_rule(rule_name(("q_gap", 0.1 + 0.2, "F", "B", 0.05))) == ("q_gap", 0.1 + 0.2, "F", "B", 0.05), "rule names parse back to the exact rule")
    Xs = {"a": np.array([[0.1] * 12 + [1.0] * 9, [0.3] * 12 + [1.0] * 9]), "b": np.array([[0.2] * 12 + [3.0] * 9])}
    tt = thresholds(Xs)
    check(tt["nodes"] == [2.0] and len(tt["q_top1"]) >= 2 and tt["q_top1"][0] >= 0.1 and tt["q_top1"][-1] <= 0.3, "thresholds: a graph number splits between neighbouring set values; a question number at its deciles")
    A_ = np.array([[0.9, 0.9], [0.9, 0.9], [0.85, 0.85], [0.8, 0.8]])
    N_ = np.array([[2000, 2000], [1500, 1500], [800, 900], [900, 950]], dtype=float)
    check(pick(A_, N_) == 1 and pick(A_, N_, 1000) == 2 and pick(A_, N_, 100) is None and pick(A_, N_, among=[0, 3]) == 0, "pick: ties to the smaller macro pool; the lean pick keeps only rules within the bound on every set")
    check(pareto(A_, N_) == [2, 1], "pareto: the 850-node rule, then the 1,500-node rule with the higher ALL")
    A2, N2 = evaluate([(T, X)], [(None, None, "F", None, None), ("q_top1", 0.4, "F", "B", 0.5)])
    check(abs(A2[0, 0] - 0.75) < 1e-12 and abs(A2[1, 0] - 0.25) < 1e-12 and abs(N2[1, 0] - 15) < 1e-12, "evaluate gives rule_pool's ALL and mean pool")
    check(auc([1, 2, 3, 4], [False, False, True, True]) == 1.0 and auc([1, 1, 1, 1], [False, True, False, True]) == 0.5 and auc([4, 3, 2, 1], [False, False, True, True]) == 0.0 and auc([1, 2], [True, True]) is None, "auc: separation, ties count half, none without both classes")
    a1 = np.array([True, False, True, True] * 25)
    pr = paired((a1, np.full(100, 10.0)), (a1, np.full(100, 10.0)), np.random.default_rng(1))
    check(pr["all_diff"] == 0.0 and pr["all_diff_ci"] == [0.0, 0.0] and D2.gain_call(pr["all_diff_ci"]) == "LEVEL", "paired: a rule against itself has a zero difference and a LEVEL call")
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("selftest", "choose", "heldout"):
        sub.add_parser(c)
    for c in ("screen", "read"):
        p = sub.add_parser(c)
        p.add_argument("--ds", choices=tuple(s for s in SETS if s not in KBS))
        p.add_argument("--kb", choices=KBS)
        p.add_argument("--host", action="store_true")
        if c == "screen":
            p.add_argument("--chunks", type=int, default=0)
            p.add_argument("--shard", default=None)
    a = ap.parse_args()
    if a.cmd in ("screen", "read") and bool(a.ds) == bool(a.kb):
        stop("give exactly one of --ds and --kb")
    return {"selftest": cmd_selftest, "choose": cmd_choose, "heldout": cmd_heldout, "screen": cmd_screen, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
