"""LNK1 (docs/LNK1_MISSED_GOLD_CENSUS.md): for every gold that UNI6's pool `r4d` (the first 2,500 nodes of the fused order F of the walk's order, two PPR orders and the dense list) does not hold,
whether the graph has a path to it at all, whether every path to it runs through long rows, or whether a cheap path exists and only the order leaves it out. A gold-reading diagnostic on the
development chunks of all ten datasets; no pool, link or rule is changed.

Per question the order F is computed exactly as UNI7 computes it (zuni7.py's functions and constants), so its first 2,500 nodes are UNI6's recorded `r4d` (G-N0) and its completion position is
UNI7's (G-N3). A gold outside those 2,500 nodes is a missed gold. For each missed gold, over the walk stores (structural and ner; the knn slot empty, the dense-only arm of DRP1):

  p_seed = the largest product of 1 / (row length) over the nodes of one walk of at most three steps from one of the five dense seeds to the gold (the share of a unit of mass that a single
           path carries; row length = the node's entries over the stores, as in the PPR walk), 0 when no such walk exists;
  p_gold = the same from the question's golds that are inside the pool (the chain's earlier hops), 0 when there are none or no walk exists;
  d_seed, d_gold = the fewest steps of such a walk (255 = none within three).

  class ORDER    : max(p_seed, p_gold) >= TAU = 1 / 2,500: a walk that keeps at least one 2,500th of the mass reaches the gold, and still the fused order puts it after 2,500 nodes;
        CROWDED  : 0 < max(p_seed, p_gold) < TAU: walks reach the gold, but each passes rows long enough to thin the mass below one 2,500th;
        NO_PATH  : no walk of at most three steps from the seeds or the pool's golds, and no search was cut;
        CUT      : no walk found and a search was cut (a step would gather more than GST1's 40-million-entry cap).

Steps one and two run forward from the anchors; step three is read backwards over the gold's in-edges (the same walks, without gathering the third step's whole frontier).
Every constant is the same on all ten datasets and nothing here names one. Imports zbrg1, zdrp1, zgst1, zpl2g, zpl3g, zpl5g, zuni1, zuni3, zuni6 and zuni7 and edits none of them.
The PPR search of F runs through zfastx.py's bit-identical functions when the screen is started with `zfastx.py run`.

    python -E -P -B outputs/mp_unified/zlnk1.py selftest
    python -E -P -B outputs/mp_unified/zlnk1.py screen --ds D | --kb K [--chunks 3] [--shard I/K] [--host]
    python -E -P -B outputs/mp_unified/zlnk1.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zlnk1.py table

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
import zuni6 as U6  # noqa: E402
import zuni7 as U7  # noqa: E402

try:
    import numba as nb  # noqa: E402
except ImportError:
    nb = None

DOC = "docs/LNK1_MISSED_GOLD_CENSUS.md"
OUT = ROOT / "outputs" / "lnk1"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS, POOL = U1.SEEDS, U1.POOL_MAX
STEPS = 3
CAP = G.PPR_CAP
TAU = 1.0 / POOL
NBIG = U7.NBIG
SLOTS = ("structural", "ner", "knn")                  # the three walk stores; the knn slot is empty in the dense-only arm
ORDER_C, CROWDED_C, NOPATH_C, CUT_C = range(4)
CLASSES = ("ORDER", "CROWDED", "NO_PATH", "CUT")
SEVERITY = (NOPATH_C, CUT_C, CROWDED_C, ORDER_C)      # a question's class = its first class in this list held by one of its missed golds
QCOLS = ("q", "ng", "p_r4d", "s_r4d", "need_F", "missed", "inpool_golds", "cut_seed", "cut_gold", "qclass")
GCOLS = ("q", "g", "bits", "posF", "d_seed", "d_gold", "cls")
GFCOLS = ("p_seed", "p_gold")


# ── the walks (pure; self-tested) ────────────────────────────────────────────

def _prop_py(ip0, c0, ip1, c1, ip2, c2, plen, xn, xv, acc, mark, touched):
    """One forward step of the max-product walk: for every node u of xn (value xv) and every entry u -> v of the three stores, acc[v] = max(acc[v], xv(u) / max(plen(u), 1)).
    acc (zeros) and mark (False) are node-indexed and returned to that state by the caller over touched[:k]. Returns k, the number of distinct nodes touched."""
    k = 0
    for i in range(xn.size):
        u = xn[i]
        pl = plen[u]
        if pl < 1:
            pl = 1
        s = xv[i] / pl
        for ip, cc in ((ip0, c0), (ip1, c1), (ip2, c2)):
            for e in range(ip[u], ip[u + 1]):
                v = cc[e]
                if not mark[v]:
                    mark[v] = True
                    touched[k] = v
                    k += 1
                if s > acc[v]:
                    acc[v] = s
    return k


def _prop_nb_src(ip0, c0, ip1, c1, ip2, c2, plen, xn, xv, acc, mark, touched):
    k = 0
    for i in range(xn.size):
        u = xn[i]
        pl = plen[u]
        if pl < 1:
            pl = 1
        s = xv[i] / pl
        for e in range(ip0[u], ip0[u + 1]):
            v = c0[e]
            if not mark[v]:
                mark[v] = True
                touched[k] = v
                k += 1
            if s > acc[v]:
                acc[v] = s
        for e in range(ip1[u], ip1[u + 1]):
            v = c1[e]
            if not mark[v]:
                mark[v] = True
                touched[k] = v
                k += 1
            if s > acc[v]:
                acc[v] = s
        for e in range(ip2[u], ip2[u + 1]):
            v = c2[e]
            if not mark[v]:
                mark[v] = True
                touched[k] = v
                k += 1
            if s > acc[v]:
                acc[v] = s
    return k


_prop_nb = nb.njit(cache=False, nogil=True)(_prop_nb_src) if nb is not None else None


class Walker:
    """The max-product walk over the three stores of one graph, with node-indexed work arrays reused across questions."""

    def __init__(self, stores, plen, n, use_nb=True, cap=CAP):
        self.ip = [np.ascontiguousarray(np.asarray(s.indptr), dtype=np.int64) for s in stores]
        self.col = [np.ascontiguousarray(np.asarray(s.col)) for s in stores]          # the store's own dtype (no copy of the large column arrays)
        self.plen = np.ascontiguousarray(plen, dtype=np.int64)
        self.n = int(n)
        self.cap = int(cap)
        self.acc = np.zeros(self.n, dtype=np.float64)
        self.mark = np.zeros(self.n, dtype=np.bool_)
        self.touched = np.zeros(self.n, dtype=np.int64)
        self.fn = _prop_nb if (use_nb and _prop_nb is not None) else _prop_py

    def entries(self, xn):
        return sum(int((ip[xn + 1] - ip[xn]).sum()) for ip in self.ip)

    def step(self, xn, xv):
        """(nodes, values) after one step, nodes sorted; None when the step would gather more than the cap."""
        if xn.size == 0:
            return np.empty(0, np.int64), np.empty(0, np.float64)
        if self.entries(xn) > self.cap:
            return None
        k = self.fn(self.ip[0], self.col[0], self.ip[1], self.col[1], self.ip[2], self.col[2], self.plen, xn, xv, self.acc, self.mark, self.touched)
        t = np.sort(self.touched[:k])
        v = self.acc[t].copy()
        self.acc[t] = 0.0
        self.mark[t] = False
        return t, v

    def best(self, anchors, targets, inedges):
        """For each target: (the largest single-walk product within STEPS steps, the fewest steps, 255 = none) and whether a search was cut.
        Steps 1 .. STEPS-1 run forward; the last step is read over the targets' in-edges: inedges = {target: [(rows, places) per store]} (B.in_edges' form)."""
        targets = np.asarray(targets, dtype=np.int64)
        bestv = np.zeros(targets.size, dtype=np.float64)
        dist = np.full(targets.size, 255, dtype=np.int64)
        an = np.unique(np.asarray(anchors, dtype=np.int64))
        if an.size == 0 or targets.size == 0:
            return bestv, dist, False
        xn, xv = an, np.ones(an.size, dtype=np.float64)
        hit = np.isin(targets, an)
        bestv[hit], dist[hit] = 1.0, 0
        cut = False
        for t in range(1, STEPS):
            r = self.step(xn, xv)
            if r is None:
                return bestv, dist, True
            xn, xv = r
            pos = np.searchsorted(xn, targets)
            ok = pos < xn.size
            ok[ok] = xn[pos[ok]] == targets[ok]
            val = np.zeros(targets.size)
            val[ok] = xv[pos[ok]]
            dist[(val > 0) & (dist == 255)] = t
            bestv = np.maximum(bestv, val)
        self.acc[xn] = xv
        try:
            for i, g in enumerate(targets.tolist()):
                rows = [x[0] for x in inedges.get(int(g), []) if x[0].size]
                if not rows:
                    continue
                u = np.concatenate(rows)
                w = self.acc[u] / np.maximum(self.plen[u], 1)
                m = float(w.max()) if w.size else 0.0
                if m > 0:
                    if dist[i] == 255:
                        dist[i] = STEPS
                    bestv[i] = max(bestv[i], m)
        finally:
            self.acc[xn] = 0.0
        return bestv, dist, cut


def classify(p_seed, p_gold, cut_any):
    """The class of one missed gold (see the module text)."""
    p = max(float(p_seed), float(p_gold))
    if p >= TAU:
        return ORDER_C
    if p > 0:
        return CROWDED_C
    return CUT_C if cut_any else NOPATH_C


def qclass(classes):
    """A question's class: the first class of SEVERITY that one of its missed golds holds; -1 when none is missed."""
    s = set(int(c) for c in classes)
    for c in SEVERITY:
        if c in s:
            return c
    return -1


def brute_best(fams, plen, anchors, target, steps=STEPS):
    """Reference: enumerate every walk of at most `steps` steps from the anchors (each with value 1) and return (largest product, fewest steps, 255 = none)."""
    best, dist = 0.0, 255
    an = sorted(set(int(a) for a in anchors))
    if target in an:
        return 1.0, 0
    frontier = [(a, 1.0) for a in an]
    for t in range(1, steps + 1):
        nxt = []
        for u, val in frontier:
            s = val / max(int(plen[u]), 1)
            for f in fams:
                for e in range(int(f.indptr[u]), int(f.indptr[u + 1])):
                    v = int(f.col[e])
                    nxt.append((v, s))
                    if v == target:
                        best = max(best, s)
                        dist = min(dist, t)
        frontier = nxt
    return best, dist


# ── the census of one chunk ──────────────────────────────────────────────────

def census_range(op, d, plan, fams, plen, walker, lo, hi):
    """Per question the r4d pool and its missed golds with their walks. Returns (Q rows, gold int rows, gold float rows, questions where A differs from the engine's walk pool)."""
    (wkey,) = list(plan.walks)
    qs = list(range(lo, hi))
    golds_all = np.unique(np.concatenate([np.asarray(d.golds[q], dtype=np.int64) for q in qs])) if qs else np.empty(0, np.int64)
    ie_f = [B.in_edges(d.fams[f], golds_all, d.n) for f in SLOTS]
    Qr, Gi, Gf, a_bad = [], [], [], 0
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
        layers, _cut = U3.expand(dn[:SEEDS], fams, plen)
        u, s = U3.scores(layers, U7.STEPS, U7.ALPHA)
        b = U3.ranked(u, s)[:U7.LIST_B]
        c = dn[:U7.LIST_B]
        du, ds_ = U3.scores(layers, U7.STEPS, U7.ALPHA_D)
        dl = U3.ranked(du, ds_)[:U7.LIST_B]
        f = U6.rrf_pool([a, b, c, dl], U7.K_RRF, NBIG)
        pool = f[:POOL]
        inp = np.isin(g, pool)
        missed, ingold = g[~inp], g[inp]
        cut_s = cut_g = False
        cls = []
        if missed.size:
            ie = {int(x): [ief.get(int(x), (np.empty(0, np.int64), np.empty(0, np.int64))) for ief in ie_f] for x in missed.tolist()}
            ps, ds, cut_s = walker.best(dn[:SEEDS], missed, ie)
            if ingold.size:
                pg, dg, cut_g = walker.best(ingold, missed, ie)
            else:
                pg, dg = np.zeros(missed.size), np.full(missed.size, 255, dtype=np.int64)
            fpos = {int(x): i + 1 for i, x in enumerate(f.tolist())}
            bits = np.isin(missed, a).astype(np.int64) + 2 * np.isin(missed, b) + 4 * np.isin(missed, c) + 8 * np.isin(missed, dl)
            for i, x in enumerate(missed.tolist()):
                k = classify(ps[i], pg[i], cut_s or cut_g)
                cls.append(k)
                Gi.append([q, x, int(bits[i]), fpos.get(x, NBIG), int(ds[i]), int(dg[i]), k])
                Gf.append([float(ps[i]), float(pg[i])])
        Qr.append([q, int(g.size), int(inp.sum()), int(pool.size), U7.need(f, g), int(missed.size), int(ingold.size), int(cut_s), int(cut_g), qclass(cls)])
    return (np.asarray(Qr, dtype=np.int64).reshape(-1, len(QCOLS)), np.asarray(Gi, dtype=np.int64).reshape(-1, len(GCOLS)),
            np.asarray(Gf, dtype=np.float64).reshape(-1, len(GFCOLS)), a_bad)


def g_n2(Q, Gi, Gf):
    """G-N2 on one chunk: missed = golds - golds in the pool; one gold row per missed gold; every class in range; a distance within STEPS exactly when its product is positive;
    the class follows from the products; the question's class follows from its golds' classes. Returns the failed statements."""
    bad = []
    if not np.array_equal(Q[:, QCOLS.index("missed")], Q[:, 1] - Q[:, 2]):
        bad.append("missed != golds - golds in the pool")
    if int(Q[:, QCOLS.index("missed")].sum()) != Gi.shape[0]:
        bad.append("gold rows != missed golds")
    cl = Gi[:, GCOLS.index("cls")]
    if Gi.shape[0] and (cl.min() < 0 or cl.max() > 3):
        bad.append("class out of range")
    for dc, pc in (("d_seed", "p_seed"), ("d_gold", "p_gold")):
        dd, pp = Gi[:, GCOLS.index(dc)], Gf[:, GFCOLS.index(pc)]
        if not np.array_equal(dd <= STEPS, pp > 0):
            bad.append(f"{dc} within {STEPS} steps differs from {pc} > 0")
    qi = {int(q): k for k, q in enumerate(Q[:, 0])}
    for k in range(Gi.shape[0]):
        r = Q[qi[int(Gi[k, 0])]]
        if classify(Gf[k, 0], Gf[k, 1], bool(r[QCOLS.index("cut_seed")] or r[QCOLS.index("cut_gold")])) != int(cl[k]):
            bad.append("a class does not follow from its products")
            break
    for r in Q:
        want = qclass(cl[Gi[:, 0] == r[0]].tolist())
        if int(r[QCOLS.index("qclass")]) != want:
            bad.append("a question's class does not follow from its golds")
            break
    return bad


# ── commands ─────────────────────────────────────────────────────────────────

def cmd_screen(a):
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    if tuple(sorted(SLOTS)) != tuple(pool_f):
        stop(f"the walk stores are {pool_f}, this page reads {SLOTS}")
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    walker = Walker([d.fams[f] for f in SLOTS], plen, d.n)
    plan = Z5.Plan5([U7.CELL, U7.KCELL])
    npos = min(int(a.chunks), nch)
    shard = U1.parse_shard(getattr(a, "shard", None))
    pos_list = [p for p in range(npos) if p % shard[1] == shard[0]]
    outd = OUT / name
    outd.mkdir(parents=True, exist_ok=True)
    gate_p = outd / f"gate_{shard[0]}of{shard[1]}.json"
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "LNK1 gates", "declared_in": DOC, "set": name, "steps": STEPS, "tau": TAU, "cap": CAP, "seeds": SEEDS, "pool": POOL, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    for pos in pos_list:
        c = order[pos]
        path = outd / f"cen_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, Gi, Gf, a_bad = census_range(op, d, plan, fams, plen, walker, lo, hi)
        bad = g_n2(Q, Gi, Gf)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "missed_golds": int(Gi.shape[0]), "G-N2": bad, "G-F0_questions_differing": int(a_bad), "seconds": round(time.time() - t1, 1)}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["G-N2"] or v["G-F0_questions_differing"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or a_bad:
            stop(f"{name}: chunk {c}: G-N2 failed for {bad}, G-F0 on {a_bad} questions")
        U1.atomic_savez(path, quest=Q, qcols=np.asarray(QCOLS), gold=Gi, gcols=np.asarray(GCOLS), goldf=Gf, gfcols=np.asarray(GFCOLS), pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}): G-N2 and G-F0 PASS, {Q.shape[0]} questions, {Gi.shape[0]} missed golds, {time.time() - t1:.0f} s; {len(gates['chunks'])}/{len(pos_list)} chunks")
    return 0


def load_census(name):
    Qs, Gis, Gfs = [], [], []
    for p in sorted((OUT / name).glob("cen_c*.npz")):
        with np.load(p, allow_pickle=False) as z:
            Qs.append(z["quest"])
            Gis.append(z["gold"])
            Gfs.append(z["goldf"])
    if not Qs:
        return None
    return np.concatenate(Qs), np.concatenate(Gis), np.concatenate(Gfs)


def cross_checks(name, Q):
    """G-N0: this page's r4d (golds in the pool, pool size) equals UNI6's recorded r4d on every question both hold. G-N3: the completion position of F equals UNI7's on every question both hold."""
    res = {"G-N0": {"questions": 0, "equal": None}, "G-N3": {"questions": 0, "equal": None}}
    ref = U6.load_screen(name)
    if "r4d" in ref:
        q6, _n6, p6, s6, _x6 = ref["r4d"]
        i6 = {int(q): k for k, q in enumerate(q6)}
        com = [(i6[int(q)], k) for k, q in enumerate(Q[:, 0]) if int(q) in i6]
        if com:
            x, y = np.asarray([t[0] for t in com]), np.asarray([t[1] for t in com])
            res["G-N0"] = {"questions": len(com), "equal": bool(np.array_equal(p6[x], Q[y, 2]) and np.array_equal(s6[x], Q[y, 3]))}
    C = U7.load_curve(name)
    if C is not None:
        i7 = {int(q): k for k, q in enumerate(C[:, 0])}
        com = [(i7[int(q)], k) for k, q in enumerate(Q[:, 0]) if int(q) in i7]
        if com:
            x, y = np.asarray([t[0] for t in com]), np.asarray([t[1] for t in com])
            res["G-N3"] = {"questions": len(com), "equal": bool(np.array_equal(C[x, 1 + U7.ORDERS.index("F")], Q[y, QCOLS.index("need_F")]))}
    return res


def summary(Q, Gi, Gf):
    """The census of one set: shares of missed golds by class (counted, and with each incomplete question's weight split over its missed golds), the question-level classes,
    the distances, the products' quantiles by class and the list membership of the missed golds."""
    nq = int(Q.shape[0])
    inc = Q[:, QCOLS.index("missed")] > 0
    out = {"questions": nq, "ALL_r4d": float((~inc).mean()) if nq else None, "incomplete": int(inc.sum()), "missed_golds": int(Gi.shape[0]),
           "golds": int(Q[:, 1].sum()), "cut_questions": int(((Q[:, QCOLS.index("cut_seed")] + Q[:, QCOLS.index("cut_gold")]) > 0).sum())}
    if Gi.shape[0] == 0:
        return out
    cl = Gi[:, GCOLS.index("cls")]
    w = np.zeros(Gi.shape[0])
    mi = {int(q): int(m) for q, m in zip(Q[:, 0], Q[:, QCOLS.index("missed")])}
    for k in range(Gi.shape[0]):
        w[k] = 1.0 / mi[int(Gi[k, 0])]
    out["class_golds"] = {c: float((cl == i).mean()) for i, c in enumerate(CLASSES)}
    out["class_weighted"] = {c: float(w[cl == i].sum() / w.sum()) for i, c in enumerate(CLASSES)}
    qc = Q[inc, QCOLS.index("qclass")]
    out["class_questions"] = {c: float((qc == i).mean()) for i, c in enumerate(CLASSES)}
    out["questions_of_class_share_of_all"] = {c: float((qc == i).sum() / nq) for i, c in enumerate(CLASSES)}
    for dc in ("d_seed", "d_gold"):
        dd = Gi[:, GCOLS.index(dc)]
        out[dc] = {str(k): float((dd == k).mean()) for k in (0, 1, 2, 3)} | {"none": float((dd == 255).mean())}
    p = Gf.max(axis=1)
    out["log10_p_quantiles_by_class"] = {}
    for i, c in enumerate(CLASSES):
        m = (cl == i) & (p > 0)
        out["log10_p_quantiles_by_class"][c] = [float(x) for x in np.quantile(np.log10(p[m]), (0.1, 0.25, 0.5, 0.75, 0.9))] if m.any() else None
    out["from_pool_golds_better"] = float((Gf[:, 1] > Gf[:, 0]).mean())
    bits = Gi[:, GCOLS.index("bits")]
    out["missed_in_no_list"] = float((bits == 0).mean())
    out["missed_in_F_beyond_pool"] = float((Gi[:, GCOLS.index("posF")] < NBIG).mean())
    return out


def cmd_read(a):
    name = a.ds or a.kb
    x = load_census(name)
    if x is None:
        stop(f"{name}: no census files")
    Q, Gi, Gf = x
    rec = {"stage": "LNK1 read", "declared_in": DOC, "set": name, "utc": utc(), "tau": TAU, "steps": STEPS}
    rec.update(cross_checks(name, Q))
    rec["census"] = summary(Q, Gi, Gf)
    wjson(OUT / f"read_{name}.json", rec)
    s = rec["census"]
    log(f"{name}: G-N0 {rec['G-N0']}, G-N3 {rec['G-N3']}; {s['questions']} questions, ALL r4d {100 * s['ALL_r4d']:.1f}, {s['missed_golds']} missed golds")
    if s.get("class_weighted"):
        log(f"{name}: weighted " + ", ".join(f"{k} {100 * v:.1f}" for k, v in s["class_weighted"].items()) + "; questions " + ", ".join(f"{k} {100 * v:.1f}" for k, v in s["class_questions"].items()))
    return 0


def cmd_table(_a):
    rows = {}
    for s in SETS:
        p = OUT / f"read_{s}.json"
        if p.is_file():
            rows[s] = rjson(p)
    tab = {"stage": "LNK1 table", "declared_in": DOC, "utc": utc(), "sets": {}}
    for s, r in rows.items():
        c = r["census"]
        tab["sets"][s] = {"G-N0": r["G-N0"], "G-N3": r["G-N3"], "questions": c["questions"], "ALL_r4d": c["ALL_r4d"], "missed_golds": c["missed_golds"],
                          "class_weighted": c.get("class_weighted"), "class_questions": c.get("class_questions"), "questions_of_class_share_of_all": c.get("questions_of_class_share_of_all"),
                          "d_gold": c.get("d_gold"), "d_seed": c.get("d_seed"), "missed_in_no_list": c.get("missed_in_no_list")}
        cw = c.get("class_weighted") or {}
        log(f"{s:12s} ALL {100 * c['ALL_r4d']:5.1f}  missed {c['missed_golds']:6d}  " + "  ".join(f"{k} {100 * cw.get(k, 0):5.1f}" for k in CLASSES))
    wjson(OUT / "table.json", tab)
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

def _rand_graph(rng, n, deg):
    fams = []
    for _k in range(3):
        ln = rng.integers(0, deg + 1, n) if _k < 2 else np.zeros(n, dtype=np.int64)
        ip = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64)
        col = rng.integers(0, n, int(ip[-1])).astype(np.int64)
        fams.append(SimpleNamespace(indptr=ip, col=col))
    plen = sum(np.diff(f.indptr) for f in fams).astype(np.int64)
    return fams, plen


def _inedges(fams, golds, n):
    return [B.in_edges(f, golds, n) for f in fams]


def cmd_selftest(_a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)

    rng = np.random.default_rng(20261130)
    good_v = good_d = good_nb = True
    for trial in range(60):
        n = int(rng.integers(8, 40))
        fams, plen = _rand_graph(rng, n, int(rng.integers(1, 5)))
        anchors = rng.integers(0, n, int(rng.integers(1, 4)))
        targets = np.unique(rng.integers(0, n, int(rng.integers(1, 6))))
        ie_f = _inedges(fams, targets, n)
        ie = {int(x): [f.get(int(x), (np.empty(0, np.int64), np.empty(0, np.int64))) for f in ie_f] for x in targets.tolist()}
        for use_nb in ((False, True) if _prop_nb is not None else (False,)):
            w = Walker(fams, plen, n, use_nb=use_nb)
            bv, dv, cut = w.best(anchors, targets, ie)
            ref = [brute_best(fams, plen, anchors, int(t)) for t in targets.tolist()]
            good_v = good_v and np.allclose(bv, [r[0] for r in ref], rtol=0, atol=0) and not cut
            good_d = good_d and [int(x) for x in dv] == [r[1] for r in ref]
            good_nb = good_nb and not w.acc.any() and not w.mark.any()
    check(good_v, "Walker.best: the largest single-walk product equals a brute-force enumeration of every walk of at most three steps (60 random three-store graphs, exact floats)")
    check(good_d, "Walker.best: the fewest steps equal the brute force's (255 when no walk exists within three steps)")
    check(good_nb, "Walker: the work arrays are back to zeros and False after every search")
    check(_prop_nb is not None, "numba compiles the forward step (the python step is the reference)")
    fams, plen = _rand_graph(rng, 30, 6)
    w = Walker(fams, plen, 30, use_nb=False, cap=1)
    an = np.flatnonzero(plen > 1)[:2]
    bv, dv, cut = w.best(an, np.array([int(an[0]), 29]), {})
    check(cut and bv[0] == 1.0 and dv[0] == 0, "Walker.best: a step over the cap stops the search and flags it; an anchor that is a target keeps value 1 at distance 0")
    check(classify(TAU, 0, False) == ORDER_C and classify(0, TAU * 0.999, False) == CROWDED_C and classify(0, 0, False) == NOPATH_C and classify(0, 0, True) == CUT_C and classify(TAU / 2, 0, True) == CROWDED_C,
          "classify: TAU and above ORDER, positive below TAU CROWDED, zero NO_PATH, zero after a cut CUT")
    check(qclass([ORDER_C, CROWDED_C]) == CROWDED_C and qclass([CROWDED_C, NOPATH_C]) == NOPATH_C and qclass([CUT_C, CROWDED_C]) == CUT_C and qclass([]) == -1, "qclass: the most severe class of the question's missed golds")
    check(abs(TAU - 1 / 2500) < 1e-15 and STEPS == 3 and CAP == 40_000_000 and SEEDS == 5 and POOL == 2500, "constants: TAU 1/2,500, three steps, GST1's 40-million cap, five dense seeds, pool 2,500")
    check(not any(s in " ".join(CLASSES + QCOLS + GCOLS + SLOTS) for s in SETS), "no class, column or store name names a set")
    Q = np.array([[0, 3, 1, 2500, NBIG, 2, 1, 0, 0, CROWDED_C], [1, 2, 2, 2500, 100, 0, 2, 0, 0, -1]], dtype=np.int64)
    Gi = np.array([[0, 7, 1, 3000, 2, 1, CROWDED_C], [0, 8, 0, NBIG, 255, 2, ORDER_C]], dtype=np.int64)
    Gf = np.array([[TAU / 10, TAU / 20], [0.0, TAU * 2]])
    check(g_n2(Q, Gi, Gf) == [], "g_n2 passes a consistent constructed chunk")
    Gb = Gi.copy()
    Gb[0, GCOLS.index("cls")] = ORDER_C
    Q2 = Q.copy()
    Q2[0, QCOLS.index("missed")] = 1
    check(len(g_n2(Q, Gb, Gf)) >= 1 and len(g_n2(Q2, Gi, Gf)) >= 1, "g_n2 flags a class that does not follow from its products and a missed count that does not match")
    s = summary(Q, Gi, Gf)
    check(s["incomplete"] == 1 and abs(s["class_weighted"]["CROWDED"] - 0.5) < 1e-12 and s["class_questions"]["CROWDED"] == 1.0 and abs(s["ALL_r4d"] - 0.5) < 1e-12,
          "summary: one incomplete question of two, its two missed golds weighted a half each, the question CROWDED")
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
        if c == "screen":
            p.add_argument("--chunks", type=int, default=DEV)
            p.add_argument("--shard", default=None)
    a = ap.parse_args()
    if a.cmd in ("screen", "read") and bool(a.ds) == bool(a.kb):
        stop("give exactly one of --ds and --kb")
    return {"selftest": cmd_selftest, "table": cmd_table, "screen": cmd_screen, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
