"""EXH1 (docs/EXH1_UNLEARNED_EXHAUSTION.md): what kinds of graph the ten sets are, what each kind needs, whether a graph's own features
tell its needs, and how far any parameter-free switch among the recorded configurations can go. Laptop only; it reads filed records and
writes outputs/exh1/. It runs no walk and changes no record; nothing here names a dataset in a rule.

Inputs (all filed): the development per-question files of UNI1 to UNI7 and UNI9 to UNI13 (outputs/uniN/<set>/scr_dev_c*.npz; UNI13 on the
sets with two or more relation types, its other sets by construction from UNI10 and UNI9 as UNI13's G-L1 says); GST1's statistics
(outputs/gst1/buckets.json "values"); UNI13's relation records (outputs/uni13/<set>/names.json "types"); UNI8's question numbers
(outputs/uni8/<set>/scr_c*.npz, rows at chunk positions 0 to 2); LNK1's census reads (outputs/lnk1/read_<set>.json).

Part T, the taxonomy. Four views of a set, each a point per set:
  G  graph (deployable, no gold): GST1's graph-only statistics, three relation statistics (UNI13's type count as log10(1 + types), GST1's
     relation entropy and top-type share, MultiHop-RAG, which has no structural store, entropy 0 and top share 1) and two question numbers
     without golds (words per question, the dense seeds' row ratio); every column standardised over the ten sets, each family weighted
     1/sqrt(its size);
  T  task (uses the development golds; description only): GST1's question-gold, gold-in-graph, dense-head, reach and PPR statistics with a
     value on all ten sets, standardised, family-weighted;
  N  need: per set, the development ALL of every eligible recorded configuration minus the set's walk alone (UNI1 bfh3fu), in points, not
     standardised (one unit for all); a family per UNI page, weighted 1/sqrt(its size);
  M  misses: LNK1's class shares of the golds r4d misses (ORDER, CROWDED, NO_PATH, CUT).
Per view: Ward clusters for k = 2..5, k chosen by the mean silhouette (ties to the smaller k), average linkage beside; stability by 1,000
bootstrap replicates (G and T: columns resampled within families; N: questions resampled within each set) at the chosen k; a stable type
is a connected group of sets co-assigned in at least 80 percent of replicates. Agreement between views: the Mantel rank correlation of their
45 pairwise distances, one-sided p over all 10! relabellings (exact); the same per G and T column and per family against N (Holm within the
view); the adjusted Rand index of the G and N partitions with its exact p.

Part B, bounds over the eligible configurations (every development question's pool at most 2,500 nodes on every set; configurations equal
on every question of every set counted once): the best fixed configuration F*, O_set (each set its own best configuration: the ceiling of any
set-level switch, graph types and clusters included), O_q (a question complete under any configuration: the ceiling of any question-level
switch) and the best fixed pair under a per-question oracle.

Part C, switches read leave one graph out (each set read by a rule built on the other nine): C1 the best fixed configuration; C2 one graph
column with one threshold (two configurations); C3 the training sets' G clusters (k = 2, 3), a held-out set taking its nearest centre's
configuration; C4 the k = 1, 2, 3 nearest training graphs in G; C5 one question number of UNI8's twelve with one threshold at a decile of the
training questions (two configurations); C6 a C2 split and then a C5 rule within each branch. A family carries only if its macro is at least
1.0 point above C1's and no set falls more than 1.0 point below its own C1 read.

    python -E -P -B outputs/mp_unified/zexh1.py selftest
    python -E -P -B outputs/mp_unified/zexh1.py run            (Parts B, C and T; writes outputs/exh1/{bounds,gates,taxonomy}.json)

Run from the workspace root.
"""
import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "exh1"
DOC = "docs/EXH1_UNLEARNED_EXHAUSTION.md"
SETS = ("2wiki", "hotpotqa", "metaqa", "multihoprag", "musique", "squad", "webqsp", "prime", "mag", "amazon")
DEV = 3
POOL = 2500
GAIN = 0.01                       # 1.0 point, the carry margin
SEED = 20261201
BOOT = 1000
STABLE = 0.8
KS = (2, 3, 4, 5)
C3K = (2, 3)
C4K = (1, 2, 3)
DECILES = tuple(range(10, 100, 10))
PAGES = ("uni1", "uni2", "uni3", "uni4", "uni5", "uni6", "uni7", "uni9", "uni10", "uni11", "uni12", "uni13")
REF = "uni1:bfh3fu"               # the walk alone: the need view's zero
ONE_TYPE = {"base": ("uni10", "base"), "r4d": ("uni10", "r4d"), "qrank": ("uni10", "qrank"), "u7": ("uni10", "u7"),
            "nr4": ("uni10", "r4d"), "nqrank": ("uni10", "qrank"), "u7n": ("uni10", "u7"),
            "pB": ("uni9", "pB"), "pBrank": ("uni9", "pBrank"), "pBn": ("uni9", "pB"), "pBnq": ("uni9", "pBrank")}
REL_FILL = {"G_struct_rel_entropy": 0.0, "G_struct_rel_top_share": 1.0}   # a set with no structural store
QUESTION_G = ("Q_words_per_question", "D_seed_row_ratio_log10")          # question numbers without golds, in G
TASK_PREFIX = ("Q_", "QG_", "D_", "R_", "P_")
MISS = ("ORDER", "CROWDED", "NO_PATH", "CUT")
EPS = 1e-9


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    print(msg, flush=True)


def stop(msg):
    print("STOP: " + msg, file=sys.stderr, flush=True)
    raise SystemExit(2)


def rjson(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def wjson(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=False, default=float)
    tmp.replace(p)


# ---------------------------------------------------------------- loading

def load_page_set(page, s):
    """{variant: array (n, 4) of q, ng, p, s} over the development chunks, rows sorted by q; {} when the page has no file for the set."""
    rows = {}
    for f in sorted((ROOT / "outputs" / page / s).glob("scr_dev_c*.npz")):
        z = np.load(f, allow_pickle=False)
        try:
            Q, vn, pos = z["quest"], [str(x) for x in z["variants"]], int(z["pos"])
        finally:
            z.close()
        if pos >= DEV:
            stop(f"{page} {s}: a development file at position {pos}")
        n = len(vn)
        for k, v in enumerate(vn):
            rows.setdefault(v, []).append(np.stack([Q[:, 0], Q[:, 1], Q[:, 2 + k], Q[:, 2 + n + k]], 1).astype(np.int64))
    out = {}
    for v, lst in rows.items():
        a = np.concatenate(lst)
        out[v] = a[np.argsort(a[:, 0], kind="stable")]
    return out


def one_type(s):
    return bool(rjson(ROOT / "outputs" / "uni13" / s / "names.json").get("one_type"))


def load_configs():
    """(qids per set, ng per set, ordered keys, comp {key: [bool arrays per set]}, pool {key: [int arrays per set]}, gate record)."""
    raw = {p: {s: load_page_set(p, s) for s in SETS} for p in PAGES}
    gate = {"G-E0": {}, "G-E1": {}, "G-E2": {}}
    ref = raw["uni1"]
    qids, ng = {}, {}
    for s in SETS:
        r = ref[s].get("bfh3fu")
        if r is None:
            stop(f"uni1 {s}: no bfh3fu rows")
        qids[s], ng[s] = r[:, 0], r[:, 1]
    for s in SETS:
        ot = one_type(s)
        gate["G-E2"][s] = {"one_type": ot, "uni13_files": bool(raw["uni13"][s])}
        if ot == bool(raw["uni13"][s]):
            stop(f"{s}: one_type {ot} but UNI13 files present {bool(raw['uni13'][s])}")
        if ot:
            raw["uni13"][s] = {v: raw[p][s][w] for v, (p, w) in ONE_TYPE.items()}
    keys, comp, pool = [], {}, {}
    for p in PAGES:
        names = None
        for s in SETS:
            vs = list(raw[p][s])
            if not vs:
                stop(f"{p} {s}: no development files")
            names = vs if names is None else [v for v in names if v in vs]
        for v in names:
            k = f"{p}:{v}"
            cs, ps = [], []
            for s in SETS:
                a = raw[p][s][v]
                ok = a.shape[0] == qids[s].size and np.array_equal(a[:, 0], qids[s]) and np.array_equal(a[:, 1], ng[s])
                gate["G-E0"].setdefault(k, True)
                gate["G-E0"][k] = bool(gate["G-E0"][k] and ok)
                if not ok:
                    stop(f"G-E0 {k} {s}: question ids or gold counts differ from UNI1's bfh3fu")
                cs.append(a[:, 2] == a[:, 1])
                ps.append(a[:, 3])
            keys.append(k)
            comp[k], pool[k] = cs, ps
    # G-E1: the development ALL recomputed here equals each page's filed read (where the page filed one per set)
    for p in PAGES:
        for s in SETS:
            f = ROOT / "outputs" / p / f"read_{s}.json"
            if p == "uni13" and one_type(s):
                continue
            if not f.is_file():
                gate["G-E1"][f"{p}:{s}"] = "no read file"
                continue
            rec = rjson(f)["variants"]
            bad = []
            for v, r in rec.items():
                k = f"{p}:{v}"
                if k in comp and r.get("dev"):
                    i = SETS.index(s)
                    if abs(float(comp[k][i].mean()) - r["dev"]["ALL"]) > 1e-12 or abs(float(pool[k][i].mean()) - r["dev"]["mean_nodes"]) > 1e-9:
                        bad.append(v)
            gate["G-E1"][f"{p}:{s}"] = "PASS" if not bad else f"FAIL {bad}"
            if bad:
                stop(f"G-E1 {p} {s}: {bad}")
    return qids, ng, keys, comp, pool, gate


def dedupe_eligible(keys, comp, pool):
    """(eligible keys, aliases {dropped: kept}, ineligible keys): a key equal on every question of every set (complete bit and pool) to an
    earlier key is dropped; a key with a development pool above POOL on any question of any set is ineligible."""
    kept, alias, inel = [], {}, []
    for k in keys:
        if any(int(x.max()) > POOL for x in pool[k]):
            inel.append(k)
            continue
        twin = next((j for j in kept if all(np.array_equal(comp[k][i], comp[j][i]) and np.array_equal(pool[k][i], pool[j][i]) for i in range(len(SETS)))), None)
        if twin is None:
            kept.append(k)
        else:
            alias[k] = twin
    return kept, alias, inel


def load_qnum(qids):
    """{set: (n, 12) float} UNI8's twelve question numbers in the order of qids, and their names."""
    out, names = {}, None
    for s in SETS:
        R, S = [], []
        for f in sorted((ROOT / "outputs" / "uni8" / s).glob("scr_c*.npz")):
            z = np.load(f, allow_pickle=False)
            try:
                if int(z["pos"]) >= DEV:
                    continue
                R.append(z["rows"][:, 0].astype(np.int64))
                S.append(z["sig"].astype(np.float64))
                nm = [str(x) for x in z["numbers"]]
            finally:
                z.close()
            names = nm if names is None else names
            if nm != names:
                stop(f"uni8 {s}: question number names differ")
        r, sg = np.concatenate(R), np.concatenate(S)
        o = np.argsort(r, kind="stable")
        r, sg = r[o], sg[o]
        if not np.array_equal(r, qids[s]):
            stop(f"G-E3 uni8 {s}: development question ids differ from UNI1's")
        out[s] = sg
    return out, names


# ---------------------------------------------------------------- views

def family_g(c):
    if c in QUESTION_G:
        return "question"
    if c.startswith("T_"):
        return "text"
    if c.startswith("G_overlap"):
        return "overlap"
    if c in ("G_struct_rel_types_log10", "G_struct_rel_entropy", "G_struct_rel_top_share"):
        return "relation"
    if c == "N_nodes_log10" or c.endswith("_entries_log10") or c == "G_comp_count_log10":
        return "size"
    if any(t in c for t in ("row_mean", "mean_degree", "_p99_", "density")):
        return "degree"
    if any(t in c for t in ("gini", "hub25", "hub50", "in_max", "in_top1pct")):
        return "concentration"
    if c.endswith("_empty") or c in ("G_comp_isolated", "G_comp_largest"):
        return "sparsity"
    stop(f"no family for {c}")


def family_t(c):
    return {"Q_": "question-gold", "QG": "gold-in-graph", "D_": "dense-head", "R_": "reach", "P_": "ppr"}[c[:2]]


def view_g():
    b = rjson(ROOT / "outputs" / "gst1" / "buckets.json")
    vals = b["values"]
    cols = list(b["graph_only"]["features_used"]) + ["G_struct_rel_types_log10", "G_struct_rel_entropy", "G_struct_rel_top_share"] + list(QUESTION_G)
    X = np.zeros((len(SETS), len(cols)))
    for i, s in enumerate(SETS):
        types = int(rjson(ROOT / "outputs" / "uni13" / s / "names.json")["types"])
        for j, c in enumerate(cols):
            if c == "G_struct_rel_types_log10":
                x = math.log10(1 + types)
            else:
                x = vals[s].get(c)
                x = float("nan") if x is None else float(x)
                if not np.isfinite(x) and c in REL_FILL and types == 0:
                    x = REL_FILL[c]
            X[i, j] = x
    if not np.all(np.isfinite(X)):
        bad = [cols[j] for j in range(len(cols)) if not np.all(np.isfinite(X[:, j]))]
        stop(f"G-E4: graph view has missing values in {bad}")
    return X, cols, [family_g(c) for c in cols]


def view_t():
    b = rjson(ROOT / "outputs" / "gst1" / "buckets.json")
    vals = b["values"]
    cols = sorted(c for c in vals[SETS[0]] if c.startswith(TASK_PREFIX) and c not in QUESTION_G and c != "Q_words_per_question")
    keep, drop = [], []
    for c in cols:
        v = np.array([float("nan") if vals[s].get(c) is None else float(vals[s][c]) for s in SETS])
        (keep if np.all(np.isfinite(v)) and np.std(v) > 0 else drop).append(c)
    X = np.array([[float(vals[s][c]) for c in keep] for s in SETS])
    return X, keep, [family_t(c) for c in keep], drop


def weighted(X, fams, mean=None, sd=None):
    """standardised columns (population sd over the rows given, or the mean and sd given), each family weighted 1/sqrt(its size among
    the kept columns); columns with no spread dropped. Returns (Xw, kept column index, mean, sd, weights)."""
    mean = X.mean(0) if mean is None else mean
    sd = X.std(0) if sd is None else sd
    keep = np.flatnonzero(sd > 1e-12)
    fk = [fams[j] for j in keep]
    cnt = {f: fk.count(f) for f in set(fk)}
    w = np.array([1.0 / math.sqrt(cnt[f]) for f in fk])
    Z = (X[:, keep] - mean[keep]) / sd[keep] * w
    return Z, keep, mean, sd, w


def need_view(comp, keys):
    """(N (10, K-1) in points, column keys, families): each eligible key's development ALL minus REF's, per set."""
    cols = [k for k in keys if k != REF]
    A = np.array([[comp[k][i].mean() for k in cols] for i in range(len(SETS))])
    r = np.array([comp[REF][i].mean() for i in range(len(SETS))])
    return 100.0 * (A - r[:, None]), cols, [k.split(":")[0] for k in cols]


def need_weights(fams):
    cnt = {f: fams.count(f) for f in set(fams)}
    return np.array([1.0 / math.sqrt(cnt[f]) for f in fams])


# ---------------------------------------------------------------- clustering

def canon(lab):
    """relabel 1, 2, ... by first appearance in row order."""
    m, out = {}, []
    for x in lab:
        m.setdefault(int(x), len(m) + 1)
        out.append(m[int(x)])
    return np.array(out)


def ward(Xw, k):
    if Xw.shape[0] <= k:
        return np.arange(1, Xw.shape[0] + 1)
    return canon(fcluster(linkage(Xw, method="ward"), k, criterion="maxclust"))


def average(D, k):
    return canon(fcluster(linkage(squareform(D, checks=False), method="average"), k, criterion="maxclust"))


def silhouette(D, lab):
    n, s = len(lab), []
    for i in range(n):
        same = (lab == lab[i])
        same[i] = False
        if not same.any():
            s.append(0.0)
            continue
        a = D[i, same].mean()
        b = min(D[i, lab == c].mean() for c in set(lab.tolist()) if c != lab[i])
        s.append(0.0 if max(a, b) == 0 else (b - a) / max(a, b))
    return float(np.mean(s))


def choose_k(Xw):
    D = squareform(pdist(Xw))
    sil = {k: silhouette(D, ward(Xw, k)) for k in KS}
    best = max(KS, key=lambda k: (round(sil[k], 12), -k))
    return best, sil


def stable_types(co):
    """connected groups of rows under co-assignment >= STABLE; groups in row order."""
    n, seen, out = co.shape[0], set(), []
    for i in range(n):
        if i in seen:
            continue
        grp, todo = [], [i]
        seen.add(i)
        while todo:
            u = todo.pop()
            grp.append(u)
            for v in range(n):
                if v not in seen and co[u, v] >= STABLE - EPS:
                    seen.add(v)
                    todo.append(v)
        out.append(sorted(grp))
    return out


def coassign(labs):
    L = np.asarray(labs)
    return (L[:, :, None] == L[:, None, :]).mean(0)


def ari(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ua, ub = np.unique(a), np.unique(b)
    ct = np.array([[np.sum((a == x) & (b == y)) for y in ub] for x in ua])
    c2 = lambda x: x * (x - 1) / 2.0  # noqa: E731
    s_ij, s_a, s_b, tot = c2(ct).sum(), c2(ct.sum(1)).sum(), c2(ct.sum(0)).sum(), c2(len(a))
    exp = s_a * s_b / tot if tot else 0.0
    mx = 0.5 * (s_a + s_b)
    return 0.0 if mx == exp else float((s_ij - exp) / (mx - exp))


# ---------------------------------------------------------------- exact permutation tests

def pair_index(n):
    I, J = np.triu_indices(n, 1)
    L = np.zeros((n, n), dtype=np.int64)
    L[I, J] = np.arange(I.size)
    L[J, I] = np.arange(I.size)
    return I, J, L


def perm_exact(X, y, n, chunk=200000):
    """one-sided exact p of the statistic X[f] . y over every relabelling of the n objects (y's pairs permuted); X (F, P), y (P,).
    Returns (observed (F,), p (F,), permutations)."""
    I, J, L = pair_index(n)
    obs = X @ y
    cnt = np.zeros(X.shape[0])
    tot = 0
    it = itertools.permutations(range(n))
    while True:
        blk = list(itertools.islice(it, chunk))
        if not blk:
            break
        pi = np.array(blk, dtype=np.int64)
        yp = y[L[pi[:, I], pi[:, J]]]
        cnt += ((X @ yp.T) >= obs[:, None] - 1e-12).sum(1)
        tot += pi.shape[0]
    return obs, cnt / tot, tot


def crank(v):
    r = rankdata(v)
    r = r - r.mean()
    nr = np.linalg.norm(r)
    return r / nr if nr > 0 else r * np.nan


def mantel(xs, y, n):
    """Spearman Mantel of each condensed vector in xs with y; exact one-sided p. Returns (rho list, p list, permutations)."""
    X = np.array([crank(x) for x in xs])
    ok = np.all(np.isfinite(X), axis=1)
    rho = np.full(len(xs), np.nan)
    p = np.full(len(xs), np.nan)
    yr = crank(y)
    o, pp, tot = perm_exact(X[ok], yr, n)
    rho[ok], p[ok] = o, pp
    return rho, p, tot


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full(p.size, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    o = ok[np.argsort(p[ok], kind="stable")]
    m, run = len(o), 0.0
    for r, j in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[j]))
        out[j] = run
    return out


# ---------------------------------------------------------------- bounds

def bounds(keys, comp):
    A = np.array([[comp[k][i].mean() for k in keys] for i in range(len(SETS))])
    mac = A.mean(0)
    f = int(np.argmax(np.round(mac, 12)))
    oset = A.max(1)
    oq = np.array([np.any(np.array([comp[k][i] for k in keys]), 0).mean() for i in range(len(SETS))])
    best_pair, bp = None, -1.0
    C = [np.array([comp[k][i] for k in keys]) for i in range(len(SETS))]
    for a in range(len(keys)):
        tot = np.mean([np.mean(C[i][a][None, :] | C[i][a:], axis=1) for i in range(len(SETS))], axis=0)
        j = int(np.argmax(np.round(tot, 12)))
        if tot[j] > bp + 1e-12:
            bp, best_pair = float(tot[j]), (keys[a], keys[a + j])
    per = {s: {"F*": float(A[i, f]), "best": keys[int(np.argmax(np.round(A[i], 12)))], "O_set": float(oset[i]), "O_q": float(oq[i])} for i, s in enumerate(SETS)}
    return {"F*": keys[f], "macro_F*": float(mac[f]), "O_set": float(oset.mean()), "O_q": float(oq.mean()), "pair": list(best_pair),
            "macro_pair_oracle": bp, "sets_at_floor": {"F*": int(np.sum(A[:, f] >= 0.95 - 1e-12)), "O_set": int(np.sum(oset >= 0.95 - 1e-12)),
                                                       "O_q": int(np.sum(oq >= 0.95 - 1e-12))}, "per_set": per,
            "top_fixed": [[keys[j], float(mac[j])] for j in np.argsort(-np.round(mac, 12), kind="stable")[:10]]}


# ---------------------------------------------------------------- switches, leave one graph out

def argmax_first(x):
    return int(np.argmax(np.round(x, 12)))


def c1_rule(A, tr):
    return argmax_first(A[tr].sum(0))


def c2_rule(A, G, tr):
    """best (none) or (column, threshold, v_le, v_gt) on the training rows; ties to no split, then the earlier column and threshold."""
    v0 = c1_rule(A, tr)
    best, bs = ("none", v0), round(float(A[tr, v0].sum()), 12)
    for j in range(G.shape[1]):
        u = np.unique(G[tr, j])
        for t in (u[:-1] + u[1:]) / 2.0:
            le = [i for i in tr if G[i, j] <= t]
            gt = [i for i in tr if G[i, j] > t]
            a, b = argmax_first(A[le].sum(0)), argmax_first(A[gt].sum(0))
            sc = round(float(A[le, a].sum() + A[gt, b].sum()), 12)
            if sc > bs + 1e-12:
                best, bs = ("split", j, float(t), a, b), sc
    return best


def c2_apply(rule, G, h):
    if rule[0] == "none":
        return rule[1]
    _, j, t, a, b = rule
    return a if G[h, j] <= t else b


def fold_space(G, fams, tr):
    mean, sd = G[tr].mean(0), G[tr].std(0)
    Z, keep, _, _, w = weighted(G, fams, mean, sd)
    return Z


def c3_pick(A, G, fams, tr, h, k):
    Z = fold_space(G, fams, tr)
    lab = ward(Z[tr], k)
    cent = {c: Z[[tr[i] for i in range(len(tr)) if lab[i] == c]].mean(0) for c in sorted(set(lab.tolist()))}
    cv = {c: argmax_first(A[[tr[i] for i in range(len(tr)) if lab[i] == c]].sum(0)) for c in cent}
    d = {c: float(np.linalg.norm(Z[h] - cent[c])) for c in cent}
    c = min(sorted(d), key=lambda x: d[x])
    return cv[c], {"clusters": {str(c): [SETS[tr[i]] for i in range(len(tr)) if lab[i] == c] for c in cent}, "assigned": int(c)}


def c4_pick(A, G, fams, tr, h, k):
    Z = fold_space(G, fams, tr)
    d = np.array([np.linalg.norm(Z[h] - Z[i]) for i in tr])
    nb = [tr[i] for i in np.argsort(d, kind="stable")[:k]]
    return argmax_first(A[nb].sum(0)), {"neighbours": [SETS[i] for i in nb]}


def qmasks(qn, tr):
    """thresholds (F, 9) at the deciles of the pooled training questions' finite values per number."""
    F = next(iter(qn.values())).shape[1]
    th = np.zeros((F, len(DECILES)))
    for f in range(F):
        v = np.concatenate([qn[SETS[i]][:, f] for i in tr])
        v = v[np.isfinite(v)]
        th[f] = np.percentile(v, DECILES) if v.size else np.inf
    return th


def qsplit_tables(C, qn, th):
    """per set (FT, K) shares of questions complete under each key on the <= side (A) and on the other side (B)."""
    F, T = th.shape
    out = []
    for i, s in enumerate(SETS):
        x = qn[s]
        m = np.zeros((F * T, x.shape[0]))
        for f in range(F):
            for t in range(T):
                m[f * T + t] = np.isfinite(x[:, f]) & (x[:, f] <= th[f, t])
        c = C[i].astype(float)
        n = x.shape[0]
        out.append(((m @ c.T) / n, ((1.0 - m) @ c.T) / n))
    return out


def best_qrule(tabs, A, rows):
    """best question rule on the given set rows: ('none', v) or ('q', ft, v_le, v_gt) and its summed score."""
    v0 = argmax_first(A[rows].sum(0))
    best, bs = ("none", v0), round(float(A[rows, v0].sum()), 12)
    SA = sum(tabs[i][0] for i in rows)
    SB = sum(tabs[i][1] for i in rows)
    a, b = np.argmax(np.round(SA, 12), 1), np.argmax(np.round(SB, 12), 1)
    sc = np.round(SA[np.arange(SA.shape[0]), a] + SB[np.arange(SB.shape[0]), b], 12)
    ft = int(np.argmax(sc))
    if sc[ft] > bs + 1e-12:
        best, bs = ("q", ft, int(a[ft]), int(b[ft])), float(sc[ft])
    return best, bs


def qrule_read(rule, C, qn, th, i):
    if rule[0] == "none":
        return float(C[i][rule[1]].mean())
    _, ft, a, b = rule
    T = th.shape[1]
    f, t = divmod(ft, T)
    x = qn[SETS[i]][:, f]
    m = np.isfinite(x) & (x <= th[f, t])
    return float(np.where(m, C[i][a], C[i][b]).mean())


def c6_rule(A, G, tabs, tr):
    r0, s0 = best_qrule(tabs, A, tr)
    best, bs = ("none", r0), round(s0, 12)
    for j in range(G.shape[1]):
        u = np.unique(G[tr, j])
        for t in (u[:-1] + u[1:]) / 2.0:
            le = [i for i in tr if G[i, j] <= t]
            gt = [i for i in tr if G[i, j] > t]
            ra, sa = best_qrule(tabs, A, le)
            rb, sb = best_qrule(tabs, A, gt)
            sc = round(sa + sb, 12)
            if sc > bs + 1e-12:
                best, bs = ("split", j, float(t), ra, rb), sc
    return best


def run_gates(keys, comp, G, gcols, gfams, qn, qnames):
    n = len(SETS)
    A = np.array([[comp[k][i].mean() for k in keys] for i in range(n)])
    C = [np.array([comp[k][i] for k in keys]) for i in range(n)]
    reads = {f: {} for f in ("C1", "C2", "C3k2", "C3k3", "C4k1", "C4k2", "C4k3", "C5", "C6")}
    detail = {f: {} for f in reads}
    for h in range(n):
        tr = [i for i in range(n) if i != h]
        s = SETS[h]
        v = c1_rule(A, tr)
        reads["C1"][s], detail["C1"][s] = float(A[h, v]), {"key": keys[v]}
        r = c2_rule(A, G, tr)
        v = c2_apply(r, G, h)
        reads["C2"][s] = float(A[h, v])
        detail["C2"][s] = {"key": keys[v], "rule": "none" if r[0] == "none" else f"{gcols[r[1]]} <= {r[2]:.6g}: {keys[r[3]]}; else {keys[r[4]]}"}
        for k in C3K:
            v, d = c3_pick(A, G, gfams, tr, h, k)
            reads[f"C3k{k}"][s], detail[f"C3k{k}"][s] = float(A[h, v]), dict(d, key=keys[v])
        for k in C4K:
            v, d = c4_pick(A, G, gfams, tr, h, k)
            reads[f"C4k{k}"][s], detail[f"C4k{k}"][s] = float(A[h, v]), dict(d, key=keys[v])
        th = qmasks(qn, tr)
        tabs = qsplit_tables(C, qn, th)
        r, _ = best_qrule(tabs, A, tr)
        reads["C5"][s] = qrule_read(r, C, qn, th, h)
        detail["C5"][s] = qdesc(r, keys, qnames, th)
        r6 = c6_rule(A, G, tabs, tr)
        if r6[0] == "none":
            reads["C6"][s] = qrule_read(r6[1], C, qn, th, h)
            detail["C6"][s] = {"graph": "none", "branch": qdesc(r6[1], keys, qnames, th)}
        else:
            _, j, t, ra, rb = r6
            br = ra if G[h, j] <= t else rb
            reads["C6"][s] = qrule_read(br, C, qn, th, h)
            detail["C6"][s] = {"graph": f"{gcols[j]} <= {t:.6g}", "side": "le" if G[h, j] <= t else "gt", "branch": qdesc(br, keys, qnames, th)}
    base = reads["C1"]
    fam = {}
    for f, r in reads.items():
        mac = float(np.mean([r[s] for s in SETS]))
        diff = {s: 100.0 * (r[s] - base[s]) for s in SETS}
        carries = f != "C1" and mac >= float(np.mean([base[s] for s in SETS])) + GAIN - EPS and min(diff.values()) >= -100.0 * GAIN - EPS
        fam[f] = {"macro": mac, "minus_C1_points": 100.0 * (mac - float(np.mean([base[s] for s in SETS]))), "min_set_minus_C1": min(diff.values()),
                  "carries": bool(carries), "reads": r, "minus_C1": diff, "at_floor": int(sum(r[s] >= 0.95 - 1e-12 for s in SETS)), "detail": detail[f]}
    # in-sample fits (all ten train, read on themselves): how much a family fits when it sees the set it is read on
    allr = list(range(n))
    ins = {"C1": float(A[:, c1_rule(A, allr)].mean())}
    r = c2_rule(A, G, allr)
    ins["C2"] = float(np.mean([A[i, c2_apply(r, G, i)] for i in allr]))
    th = qmasks(qn, allr)
    tabs = qsplit_tables(C, qn, th)
    r, _ = best_qrule(tabs, A, allr)
    ins["C5"] = float(np.mean([qrule_read(r, C, qn, th, i) for i in allr]))
    r6 = c6_rule(A, G, tabs, allr)
    if r6[0] == "none":
        ins["C6"] = float(np.mean([qrule_read(r6[1], C, qn, th, i) for i in allr]))
    else:
        _, j, t, ra, rb = r6
        ins["C6"] = float(np.mean([qrule_read(ra if G[i, j] <= t else rb, C, qn, th, i) for i in allr]))
    return fam, ins


def qdesc(r, keys, qnames, th):
    if r[0] == "none":
        return {"key": keys[r[1]], "rule": "none"}
    _, ft, a, b = r
    f, t = divmod(ft, th.shape[1])
    return {"rule": f"{qnames[f]} <= {th[f, t]:.6g} (decile {DECILES[t]}): {keys[a]}; else {keys[b]}"}


# ---------------------------------------------------------------- taxonomy

def view_block(name, Xw, D, rng, boot_fn):
    k, sil = choose_k(Xw)
    lab_w = ward(Xw, k)
    lab_a = average(D, k)
    labs = [boot_fn(rng, k) for _ in range(BOOT)]
    co = coassign(labs)
    types = stable_types(co)
    return {"k": k, "silhouette": {str(x): sil[x] for x in KS}, "ward": {s: int(lab_w[i]) for i, s in enumerate(SETS)},
            "average": {s: int(lab_a[i]) for i, s in enumerate(SETS)}, "ward_cuts": {str(x): {s: int(v) for s, v in zip(SETS, ward(Xw, x))} for x in KS},
            "stable_types": [[SETS[i] for i in g] for g in types], "coassign": {SETS[i]: {SETS[j]: float(co[i, j]) for j in range(len(SETS))} for i in range(len(SETS))}}, lab_w


def boot_cols(X, fams):
    fl = sorted(set(fams))
    idx = {f: [j for j in range(len(fams)) if fams[j] == f] for f in fl}

    def fn(rng, k):
        cols = []
        for f in fl:
            cols += list(rng.choice(idx[f], size=len(idx[f]), replace=True))
        Z, _, _, _, _ = weighted(X[:, cols], [fams[j] for j in cols])
        return ward(Z, k)
    return fn


def boot_need(comp, keys, ncols, nfams):
    w = need_weights(nfams)
    C = [np.array([comp[k][i] for k in ncols]).astype(float) for i in range(len(SETS))]
    R = [comp[REF][i].astype(float) for i in range(len(SETS))]

    def fn(rng, k):
        rows = []
        for i in range(len(SETS)):
            ix = rng.integers(0, R[i].size, R[i].size)
            rows.append(100.0 * (C[i][:, ix].mean(1) - R[i][ix].mean()))
        return ward(np.array(rows) * w, k)
    return fn


def run_taxonomy(keys, comp, qids):
    rng = np.random.default_rng(SEED)
    n = len(SETS)
    G, gcols, gfams = view_g()
    Gw, gkeep, _, _, _ = weighted(G, gfams)
    T, tcols, tfams, tdrop = view_t()
    Tw, tkeep, _, _, _ = weighted(T, tfams)
    N, ncols, nfams = need_view(comp, keys)
    Nw = N * need_weights(nfams)
    Ns = N - N.mean(1, keepdims=True)
    Nsw = Ns * need_weights(nfams)
    lk = {s: rjson(ROOT / "outputs" / "lnk1" / f"read_{s}.json")["census"] for s in SETS}
    for s in SETS:   # Amendment 1: a set where r4d misses no gold has no class block; its shares are all zero (nothing missed)
        if "class_golds" not in lk[s] and int(lk[s]["missed_golds"]) != 0:
            stop(f"LNK1 {s}: no class block but {lk[s]['missed_golds']} missed golds")
    M = np.array([[float(lk[s].get("class_golds", {}).get(c, 0.0)) for c in MISS] for s in SETS])
    views = {}
    Dm = {}
    for name, Xw, fn in (("G", Gw, boot_cols(G, gfams)), ("T", Tw, boot_cols(T, tfams)), ("N", Nw, boot_need(comp, keys, ncols, nfams)),
                         ("N_shape", Nsw, None), ("M", M, None)):
        D = squareform(pdist(Xw))
        Dm[name] = pdist(Xw)
        if fn is None:
            k, sil = choose_k(Xw)
            lab = ward(Xw, k)
            views[name] = {"k": k, "silhouette": {str(x): sil[x] for x in KS}, "ward": {s: int(lab[i]) for i, s in enumerate(SETS)},
                           "average": {s: int(v) for s, v in zip(SETS, average(D, k))},
                           "ward_cuts": {str(x): {s: int(v) for s, v in zip(SETS, ward(Xw, x))} for x in KS}}
        else:
            views[name], _ = view_block(name, Xw, D, rng, fn)
    pairs = [("G", "N"), ("T", "N"), ("G", "T"), ("G", "N_shape"), ("T", "N_shape"), ("G", "M"), ("T", "M"), ("N", "M")]
    agree = {}
    for a, b in pairs:
        r_, p_, tot = mantel([Dm[a]], Dm[b], n)
        agree[f"{a}~{b}"] = {"rho": float(r_[0]), "p": float(p_[0])}
    # per column and per family against N (and N_shape)
    per = {}
    for vname, X, cols, fams in (("G", G, gcols, gfams), ("T", T, tcols, tfams)):
        xs = [pdist(X[:, [j]]) for j in range(len(cols))]
        fl = sorted(set(fams))
        fx = []
        for f in fl:
            jj = [j for j in range(len(cols)) if fams[j] == f]
            Z, _, _, _, _ = weighted(X[:, jj], [f] * len(jj))
            fx.append(pdist(Z))
        for target in ("N", "N_shape"):
            r_, p_, _ = mantel(xs, Dm[target], n)
            rf, pf, _ = mantel(fx, Dm[target], n)
            per[f"{vname}~{target}"] = {"columns": {c: {"family": fams[j], "rho": float(r_[j]), "p": float(p_[j]), "holm": float(h)} for j, (c, h) in enumerate(zip(cols, holm(p_)))},
                                        "families": {f: {"rho": float(rf[j]), "p": float(pf[j]), "holm": float(h)} for j, (f, h) in enumerate(zip(fl, holm(pf)))}}
    # adjusted Rand of the G and N partitions (and T and N), exact p: n11 is monotone in the ARI at fixed cluster sizes
    I, J = np.triu_indices(n, 1)
    ar = {}
    for a, b in (("G", "N"), ("T", "N"), ("G", "T"), ("G", "M")):
        la = np.array([views[a]["ward"][s] for s in SETS])
        lb = np.array([views[b]["ward"][s] for s in SETS])
        xa = (la[I] == la[J]).astype(float)
        xb = (lb[I] == lb[J]).astype(float)
        _, pp, _ = perm_exact(xa[None, :], xb, n)
        ar[f"{a}~{b}"] = {"ari": ari(la, lb), "p": float(pp[0])}
    # holdout folds for the learned stage: the G view's stable types (a set in no stable group is its own fold)
    folds = views["G"]["stable_types"]
    desc = {}
    for vname in ("G", "N"):
        lab = views[vname]["ward"]
        for c in sorted(set(lab.values())):
            mem = [i for i, s in enumerate(SETS) if lab[s] == c]
            top = np.mean(N[mem], 0)
            fam_gain = {f: float(np.max(top[[j for j in range(len(ncols)) if nfams[j] == f]])) for f in sorted(set(nfams))}
            desc[f"{vname}{c}"] = {"sets": [SETS[i] for i in mem],
                                   "graph": {c2: float(np.mean(G[mem, gcols.index(c2)])) for c2 in ("N_nodes_log10", "T_words_mean_log10", "G_struct_rel_types_log10", "G_pool_hub50", "G_pool_row_mean_log10", "G_pool_gini") if c2 in gcols},
                                   "best_key": ncols[int(np.argmax(np.round(top, 9)))], "best_gain_points": float(np.max(top)), "family_best_gain_points": fam_gain}
    return {"views": views, "columns": {"G": gcols, "G_families": gfams, "T": tcols, "T_families": tfams, "T_dropped": tdrop, "N": ncols, "N_families": nfams, "M": list(MISS)},
            "values": {"G": G.tolist(), "T": T.tolist(), "N_points": N.tolist(), "M": M.tolist()}, "agreement_mantel": agree, "per_feature": per,
            "ari": ar, "permutations": int(math.factorial(n)), "folds_from_G": folds, "types": desc}


# ---------------------------------------------------------------- commands

def sha():
    import hashlib
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def cmd_run(_a):
    t0 = time.time()
    qids, ng, keys, comp, pool, gate = load_configs()
    elig, alias, inel = dedupe_eligible(keys, comp, pool)
    if REF not in elig:
        stop(f"{REF} not eligible or aliased")
    log(f"configurations: {len(keys)} recorded, {len(inel)} ineligible (pool above {POOL}), {len(alias)} equal to an earlier one, {len(elig)} kept")
    qn, qnames = load_qnum(qids)
    G, gcols, gfams = view_g()
    b = bounds(elig, comp)
    log(f"bounds: F* {b['F*']} {100 * b['macro_F*']:.2f}; O_set {100 * b['O_set']:.2f}; O_q {100 * b['O_q']:.2f}; pair oracle {100 * b['macro_pair_oracle']:.2f} {b['pair']}")
    head = {"stage": "EXH1", "declared_in": DOC, "utc": utc(), "module_sha256_16": sha(), "gates": gate, "eligible": elig, "aliases": alias, "ineligible": inel,
            "questions": {s: int(qids[s].size) for s in SETS}}
    wjson(OUT / "bounds.json", dict(head, bounds=b))
    fam, ins = run_gates(elig, comp, G, gcols, gfams, qn, qnames)
    for f, r in fam.items():
        log(f"{f}: LOGO macro {100 * r['macro']:.2f} ({r['minus_C1_points']:+.2f} vs C1), lowest set {r['min_set_minus_C1']:+.1f}, carries {r['carries']}, at 0.95 {r['at_floor']}")
    wjson(OUT / "gates.json", dict(head, families=fam, in_sample=ins, question_numbers=qnames, graph_columns=gcols))
    tx = run_taxonomy(elig, comp, qids)
    for v in ("G", "T", "N", "N_shape", "M"):
        log(f"view {v}: k {tx['views'][v]['k']}, ward {tx['views'][v]['ward']}, stable {tx['views'][v].get('stable_types')}")
    for k, r in tx["agreement_mantel"].items():
        log(f"Mantel {k}: rho {r['rho']:+.3f} p {r['p']:.4f}")
    for k, r in tx["ari"].items():
        log(f"ARI {k}: {r['ari']:+.3f} p {r['p']:.4f}")
    wjson(OUT / "taxonomy.json", dict(head, taxonomy=tx))
    log(f"done in {time.time() - t0:.0f} s")
    return 0


def cmd_kinds(_a):
    """Amendment 2: every Ward cut k = 2..5 of G, T and N with its own 1,000 bootstrap replicates (seed SEED + k), each group's smallest
    within-group co-assignment, and the folds: the largest k at which every G group of two or more sets has a smallest within-group
    co-assignment of at least STABLE (a singleton is its own fold)."""
    qids, ng, keys, comp, pool, gate = load_configs()
    elig, alias, inel = dedupe_eligible(keys, comp, pool)
    G, gcols, gfams = view_g()
    T, tcols, tfams, tdrop = view_t()
    N, ncols, nfams = need_view(comp, elig)
    Gw = weighted(G, gfams)[0]
    Tw = weighted(T, tfams)[0]
    Nw = N * need_weights(nfams)
    out = {}
    for name, Xw, fn in (("G", Gw, boot_cols(G, gfams)), ("T", Tw, boot_cols(T, tfams)), ("N", Nw, boot_need(comp, elig, ncols, nfams))):
        out[name] = {}
        for k in KS:
            rng = np.random.default_rng(SEED + k)
            lab = ward(Xw, k)
            co = coassign([fn(rng, k) for _ in range(BOOT)])
            grp = []
            for c in sorted(set(lab.tolist())):
                mem = [i for i in range(len(SETS)) if lab[i] == c]
                mn = 1.0 if len(mem) == 1 else float(min(co[i, j] for i in mem for j in mem if i < j))
                grp.append({"sets": [SETS[i] for i in mem], "min_within": mn, "stable": bool(len(mem) == 1 or mn >= STABLE - EPS)})
            out[name][str(k)] = {"groups": grp, "all_stable": all(g["stable"] for g in grp), "silhouette": silhouette(squareform(pdist(Xw)), lab)}
            log(f"{name} k {k}: " + "; ".join(f"{'+'.join(s[:5] for s in g['sets'])} {g['min_within']:.2f}" for g in grp))
    ks = [k for k in KS if out["G"][str(k)]["all_stable"]]
    fk = max(ks) if ks else None
    folds = [g["sets"] for g in out["G"][str(fk)]["groups"]] if fk else [[s] for s in SETS]
    log(f"folds from G: k {fk}: {folds}")
    wjson(OUT / "kinds.json", {"stage": "EXH1 Amendment 2", "declared_in": DOC, "utc": utc(), "module_sha256_16": sha(), "views": out, "fold_k": fk, "folds": folds})
    return 0


def cmd_check(_a):
    """the input gates only (G-E0 to G-E4) and the shape of each view; prints no result."""
    qids, ng, keys, comp, pool, gate = load_configs()
    elig, alias, inel = dedupe_eligible(keys, comp, pool)
    qn, qnames = load_qnum(qids)
    G, gcols, gfams = view_g()
    T, tcols, tfams, tdrop = view_t()
    log(f"G-E0 to G-E3 PASS: {len(keys)} configurations, {len(inel)} ineligible, {len(alias)} equal to an earlier one, {len(elig)} kept; REF kept {REF in elig}")
    log("G-E1 " + ", ".join(sorted(set(gate["G-E1"].values()))))
    log(f"G view {len(gcols)} columns: " + ", ".join(f"{f} {gfams.count(f)}" for f in sorted(set(gfams))))
    log(f"T view {len(tcols)} columns: " + ", ".join(f"{f} {tfams.count(f)}" for f in sorted(set(tfams))) + f"; dropped {tdrop}")
    fam = [k.split(":")[0] for k in elig if k != REF]
    log("N view families: " + ", ".join(f"{p} {fam.count(p)}" for p in PAGES))
    log(f"question numbers {qnames}")
    return 0


def cmd_selftest(_a):
    rng = np.random.default_rng(7)
    ok = []
    # 1. exact permutation p equals a brute force loop on 6 objects
    n = 6
    I, J, L = pair_index(n)
    x, y = rng.random(I.size), rng.random(I.size)
    rho, p, tot = mantel([x], y, n)
    xr, yr = crank(x), crank(y)
    obs = xr @ yr
    c = 0
    for pi in itertools.permutations(range(n)):
        pi = np.array(pi)
        c += (xr @ yr[L[pi[I], pi[J]]]) >= obs - 1e-12
    ok.append(("perm exact = brute force", tot == 720 and abs(p[0] - c / 720) < 1e-15 and abs(rho[0] - np.corrcoef(rankdata(x), rankdata(y))[0, 1]) < 1e-12))
    # 2. identical distances give rho 1 and p 1/n!
    r2, p2, _ = mantel([x], x, n)
    ok.append(("self Mantel rho 1, p = 1/720", abs(r2[0] - 1) < 1e-12 and abs(p2[0] - 1 / 720) < 1e-15))
    # 3. ARI: equal partitions 1, relabelled 1, and n11 test monotone
    a = np.array([1, 1, 2, 2, 3, 3])
    ok.append(("ARI equal and relabelled 1", abs(ari(a, a) - 1) < 1e-12 and abs(ari(a, np.array([2, 2, 3, 3, 1, 1])) - 1) < 1e-12 and ari(a, np.array([1, 2, 3, 1, 2, 3])) < 0))
    # 4. silhouette on two clear clusters near 1, singleton 0
    X = np.array([[0.0], [0.1], [10.0], [10.1]])
    D = squareform(pdist(X))
    ok.append(("silhouette", silhouette(D, np.array([1, 1, 2, 2])) > 0.98 and silhouette(D, np.array([1, 2, 3, 3])) < silhouette(D, np.array([1, 1, 2, 2]))))
    # 5. Holm
    hp = holm([0.01, 0.04, 0.03, np.nan])
    ok.append(("Holm", np.allclose(hp[:3], [0.03, 0.06, 0.06]) and np.isnan(hp[3])))
    # 6. weighted: each family's expected share equal; dropped constant column
    Xg = rng.random((10, 5))
    Xg[:, 4] = 1.0
    Z, keep, _, _, w = weighted(Xg, ["a", "a", "a", "b", "b"])
    ok.append(("family weights", list(keep) == [0, 1, 2, 3] and np.allclose(w, [1 / math.sqrt(3)] * 3 + [1.0]) and np.allclose((Z ** 2).sum(0)[:3].sum(), (Z ** 2).sum(0)[3:].sum())))
    # 7. C2 rule equals brute force; held-out data never enters a rule
    A = rng.random((10, 6))
    Gm = rng.random((10, 3))
    tr = list(range(1, 10))
    r = c2_rule(A, Gm, tr)
    best = A[tr].sum(0).max()
    for j in range(3):
        u = np.unique(Gm[tr, j])
        for t in (u[:-1] + u[1:]) / 2:
            le = [i for i in tr if Gm[i, j] <= t]
            gt = [i for i in tr if Gm[i, j] > t]
            best = max(best, A[le].sum(0).max() + A[gt].sum(0).max())
    sc = A[tr, r[1]].sum() if r[0] == "none" else A[[i for i in tr if Gm[i, r[1]] <= r[2]], r[3]].sum() + A[[i for i in tr if Gm[i, r[1]] > r[2]], r[4]].sum()
    A2 = A.copy()
    A2[0] = rng.random(6)
    ok.append(("C2 brute force, no held-out leak", abs(sc - best) < 1e-9 and c2_rule(A2, Gm, tr) == r))
    # 8. question rule: separable best equals brute force over (f, t, v1, v2)
    Cq = [rng.random((4, 30)) < 0.6 for _ in range(10)]
    qn = {s: rng.random((30, 2)) for s in SETS}
    Aq = np.array([[Cq[i][k].mean() for k in range(4)] for i in range(10)])
    th = qmasks(qn, tr)
    tabs = qsplit_tables(Cq, qn, th)
    rq, sq = best_qrule(tabs, Aq, tr)
    bb = Aq[tr].sum(0).max()
    for f in range(2):
        for t in range(len(DECILES)):
            for v1 in range(4):
                for v2 in range(4):
                    bb = max(bb, sum(np.where(qn[SETS[i]][:, f] <= th[f, t], Cq[i][v1], Cq[i][v2]).mean() for i in tr))
    ok.append(("question rule brute force", abs(sq - bb) < 1e-9 and abs(np.mean([qrule_read(rq, Cq, qn, th, i) for i in tr]) * 9 - sq) < 1e-9))
    # 9. stable types: a chain above the cut joins, a weak pair does not
    co = np.eye(4)
    co[0, 1] = co[1, 0] = 0.9
    co[1, 2] = co[2, 1] = 0.85
    co[2, 3] = co[3, 2] = 0.5
    ok.append(("stable types", stable_types(co) == [[0, 1, 2], [3]]))
    # 10. canon labels by first appearance
    ok.append(("canon", list(canon([3, 3, 1, 2, 1])) == [1, 1, 2, 3, 2]))
    for t, v in ok:
        log(f"{'PASS' if v else 'FAIL'} {t}")
    if all(v for _, v in ok):
        log(f"self-test PASS ({len(ok)} checks), sha256 {sha()}")
        return 0
    log("self-test FAIL")
    return 1


def main():
    ap = argparse.ArgumentParser(description="EXH1")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    sp.add_parser("check")
    sp.add_parser("run")
    sp.add_parser("kinds")
    a = ap.parse_args()
    return {"selftest": cmd_selftest, "check": cmd_check, "run": cmd_run, "kinds": cmd_kinds}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
