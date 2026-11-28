"""GST1 (docs/GST1_GRAPH_BUCKETS.md, with Amendment 1): statistics of the ten graphs and the buckets they fall into. Descriptive; no walk is run
(the one scoring read, `ppr`, is a truncated personalised PageRank from the dense seeds on one chunk).

    python -E -P -B outputs/mp_unified/zgst1.py selftest
    python -E -P -B outputs/mp_unified/zgst1.py collect --ds D | --kb K [--host]     # outputs/gst1/stats_<set>.json  (text, questions, graph, gold links, dense first stage)
    python -E -P -B outputs/mp_unified/zgst1.py ppr --ds D | --kb K [--host]         # outputs/gst1/ppr_<set>.json    (chunk position 0 of the set's order)
    python -E -P -B outputs/mp_unified/zgst1.py buckets                              # outputs/gst1/buckets.json, from the stats files, UNI1's read files and the ppr files

Run from the workspace root. Imports zbrg1, zdrp1, zpl5g, zuni1, zworld, zstk2 (none edited). No branch names a dataset: the ten names come from UNI1's tuples.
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
import itertools  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import zbrg1 as B  # noqa: E402
import zdrp1 as D1  # noqa: E402
import zpl2g as P2  # noqa: E402
import zpl5g as Z5  # noqa: E402
import zuni1 as U1  # noqa: E402

DOC = "docs/GST1_GRAPH_BUCKETS.md"
OUT = ROOT / "outputs" / "gst1"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS = U1.SETS, U1.KBS
HUB = 50
COMP_CAP = 250_000_000          # pooled entries above which the components are not computed (reported as missing)
OVL_CAP = 150_000_000           # entries per store above which the store overlap is not computed
PAIR_Q, PAIR_G = 200, 6         # gold pairs: the first 200 questions with two or more distinct golds, at most six golds each
PPR_A, PPR_T, PPR_CAP = 0.15, 3, 40_000_000
TOKEN = re.compile(r"[a-z0-9]{4,}")
CORE = ("N_nodes_log10", "G_pool_row_mean_log10", "G_pool_p99_log10", "G_pool_hub50", "G_pool_empty", "Q_golds_mean", "QG_gold_row_rank", "R_head", "R_within2")


def pct_idx(lens, p):
    x = np.sort(np.asarray(lens, dtype=np.int64))
    if x.size == 0:
        return 0
    k = int(np.ceil(p * x.size / 100.0 - 1e-9)) - 1
    return int(x[min(max(k, 0), x.size - 1)])


def store_lengths(d, names):
    """Per node: the sum of its row lengths over the named stores (each once)."""
    tot = None
    for f in names:
        ln = np.diff(np.asarray(d.fams[f].indptr)).astype(np.int64)
        tot = ln if tot is None else tot + ln
    return tot


def in_degree(d, names, n):
    tot = np.zeros(n, dtype=np.int64)
    for f in names:
        col = np.asarray(d.fams[f].col)
        if col.size:
            tot += np.bincount(col, minlength=n).astype(np.int64)
    return tot


def row_stats(nl):
    """Statistics of the non-empty rows from the per-node lengths."""
    n = int(nl.size)
    ne = nl[nl > 0]
    tot = int(ne.sum())
    out = {"nodes": n, "rows": int(ne.size), "entries": tot, "empty_nodes": float((nl == 0).mean()) if n else 0.0, "max": int(ne.max()) if ne.size else 0,
           "mean": float(ne.mean()) if ne.size else 0.0, "percentile_len": {f"p{p:g}": pct_idx(ne, p) for p in (50, 90, 95, 99, 99.9)}}
    for t in (25, HUB):
        out[f"share_rows_over_{t}"] = float((ne > t).mean()) if ne.size else 0.0
        out[f"share_entries_over_{t}"] = float(ne[ne > t].sum() / tot) if tot else 0.0
    return out


def gini(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n, s = x.size, float(x.sum())
    if n == 0 or s == 0:
        return 0.0
    i = np.arange(1, n + 1, dtype=np.float64)
    return float(2.0 * np.sum(i * x) / (n * s) - (n + 1.0) / n)


def degree_stats(lens, indeg):
    """Row statistics plus density, Gini of the row lengths, the in-degree's maximum and the top 1 percent's share of it, and the length-in-degree correlation."""
    n = int(lens.size)
    out = row_stats(lens)
    out["mean_degree"] = float(lens.sum() / n) if n else 0.0
    out["density"] = float(lens.sum() / (n * (n - 1.0))) if n > 1 else 0.0
    out["gini"] = gini(lens)
    out["in_max"] = int(indeg.max()) if n else 0
    k = max(1, int(np.ceil(0.01 * n)))
    srt = np.sort(indeg)[::-1]
    out["in_top1pct_share"] = float(srt[:k].sum() / max(int(indeg.sum()), 1))
    a, b = np.log1p(lens.astype(np.float64)), np.log1p(indeg.astype(np.float64))
    out["inout_corr"] = float(np.corrcoef(a, b)[0, 1]) if n > 1 and a.std() > 0 and b.std() > 0 else float("nan")
    return out


def relation_stats(rel):
    """Relation types of the structural store: how many are in use, the commonest one's share, the entropy in bits."""
    rel = np.asarray(rel)
    if rel.size == 0:
        return {"in_use": 0, "top_share": float("nan"), "entropy_bits": float("nan")}
    c = np.bincount(rel.astype(np.int64) - int(rel.min()))
    c = c[c > 0].astype(np.float64)
    p = c / c.sum()
    return {"in_use": int(c.size), "top_share": float(p.max()), "entropy_bits": float(-(p * np.log2(p)).sum())}


def components(fams, n, cap=COMP_CAP):
    """Weakly connected components of the pooled graph: count, the largest one's share of the nodes, the share of nodes alone."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    tot = sum(int(np.asarray(f.indptr)[-1]) for f in fams)
    if tot > cap:
        return None
    A = None
    for f in fams:
        m = int(np.asarray(f.indptr)[-1])
        x = sp.csr_matrix((np.ones(m, np.float32), np.asarray(f.col), np.asarray(f.indptr)), shape=(n, n))
        A = x if A is None else A + x
    nc, lab = connected_components(A, directed=True, connection="weak")
    sz = np.bincount(lab)
    return {"count": int(nc), "largest_share": float(sz.max() / n), "isolated_share": float((sz == 1).sum() / n)}


def keys_of(f, n):
    ln = np.diff(np.asarray(f.indptr).astype(np.int64))
    return np.repeat(np.arange(n, dtype=np.int64), ln) * n + np.asarray(f.col).astype(np.int64)


def overlap(fa, fb, n, cap=OVL_CAP):
    """(share of fb's entries that are in fa, share of fa's entries that are in fb); None above the cap."""
    ea, eb = int(np.asarray(fa.indptr)[-1]), int(np.asarray(fb.indptr)[-1])
    if ea > cap or eb > cap:
        return None
    if ea == 0 or eb == 0:
        return 0.0, 0.0
    ka, kb = np.sort(keys_of(fa, n)), np.sort(keys_of(fb, n))

    def inside(x, srt):
        pos = np.searchsorted(srt, x)
        pos[pos >= srt.size] = srt.size - 1
        return float((srt[pos] == x).mean())
    return inside(kb, ka), inside(ka, kb)


def has_entry(f, a, b):
    ip = f.indptr
    return bool((np.asarray(f.col[int(ip[a]):int(ip[a + 1])]) == b).any())


def pair_stats(golds, fs, fn, limit_q=PAIR_Q, max_g=PAIR_G):
    """Gold pairs of the first questions with two or more distinct golds: adjacent in the structural store, in the ner store, in either (either direction),
    and the share within two hops (adjacent or a common neighbour over both stores)."""
    tot = a_s = a_n = a_any = w2 = nq_used = 0
    for g in golds:
        g = np.unique(np.asarray(g, dtype=np.int64))
        if g.size < 2:
            continue
        nq_used += 1
        for a, b in itertools.combinations(g[:max_g].tolist(), 2):
            tot += 1
            s_adj = has_entry(fs, a, b) or has_entry(fs, b, a)
            n_adj = has_entry(fn, a, b) or has_entry(fn, b, a)
            a_s += int(s_adj)
            a_n += int(n_adj)
            if s_adj or n_adj:
                a_any += 1
                w2 += 1
                continue
            na = np.concatenate([np.asarray(f.col[int(f.indptr[a]):int(f.indptr[a + 1])]) for f in (fs, fn)])
            nb = np.concatenate([np.asarray(f.col[int(f.indptr[b]):int(f.indptr[b + 1])]) for f in (fs, fn)])
            w2 += int(np.intersect1d(na, nb).size > 0)
        if nq_used >= limit_q:
            break
    if tot == 0:
        return {"questions": 0, "pairs": 0}
    return {"questions": nq_used, "pairs": tot, "adjacent_structural": a_s / tot, "adjacent_ner": a_n / tot, "adjacent_any": a_any / tot, "within_two_hops": w2 / tot}


def gold_stats(golds, nl, indeg, nq):
    """Golds per question, and the gold nodes against all nodes: the share of nodes whose pooled row length (in-degree) is at most the gold's (near 1 = a hub),
    the gold's row length against the mean, the share of gold nodes with no row."""
    srt, srt_in = np.sort(nl), np.sort(indeg)
    cnt, multi, allg = [], 0, []
    for q in range(nq):
        g = np.unique(np.asarray(golds[q], dtype=np.int64))
        g = g[(g >= 0) & (g < nl.size)]
        cnt.append(g.size)
        multi += int(g.size >= 2)
        if g.size:
            allg.append(g)
    gg = np.concatenate(allg) if allg else np.empty(0, dtype=np.int64)
    rr = np.searchsorted(srt, nl[gg], side="right") / float(nl.size) if gg.size else np.empty(0)
    ri = np.searchsorted(srt_in, indeg[gg], side="right") / float(nl.size) if gg.size else np.empty(0)
    mean_nl = float(nl.mean()) if nl.size else 0.0
    return {"questions": int(nq), "golds_per_question": float(np.mean(cnt)), "golds_median": float(np.median(cnt)), "max_golds": int(max(cnt)) if cnt else 0,
            "share_questions_with_2plus_golds": multi / float(nq), "gold_nodes": int(gg.size),
            "gold_row_rank_mean": float(rr.mean()) if rr.size else float("nan"), "gold_row_rank_median": float(np.median(rr)) if rr.size else float("nan"),
            "gold_in_rank_mean": float(ri.mean()) if ri.size else float("nan"),
            "gold_row_ratio": float(nl[gg].mean() / mean_nl) if gg.size and mean_nl > 0 else float("nan"),
            "gold_empty_row_share": float((nl[gg] == 0).mean()) if gg.size else float("nan")}


def dense_stats(dense, golds, plen):
    """The dense first stage against the golds: the share of golds at rank at most 5, 20, 50, 200 and the list's depth, the share of questions with every gold
    in the top 200, the top-1 precision, the share of the five seeds that are golds, the seeds' row length against the mean row length."""
    dense = np.asarray(dense, dtype=np.int64)
    nq, depth = dense.shape
    cuts = (5, 20, 50, 200, depth)
    hit, ng, all200, p1, seedg = np.zeros(len(cuts)), 0, 0, 0, 0.0
    for q in range(nq):
        g = np.unique(np.asarray(golds[q], dtype=np.int64))
        pos = np.flatnonzero(np.isin(dense[q], g))
        ng += g.size
        for k, c in enumerate(cuts):
            hit[k] += int((pos < c).sum())
        all200 += int((pos < 200).sum() == g.size)
        p1 += int(dense[q, 0] in set(g.tolist()))
        seedg += float(np.isin(dense[q, :5], g).mean())
    mean_pl = float(plen.mean()) if plen.size else 0.0
    seed_len = float(plen[dense[:, :5].ravel()].mean())
    return {"depth": int(depth), "questions": int(nq), "rank_le_5": hit[0] / ng, "rank_le_20": hit[1] / ng, "rank_le_50": hit[2] / ng, "rank_le_200": hit[3] / ng,
            "rank_le_depth": hit[4] / ng, "questions_all_in_200": all200 / nq, "precision_at_1": p1 / nq, "seed_gold_share": seedg / nq,
            "seed_row_ratio": seed_len / mean_pl if mean_pl > 0 else float("nan")}


def text_pass(w, n, gold_nodes):
    """Words and characters per node (line order), and the tokens of the gold nodes' texts (tokens: lower-case letters and digits, length at least 4)."""
    words, chars, gs, gold_tok, i = np.zeros(n, np.int32), np.zeros(n, np.int32), set(int(x) for x in gold_nodes), {}, -1
    for i, (_nid, text) in enumerate(w.iter_nodes()):
        t = text or ""
        words[i], chars[i] = len(t.split()), len(t)
        if i in gs:
            gold_tok[i] = set(TOKEN.findall(t.lower()))
    if i + 1 != n:
        stop(f"{n} nodes expected, {i + 1} read")
    return words, chars, gold_tok


def text_stats(words, chars):
    w = words.astype(np.float64)
    return {"words_mean": float(w.mean()), "words_median": float(np.median(w)), "words_p90": float(np.percentile(w, 90)), "words_p99": float(np.percentile(w, 99)), "words_max": int(w.max()),
            "share_up_to_3_words": float((w <= 3).mean()), "chars_mean": float(chars.mean())}


def question_stats(qids, golds, qtext, gold_tok, words):
    """Words per question; the words of the gold nodes; the lexical cover: per question the share of its distinct tokens that occur in some gold's text (mean over the questions)."""
    qw, cover, gw, found = [], [], [], 0
    for q, qid in enumerate(qids):
        t = qtext.get(qid)
        if t is None:
            continue
        found += 1
        qw.append(len(t.split()))
        qt = set(TOKEN.findall(t.lower()))
        g = np.unique(np.asarray(golds[q], dtype=np.int64))
        gw.extend(words[g].tolist())
        if qt:
            gt = set().union(*[gold_tok.get(int(x), set()) for x in g])
            cover.append(len(qt & gt) / len(qt))
    return {"questions_with_text": found, "words_per_question": float(np.mean(qw)) if qw else float("nan"),
            "gold_words_mean": float(np.mean(gw)) if gw else float("nan"), "lexical_cover": float(np.mean(cover)) if cover else float("nan")}


def cmd_collect(a):
    import zstk2 as K2
    import zworld as W
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    n, nq = int(d.n), int(src.nq)
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    w = W.load(K2.KBS[name] if name in KBS else name)
    t0 = time.time()
    nl = store_lengths(d, pool_f)
    ind = in_degree(d, pool_f, n)
    rec = {"stage": "GST1 collect", "declared_in": DOC, "set": name, "utc": utc(), "nodes": n, "questions": nq}
    rec["stores"] = {"pool": degree_stats(nl, ind)}
    for f in ("structural", "ner"):
        rec["stores"][f] = degree_stats(store_lengths(d, [f]), in_degree(d, [f], n))
    rec["stores"]["knn_entries"] = int(np.asarray(d.fams["knn"].indptr)[-1])
    census = ((w.rec.get("graph") or {}).get("families") or {})
    rec["record"] = {f: {"n_edges": (census.get(f) or {}).get("n_edges"), "directed": (census.get(f) or {}).get("directed"),
                         "reverse_rows": ((census.get(f) or {}).get("storage_census") or {}).get("reverse_rows_present"),
                         "self_loops": ((census.get(f) or {}).get("storage_census") or {}).get("self_loops"),
                         "relation_vocabulary": len((census.get(f) or {}).get("relation_vocabulary") or [])} for f in ("structural", "ner")}
    ef = w.edge_file("structural")
    rel = None
    if ef is not None:
        with np.load(ef) as z:
            rel = z["rel"] if "rel" in z.files else None
    rec["relations"] = relation_stats(rel) if rel is not None else None
    del rel
    rec["components"] = components([d.fams[f] for f in pool_f], n)
    ov = overlap(d.fams["structural"], d.fams["ner"], n)
    rec["overlap"] = None if ov is None else {"ner_in_structural": ov[0], "structural_in_ner": ov[1]}
    rec["gold"] = gold_stats(d.golds, nl, ind, nq)
    rec["pairs"] = pair_stats(d.golds, d.fams["structural"], d.fams["ner"])
    rec["dense"] = dense_stats(d.dense, d.golds, nl)
    gnodes = np.unique(np.concatenate([np.asarray(g, dtype=np.int64) for g in d.golds]))
    words, chars, gold_tok = text_pass(w, n, gnodes)
    rec["text"] = text_stats(words, chars)
    qtext = {q["query_id"]: q["question"] for q in w.iter_queries(resolve=False)}
    rec["question_text"] = question_stats([str(x) for x in src.qids], d.golds, qtext, gold_tok, words)
    rec["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    wjson(OUT / f"stats_{name}.json", rec)
    p, g = rec["stores"]["pool"], rec["gold"]
    log(f"{name}: {n:,} nodes, {p['entries']:,} entries, mean row {p['mean']:.1f}, p99 {p['percentile_len']['p99']}, hub mass {100 * p['share_entries_over_50']:.1f}%, empty {100 * p['empty_nodes']:.1f}%, "
        f"{rec['text']['words_mean']:.1f} words per node; {nq:,} questions, {g['golds_per_question']:.2f} golds each, gold row rank {g['gold_row_rank_mean']:.2f}, {rec['seconds']:.0f} s")
    return 0


# ── PPR: a truncated personalised PageRank from the five dense seeds ───────────────────────────

def ppr_scores(seeds, fams, plen, alpha=PPR_A, steps=PPR_T, cap=PPR_CAP):
    """Truncated personalised PageRank over the pooled stores: x0 uniform on the seeds, x_{t+1}(v) = sum over u of x_t(u) * (entries u->v) / plen(u), score = sum over
    t = 0..steps of alpha * (1 - alpha)^t * x_t. Returns (sorted nodes, scores, cut), cut = a step would gather more than `cap` entries (the steps done are kept)."""
    xn = np.unique(np.asarray(seeds, dtype=np.int64))
    xm = np.full(xn.size, 1.0 / xn.size)
    nodes, mass, coef, cut = [xn], [alpha * xm], alpha, False
    for _t in range(steps):
        coef *= 1.0 - alpha
        lens = [(np.asarray(f.indptr)[xn].astype(np.int64), np.asarray(f.indptr)[xn + 1].astype(np.int64)) for f in fams]
        if sum(int((e - s).sum()) for s, e in lens) > cap:
            cut = True
            break
        cols, ms = [], []
        share = xm / np.maximum(plen[xn], 1)
        for f, (st, en) in zip(fams, lens):
            ln = en - st
            tot = int(ln.sum())
            if tot == 0:
                continue
            off = np.cumsum(ln) - ln
            idx = np.arange(tot, dtype=np.int64) - np.repeat(off, ln) + np.repeat(st, ln)
            cols.append(np.asarray(f.col)[idx].astype(np.int64))
            ms.append(np.repeat(share, ln))
        if not cols:
            break
        u, inv = np.unique(np.concatenate(cols), return_inverse=True)
        xn, xm = u, np.bincount(inv, weights=np.concatenate(ms), minlength=u.size)
        nodes.append(xn)
        mass.append(coef * xm)
    u, inv = np.unique(np.concatenate(nodes), return_inverse=True)
    return u, np.bincount(inv, weights=np.concatenate(mass), minlength=u.size), cut


def gold_places(u, s, golds):
    """1-based place of each gold among the scored nodes (by score, ties to the lower node id); 0 = not scored."""
    out = []
    for g in golds:
        k = int(np.searchsorted(u, g))
        if k >= u.size or u[k] != g:
            out.append(0)
            continue
        out.append(int(np.count_nonzero(s > s[k]) + np.count_nonzero((s == s[k]) & (u < g))) + 1)
    return out


def cmd_ppr(a):
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    fams = [d.fams[f] for f in pool_f]
    plen = store_lengths(d, pool_f)
    lo, hi = crange(order[0], src.nq)
    t0 = time.time()
    ng = p200 = p2000 = d200 = u200_2000 = unsc = cutq = 0
    for q in range(lo, hi):
        g = np.unique(np.asarray(d.golds[q], dtype=np.int64))
        dn = np.asarray(d.dense[q], dtype=np.int64)
        u, s, cut = ppr_scores(dn[:U1.SEEDS], fams, plen)
        pl = np.asarray(gold_places(u, s, g))
        ind = np.isin(g, dn[:U1.HEAD])
        ng += g.size
        p200 += int(((pl > 0) & (pl <= 200)).sum())
        p2000 += int(((pl > 0) & (pl <= 2000)).sum())
        d200 += int(ind.sum())
        u200_2000 += int((ind | ((pl > 0) & (pl <= 2000))).sum())
        unsc += int((pl == 0).sum())
        cutq += int(cut)
    rec = {"stage": "GST1 ppr", "declared_in": DOC, "set": name, "utc": utc(), "chunk": int(order[0]), "questions": hi - lo, "golds": int(ng), "alpha": PPR_A, "steps": PPR_T, "cap": PPR_CAP,
           "ppr_top200": p200 / ng, "ppr_top2000": p2000 / ng, "dense_top200": d200 / ng, "union_dense200_ppr2000": u200_2000 / ng, "not_scored": unsc / ng, "cut_questions": cutq,
           "seconds": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    wjson(OUT / f"ppr_{name}.json", rec)
    log(f"{name}: PPR over {hi - lo} questions: top200 {100 * rec['ppr_top200']:.1f}, top2000 {100 * rec['ppr_top2000']:.1f}, dense top200 {100 * rec['dense_top200']:.1f}, "
        f"union {100 * rec['union_dense200_ppr2000']:.1f}, not scored {100 * rec['not_scored']:.1f}, cut {cutq}, {rec['seconds']:.0f} s")
    return 0


# ── features, buckets, rank correlations ───────────────────────────────────────────────────

def lg(x):
    return float(np.log10(max(float(x), 1e-9)))


def nan_if(x, v):
    return float("nan") if x != x else v


def flat(st, read, ppr):
    """Every scalar statistic of one set, by name. A prefix says the group: N nodes, T text, Q questions, G graph, QG golds in the graph, D dense first stage, R reach (UNI1), P ppr."""
    f = {"N_nodes_log10": lg(st["nodes"]), "N_questions_log10": lg(st["questions"])}
    t = st["text"]
    f.update({"T_words_mean_log10": lg(t["words_mean"]), "T_words_median_log10": lg(t["words_median"]), "T_words_p90_log10": lg(t["words_p90"]), "T_words_p99_log10": lg(t["words_p99"]),
              "T_short_nodes": t["share_up_to_3_words"], "T_chars_mean_log10": lg(t["chars_mean"])})
    q, g = st["question_text"], st["gold"]
    f.update({"Q_words_per_question": q["words_per_question"], "Q_gold_words_log10": nan_if(q["gold_words_mean"], lg(q["gold_words_mean"])),
              "Q_lexical_cover": q["lexical_cover"], "Q_golds_mean": g["golds_per_question"], "Q_golds_max": float(g["max_golds"]), "Q_multi_gold": g["share_questions_with_2plus_golds"]})
    for key, nm in (("pool", "pool"), ("structural", "struct"), ("ner", "ner")):
        s = st["stores"][key]
        f.update({f"G_{nm}_entries_log10": lg(s["entries"] + 1), f"G_{nm}_mean_degree_log10": lg(s["mean_degree"] + 1e-6), f"G_{nm}_density_log10": lg(s["density"] + 1e-12),
                  f"G_{nm}_empty": s["empty_nodes"], f"G_{nm}_row_mean_log10": lg(s["mean"] + 1e-6), f"G_{nm}_p99_log10": lg(s["percentile_len"]["p99"] + 1e-6),
                  f"G_{nm}_max_log10": lg(s["max"] + 1), f"G_{nm}_hub25": s["share_entries_over_25"], f"G_{nm}_hub50": s["share_entries_over_50"], f"G_{nm}_gini": s["gini"],
                  f"G_{nm}_in_max_log10": lg(s["in_max"] + 1), f"G_{nm}_in_top1pct": s["in_top1pct_share"], f"G_{nm}_inout_corr": s["inout_corr"]})
    rc = st["record"]["structural"]
    ne = rc["n_edges"] or 0
    f["G_struct_directed"] = float(bool(rc["directed"])) if rc["directed"] is not None else float("nan")
    f["G_struct_reverse_share"] = (rc["reverse_rows"] or 0) / ne if ne else float("nan")
    f["G_struct_selfloop_share"] = (rc["self_loops"] or 0) / ne if ne else float("nan")
    rl = st["relations"]
    f["G_struct_rel_in_use_log10"] = lg(rl["in_use"]) if rl and rl["in_use"] else float("nan")
    f["G_struct_rel_top_share"] = rl["top_share"] if rl else float("nan")
    f["G_struct_rel_entropy"] = rl["entropy_bits"] if rl else float("nan")
    cp, ov = st["components"], st["overlap"]
    f["G_comp_count_log10"] = lg(cp["count"]) if cp else float("nan")
    f["G_comp_largest"] = cp["largest_share"] if cp else float("nan")
    f["G_comp_isolated"] = cp["isolated_share"] if cp else float("nan")
    f["G_overlap_ner_in_struct"] = ov["ner_in_structural"] if ov else float("nan")
    f["G_overlap_struct_in_ner"] = ov["structural_in_ner"] if ov else float("nan")
    f.update({"QG_gold_row_rank": g["gold_row_rank_mean"], "QG_gold_in_rank": g["gold_in_rank_mean"], "QG_gold_row_ratio_log10": nan_if(g["gold_row_ratio"], lg(g["gold_row_ratio"])),
              "QG_gold_empty_row": g["gold_empty_row_share"]})
    pr = st["pairs"]
    for k, nm in (("adjacent_structural", "pair_adj_struct"), ("adjacent_ner", "pair_adj_ner"), ("adjacent_any", "pair_adj_any"), ("within_two_hops", "pair_within2")):
        f[f"QG_{nm}"] = pr.get(k, float("nan"))
    de = st["dense"]
    f.update({"D_rank5": de["rank_le_5"], "D_rank20": de["rank_le_20"], "D_rank50": de["rank_le_50"], "D_rank200": de["rank_le_200"], "D_rank_depth": de["rank_le_depth"],
              "D_all_in_200": de["questions_all_in_200"], "D_p1": de["precision_at_1"], "D_seed_gold": de["seed_gold_share"], "D_seed_row_ratio_log10": nan_if(de["seed_row_ratio"], lg(de["seed_row_ratio"]))})
    rh = ((read or {}).get("reach") or {}).get("dev")
    if rh:
        f["R_head"] = rh["head"]
        for H in (1, 2, 3):
            f[f"R_within{H}"] = rh.get(f"golds_within_{H}", float("nan"))
        f["R_not_reached"] = rh["not_reached"]
    if ppr:
        f.update({"P_ppr200": ppr["ppr_top200"], "P_ppr2000": ppr["ppr_top2000"], "P_dense200": ppr["dense_top200"], "P_union": ppr["union_dense200_ppr2000"], "P_not_scored": ppr["not_scored"]})
    return f


def graph_only(names):
    """The statistics a graph has before any question: nodes, text and graph (the groups N_nodes, T and G)."""
    return [k for k in names if k == "N_nodes_log10" or k.startswith("T_") or k.startswith("G_")]


def standardise(X):
    X = np.asarray(X, dtype=float)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    keep = sd > 1e-12
    Z = np.zeros_like(X)
    Z[:, keep] = (X[:, keep] - mu[keep]) / sd[keep]
    return Z, keep


def ward_cuts(Z, ks=(2, 3, 4)):
    from scipy.cluster.hierarchy import fcluster, linkage
    L = linkage(Z, method="ward")
    cuts = {}
    for k in ks:
        lab = fcluster(L, t=k, criterion="maxclust")
        mp = {}
        for v in lab:
            if v not in mp:
                mp[v] = len(mp) + 1
        cuts[k] = [mp[v] for v in lab]
    return cuts, [float(h) for h in L[:, 2]]


def cluster_view(names, F, feats):
    """Ward on the standardised features `feats` of the sets (a feature missing on any set is dropped and listed)."""
    ok = [k for k in feats if all(k in F[s] and F[s][k] == F[s][k] for s in names)]
    X = np.asarray([[F[s][k] for k in ok] for s in names], dtype=float)
    Z, keep = standardise(X)
    use = [k for k, kp in zip(ok, keep) if kp]
    dup = {}                                  # a column equal to an earlier one on every set carries the same information twice: the first (by name order) is kept
    for k in sorted(use):
        for j in dup.get("_kept", []):
            if np.allclose(X[:, ok.index(k)], X[:, ok.index(j)], rtol=0, atol=1e-9):
                dup[k] = j
                break
        else:
            dup.setdefault("_kept", []).append(k)
    use = [k for k in use if k not in dup]
    Zu = Z[:, [ok.index(k) for k in use]]
    cuts, hts = ward_cuts(Zu)
    dup.pop("_kept", None)
    return {"features_used": use, "dropped": [k for k in feats if k not in use and k not in dup], "duplicates": dup,
            "cuts": {str(k): dict(zip(names, v)) for k, v in cuts.items()}, "merge_heights": hts}


def spearman(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    m = (x == x) & (y == y)
    if m.sum() < 8 or np.unique(x[m]).size < 3 or np.unique(y[m]).size < 3:
        return None
    r = spearmanr(x[m], y[m])
    return {"rho": float(r.statistic), "p_uncorrected": float(r.pvalue), "sets": int(m.sum())}


def cmd_buckets(_a):
    names, F, miss = [], {}, []
    for s in SETS:
        sp, rp = OUT / f"stats_{s}.json", U1.OUT / f"read_{s}.json"
        if not sp.is_file() or not rp.is_file():
            miss.append(f"{s}: " + ("no stats file" if not sp.is_file() else "no UNI1 read file"))
            continue
        pp = OUT / f"ppr_{s}.json"
        f = flat(rjson(sp), rjson(rp), rjson(pp) if pp.is_file() else None)
        if "R_within2" not in f or f["R_within2"] != f["R_within2"]:
            miss.append(f"{s}: no reach figures (G-G0)")
            continue
        names.append(s)
        F[s] = f
    if miss:
        stop("G-G0 failed: " + "; ".join(miss))
    gates = {"G-G2": {}, "G-G4": {}}
    for s in names:
        st, u2 = rjson(OUT / f"stats_{s}.json"), OUT.parent / "uni2" / f"rowstats_{s}.json"
        if u2.is_file():
            fam = rjson(u2)["families"]
            gates["G-G2"][s] = all(fam[f]["rows"] == st["stores"][f]["rows"] and fam[f]["entries"] == st["stores"][f]["entries"] and fam[f]["percentile_len"] == st["stores"][f]["percentile_len"] for f in ("structural", "ner"))
        else:
            gates["G-G2"][s] = None
        gates["G-G4"][s] = abs(F[s]["D_rank200"] - F[s]["R_head"]) <= 0.03
    for g, v in gates.items():
        bad = [s for s, ok in v.items() if ok is False]
        log(f"{g}: " + ("PASS on all read sets" if not bad else "FAIL on " + ", ".join(bad)) + (f" (no UNI2 rowstats file: {', '.join(s for s, ok in v.items() if ok is None)})" if any(ok is None for ok in v.values()) else ""))
    allk = sorted(set.intersection(*[set(F[s]) for s in names]))
    rec = {"stage": "GST1 buckets", "declared_in": DOC, "utc": utc(), "sets": names, "gates": gates, "features": allk, "values": F,
           "core": cluster_view(names, F, list(CORE)), "graph_only": cluster_view(names, F, graph_only(allk)), "all": cluster_view(names, F, allk)}
    ch = U1.OUT / "choice.json"
    if ch.is_file():
        dev = rjson(ch)["dev"]
        rec["uni1_dev"] = {}
        for s in names:
            t = dev[s]
            best = max(t.items(), key=lambda kv: (kv[1]["ALL"], -kv[1]["mean_nodes"]))
            rec["uni1_dev"][s] = {"bfh3fu_ALL": t["bfh3fu"]["ALL"], "bfh3fu_nodes": t["bfh3fu"]["mean_nodes"], "bfh3fu_rl_minus_bfh3fu": t["bfh3fu_rl"]["ALL"] - t["bfh3fu"]["ALL"],
                                  "best_variant": best[0], "best_ALL": best[1]["ALL"]}
        ya = [rec["uni1_dev"][s]["bfh3fu_ALL"] for s in names]
        yb = [rec["uni1_dev"][s]["bfh3fu_rl_minus_bfh3fu"] for s in names]
        rec["spearman"] = {k: {"vs_bfh3fu_ALL": spearman([F[s].get(k, float("nan")) for s in names], ya), "vs_length_rule_effect": spearman([F[s].get(k, float("nan")) for s in names], yb)} for k in allk}
    wjson(OUT / "buckets.json", rec)
    for view in ("core", "graph_only", "all"):
        for k in (2, 3, 4):
            groups = {}
            for s, b in rec[view]["cuts"][str(k)].items():
                groups.setdefault(b, []).append(s)
            log(f"{view} k = {k}: " + " | ".join(f"{b}: " + ", ".join(v) for b, v in sorted(groups.items())))
    return 0


# ── self-test ─────────────────────────────────────────────────────────────────────────

class _C:
    def __init__(self, rows, n):
        ln = [len(r) for r in rows] + [0] * (n - len(rows))
        self.indptr = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64)
        self.col = np.asarray([c for r in rows for c in r], dtype=np.int32)


def cmd_selftest(_a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)
    nl = np.array([0, 1, 2, 3, 100, 0, 5])
    st = row_stats(nl)
    check(st["nodes"] == 7 and st["rows"] == 5 and st["entries"] == 111 and abs(st["empty_nodes"] - 2 / 7) < 1e-12, "row stats: counts and empty share")
    check(abs(st["share_entries_over_50"] - 100 / 111) < 1e-12 and abs(st["share_rows_over_50"] - 0.2) < 1e-12, "row stats: hub mass and hub row share")
    check(pct_idx(np.arange(1, 1001), 99) == 990 and pct_idx(np.arange(1, 1001), 99.9) == 999, "percentile length rounds as UNI2's")
    check(abs(gini(np.array([1, 1, 1, 1]))) < 1e-12 and abs(gini(np.array([0, 0, 0, 4])) - 0.75) < 1e-12, "gini: equal rows 0, one row holding all 0.75")
    A = _C([[1, 2], [2], [], [3]], 6)          # 0->1, 0->2, 1->2, 3->3; nodes 4 and 5 alone
    ln = np.diff(A.indptr).astype(np.int64)
    ind = np.bincount(A.col, minlength=6).astype(np.int64)
    ds = degree_stats(ln, ind)
    check(ds["entries"] == 4 and ds["in_max"] == 2 and abs(ds["density"] - 4 / 30.0) < 1e-12 and abs(ds["empty_nodes"] - 3 / 6) < 1e-12 and abs(ds["mean_degree"] - 4 / 6) < 1e-12, "degree stats: entries, in-degree, density, empty share")
    cp = components([A], 6)
    check(cp["count"] == 4 and abs(cp["largest_share"] - 0.5) < 1e-12 and abs(cp["isolated_share"] - 0.5) < 1e-12, "components: {0,1,2}, {3}, {4}, {5}")
    Bc = _C([[1], [2], [], []], 6)
    o = overlap(A, Bc, 6)
    check(abs(o[0] - 1.0) < 1e-12 and abs(o[1] - 0.5) < 1e-12, "overlap: both of B's entries are in A, two of A's four are in B")
    check(has_entry(A, 0, 2) and not has_entry(A, 2, 0), "has_entry reads one direction")
    P = pair_stats([np.array([0, 2]), np.array([1, 3]), np.array([4])], A, Bc)
    check(P["pairs"] == 2 and abs(P["adjacent_structural"] - 0.5) < 1e-12 and abs(P["adjacent_ner"]) < 1e-12 and abs(P["within_two_hops"] - 0.5) < 1e-12, "gold pairs: (0,2) adjacent, (1,3) not within two hops")
    rs = relation_stats(np.array([3, 3, 3, 5]))
    check(rs["in_use"] == 2 and abs(rs["top_share"] - 0.75) < 1e-12 and abs(rs["entropy_bits"] - (-(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25)))) < 1e-12, "relation types: in use, top share, entropy")
    gs = gold_stats([np.array([4, 4, 1]), np.array([0]), np.array([6, 2])], nl, np.array([0, 1, 2, 3, 4, 5, 6]), 3)
    check(abs(gs["golds_per_question"] - 5 / 3) < 1e-12 and gs["max_golds"] == 2 and abs(gs["share_questions_with_2plus_golds"] - 2 / 3) < 1e-12, "gold stats: distinct golds per question")
    exp = np.mean([3 / 7, 7 / 7, 2 / 7, 4 / 7, 6 / 7])
    check(abs(gs["gold_row_rank_mean"] - exp) < 1e-12 and abs(gs["gold_empty_row_share"] - 1 / 5) < 1e-12, "gold stats: the rank of a gold's row length among all nodes, the empty share")
    de = dense_stats(np.array([[2, 0, 1, 3], [1, 2, 3, 0]]), [np.array([0, 1]), np.array([4])], np.array([1, 1, 1, 1, 1]))
    check(abs(de["rank_le_5"] - 2 / 3) < 1e-12 and de["questions_all_in_200"] == 0.5 and abs(de["precision_at_1"]) < 1e-12, "dense stats: golds in the list, questions with every gold, top-1")
    path = _C([[1], [0, 2], [1, 3], [2, 4], [3]], 5)            # the path 0-1-2-3-4
    pl = np.diff(path.indptr).astype(np.int64)
    u, s, cut = ppr_scores(np.array([2]), [path], pl)
    M = np.zeros((5, 5))
    for i in range(5):
        for j in path.col[path.indptr[i]:path.indptr[i + 1]]:
            M[i, j] += 1.0 / pl[i]
    x, tot = np.zeros(5), np.zeros(5)
    x[2] = 1.0
    for t in range(4):
        tot += PPR_A * (1 - PPR_A) ** t * x
        x = x @ M
    check(not cut and np.allclose(s, tot[u]) and u.tolist() == [0, 1, 2, 3, 4], "ppr: matches the power series of the transition matrix")
    u2, s2, cut2 = ppr_scores(np.array([2]), [path], pl, cap=1)
    check(cut2 and u2.tolist() == [2], "ppr: the cap stops before the first step and keeps the seed")
    check(gold_places(u, s, [2, 1, 3, 0, 4]) == [1, 2, 3, 4, 5], "ppr: places by score, the tie of 1 and 3 and of 0 and 4 to the lower id")
    check(gold_places(np.array([1, 5]), np.array([0.5, 0.5]), [5, 1, 3]) == [2, 1, 0], "gold places: ties to the lower id, 0 = not scored")
    qs = question_stats(["a", "b"], [np.array([0]), np.array([1])], {"a": "Paris hosts the Louvre museum", "b": "x"}, {0: {"paris", "louvre", "museum"}, 1: set()}, np.array([3, 4]))
    check(abs(qs["lexical_cover"] - 0.75) < 1e-12 and abs(qs["words_per_question"] - 3.0) < 1e-12 and abs(qs["gold_words_mean"] - 3.5) < 1e-12, "question stats: cover (3 of 4 tokens), words")
    X = np.array([[1.0, 0.0, 5.0], [1.1, 0.1, 5.0], [8.0, 7.0, 5.0], [8.2, 7.1, 5.0]])
    Z, keep = standardise(X)
    check(keep.tolist() == [True, True, False] and abs(Z[:, 0].mean()) < 1e-12, "standardise: a feature without spread is dropped")
    cuts, h = ward_cuts(Z[:, keep], ks=(2,))
    check(cuts[2] == [1, 1, 2, 2], "ward: two clear groups, labels by first appearance")
    Fd = {s: {"x": v, "y": v, "z": w, "c": 1.0, "n": float("nan")} for s, v, w in zip("abcd", (1.0, 1.1, 8.0, 8.2), (0.0, 0.2, 7.0, 7.1))}
    cv = cluster_view(list("abcd"), Fd, ["x", "y", "z", "c", "n"])
    check(cv["features_used"] == ["x", "z"] and cv["duplicates"] == {"y": "x"} and sorted(cv["dropped"]) == ["c", "n"] and cv["cuts"]["2"] == {"a": 1, "b": 1, "c": 2, "d": 2},
          "cluster view: a duplicate column is listed and not counted twice, a constant and a missing one are dropped")
    r = spearman(list(range(10)), [v * 2 for v in range(10)])
    check(r is not None and abs(r["rho"] - 1.0) < 1e-12 and spearman(list(range(10)), [1] * 10) is None, "spearman: monotone = 1, a constant = none")
    check(len(SETS) == 10 and len(set(CORE)) == 9, "ten sets, nine core features")
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("buckets")
    for c in ("collect", "ppr"):
        p = sub.add_parser(c)
        p.add_argument("--ds", choices=tuple(s for s in SETS if s not in KBS))
        p.add_argument("--kb", choices=KBS)
        p.add_argument("--host", action="store_true")
    a = ap.parse_args()
    if a.cmd in ("collect", "ppr") and bool(a.ds) == bool(a.kb):
        stop("give exactly one of --ds and --kb")
    return {"selftest": cmd_selftest, "buckets": cmd_buckets, "collect": cmd_collect, "ppr": cmd_ppr}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
