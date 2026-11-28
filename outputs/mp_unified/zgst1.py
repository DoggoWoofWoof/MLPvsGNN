"""GST1 (docs/GST1_GRAPH_BUCKETS.md): graph statistics of the ten datasets and the buckets they fall into. Descriptive; no walk is run.

    python -E -P -B outputs/mp_unified/zgst1.py selftest
    python -E -P -B outputs/mp_unified/zgst1.py collect --ds D | --kb K [--host]     # outputs/gst1/stats_<set>.json
    python -E -P -B outputs/mp_unified/zgst1.py buckets                                # outputs/gst1/buckets.json, from the ten stats files and UNI1's read files

Run from the workspace root. Imports zbrg1, zdrp1, zpl5g, zuni1 (none edited). No branch names a dataset: the ten names come from UNI1's tuples.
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
FEATURES = ("F1_nodes_log10", "F2_mean_row_log10", "F3_p99_row_log10", "F4_hub_mass", "F5_empty_nodes", "F6_golds_per_question", "F7_gold_row_rank", "F8_head_share", "F9_near_share")


def pooled_node_lengths(d):
    """Per node: the sum of its row lengths over the stores of the regime FULL (each store once)."""
    h1, h2 = Z5.REG3["FULL"]
    tot = None
    for f in sorted(set(h1) | set(h2)):
        ln = np.diff(np.asarray(d.fams[f].indptr)).astype(np.int64)
        tot = ln if tot is None else tot + ln
    return tot


def U1_pct(lens, p):
    x = np.sort(np.asarray(lens, dtype=np.int64))
    if x.size == 0:
        return 0
    k = int(np.ceil(p * x.size / 100.0 - 1e-9)) - 1
    return int(x[min(max(k, 0), x.size - 1)])


def row_stats(nl):
    """Statistics of the non-empty pooled rows from the per-node pooled lengths."""
    n = int(nl.size)
    ne = nl[nl > 0]
    tot = int(ne.sum())
    out = {"nodes": n, "rows": int(ne.size), "entries": tot, "empty_nodes": float((nl == 0).mean()), "max": int(ne.max()) if ne.size else 0,
           "mean": float(ne.mean()) if ne.size else 0.0,
           "percentile_len": {f"p{p:g}": U1_pct(ne, p) for p in (50, 90, 95, 99, 99.9)}}
    for t in (25, HUB):
        out[f"share_rows_over_{t}"] = float((ne > t).mean()) if ne.size else 0.0
        out[f"share_entries_over_{t}"] = float(ne[ne > t].sum() / tot) if tot else 0.0
    return out


def gold_stats(golds, nl, nq):
    """Golds per question and the rank of the gold nodes' pooled row length among all nodes (share of nodes with a row at most as long)."""
    srt = np.sort(nl)
    cnt, ranks, multi = [], [], 0
    for q in range(nq):
        g = np.unique(np.asarray(golds[q], dtype=np.int64))
        g = g[(g >= 0) & (g < nl.size)]
        cnt.append(g.size)
        multi += int(g.size >= 2)
        if g.size:
            ranks.append(np.searchsorted(srt, nl[g], side="right") / float(nl.size))
    r = np.concatenate(ranks) if ranks else np.empty(0)
    return {"questions": int(nq), "golds_per_question": float(np.mean(cnt)), "share_questions_with_2plus_golds": multi / float(nq), "max_golds": int(max(cnt)) if cnt else 0,
            "gold_row_rank_mean": float(r.mean()) if r.size else float("nan"), "gold_row_rank_median": float(np.median(r)) if r.size else float("nan"),
            "gold_nodes": int(r.size)}


def cmd_collect(a):
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    nl = pooled_node_lengths(d)
    rec = {"stage": "GST1 collect", "declared_in": DOC, "set": name, "utc": utc(), "pooled": row_stats(nl), "gold": gold_stats(d.golds, nl, int(src.nq))}
    h1, h2 = Z5.REG3["FULL"]
    rec["stores"] = {f: row_stats(np.diff(np.asarray(d.fams[f].indptr)).astype(np.int64)) for f in sorted(set(h1) | set(h2))}
    OUT.mkdir(parents=True, exist_ok=True)
    wjson(OUT / f"stats_{name}.json", rec)
    p, g = rec["pooled"], rec["gold"]
    log(f"{name}: {p['nodes']:,} nodes, {p['entries']:,} entries, mean row {p['mean']:.1f}, p99 {p['percentile_len']['p99']}, hub mass {100 * p['share_entries_over_50']:.1f}%, empty {100 * p['empty_nodes']:.1f}%; "
        f"{g['questions']:,} questions, {g['golds_per_question']:.2f} golds each, gold row rank {g['gold_row_rank_mean']:.2f}")
    return 0


def features(stats, uni1_read):
    """The nine features of one set, from its stats file and UNI1's read file (development reach block)."""
    p, g = stats["pooled"], stats["gold"]
    rch = (uni1_read or {}).get("reach", {}).get("dev")
    if rch is None:
        return None
    return [float(np.log10(p["nodes"])), float(np.log10(p["mean"])), float(np.log10(max(p["percentile_len"]["p99"], 1))), p["share_entries_over_50"], p["empty_nodes"],
            g["golds_per_question"], g["gold_row_rank_mean"], rch["head"], rch["golds_within_2"] if "golds_within_2" in rch else float("nan")]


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
        # relabel: bucket 1 holds the first set in the order of the sets, then the next new one, so the labels do not depend on scipy's numbering
        seen, mp = [], {}
        for v in lab:
            if v not in mp:
                mp[v] = len(mp) + 1
        cuts[k] = [mp[v] for v in lab]
    return cuts, [float(h) for h in L[:, 2]]


def cmd_buckets(_a):
    names, X, miss = [], [], []
    for s in SETS:
        sp, rp = OUT / f"stats_{s}.json", U1.OUT / f"read_{s}.json"
        if not sp.is_file() or not rp.is_file():
            miss.append(f"{s}: " + ("no stats file" if not sp.is_file() else "no UNI1 read file"))
            continue
        f = features(rjson(sp), rjson(rp))
        if f is None or any(np.isnan(f)):
            miss.append(f"{s}: no reach figures (G-G0)")
            continue
        names.append(s)
        X.append(f)
    if miss:
        stop("G-G0 failed: " + "; ".join(miss))
    X = np.asarray(X)
    Z, keep = standardise(X)
    cuts, heights = ward_cuts(Z[:, keep])
    rec = {"stage": "GST1 buckets", "declared_in": DOC, "utc": utc(), "sets": names, "features": list(FEATURES), "dropped_features": [FEATURES[i] for i in range(len(FEATURES)) if not keep[i]],
           "raw": {s: dict(zip(FEATURES, map(float, X[i]))) for i, s in enumerate(names)}, "z": {s: dict(zip(FEATURES, map(float, Z[i]))) for i, s in enumerate(names)},
           "cuts": {str(k): dict(zip(names, v)) for k, v in cuts.items()}, "merge_heights": heights}
    prim = cuts[3]
    rec["centre_distance"] = {}
    for b in sorted(set(prim)):
        idx = [i for i, v in enumerate(prim) if v == b]
        c = Z[idx][:, keep].mean(axis=0)
        for i in idx:
            rec["centre_distance"][names[i]] = float(np.sqrt(((Z[i, keep] - c) ** 2).sum() / max(keep.sum(), 1)))
    # description joined from UNI1
    ch = U1.OUT / "choice.json"
    if ch.is_file():
        dev = rjson(ch)["dev"]
        rec["uni1_dev"] = {}
        for s in names:
            t = dev[s]
            best = max(t.items(), key=lambda kv: (kv[1]["ALL"], -kv[1]["mean_nodes"]))
            rec["uni1_dev"][s] = {"bfh3fu_ALL": t["bfh3fu"]["ALL"], "bfh3fu_nodes": t["bfh3fu"]["mean_nodes"], "bfh3fu_rl_minus_bfh3fu": t["bfh3fu_rl"]["ALL"] - t["bfh3fu"]["ALL"], "best_variant": best[0], "best_ALL": best[1]["ALL"]}
    wjson(OUT / "buckets.json", rec)
    for k in (2, 3, 4):
        groups = {}
        for s, b in zip(names, cuts[k]):
            groups.setdefault(b, []).append(s)
        log(f"k = {k}: " + " | ".join(f"{b}: " + ", ".join(v) for b, v in sorted(groups.items())))
    log("merge heights " + ", ".join(f"{h:.2f}" for h in heights))
    return 0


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
    check(U1_pct(np.arange(1, 1001), 99) == 990 and U1_pct(np.arange(1, 1001), 99.9) == 999, "percentile length rounds as UNI2's")
    gs = gold_stats([np.array([4, 4, 1]), np.array([0]), np.array([6, 2])], nl, 3)
    check(abs(gs["golds_per_question"] - (2 + 1 + 2) / 3) < 1e-12 and gs["max_golds"] == 2 and abs(gs["share_questions_with_2plus_golds"] - 2 / 3) < 1e-12, "gold stats: distinct golds per question")
    # node 4 has length 100: rank 7/7 = 1; node 1: rank (<=1) = 3/7 (two empty nodes + itself); node 0: 2/7; node 6: 5 -> 6/7; node 2: 2 -> 4/7
    exp = np.mean([7 / 7, 3 / 7, 2 / 7, 6 / 7, 4 / 7])
    check(abs(gs["gold_row_rank_mean"] - exp) < 1e-12, "gold stats: the rank of a gold's row length among all nodes")
    X = np.array([[1.0, 0.0, 5.0], [1.1, 0.1, 5.0], [8.0, 7.0, 5.0], [8.2, 7.1, 5.0]])
    Z, keep = standardise(X)
    check(keep.tolist() == [True, True, False] and abs(Z[:, 0].mean()) < 1e-12, "standardise: a feature without spread is dropped")
    cuts, h = ward_cuts(Z[:, keep], ks=(2,))
    check(cuts[2] == [1, 1, 2, 2], "ward: two clear groups, labels by first appearance")
    check(len(SETS) == 10 and len(FEATURES) == 9, "ten sets, nine features")
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("buckets")
    p = sub.add_parser("collect")
    p.add_argument("--ds", choices=tuple(s for s in SETS if s not in KBS))
    p.add_argument("--kb", choices=KBS)
    p.add_argument("--host", action="store_true")
    a = ap.parse_args()
    if a.cmd == "collect" and bool(a.ds) == bool(a.kb):
        stop("give exactly one of --ds and --kb")
    return {"selftest": cmd_selftest, "buckets": cmd_buckets, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
