"""LRN1 (docs/LRN1_JOINT_MODEL.md): the data layer and the reads the two families share. No model is defined here.

What it holds:
  - the tables of zlrn1b.py loaded per set and population (train = fit / train shards, select = select / dev shards, eval = the development chunks);
  - the row features both families read, built from a table row and the graph's row table alone (31 numbers) and the per-graph vector (EXH1's G view, 47 columns, its two question columns
    left out, standardised by the graphs a model is trained on);
  - the control arms' data: the label-shuffled arm's labels (permuted within a question and position band, the gold count and the weights of each band kept), the arm without the graph vector;
  - the reads: the golds a score puts inside its first K candidates (K = 5, 20, 2,500, 5,000, 10,000), ALL and FC/PR at those K per question; u7n's and the candidate ceilings from the table's own
    columns; the paired bootstrap (2,000 resamples) and the calls (ABOVE if the lower end of the paired interval is above +1.0 points, BELOW if the upper end is below -1.0, LEVEL otherwise).

    python -E -P -B outputs/mp_unified/zlrn1d.py selftest

Run from the workspace root.
"""
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
for _p in (ROOT / "scripts", ROOT / "src", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

DOC = "docs/LRN1_JOINT_MODEL.md"
OUT = Path(os.environ["LRN1_OUT"]) if os.environ.get("LRN1_OUT") else ROOT / "outputs" / "lrn1"
SETS = ("2wiki", "hotpotqa", "metaqa", "multihoprag", "musique", "squad", "webqsp", "prime", "mag", "amazon")   # EXH1's order (its taxonomy rows)
KBS = ("prime", "mag", "amazon")
KS = (5, 20, 2500, 5000, 10000)
DX = 31                                                                            # row features
DG = 47                                                                            # graph vector
DQN = 4                                                                            # question numbers
Q_COLS = ("Q_words_per_question", "D_seed_row_ratio_log10")                         # the G view's two question columns: left out
LOG65 = float(np.log(65536.0))
LOG10K = float(np.log(10001.0))
KINDS = {"train": ("fit_*.npz", "train_*.npz"), "select": ("select_*.npz", "dev_*.npz"), "eval": ("eval_c*.npz",)}
CHECK_G = {"musique": ("G_struct_rel_types_log10", 0.3010), "webqsp": ("G_struct_rel_types_log10", 3.8486), "prime": ("G_struct_rel_types_log10", 1.2788)}   # log10(1 + types): the row order is read, not assumed


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] zlrn1d: {msg}", flush=True)


def stop(msg):
    print(f"zlrn1d: STOP: {msg}", flush=True)
    raise SystemExit(2)


def module_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


# ── tables ───────────────────────────────────────────────────────────────────

def tab_files(name, kind, root=None):
    d = (Path(root) if root else OUT) / "t" / name
    out = []
    for pat in KINDS[kind]:
        out += sorted(d.glob(pat))
    return out


def load_tab(name, kind, root=None):
    """The set's shards of one kind concatenated: a dict of arrays with `off` (question offsets into the row arrays), or None when there is none."""
    fs = tab_files(name, kind, root)
    if not fs:
        return None
    parts = []
    for p in fs:
        z = np.load(p, allow_pickle=False)
        try:
            parts.append({k: z[k] for k in z.files})
        finally:
            z.close()
    cat = np.concatenate
    t = {k: cat([p[k] for p in parts]) for k in ("qid", "ids", "pos", "rk", "cos", "lab", "w", "bneg", "ng", "cov", "qvec", "qnum", "pool_u7n")}
    sizes = cat([np.diff(p["off"]) for p in parts])
    t["off"] = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    t["set"] = name
    t["kind"] = kind
    t["files"] = [p.name for p in fs]
    return t


def graph_matrix(root=None):
    """(columns, {set: raw row}) from EXH1's taxonomy: the G view without its two question columns. The row order is read against known values."""
    p = ROOT / "outputs" / "exh1" / "taxonomy.json"
    tx = json.loads(p.read_text(encoding="utf-8"))["taxonomy"]
    cols = list(tx["columns"]["G"])
    vals = np.asarray(tx["values"]["G"], dtype=np.float64)
    if vals.shape != (len(SETS), len(cols)):
        stop(f"the G view is {vals.shape}, expected {(len(SETS), len(cols))}")
    for s, (c, v) in CHECK_G.items():
        if abs(vals[SETS.index(s), cols.index(c)] - v) > 5e-3:
            stop(f"the taxonomy's row order is not SETS: {s} {c} = {vals[SETS.index(s), cols.index(c)]}, expected {v}")
    keep = [i for i, c in enumerate(cols) if c not in Q_COLS]
    if len(keep) != DG:
        stop(f"{len(keep)} graph columns, expected {DG}")
    return [cols[i] for i in keep], {s: vals[k, keep] for k, s in enumerate(SETS)}


def graph_vectors(train_sets, root=None):
    """{set: float32 [47]}: the raw columns standardised by the mean and the sd of the graphs the model is trained on (a constant column becomes 0)."""
    _cols, raw = graph_matrix(root)
    M = np.stack([raw[s] for s in train_sets])
    mu, sd = M.mean(axis=0), M.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return {s: ((raw[s] - mu) / sd).astype(np.float32) for s in SETS}


def rowfeat(name, root=None):
    return np.load((Path(root) if root else OUT) / "t" / name / "rowfeat.npy", mmap_mode="r")


ROW_SCALE = np.asarray([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 1.0], dtype=np.float32)   # zlrn1b.ROWCOLS: the logs and the entropy over 10, the share as it is


def features(tab, rf):
    """float16 [rows, 31]: 11 list ranks as log1p(rank)/log(65,536) (0 if absent), 11 presence flags, log position, cosine, 7 row-table numbers."""
    rk = tab["rk"].astype(np.float32)
    pres = (rk > 0).astype(np.float32)
    lr = np.where(rk > 0, np.log1p(rk) / LOG65, 0.0).astype(np.float32)
    pos = (np.log1p(tab["pos"].astype(np.float32)) / LOG10K)[:, None]
    cos = tab["cos"].astype(np.float32)[:, None]
    rows = np.asarray(rf[tab["ids"].astype(np.int64)], dtype=np.float32) * ROW_SCALE
    return np.concatenate([lr, pres, pos, cos, rows], axis=1).astype(np.float16)


def qnumbers(tab):
    """float32 [questions, 4]: top-1 and top-5 mean cosine, log walk size over 12, log fused size over 10."""
    q = tab["qnum"].astype(np.float32).copy()
    q[:, 2] /= 12.0
    q[:, 3] /= 10.0
    return q


# ── the control arms ─────────────────────────────────────────────────────────

BANDS = (0, 25, 100, 500, 2500, 5000, 10000)


def shuffled_labels(tab, seed):
    """The label-shuffled arm: within each question and position band the labels of the kept rows are permuted (the gold count of every band kept), and the weights follow the new
    labels (a gold's is 1; a non-gold's is its band's non-gold count over the number of non-golds kept). Returns (lab, w)."""
    rng = np.random.default_rng([int(seed), 7919])
    lab, w = tab["lab"].copy(), tab["w"].copy()
    off, pos = tab["off"], tab["pos"].astype(np.int64)
    band = np.searchsorted(np.asarray(BANDS[1:], dtype=np.int64), pos, side="right")
    for q in range(off.size - 1):
        a, b = int(off[q]), int(off[q + 1])
        for k in range(len(BANDS) - 1):
            idx = np.flatnonzero(band[a:b] == k) + a
            if idx.size < 2:
                continue
            perm = rng.permutation(idx.size)
            nl = lab[idx][perm]
            ng_kept = int((nl == 0).sum())
            lab[idx] = nl
            w[idx] = np.where(nl == 1, 1.0, float(tab["bneg"][q, k]) / max(ng_kept, 1)).astype(np.float32)
    return lab, w


# ── reads ────────────────────────────────────────────────────────────────────

def order_of(scores):
    """Indices from the best score down; ties go to the lower index (the lower position in the fused order)."""
    return np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")


def read_question(scores, lab, ng):
    """Per question: golds inside the first K of the score's order for K in KS. Returns int array [len(KS)]."""
    o = order_of(scores)
    hit = np.cumsum(np.asarray(lab, dtype=np.int64)[o])
    return np.asarray([int(hit[min(k, hit.size) - 1]) if hit.size else 0 for k in KS], dtype=np.int64)


def read_table(score_fn, tab, chunk=64):
    """Golds inside the first K for every question of a full table. score_fn(lo, hi) returns the scores of the rows of questions lo..hi (a flat array in table order)."""
    nq = tab["off"].size - 1
    out = np.zeros((nq, len(KS)), dtype=np.int64)
    for lo in range(0, nq, chunk):
        hi = min(lo + chunk, nq)
        s = score_fn(lo, hi)
        base = int(tab["off"][lo])
        for q in range(lo, hi):
            a, b = int(tab["off"][q]) - base, int(tab["off"][q + 1]) - base
            out[q] = read_question(s[a:b], tab["lab"][a + base:b + base], int(tab["ng"][q]))
    return out


def all_pr(hits, ng):
    """(ALL, PR) per K: ALL = share of questions with every gold inside; PR = mean share of the golds inside."""
    ng = np.maximum(np.asarray(ng, dtype=np.int64), 1)[:, None]
    return (hits >= ng).astype(np.float64), np.minimum(hits / ng, 1.0)


def ceilings(tab):
    """The table's own columns: u7n's pool and the first 2,500 / 5,000 / 10,000 candidates, as ALL flags per question."""
    ng = tab["ng"].astype(np.int64)
    return {"u7n": (tab["pool_u7n"].astype(np.int64) >= ng).astype(np.float64), "c2500": (tab["cov"][:, 0] >= ng).astype(np.float64),
            "c5000": (tab["cov"][:, 1] >= ng).astype(np.float64), "c10000": (tab["cov"][:, 2] >= ng).astype(np.float64)}


def paired_boot(d, n=2000, seed=0):
    """Mean of the paired differences d (per question, in points) and its 95% interval, by resampling the questions."""
    d = np.asarray(d, dtype=np.float64) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n, d.size))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def call_of(lo, hi):
    return "ABOVE" if lo > 1.0 else ("BELOW" if hi < -1.0 else "LEVEL")


def macro_boot(diffs, n=2000, seed=0):
    """The macro over sets of the paired difference: each set's questions resampled on their own. diffs: {set: per-question differences}. Returns (mean, lo, hi) in points."""
    rng = np.random.default_rng(seed)
    sets = list(diffs)
    ms = np.zeros((n, len(sets)))
    for k, s in enumerate(sets):
        d = np.asarray(diffs[s], dtype=np.float64) * 100.0
        idx = rng.integers(0, d.size, size=(n, d.size))
        ms[:, k] = d[idx].mean(axis=1)
    m = ms.mean(axis=1)
    pt = float(np.mean([np.asarray(diffs[s], dtype=np.float64).mean() * 100.0 for s in sets]))
    return pt, float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ── self-test ────────────────────────────────────────────────────────────────

def cmd_selftest():
    ok = [0]

    def check(c, msg):
        if not c:
            stop(f"selftest FAILED: {msg}")
        ok[0] += 1

    # order_of: ties go to the lower index
    check(order_of([1.0, 3.0, 3.0, 2.0]).tolist() == [1, 2, 3, 0], "order with ties")
    # read_question
    lab = np.asarray([0, 1, 0, 0, 1, 0])
    h = read_question(np.asarray([0.1, 0.9, 0.2, 0.3, 0.8, 0.0]), lab, 2)
    check(h.tolist() == [2, 2, 2, 2, 2], f"read_question {h.tolist()}")
    h = read_question(np.asarray([7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]), np.asarray([0, 1, 0, 0, 0, 0, 1]), 2)
    check(h.tolist() == [1, 2, 2, 2, 2], f"read_question {h.tolist()}")
    # all_pr
    a, p = all_pr(np.asarray([[1, 2], [0, 2]]), np.asarray([2, 2]))
    check(a.tolist() == [[0.0, 1.0], [0.0, 1.0]] and p.tolist() == [[0.5, 1.0], [0.0, 1.0]], "ALL and PR")
    # a synthetic two-question table for read_table, shuffled labels, features
    rng = np.random.default_rng(3)
    pos = np.concatenate([np.arange(0, 40), np.arange(0, 3)]).astype(np.int16)
    off = np.asarray([0, 40, 43], dtype=np.int64)
    lab0 = np.zeros(43, dtype=np.uint8)
    lab0[[2, 30, 41]] = 1
    w0 = np.where(lab0 == 1, 1.0, 1.0).astype(np.float32)
    tab = {"pos": pos, "off": off, "lab": lab0, "w": w0, "bneg": np.asarray([[24, 15, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0]], dtype=np.int64),
           "ng": np.asarray([2, 1]), "ids": np.arange(43, dtype=np.int32), "rk": rng.integers(0, 100, size=(43, 11)).astype(np.uint16), "cos": rng.random(43).astype(np.float16),
           "cov": np.asarray([[1, 2, 2], [1, 1, 1]]), "pool_u7n": np.asarray([1, 1])}
    tab["w"] = np.where(lab0 == 1, 1.0, np.where(np.arange(43) < 40, 1.0, 1.0)).astype(np.float32)
    sl, sw = shuffled_labels(tab, 0)
    band = np.searchsorted(np.asarray(BANDS[1:]), pos.astype(np.int64), side="right")
    for q in (0, 1):
        a, b = off[q], off[q + 1]
        for k in range(len(BANDS) - 1):
            m = band[a:b] == k
            check(int(sl[a:b][m].sum()) == int(lab0[a:b][m].sum()), f"shuffled labels keep each band's gold count (q{q} band {k})")
    check(not np.array_equal(sl, lab0), "the shuffle moved a label")
    check(np.all(sw[sl == 1] == 1.0), "a shuffled gold has weight 1")
    sl2, _ = shuffled_labels(tab, 0)
    check(np.array_equal(sl, sl2), "the shuffle is seeded")
    X = features(tab, np.zeros((43, 7), dtype=np.float16))
    check(X.shape == (43, DX) and X.dtype == np.float16, "feature shape")
    check(np.all(X[:, 11:22].astype(np.float32)[tab["rk"] == 0] == 0) and np.all(X[:, :11].astype(np.float32)[tab["rk"] == 0] == 0), "an absent list is 0 and not present")
    sc = rng.standard_normal(43)
    hits = read_table(lambda lo, hi: sc[int(off[lo]):int(off[hi])], tab, chunk=1)
    check(hits.shape == (2, len(KS)) and np.all(hits[:, -1] == [2, 1]), "read_table sees every gold at 10,000")
    # paired bootstrap and the call
    d = np.concatenate([np.ones(300), np.zeros(700)])
    m, lo, hi = paired_boot(d, 500, 1)
    check(abs(m - 30.0) < 1e-9 and 25.0 < lo < 30.0 < hi < 35.0 and call_of(lo, hi) == "ABOVE", f"bootstrap {m, lo, hi}")
    check(call_of(-3.0, -1.5) == "BELOW" and call_of(-0.5, 2.0) == "LEVEL", "calls")
    mm, mlo, mhi = macro_boot({"a": d, "b": np.zeros(500)}, 500, 1)
    check(abs(mm - 15.0) < 1e-9 and mlo < mm < mhi, "macro bootstrap")
    # graph vectors: standardised over the training graphs, the question columns left out
    cols, raw = graph_matrix()
    check(len(cols) == DG and "Q_words_per_question" not in cols and set(raw) == set(SETS), "graph columns")
    gv = graph_vectors(SETS)
    M = np.stack([gv[s] for s in SETS])
    check(np.allclose(M.mean(axis=0), 0.0, atol=1e-5), "graph vectors are centred")
    gv9 = graph_vectors([s for s in SETS if s != "webqsp"])
    check(not np.allclose(gv9["webqsp"], gv["webqsp"]), "a held-out graph is standardised by the other nine")
    log(f"selftest PASS ({ok[0]} checks)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(cmd_selftest())
    print(__doc__)
