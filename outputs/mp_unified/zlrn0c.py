"""LRN0 L0(c) (docs/LRN0_L0_CENSUS.md, Amendment 1): the training questions of the learned stage and their first-stage lists, built the way the eval carve's are.

Nothing here trains a weight, reads an eval or test question's list, or changes zlrn0.py or any module it imports.

The training populations (never the eval carve, never a STaRK test row):
  the six package sets with a train split: M3b's fit and select carves (scripts/m3b_compile.carves_for's rule: m3b_pools.carve_ids over sorted(train), webqsp over
    sorted(train)[1::2]); the carves' digests must equal outputs/m3b/carves.json's, and neither carve may meet the set's eval carve (s1eval);
  prime, mag, amazon: the train split (fit) and the dev split (select) of the benchmark's own index files (zworld.iter_queries);
  MultiHop-RAG: s1sel's 224 (zpl2g.load_source(.., "dev", "e3v") already reads them; nothing is built here).
A question is dropped from a population when it has no gold node, or when its text (lower-cased, spaces collapsed) equals the text of any question outside the train side
(an eval or test question; for webqsp the held-out half of train too): identical strings occur across splits, so ids that are disjoint do not make the questions disjoint.

The first stage of a training question (what zpl2g.load_source reads for an eval question):
  dense: the e3v top 1,000 by an exact float32 inner product over the e3v node vectors, ties to the lower id (zenc.search at 8 BLAS threads, the builder of
    outputs/enc/e0/e3v and of STaRK's first.npz); gate G-T1 rebuilds the filed lists of the first 128 eval (test) questions first with the same code (same top 5 as sets; a node that differs at the 1,000's cut within 1e-5 of the cut's score; stored scores within two fp16 steps: the order of near-equal scores depends on the batch's size);
  splade: package sets read the package's splade_top1000.npz at the question's row (zpl2g.load_source does the same for s1sel); prime, mag, amazon score the stored SPV1
    vectors (fp16 round trips, 65,536-row shards) with SPLADE's inner product, the replay of zspv1.cmd_replay, to the top 1,000; information: its set agreement with the
    filed lists of the first 128 test questions.

    python -E -P -B outputs/mp_unified/zlrn0c.py selftest
    python outputs/mp_unified/zlrn0c.py pops  --ds D | --kb K [--out DIR]                               # host: the populations, gates G-T0
    python outputs/mp_unified/zlrn0c.py first --ds D | --kb K [--label fit|select|train|dev] [--out DIR] # host, 8 threads: the lists, gate G-T2
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zlrn0c.py cost --ds D | --kb K --label L [--n 64] [--out DIR] --host

Run from the workspace root. Edits to this module only through an amendment on the page.
"""
import os
import sys

if "first" in sys.argv[1:4]:                                      # the exact search's sums depend on the BLAS thread count (zenc._threads): 8, as the filed lists; set before numpy loads
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_v] = "8"
else:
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
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

DOC = "docs/LRN0_L0_CENSUS.md"
OUT = Path(os.environ["LRN0_OUT"]) if os.environ.get("LRN0_OUT") else ROOT / "outputs" / "lrn0"      # the override is for a trial run outside the record
PKG_SETS = ("metaqa", "squad", "musique", "hotpotqa", "2wiki", "webqsp")            # the six with a train split (M3b's)
KB_SETS = ("prime", "mag", "amazon")
LABELS = {"pkg": ("fit", "select"), "kb": ("train", "dev")}
KDEPTH = 1000                                                                       # the lists' depth (zpl2g's e3v lists, zstk3.DEPTH)
CHECK_Q = 128                                                                       # G-T1: the first questions of the filed list re-built
SHARD_Q = 256                                                                       # questions per SPLADE block


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] zlrn0c: {msg}", flush=True)


def stop(msg):
    print(f"zlrn0c: STOP: {msg}", flush=True)
    raise SystemExit(2)


def rjson(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def wjson(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


def digest_ids(ids):
    return hashlib.sha256(",".join(str(i) for i in ids).encode("utf-8")).hexdigest()


def norm_text(s):
    """The text a question is compared by across splits: lower-cased, every run of white space one space."""
    return re.sub(r"\s+", " ", str(s).strip().lower())


# ── pure helpers (self-tested) ───────────────────────────────────────────────

def exclusion(texts, golds, other_texts):
    """(keep mask, zero-gold count, text-duplicate count): a question is dropped when it has no gold node or its normalised text is one of `other_texts`'."""
    other = {norm_text(t) for t in other_texts}
    keep = np.ones(len(texts), dtype=bool)
    zero = dup = 0
    for i, (t, g) in enumerate(zip(texts, golds)):
        if len(g) == 0:
            keep[i] = False
            zero += 1
        elif norm_text(t) in other:
            keep[i] = False
            dup += 1
    return keep, zero, dup


def list_fails(top_i, top_s, n_nodes, depth=KDEPTH):
    """G-T2: every row holds `depth` distinct node ids inside the graph, ordered by (-score, id), scores not increasing."""
    bad = []
    if top_i.ndim != 2 or top_i.shape[1] != depth or top_s.shape != top_i.shape:
        return [f"shape {top_i.shape} / {top_s.shape}, depth {depth} wanted"]
    if top_i.size and (int(top_i.min()) < 0 or int(top_i.max()) >= int(n_nodes)):
        bad.append("a node id outside the graph")
    s = np.asarray(top_s, dtype=np.float32)
    if np.any(np.diff(s, axis=1) > 0):
        bad.append("a score that increases along a row")
    tie = (np.diff(s, axis=1) == 0) & (np.diff(top_i.astype(np.int64), axis=1) < 0)
    if np.any(tie):
        bad.append("a tie not broken to the lower id")
    srt = np.sort(top_i, axis=1)
    if np.any(srt[:, 1:] == srt[:, :-1]):
        bad.append("a node twice in a row")
    return bad


BAND = 1e-5                                                                         # G-T1: a node that differs at the depth's cut may differ from the cut's score by this much


def doc_rows(paths, dim):
    """A function ids -> the node vectors (float32) out of the node shards, whatever their row counts."""
    mm = [np.load(p, mmap_mode="r") for p in paths]
    starts = np.r_[0, np.cumsum([m.shape[0] for m in mm])]

    def get(ids):
        ids = np.asarray(ids, np.int64)
        sh = np.searchsorted(starts, ids, side="right") - 1
        out = np.empty((ids.size, dim), np.float32)
        for u in np.unique(sh):
            m = sh == u
            out[m] = mm[u][ids[m] - starts[u]]
        return out
    return get


def lists_close(a_i, a_s, b_i, b_s, Q, rows):
    """G-T1: the lists a builder gives for a batch of questions (a_i, a_s: ids and float32 scores; Q: the questions' vectors) against filed lists of the same questions
    (b_i; b_s their stored fp16 scores or None). The exact search's order of near-equal scores depends on the number of questions in the GEMM batch (the same questions in
    the filed batch give the same ids bit for bit: measured, all 2,417 of musique's s1eval rows), so the gate reads: the first 5 as sets equal on 99.5% of the questions;
    every node in the symmetric difference of the two 1,000-sets scores, recomputed in float32 from its vector (`rows`), within BAND of the built list's cut; the stored scores
    within 1e-3 (two fp16 steps below 2.0). Returns (stats, pass)."""
    a_i, b_i = np.asarray(a_i, np.int64), np.asarray(b_i, np.int64)
    if a_i.shape != b_i.shape:
        return {"shape": [list(a_i.shape), list(b_i.shape)]}, False
    n = a_i.shape[0]
    exact = float(np.mean(np.all(a_i == b_i, axis=1)))
    top5 = float(np.mean([set(a_i[q, :5].tolist()) == set(b_i[q, :5].tolist()) for q in range(n)]))
    diffs = [np.fromiter(set(a_i[q].tolist()) ^ set(b_i[q].tolist()), np.int64) for q in range(n)]
    nd = [int(d.size) for d in diffs]
    worst = 0.0
    if any(nd):
        allid = np.unique(np.concatenate(diffs))
        V = rows(allid)
        for q, d in enumerate(diffs):
            if d.size:
                dev = np.abs(V[np.searchsorted(allid, d)] @ np.asarray(Q[q], np.float32) - np.float32(a_s[q, -1]))
                worst = max(worst, float(dev.max()))
    diff = None if b_s is None else float(np.max(np.abs(np.asarray(a_s, np.float16).astype(np.float32) - np.asarray(b_s, np.float16).astype(np.float32))))
    st = {"rows_exactly_equal": round(exact, 4), "top5_set_equal": round(top5, 4), "questions_with_depth_difference": int(sum(1 for x in nd if x)),
          "differing_nodes": int(sum(nd)), "depth_difference_worst_distance_to_cut": worst, "max_score_diff_fp16": diff}
    return st, bool(top5 >= 0.995 and worst <= BAND and (diff is None or diff <= 1e-3))


def set_agreement(got, filed, k):
    """Mean over questions of |first k of got intersect first k of filed| / k."""
    return float(np.mean([len(set(x[:k].tolist()) & set(y[:k].tolist())) / k for x, y in zip(got, filed)]))


def sparse_top(Q, shards, k, qb=SHARD_Q):
    """The SPLADE inner-product top k of the rows of the CSR matrix Q over node shards given as (CSR matrix, first node id): scores that are not positive are
    not candidates, ties go to the lower id (zspl1.merge_top)."""
    import zspl1 as S
    nq = Q.shape[0]
    top_s = np.full((nq, k), -np.inf, np.float32)
    top_i = np.full((nq, k), -1, np.int64)
    for D, off in shards:
        for q0 in range(0, nq, qb):
            sc = np.asarray((D @ Q[q0:q0 + qb].T.tocsc()).T.todense())
            top_s[q0:q0 + qb], top_i[q0:q0 + qb] = S.merge_top(top_s[q0:q0 + qb], top_i[q0:q0 + qb], sc, off, k)
    return top_i, top_s


# ── populations ──────────────────────────────────────────────────────────────

def cdir(name, out=None):
    return Path(out or OUT) / "c" / name


def pop_path(name, label, out=None):
    return cdir(name, out) / f"pop_{label}.npz"


def first_path(name, label, out=None):
    return cdir(name, out) / f"first_{label}.npz"


def load_pop_file(name, label, out=None):
    p = pop_path(name, label, out)
    if not p.is_file():
        stop(f"{name}: no population file {p}: run `pops` first")
    with np.load(p, allow_pickle=False) as z:
        ids = [str(x) for x in z["ids"]]
        idx, flat, off, dg = z["idx"].astype(np.int64), z["flat"], z["off"], str(z["digest"])
    return {"ids": ids, "idx": idx, "golds": [flat[off[i]:off[i + 1]] for i in range(len(ids))], "digest": dg}


def save_pop(name, label, ids, idx, golds, extra, out=None):
    flat = np.concatenate([np.asarray(g, np.int64) for g in golds]) if golds else np.empty(0, np.int64)
    off = np.r_[0, np.cumsum([len(g) for g in golds])].astype(np.int64)
    p = pop_path(name, label, out)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, ids=np.asarray(ids, dtype=str), idx=np.asarray(idx, np.int64), flat=flat, off=off, digest=np.asarray(digest_ids(ids)),
             **{k: np.asarray(v) for k, v in extra.items()})
    os.replace(tmp, p)


def pkg_pops(name, out=None, host=False):
    """The fit and select carves of one package set, gates G-T0: carve digests equal outputs/m3b/carves.json's, fit and select disjoint, both disjoint from the eval carve
    (step 1's s1eval), no question text of the train side equals one outside it."""
    import zpl2g as P2
    import zpl6g as Z6
    from mp_retrieval import m3b_pools
    Z6.prepare(bool(host))                                        # the host's package mirror, as every host row opens the engine
    op = P2.opened()
    M3A = op.m3a
    ds = op.canonical.Dataset(name, root=str(op.served))
    train = sorted(r["query_id"] for r in ds.queries("train"))
    source = train[1::2] if name == "webqsp" else train
    fit, select = m3b_pools.carve_ids(source, select_cap=1500, select_fraction=5, fit_cap=6000)
    rec = rjson(ROOT / "outputs" / "m3b" / "carves.json")["per_dataset"][name]
    bad = []
    if digest_ids(source) != rec["source_sha256"] or digest_ids(fit) != rec["fit_sha256"] or digest_ids(select) != rec["select_sha256"]:
        bad.append("a carve's digest differs from outputs/m3b/carves.json")
    if set(fit) & set(select):
        bad.append("fit and select meet")
    ev = list(op.carves["per_dataset"][name]["eval"]["ids"])
    if set(ev) & (set(fit) | set(select)):
        bad.append(f"the eval carve meets a training carve ({len(set(ev) & (set(fit) | set(select)))} ids)")
    if bad:
        stop(f"{name}: G-T0 failed: {bad}")
    outside = [r["question"] for sp in ds.splits if sp != "train" for r in ds.queries(sp)]
    if name == "webqsp":
        held = set(train[::2])
        outside += [r["question"] for r in ds.queries("train") if r["query_id"] in held]
    positions = M3A.node_position_map(ds)
    row_of = {q: j for j, q in enumerate(ds.query_ids)}
    by = {r["query_id"]: r for r in ds.queries("train")}
    rep = {"set": name, "carve_digests": {"source": digest_ids(source), "fit": digest_ids(fit), "select": digest_ids(select)}, "eval_ids": len(ev), "labels": {}}
    for label, ids in (("fit", fit), ("select", select)):
        rows = [by[q] for q in ids]
        golds = M3A.resolve_gold(rows, positions, name)
        keep, zero, dup = exclusion([r["question"] for r in rows], golds, outside)
        kid = [q for q, k in zip(ids, keep) if k]
        save_pop(name, label, kid, [row_of[q] for q in kid], [g for g, k in zip(golds, keep) if k],
                 {"carve_digest": digest_ids(ids), "n_carve": len(ids), "n_zero_gold": zero, "n_text_dup": dup}, out)
        rep["labels"][label] = {"carve": len(ids), "kept": len(kid), "zero_gold": zero, "text_duplicates_of_outside_questions": dup, "digest": digest_ids(kid)}
        log(f"{name}: {label}: {len(ids)} in the carve, {zero} with no gold node, {dup} with a text equal to an eval or held-out question, {len(kid)} kept")
    rep["verdict"] = "PASS"
    wjson(cdir(name, out) / "pops.json", rep)
    return rep


def kb_pops(kb, out=None):
    """Train (fit) and dev (select) of a STaRK set: rows of the benchmark's own index files; gate G-T0: the splits are the disjoint index ranges, no question text of the
    two equals a test question's, test rows are never read for a label."""
    import zstk2 as K2
    import zworld as W
    w = W.load(K2.KBS[kb])
    got = {}
    for sp in ("train", "dev", "test"):
        got[sp] = [q for q in w.iter_queries(splits=[sp])]
    bad = []
    rows = {sp: {q["row"] for q in v} for sp, v in got.items()}
    if rows["train"] & rows["dev"] or rows["train"] & rows["test"] or rows["dev"] & rows["test"]:
        bad.append("the splits' query rows meet")
    ids_tr = {q["query_id"] for q in got["train"]}
    ids_dv = {q["query_id"] for q in got["dev"]}
    ids_te = {q["query_id"] for q in got["test"]}
    if ids_tr & ids_te or ids_dv & ids_te or ids_tr & ids_dv:
        bad.append("the splits' query ids meet")
    if bad:
        stop(f"{kb}: G-T0 failed: {bad}")
    outside = [q["question"] for q in got["test"]]
    rep = {"set": kb, "labels": {}}
    for label, sp in (("train", "train"), ("dev", "dev")):
        qs = got[sp]
        golds = [np.unique(q["gold_pos"]).astype(np.int64) for q in qs]
        keep, zero, dup = exclusion([q["question"] for q in qs], golds, outside)
        kq = [q for q, k in zip(qs, keep) if k]
        save_pop(kb, label, [str(q["query_id"]) for q in kq], [q["row"] for q in kq], [g for g, k in zip(golds, keep) if k],
                 {"carve_digest": digest_ids([q["query_id"] for q in qs]), "n_carve": len(qs), "n_zero_gold": zero, "n_text_dup": dup}, out)
        rep["labels"][label] = {"carve": len(qs), "kept": len(kq), "zero_gold": zero, "text_duplicates_of_test_questions": dup,
                                "digest": digest_ids([str(q["query_id"]) for q in kq])}
        log(f"{kb}: {label}: {len(qs)} in the split, {zero} with no gold node, {dup} with a text equal to a test question, {len(kq)} kept")
    rep["verdict"] = "PASS"
    wjson(cdir(kb, out) / "pops.json", rep)
    return rep


def cmd_pops(a):
    t0 = time.time()
    name = a.kb or a.ds
    if a.kb:
        kb_pops(a.kb, a.out)
    elif a.ds in PKG_SETS:
        pkg_pops(a.ds, a.out, bool(a.host))
    else:
        stop(f"{a.ds}: MultiHop-RAG's 224 s1sel questions are read by zpl2g.load_source(.., 'dev', 'e3v'); no population is built here")
    log(f"{name}: populations done in {time.time() - t0:.0f} s")
    return 0


# ── the first stage ──────────────────────────────────────────────────────────

def gather(paths, rows, shard, dim):
    """The query vectors of package rows from the stored shards (zenc.cmd_first's gather), float32."""
    Q = np.empty((rows.size, dim), np.float32)
    for s in np.unique(rows // shard):
        A = np.load(paths[int(s)], mmap_mode="r")
        m = rows // shard == s
        Q[m] = A[rows[m] - s * shard]
    return Q


def cmd_first(a):
    import zenc as E
    import zenc3v as V                                            # registers the e3v encoder (the fusion of its two parts, 1,152 wide) in zenc
    if E.THREADS != 8 or os.environ.get("OPENBLAS_NUM_THREADS") != "8":
        stop(f"the search must run at 8 BLAS threads, not {E.THREADS} (env {os.environ.get('OPENBLAS_NUM_THREADS')})")
    V.pinned(V.ENC)
    t0 = time.time()
    name = a.kb or a.ds
    labels = LABELS["kb" if a.kb else "pkg"]
    todo = [a.label] if a.label else list(labels)
    for lb in todo:
        if lb not in labels:
            stop(f"{name}: label {lb} is not one of {labels}")
    if a.kb:
        import zstk1 as S1
        import zstk2 as K2
        E.served_root = lambda: S1.PKG
        root = S1.PKG
        ds = K2.KBS[a.kb]
        qp = E.vec_shards(root, "e3v", ds, "queries")
        Qall = np.concatenate([np.load(p).astype(np.float32) for p in qp])
        dp = E.vec_shards(root, "e3v", ds, "docs")
        with np.load(ROOT / "outputs" / "stark" / a.kb / "first.npz") as z:
            trows = z["rows"].astype(np.int64)[:CHECK_Q]
            f_dense = z["top_dense_e3v"][:CHECK_Q, :KDEPTH].astype(np.int64)
            f_splade = z["top_splade"][:CHECK_Q, :KDEPTH].astype(np.int64)
        gi, gs, _ = E.search(Qall[trows], dp, KDEPTH)
        e0st, e0ok = lists_close(gi, gs, f_dense, None, Qall[trows], doc_rows(dp, int(Qall.shape[1])))
        if not e0ok:
            stop(f"{name}: G-T1 failed on the first {CHECK_Q} filed dense lists (test rows): {e0st}")
        log(f"{name}: G-T1 PASS on the first {CHECK_Q} filed dense lists (test rows, read only for this check): {e0st}")
        n_nodes = int(sum(int(np.load(p, mmap_mode="r").shape[0]) for p in dp))
    else:
        root = E.served_root()
        qp = E.vec_shards(root, "e3v", a.ds, "queries")
        dp = E.vec_shards(root, "e3v", a.ds, "docs")
        import zpl2g as P2
        with np.load(P2.E0_DIR / f"{a.ds}.npz") as z:
            erows, ei, es = z["rows"].astype(np.int64)[:CHECK_Q], z["top_ids"][:CHECK_Q], z["top_scores"][:CHECK_Q]
        Qc = gather(qp, erows, E.SHARD, E.ENCODERS["e3v"]["dim"])
        gi, gs, _ = E.search(Qc, dp, KDEPTH)
        e0st, e0ok = lists_close(gi, gs, ei, es, Qc, doc_rows(dp, E.ENCODERS["e3v"]["dim"]))
        if not e0ok:
            stop(f"{name}: G-T1 failed on the first {CHECK_Q} filed e3v lists (eval rows): {e0st}")
        log(f"{name}: G-T1 PASS on the first {CHECK_Q} filed e3v lists (eval rows, read only for this check): {e0st}")
        n_nodes = int(sum(int(np.load(p, mmap_mode="r").shape[0]) for p in dp))
        Qall = None
    agree = None                                                  # set by the first STaRK label: the SPLADE information line
    for lb in todo:
        pop = load_pop_file(name, lb, a.out)
        rows = pop["idx"]
        t1 = time.time()
        if a.kb:
            Q = Qall[rows]
        else:
            Q = gather(qp, rows, E.SHARD, E.ENCODERS["e3v"]["dim"])
        top_i, top_s, _ = E.search(Q, dp, KDEPTH)
        bad = list_fails(top_i, top_s, n_nodes)
        if bad:
            stop(f"{name} {lb}: G-T2 failed: {bad}")
        extra = {}
        if a.kb:
            import zspv1 as V
            d = V.OUT / K2.KBS[a.kb]
            man = rjson(d / "manifest.json")
            with np.load(d / man["queries"]["file"], allow_pickle=False) as z:
                QS = V.unpack(z)
            if QS.shape[0] != Qall.shape[0]:
                stop(f"{name}: the SPLADE question matrix has {QS.shape[0]} rows, the e3v vectors {Qall.shape[0]}")

            def shards():
                off = 0
                for s in man["shards"]:
                    with np.load(d / s["file"], allow_pickle=False) as z:
                        yield V.unpack(z), off
                    off += s["rows"]
            sp_i, sp_s = sparse_top(QS[rows], shards(), KDEPTH)
            extra = {"splade_ids": sp_i.astype(np.int32), "splade_scores": sp_s.astype(np.float16)}
            if agree is None:
                ci, _cs = sparse_top(QS[trows], shards(), KDEPTH)
                agree = {str(k): round(set_agreement(ci, f_splade, k), 4) for k in (5, 20, 100, 1000)}
                log(f"{name}: information: the stored vectors' SPLADE lists against the filed lists of the first {CHECK_Q} test questions: set agreement {agree}")
        p = first_path(name, lb, a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.stem + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, ids=np.asarray(pop["ids"], dtype=str), rows=rows, top_ids=top_i.astype(np.int32), top_scores=top_s.astype(np.float16), **extra)
        os.replace(tmp, p)
        wjson(cdir(name, a.out) / f"first_{lb}.json", {"stage": "LRN0 L0(c) first", "declared_in": DOC, "set": name, "label": lb, "questions": int(rows.size),
                                                       "depth": KDEPTH, "threads": int(E.THREADS), "nodes": n_nodes, "G-T1": "PASS", "G-T1_stats": e0st, "G-T2": "PASS",
                                                       "splade_agreement_information": agree, "pop_digest": pop["digest"], "seconds": round(time.time() - t1, 1),
                                                       "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        log(f"{name}: {lb}: {rows.size} questions, dense top {KDEPTH} over {n_nodes:,} nodes in {time.time() - t1:.0f} s")
    log(f"{name}: first done in {time.time() - t0:.0f} s")
    return 0


# ── the training sources (what zpl2g.load_source and zstk3.load_stark_source return for the eval carve) ───────────────

def load_train_source(name, label, out=None):
    """The engine's Source for a package set's training questions: the population file, the e3v lists of `first`, SPLADE from the package's cache at the question's row."""
    import zpl2g as P2
    if name == P2.MHR:
        return P2.opened(), P2.load_source(name, "dev", "e3v")
    op = P2.opened()
    src = P2.Source()
    src.name, src.carve, src.first = name, label, "e3v"
    ds = op.canonical.Dataset(name, root=str(op.served))
    src.n = int(ds.n_nodes)
    pop = load_pop_file(name, label, out)
    rc = Path(ds.dir) / "retrieval_cache"
    splade = P2._read_ids(rc / "splade_top1000.npz")[pop["idx"]].astype(np.int32)
    with np.load(first_path(name, label, out)) as z:
        if not np.array_equal(z["rows"].astype(np.int64), pop["idx"]) or [str(x) for x in z["ids"]] != pop["ids"]:
            stop(f"{name}: the first-stage file is not the {label} population's")
        dense = z["top_ids"].astype(np.int32)
    fams = P2.Fams(lambda f: P2.load_family(op, ds, name, f))
    e3 = ROOT / "outputs" / "enc" / "e3v" / name
    src.graph_kind = "package"
    return op, P2.finish_source(src, pop, dense, splade, fams, e3 / "queries", e3 / "docs")


def load_kb_train_source(kb, label, out=None):
    """The same for prime, mag and amazon: zstk3.load_stark_source with the lists of `first` and the split's population."""
    import zpl2g as P2
    import zstk2 as K2
    import zstk3 as T3
    import zworld as W
    op = T3.plain_op()
    ds = K2.KBS[kb]
    w = W.load(ds)
    pop = load_pop_file(kb, label, out)
    with np.load(first_path(kb, label, out)) as z:
        if not np.array_equal(z["rows"].astype(np.int64), pop["idx"]) or [str(x) for x in z["ids"]] != pop["ids"]:
            stop(f"{kb}: the first-stage file is not the {label} population's")
        dense = z["top_ids"][:, :T3.DEPTH].astype(np.int32)
        splade = z["splade_ids"][:, :T3.DEPTH].astype(np.int32)
    tab, lay = T3.read_layout(kb)
    src = P2.Source()
    src.name, src.carve, src.first, src.n = ds, label, "e3v", int(w.n)
    cache = {}

    def loader(f):
        if not cache:
            cache.update({k: P2.CSR(v.indptr, v.col) for k, v in T3.families_of(op.m3a, tab, int(w.n)).items()})
        return cache[f]
    src.graph_kind = "layout:B0"
    src.layout_sha256 = lay["layout_npz_sha256"]
    return op, P2.finish_source(src, pop, dense, splade, P2.Fams(loader), w.vector_dir("e3v", "queries"), w.vector_dir("e3v", "docs"))


# ── the cost: seconds per training question of the 11 lists ────────────────────────────

def cmd_cost(a):
    import zdrp1 as D1
    import zgst1 as G
    import zlnk1 as LK
    import zlrn0 as Z0
    import zpl5g as Z5
    import zuni1 as U1
    import zuni9 as U9
    import zuni13 as U13
    if Z0.nb is None:
        stop("numba is not importable: run through zfastx/pylib_run.py on the host")
    name = a.kb or a.ds
    if a.kb:
        import zstk3 as T3
        T3.HOSTMODE = bool(a.host)
        op, src = load_kb_train_source(a.kb, a.label, a.out)
    else:
        import zpl6g as Z6
        Z6.prepare(bool(a.host))
        op, src = load_train_source(a.ds, a.label, a.out)
    one_type = Z0.one_type_of(name)
    nrec, RV = (None, None) if one_type else U13.wait_names(name)
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    st9 = U9.Stores(fams, int(d.n))
    rst = None
    if not one_type:
        eptr, erel, rrec = U13.load_rels(name, fams[2], U13.OUT / name)
        rst = U13.RelStores(st9, eptr, erel)
    walker = LK.Walker([d.fams[f] for f in LK.SLOTS], plen, d.n)
    plan = Z5.Plan5([Z0.CELL, Z0.KCELL])
    n = min(int(a.n), src.nq)
    blocks = 4
    per = max(1, n // blocks)
    starts = [int(round(i * (src.nq - per) / max(blocks - 1, 1))) for i in range(blocks)]      # four blocks spread over the carve: an id-sorted carve's head is one kind of question
    tot = {"questions": 0, "missed_golds": 0, "seconds": 0.0, "node_scores": 0.0, "lists": {}}
    for lo in starts:
        t1 = time.time()
        Qs, QW, GW, cQ, cG, cF, a_bad, q0, t_s, t_w, cuts, ecuts = Z0.census_range(op, d, plan, fams, plen, st9, rst, RV, walker, lo, lo + per, one_type)
        bad = Z0.g_chunk(Qs, QW, GW, cQ, cG, cF, a_bad, q0, None)
        if bad:
            stop(f"{name} {a.label}: block at {lo}: {bad}")
        tot["questions"] += int(Qs.shape[0])
        tot["missed_golds"] += int(cG.shape[0])
        tot["seconds"] += time.time() - t1
        tot["node_scores"] += t_s
        for m, x in t_w.items():
            tot["lists"][m] = tot["lists"].get(m, 0.0) + x
    qn = max(tot["questions"], 1)
    rec = {"stage": "LRN0 L0(c) cost", "declared_in": DOC, "set": name, "label": a.label, "block_starts": starts, "questions": tot["questions"],
           "seconds_per_question": round(tot["seconds"] / qn, 4), "node_scores_per_question": round(tot["node_scores"] / qn, 4),
           "lists_per_question": {m: round(x / qn, 4) for m, x in tot["lists"].items()}, "missed_golds": tot["missed_golds"], "gates": "PASS",
           "population": src.nq, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    wjson(cdir(name, a.out) / f"cost_{a.label}.json", rec)
    log(f"{name} {a.label}: gates PASS on {qn} questions in {len(starts)} blocks; {rec['seconds_per_question']} s per question "
        f"(node scores {rec['node_scores_per_question']} s); the carve's {src.nq} questions would take {src.nq * rec['seconds_per_question'] / 3600:.2f} h on one CPU")
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

def cmd_selftest(a=None):
    import scipy.sparse as sp
    ok = [0]

    def check(c, msg):
        if not c:
            raise SystemExit(f"zlrn0c: selftest FAILED: {msg}")
        ok[0] += 1
        print("PASS", msg, flush=True)
    check(norm_text("  Who  Directed\tX?\n") == "who directed x?", "the compared text is lower-cased with white space collapsed")
    keep, zero, dup = exclusion(["a b", "C d", "e", "f"], [np.array([1]), np.array([], dtype=np.int64), np.array([2]), np.array([3])], ["A  B", "x"])
    check(keep.tolist() == [False, False, True, True] and zero == 1 and dup == 1, "a question with no gold or a text outside the train side is dropped, once each")
    check(digest_ids(["a", "b"]) == hashlib.sha256(b"a,b").hexdigest(), "the id digest is the sha256 of the comma-joined ids (M3b's rule)")
    rng = np.random.default_rng(5)
    n_nodes, nq, k = 300, 6, 20
    D = rng.normal(size=(n_nodes, 8)).astype(np.float32)
    Q = rng.normal(size=(nq, 8)).astype(np.float32)
    S = Q @ D.T
    order = np.lexsort((np.broadcast_to(np.arange(n_nodes), S.shape), -S), axis=1)[:, :k]
    ti, ts = order, np.take_along_axis(S, order, 1)
    check(not list_fails(ti, ts, n_nodes, k), "a correct list passes G-T2")
    bad_i = ti.copy()
    bad_i[0, 1] = bad_i[0, 0]
    check(bool(list_fails(bad_i, ts, n_nodes, k)), "G-T2 flags a node twice in a row")
    check(bool(list_fails(ti, ts[:, ::-1].copy(), n_nodes, k)), "G-T2 flags scores that increase")
    tie_s = np.zeros((1, 4), np.float32)
    check(bool(list_fails(np.array([[3, 1, 2, 0]]), tie_s, 5, 4)) and not list_fails(np.array([[0, 1, 2, 3]]), tie_s, 5, 4), "G-T2 wants ties broken to the lower id")
    check(bool(list_fails(ti + 10_000, ts, n_nodes, k)), "G-T2 flags an id outside the graph")
    rows0 = lambda ids: D[np.asarray(ids)]                                       # noqa: E731
    st_a, ok_a = lists_close(ti, ts, ti, ts, Q, rows0)
    sw = ti.copy()
    sw[:, 10], sw[:, 11] = ti[:, 11], ti[:, 10]                                 # two neighbours swapped deep in the list: the same set, the gate passes
    st_b, ok_b = lists_close(sw, ts, ti, ts, Q, rows0)
    other = ti.copy()
    other[:, 2] = (ti[:, 2] + 1) % n_nodes
    st_c, ok_c = lists_close(other, ts, ti, ts, Q, rows0)
    check(ok_a and st_a["rows_exactly_equal"] == 1.0 and ok_b and st_b["rows_exactly_equal"] == 0.0 and not ok_c,
          "G-T1 passes the same lists and a swap inside the list, and fails a different top 5")
    D2 = np.vstack([D, D[ti[0, k - 1]][None, :]])                                # node n_nodes repeats the vector of question 0's last listed node: an exact tie at the cut
    rows2 = lambda ids: D2[np.asarray(ids)]                                      # noqa: E731
    f_tie = ti[:1].copy()
    f_tie[0, -1] = n_nodes
    st_t, ok_t = lists_close(ti[:1], ts[:1], f_tie, None, Q[:1], rows2)
    f_far = ti[:1].copy()
    f_far[0, -1] = int(np.argsort(-S[0])[100])                                   # a node 100 places below the cut: its score is far from it
    st_f, ok_f = lists_close(ti[:1], ts[:1], f_far, None, Q[:1], rows2)
    check(ok_t and st_t["differing_nodes"] == 2 and st_t["depth_difference_worst_distance_to_cut"] <= BAND and not ok_f and st_f["depth_difference_worst_distance_to_cut"] > BAND,
          "G-T1 passes a node that differs at the cut by an exact tie and fails one that differs by a score far from the cut")
    Dsp = sp.random(50, 40, density=0.2, format="csr", random_state=2, dtype=np.float32)
    Qsp = sp.random(5, 40, density=0.3, format="csr", random_state=3, dtype=np.float32)
    dense_sc = np.asarray((Qsp @ Dsp.T).todense())
    got_i, got_s = sparse_top(Qsp, [(Dsp[:20], 0), (Dsp[20:], 20)], 7, qb=2)
    want = []
    for q in range(5):
        pos = np.flatnonzero(dense_sc[q] > 0)
        o = pos[np.lexsort((pos, -dense_sc[q][pos]))][:7]
        want.append(list(o) + [-1] * (7 - len(o)))
    check(np.array_equal(got_i, np.asarray(want)), "the sparse top equals a brute-force scan, over two node shards and question blocks of 2")
    A = np.arange(12 * 3, dtype=np.float32).reshape(12, 3)
    sh = 5
    paths = [A[i:i + sh] for i in range(0, 12, sh)]

    class _M:
        def __init__(self, x):
            self.x = x

        @property
        def shape(self):
            return self.x.shape

        def __getitem__(self, i):
            return self.x[i]
    orig = np.load
    try:
        np.load = lambda p, mmap_mode=None: _M(p)
        g = gather(paths, np.array([11, 0, 6, 5]), sh, 3)
        uneven = [A[0:3], A[3:10], A[10:12]]                                     # shards of 3, 7 and 2 rows
        g2 = doc_rows(uneven, 3)(np.array([11, 0, 6, 3, 2, 10]))
    finally:
        np.load = orig
    check(np.array_equal(g, A[[11, 0, 6, 5]]), "gather reads package rows out of fixed-size shards")
    check(np.array_equal(g2, A[[11, 0, 6, 3, 2, 10]]), "doc_rows reads node vectors out of shards of different sizes")
    check(set(LABELS["pkg"]) == {"fit", "select"} and set(LABELS["kb"]) == {"train", "dev"} and not any(s in " ".join(LABELS["pkg"] + LABELS["kb"]) for s in ("metaqa", "prime")),
          "the labels name no set")
    print(f"SELFTEST PASS ({ok[0]} checks)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    for c in ("pops", "first", "cost"):
        s = sub.add_parser(c)
        s.add_argument("--ds", choices=PKG_SETS + ("multihoprag",))
        s.add_argument("--kb", choices=KB_SETS)
        s.add_argument("--out", default=None, help="a trial run's folder outside the record (default outputs/lrn0)")
        s.add_argument("--host", action="store_true")
        s.add_argument("--threads", default="8")
        if c in ("first", "cost"):
            s.add_argument("--label", default=None)
        if c == "cost":
            s.add_argument("--n", type=int, default=64)
    a = p.parse_args(argv)
    if a.cmd == "selftest":
        return cmd_selftest()
    if bool(a.ds) == bool(a.kb):
        stop("give exactly one of --ds and --kb")
    if a.cmd == "cost" and not a.label:
        stop("cost needs --label")
    if a.ds == "multihoprag" and a.cmd != "cost":
        stop("MultiHop-RAG's 224 s1sel questions are read by zpl2g.load_source(.., 'dev', 'e3v'); nothing is built for it here")
    if a.ds == "multihoprag" and a.label not in (None, "dev"):
        stop("MultiHop-RAG's only training label is dev (s1sel)")
    return {"pops": cmd_pops, "first": cmd_first, "cost": cmd_cost}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
