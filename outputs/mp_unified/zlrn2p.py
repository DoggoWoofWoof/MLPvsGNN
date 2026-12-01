"""LRN2 (docs/LRN2_LEARNED_WALKER.md): the learned walker's packs, the engine side. No weight is fitted here.

For one set it writes what the walker reads, so that the walker itself (zlrn2w.py) runs without the engine:
  graph     the walk's stores as the engine loads them for the dense-only arm (zdrp1.variant(src, "both"), gate G-D1: the kNN store empty, S and R untouched), each as
            s<k>_indptr.npy (int64) and s<k>_col.npy (int32) in the engine's `fams` order; the in-rows of their union (t_indptr.npy, t_col.npy: each (u, v) pair once), which only the
            training labels read; the relation name vectors rv.npy of a typed set; and graph.json, naming the relation arrays (outputs/uni13/<set>/rels.npz), the e3v node-vector
            directory and the row table (outputs/lrn1/t/<set>/rowfeat.npy) by path and sha256, with gate G-W0.
  questions one population of the set: the question ids of the LRN1 tables of that population (eval = the development chunks, order[0:3] of the eval carve; train = fit_*/train_*;
            select = select_*/dev_*), and per question the e3v question vector, the dense top 1,000, the e3v cosine of those 1,000
            and the golds; the cosine is zuni9.NodeScores' arithmetic (a float32 dot of the stored fp16 vectors) on those 1,000 only; an eval pack also keeps u7n's golds per question from the LRN1 eval tables (the reference). Gate G-W2: question ids, gold counts and question vectors
            equal the LRN1 tables'.

    python -E -P -B outputs/mp_unified/zlrn2p.py selftest
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zlrn2p.py pack --ds D | --kb K --host [--only graph|eval|train|select]

Run from the workspace root. Edits to this module only through an amendment on the page.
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
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

DOC = "docs/LRN2_LEARNED_WALKER.md"
OUT = Path(os.environ["LRN2_OUT"]) if os.environ.get("LRN2_OUT") else ROOT / "outputs" / "lrn2"      # the override is for a trial run outside the record
LRN1 = ROOT / "outputs" / "lrn1"
N0 = 1000
KIND_PATS = {"eval": ("eval_c*.npz",), "train": ("fit_*.npz", "train_*.npz"), "select": ("select_*.npz", "dev_*.npz")}
LABELS = {"train": {"ds": "fit", "kb": "train"}, "select": {"ds": "select", "kb": "dev"}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] zlrn2p: {msg}", flush=True)


def stop(msg):
    print(f"zlrn2p: STOP: {msg}", flush=True)
    raise SystemExit(2)


def wjson(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


def rjson(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def module_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def sha_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def save_npy(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def save_npz(path, **arrs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrs)
    os.replace(tmp, path)


def rel_path(p):
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


# ── the pure part ────────────────────────────────────────────────────────────

def transpose_union(stores, n):
    """In-rows of the union of the stores, each (u, v) pair once: (indptr int64 [n+1], col int32), each in-row sorted. stores: list of (indptr, col) or (None, None)."""
    keys = []
    for ip, col in stores:
        if ip is None or int(np.asarray(ip)[-1]) == 0:
            continue
        ip = np.asarray(ip, dtype=np.int64)
        r = np.repeat(np.arange(n, dtype=np.int64), np.diff(ip))
        keys.append(np.asarray(col, dtype=np.int64) * np.int64(n) + r)
    k = np.unique(np.concatenate(keys)) if keys else np.zeros(0, dtype=np.int64)
    tip = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(k // np.int64(max(n, 1)), minlength=n), out=tip[1:])
    return tip, (k % np.int64(max(n, 1))).astype(np.int32)


def golds_flat(golds):
    gl = [np.unique(np.asarray(g, dtype=np.int64)) for g in golds]
    goff = np.zeros(len(gl) + 1, dtype=np.int64)
    goff[1:] = np.cumsum([g.size for g in gl])
    return goff, (np.concatenate(gl) if gl else np.zeros(0, np.int64)).astype(np.int32)


def table_qids(name, kind):
    """(qids, ng, qvec, pool_u7n) of the LRN1 tables of a population, in file order; None when there is none."""
    d = LRN1 / "t" / name
    fs = []
    for pat in KIND_PATS[kind]:
        fs += sorted(d.glob(pat))
    if not fs:
        return None
    q, ng, qv, pu = [], [], [], []
    for p in fs:
        with np.load(p, allow_pickle=False) as z:
            q.append(z["qid"].astype(np.int64))
            ng.append(z["ng"].astype(np.int64))
            qv.append(z["qvec"])
            pu.append(z["pool_u7n"].astype(np.int64))
    return np.concatenate(q), np.concatenate(ng), np.concatenate(qv), np.concatenate(pu), [p.name for p in fs]


# ── the engine side ──────────────────────────────────────────────────────────

def engine_args(a, label):
    b = argparse.Namespace(**vars(a))
    b.cmd, b.label = "pack", label
    return b


def cmd_graph(a, ctx):
    import zuni13 as U13
    name, _op, d, src, fams, _plen, _st9, _rst, RV, _plan, one_type, _order, _crange, pool_f = ctx
    n = int(d.n)
    od = OUT / "g" / name
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rec = {"stage": "LRN2 graph pack", "declared_in": DOC, "module_sha256_16": module_sha(), "set": name, "nodes": n, "one_type": bool(one_type), "stores": list(pool_f), "entries": [], "files": {}}
    stores, bad = [], []
    for k, f in enumerate(fams):
        ip = np.asarray(f.indptr).astype(np.int64)
        col = np.asarray(f.col)
        if col.size and (int(col.min()) < 0 or int(col.max()) >= n):
            bad.append(f"store {k}: a column outside the nodes")
        col32 = col.astype(np.int32)
        if not np.array_equal(col32.astype(np.int64), col.astype(np.int64)):
            bad.append(f"store {k}: the columns do not fit int32")
        rec["entries"].append(int(col.size))
        for nm, arr in ((f"s{k}_indptr.npy", ip), (f"s{k}_col.npy", col32)):
            save_npy(od / nm, arr)
            back = np.load(od / nm, mmap_mode="r")
            if not np.array_equal(np.asarray(back), arr):
                bad.append(f"{nm}: the written file differs from the engine's array")
            rec["files"][nm] = sha_file(od / nm)
        stores.append((ip, col32))
    if pool_f and pool_f[0] == "knn" and rec["entries"][0] != 0:
        bad.append(f"the kNN store has {rec['entries'][0]} entries (G-D1: dense-only arm, S and R only)")
    tip, tcol = transpose_union(stores, n)
    for nm, arr in (("t_indptr.npy", tip), ("t_col.npy", tcol)):
        save_npy(od / nm, arr)
        rec["files"][nm] = sha_file(od / nm)
    rec["transpose_pairs"] = int(tcol.size)
    if not one_type:
        outd = U13.OUT / name
        rr = rjson(outd / "rels.json")
        rec["rels"] = {"file": rel_path(outd / rr["file"]), "sha256": rr["sha256"], "relations": int(rr["relations"]), "typed_store": 2}
        if sha_file(outd / rr["file"]) != rr["sha256"]:
            bad.append("rels.npz is not the recorded file")
        RVa = np.asarray(RV, dtype=np.float32)
        if RVa.shape != (int(rr["relations"]), 1152):
            bad.append(f"the relation vectors are {RVa.shape}")
        save_npy(od / "rv.npy", RVa)
        rec["files"]["rv.npy"] = sha_file(od / "rv.npy")
    vd = Path(src._ddir)
    mf = rjson(vd / "manifest.json")
    rec["vectors"] = {"dir": rel_path(vd), "n_rows": int(mf["n_rows"]), "shard_size": int(mf["shard_size"]), "n_shards": int(mf["n_shards"]), "manifest_sha256": sha_file(vd / "manifest.json")}
    if int(mf["n_rows"]) != n:
        bad.append(f"the node vectors hold {mf['n_rows']} rows, the graph {n} nodes")
    rf = LRN1 / "t" / name / "rowfeat.npy"
    if not rf.is_file():
        bad.append("no LRN1 row table")
    else:
        rft = np.load(rf, mmap_mode="r")
        rec["rowfeat"] = {"file": rel_path(rf), "sha256": sha_file(rf), "shape": list(rft.shape)}
        if rft.shape != (n, 7):
            bad.append(f"the row table is {rft.shape}")
    rec["gates"] = {"G-W0": bad or "PASS"}
    rec["seconds"] = round(time.time() - t0, 1)
    rec["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    wjson(od / "graph.json", rec)
    if bad:
        stop(f"{name}: G-W0 failed: {bad}")
    log(f"{name}: graph pack written: {n} nodes, entries {rec['entries']}, {tcol.size} in-pairs ({rec['seconds']} s)")


def cmd_questions(a, ctx, kind):
    name, _op, d, src, _fams, _plen, _st9, _rst, _RV, _plan, _one_type, order, crange, _pool_f = ctx
    tq = table_qids(name, kind)
    if tq is None:
        log(f"{name}: no LRN1 {kind} tables: no {kind} pack")
        return
    qids, ng_t, qv_t, pu_t, files = tq
    bad = []
    if kind == "eval":
        want = np.concatenate([np.arange(*crange(order[pos], src.nq), dtype=np.int64) for pos in range(3)])
        if not np.array_equal(np.sort(want), np.sort(qids)):
            bad.append("the LRN1 eval tables do not hold the development chunks order[0:3]")
    t0 = time.time()
    nq = int(qids.size)
    dlen = min(N0, int(d.n))                                                # a graph of fewer than N0 nodes: the dense list holds every node, the rest is -1
    dense = np.full((nq, N0), -1, dtype=np.int32)
    dcos = np.zeros((nq, N0), dtype=np.float16)
    qvec = np.zeros((nq, 1152), dtype=np.float16)
    golds = []
    o = np.argsort(qids, kind="stable")
    runs = np.split(o, np.flatnonzero(np.diff(qids[o]) != 1) + 1) if nq else []
    for run in runs:
        lo, hi = int(qids[run[0]]), int(qids[run[-1]]) + 1
        qv = np.asarray(d.qvec(lo, hi), dtype=np.float16)
        for j, i in enumerate(run):
            q = lo + j
            dn = np.asarray(d.dense[q], dtype=np.int64)[:N0]
            if dn.size != dlen or np.unique(dn).size != dlen or (dn.size and (dn.min() < 0 or dn.max() >= int(d.n))):
                bad.append(f"q{q}: the dense list is not {dlen} distinct nodes")
            dense[i, :dn.size] = dn
            dcos[i, :dn.size] = (np.asarray(d.dvec(dn), dtype=np.float32) @ np.asarray(qv[j], dtype=np.float32)).astype(np.float16)     # zuni9.NodeScores' cosine: float32 dot of the stored fp16 vectors
            qvec[i] = qv[j]
            golds.append(d.golds[q])
            if len(bad) > 5:
                break
    goff, gids = golds_flat(golds)
    ng = np.diff(goff)
    if not np.array_equal(ng, ng_t):
        bad.append(f"gold counts differ from the LRN1 tables' on {int((ng != ng_t).sum())} questions")
    if not np.array_equal(qvec, np.asarray(qv_t, dtype=np.float16)):
        bad.append("question vectors differ from the LRN1 tables'")
    arrs = {"qid": qids.astype(np.int32), "qvec": qvec, "dense": dense, "dcos": dcos, "goff": goff, "gids": gids}
    if kind == "eval":
        arrs["pool_u7n"] = pu_t.astype(np.int32)
    meta = {"stage": f"LRN2 {kind} pack", "declared_in": DOC, "module_sha256_16": module_sha(), "set": name, "kind": kind, "questions": nq, "golds": int(gids.size),
            "lrn1_tables": files, "gates": {"G-W2": bad or "PASS"}, "seconds": round(time.time() - t0, 1), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    od = OUT / "q" / name
    wjson(od / f"{kind}.json", meta)
    if bad:
        stop(f"{name} {kind}: G-W2 failed: {bad[:5]}")
    save_npz(od / f"{kind}.npz", **arrs)
    meta["sha256"] = sha_file(od / f"{kind}.npz")
    wjson(od / f"{kind}.json", meta)
    log(f"{name}: {kind} pack: {nq} questions, {gids.size} golds ({meta['seconds']} s)")


def cmd_pack(a):
    import zlrn1b as L1
    kinds = ("graph", "eval", "train", "select") if not a.only else tuple(a.only.split(","))
    if "graph" in kinds or "eval" in kinds:
        ctx = L1.setup(engine_args(a, "eval"))
        if "graph" in kinds:
            cmd_graph(a, ctx)
        if "eval" in kinds:
            cmd_questions(a, ctx, "eval")
        del ctx
    for kind in ("train", "select"):
        if kind not in kinds:
            continue
        if table_qids(a.kb or a.ds, kind) is None:
            log(f"{a.kb or a.ds}: no LRN1 {kind} tables")
            continue
        ctx = L1.setup(engine_args(a, LABELS[kind]["kb" if a.kb else "ds"]))
        cmd_questions(a, ctx, kind)
        del ctx
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

def cmd_selftest(a=None):
    ok = [0]

    def check(c, msg):
        if not c:
            stop(f"selftest: {msg}")
        ok[0] += 1

    n = 7
    s1 = (np.asarray([0, 2, 3, 3, 4, 4, 4, 4]), np.asarray([1, 2, 0, 6], dtype=np.int32))       # 0->1, 0->2, 1->0, 3->6
    s2 = (np.asarray([0, 1, 1, 2, 2, 2, 2, 2]), np.asarray([1, 5], dtype=np.int32))             # 0->1 (again), 2->5
    tip, tcol = transpose_union([(None, None), s1, s2], n)
    check(tip.tolist() == [0, 1, 2, 3, 3, 3, 4, 5], f"transpose indptr {tip.tolist()}")
    check(tcol.tolist() == [1, 0, 0, 2, 3], f"transpose col {tcol.tolist()}")
    tip0, tcol0 = transpose_union([(None, None)], n)
    check(tip0.tolist() == [0] * (n + 1) and tcol0.size == 0, "the empty union")
    goff, gids = golds_flat([np.asarray([5, 3, 5]), np.asarray([], dtype=np.int64), [2]])
    check(goff.tolist() == [0, 2, 2, 3] and gids.tolist() == [3, 5, 2], f"golds {goff.tolist()} {gids.tolist()}")
    check(set(LABELS) == {"train", "select"} and KIND_PATS["train"] == ("fit_*.npz", "train_*.npz"), "the populations")
    print(f"zlrn2p selftest PASS ({ok[0]} checks); module {module_sha()}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    p = sub.add_parser("pack")
    p.add_argument("--ds")
    p.add_argument("--kb")
    p.add_argument("--host", action="store_true")
    p.add_argument("--only", default="")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return cmd_selftest(a)
    if bool(a.ds) == bool(a.kb):
        stop("give one of --ds and --kb")
    return cmd_pack(a)


if __name__ == "__main__":
    raise SystemExit(main())
