"""LRN1 L1a, the GNN's edges (docs/LRN1_JOINT_MODEL.md, section 4): the edges among a question's candidates, taken from the walk's three stores, with the edge numbers a model reads.

For each full table of zlrn1b (a question's first 10,000 candidates in the fused order) and the graph's stores, every entry (u, v) of a store with u and v both among the question's candidates is one
edge, kept once per store (the same pair in two stores is two edges). An edge's 8 numbers (float16), from the graph and the question vector alone, never a gold:
  store one-hot (3: the walk's stores in the order of the engine's `fams`);
  0.5 * log(1 + the number of relation ids on the entry) (a typed entry of a one-relation graph counts one);
  the mean over the entry's relation ids of three relation numbers: 0.1 * log(1 + the relation's entries), 0.1 * log(1 + its entries per distinct source), 0.1 * log(1 + its entries per distinct target);
  the largest cosine of the question vector with the name vector of the entry's relations (0 on an entry with none).
The module reads the table and the graph; it writes edges only, and never changes a table.

    python -E -P -B outputs/mp_unified/zlrn1e.py selftest
    python -E -B outputs/mp_unified/zfastx.py run outputs/mp_unified/zlrn1e.py probe --ds|--kb SET --host [--n 16]
    python -E -B outputs/mp_unified/zfastx.py run outputs/mp_unified/zlrn1e.py edges --ds|--kb SET --host [--root outputs/lrn1] [--kinds eval,select,dev]

Run from the workspace root (on the host through zfastx and pylib_run).
"""
import argparse
import hashlib
import json
import os
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
for _p in (ROOT / "scripts", ROOT / "src", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

DOC = "docs/LRN1_JOINT_MODEL.md"
OUT = ROOT / "outputs" / "lrn1"
DE = 8
K_IN = 8                                                                         # the incoming edges a node keeps (section 4)
TYPED = 2                                                                       # the typed store's place in `fams` (the relation arrays describe it)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] zlrn1e: {msg}", flush=True)


def stop(msg):
    print(f"zlrn1e: STOP: {msg}", flush=True)
    raise SystemExit(2)


def module_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def seg_max(values, lens):
    """The largest value of each consecutive group (0 for an empty group)."""
    out = np.zeros(lens.size, dtype=np.float64)
    nz = np.flatnonzero(lens > 0)
    if nz.size:
        starts = (np.cumsum(lens) - lens)[nz]
        out[nz] = np.maximum.reduceat(values, starts)
    return out


class Rel:
    """The relation arrays of the typed store: per entry the relation ids (eptr, erel), the three numbers per relation and the name vectors."""

    def __init__(self, eptr, erel, nrel, ip, col, RV):
        self.eptr, self.erel, self.nrel, self.RV = np.asarray(eptr, dtype=np.int64), np.asarray(erel, dtype=np.int64), int(nrel), RV
        n = int(ip.size - 1)
        sz = np.int64(max(n, 1))
        src_of = np.repeat(np.arange(n, dtype=np.int64), np.diff(np.asarray(ip, dtype=np.int64)))
        ent = np.repeat(np.arange(self.eptr.size - 1, dtype=np.int64), np.diff(self.eptr))
        k = max(self.nrel, 1)
        cnt = np.bincount(self.erel, minlength=k).astype(np.float64)
        ds = np.bincount(np.unique(self.erel * sz + src_of[ent]) // sz, minlength=k).astype(np.float64)               # distinct sources per relation
        dt = np.bincount(np.unique(self.erel * sz + np.asarray(col, dtype=np.int64)[ent]) // sz, minlength=k).astype(np.float64)   # distinct targets
        self.stat = np.stack([0.1 * np.log1p(cnt), 0.1 * np.log1p(cnt / np.maximum(ds, 1)), 0.1 * np.log1p(cnt / np.maximum(dt, 1))], axis=1)


def question_edges(ids, stores, scratch, rel, rs, one_type, k_in=K_IN):
    """Edges among the candidates `ids` (int64 [m], distinct). stores: list of (indptr, col). scratch: int32 [n] of -1, restored on return. rel: Rel or None. rs: [nrel] question-name cosines or None.
    Returns (src int16 [E], dst int16 [E], ef float16 [E, 8]) after cap_edges: sorted by (dst, src), one edge per pair, at most k_in per dst (0 = no cap)."""
    m = ids.size
    scratch[ids] = np.arange(m, dtype=np.int32)
    S, T, F = [], [], []
    for k, (ip, col) in enumerate(stores):
        st = ip[ids].astype(np.int64)
        ln = ip[ids + 1].astype(np.int64) - st
        tot = int(ln.sum())
        if tot == 0:
            continue
        cs = np.cumsum(ln) - ln
        idx = np.repeat(st - cs, ln) + np.arange(tot, dtype=np.int64)
        src = np.repeat(np.arange(m, dtype=np.int32), ln)
        dst = scratch[col[idx]]
        keep = (dst >= 0) & (dst != src)
        if not keep.any():
            continue
        src, dst, ent = src[keep], dst[keep], idx[keep]
        f = np.zeros((src.size, DE), dtype=np.float32)
        f[:, k] = 1.0
        if k == TYPED:
            if rel is not None:
                nr = rel.eptr[ent + 1] - rel.eptr[ent]
                tr = int(nr.sum())
                f[:, 3] = 0.5 * np.log1p(nr)
                if tr:
                    cr = np.cumsum(nr) - nr
                    ir = np.repeat(rel.eptr[ent] - cr, nr) + np.arange(tr, dtype=np.int64)
                    r = rel.erel[ir]
                    own = np.repeat(np.arange(src.size, dtype=np.int64), nr)
                    den = np.maximum(nr, 1).astype(np.float64)
                    for c in range(3):
                        f[:, 4 + c] = np.bincount(own, weights=rel.stat[r, c], minlength=src.size) / den
                    if rs is not None:
                        f[:, 7] = seg_max(np.asarray(rs, dtype=np.float64)[r], nr)
            elif one_type:
                f[:, 3] = 0.5 * np.log1p(1.0)
        S.append(src.astype(np.int16))
        T.append(dst.astype(np.int16))
        F.append(f.astype(np.float16))
    scratch[ids] = -1
    if not S:
        return np.zeros(0, np.int16), np.zeros(0, np.int16), np.zeros((0, DE), np.float16)
    return cap_edges(np.concatenate(S), np.concatenate(T), np.concatenate(F), m, k_in)


def cap_edges(src, dst, ef, m, k_in):
    """One edge per (src, dst) pair: a pair in several stores keeps the largest of each number (the store flags become several-hot). Then each node keeps its k_in incoming edges from the candidates
    that stand first in the fused order (a row's index is its position, so the smallest src): the same candidates the question's order already favours."""
    key = dst.astype(np.int64) * np.int64(m) + src.astype(np.int64)
    o = np.argsort(key, kind="stable")
    key, src, dst, ef = key[o], src[o], dst[o], ef[o]
    first = np.r_[True, key[1:] != key[:-1]]
    gs = np.flatnonzero(first)
    ef = np.maximum.reduceat(ef, gs, axis=0)
    src, dst = src[gs], dst[gs]
    if k_in and src.size:
        d64 = dst.astype(np.int64)
        start = np.r_[True, d64[1:] != d64[:-1]]
        gstart = np.flatnonzero(start)
        grp = np.cumsum(start) - 1
        rank = np.arange(src.size) - gstart[grp]
        keep = rank < k_in
        src, dst, ef = src[keep], dst[keep], ef[keep]
    return src, dst, ef


# ── the engine side ──────────────────────────────────────────────────────────

def graph_for(a):
    """(name, stores, rel, scratch, one_type): the walk's stores and the relation arrays of the set, as zlrn1b.setup builds them."""
    import zlrn1b as L1
    import zuni13 as U13
    ctx = L1.setup(a)
    name, _op, d, _src, fams, _plen, _st9, _rst, RV, _plan, one_type, _o, _c, _pf = ctx
    n = int(d.n)
    stores = [(np.asarray(f.indptr), np.asarray(f.col)) for f in fams]
    rel = None
    if not one_type:
        eptr, erel, rrec = U13.load_rels(name, fams[TYPED], U13.OUT / name)
        rel = Rel(eptr, erel, int(rrec["relations"]), stores[TYPED][0], stores[TYPED][1], RV)
    return name, stores, rel, np.full(n, -1, dtype=np.int32), one_type


def tables_of(name, root, kinds):
    d = Path(root) / "t" / name
    out = []
    for kind in kinds:
        pats = {"eval": ("eval_c*.npz",), "select": ("select_*.npz",), "dev": ("dev_*.npz",), "fit": ("fit_*.npz",), "train": ("train_*.npz",)}[kind]
        for p in pats:
            out += sorted(d.glob(p))
    return out


def edges_of_table(npz, stores, rel, scratch, one_type, limit=None, k_in=K_IN):
    z = np.load(npz, allow_pickle=False)
    try:
        t = {k: z[k] for k in ("qid", "off", "ids", "qvec", "pos")}
    finally:
        z.close()
    nq = t["qid"].size if limit is None else min(int(limit), t["qid"].size)
    S, T, F, eoff, secs = [], [], [], [0], []
    for q in range(nq):
        a, b = int(t["off"][q]), int(t["off"][q + 1])
        if not np.array_equal(t["pos"][a:b].astype(np.int64), np.arange(b - a)):
            stop(f"{Path(npz).name}: question {q} is not a full table")
        t0 = time.time()
        rs = None
        if rel is not None and rel.RV is not None:
            rs = np.asarray(rel.RV, dtype=np.float32) @ t["qvec"][q].astype(np.float32)
        s, d, f = question_edges(t["ids"][a:b].astype(np.int64), stores, scratch, rel, rs, one_type, k_in)
        secs.append(time.time() - t0)
        S.append(s)
        T.append(d)
        F.append(f)
        eoff.append(eoff[-1] + s.size)
    return {"qid": t["qid"][:nq], "eoff": np.asarray(eoff, dtype=np.int64), "src": np.concatenate(S) if S else np.zeros(0, np.int16), "dst": np.concatenate(T) if T else np.zeros(0, np.int16),
            "ef": np.concatenate(F) if F else np.zeros((0, DE), np.float16)}, np.asarray(secs), np.diff(t["off"])[:nq]


def cmd_probe(a):
    name, stores, rel, scratch, one_type = graph_for(a)
    files = tables_of(name, OUT, ("eval",))
    if not files:
        stop(f"{name}: no eval table under {OUT / 't' / name}")
    res, secs, sizes = edges_of_table(files[0], stores, rel, scratch, one_type, limit=a.n)
    E = np.diff(res["eoff"])
    raw, _s0, _z0 = edges_of_table(files[0], stores, rel, scratch, one_type, limit=a.n, k_in=0)
    E0 = np.diff(raw["eoff"])
    indeg = [float((np.bincount(raw["dst"][raw["eoff"][q]:raw["eoff"][q + 1]].astype(np.int64), minlength=int(sizes[q])) > 0).mean()) for q in range(E0.size)]
    rec = {"set": name, "table": files[0].name, "questions": int(E.size), "pairs_uncapped_mean": float(E0.mean()), "pairs_uncapped_max": int(E0.max()), "share_nodes_with_an_incoming_edge": float(np.mean(indeg)), "k_in": K_IN, "candidates_per_question": float(sizes.mean()), "edges_mean": float(E.mean()), "edges_median": float(np.median(E)), "edges_max": int(E.max()),
           "edges_p90": float(np.percentile(E, 90)), "edges_per_node_mean": float((E / np.maximum(sizes, 1)).mean()), "seconds_per_question": float(secs.mean()), "bytes_per_question_mean": float((E * (2 + 2 + 2 * DE)).mean()),
           "stores": [int(np.sum(res["ef"][:, k] > 0)) for k in range(3)], "typed_edges_with_relation": int(np.sum(res["ef"][:, 3] > 0)), "relations": (None if rel is None else rel.nrel),
           "one_type": bool(one_type), "module": module_sha(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    od = OUT / "e" / name
    od.mkdir(parents=True, exist_ok=True)
    (od / "probe.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log(f"{name}: {json.dumps(rec)}")
    return 0


def cmd_edges(a):
    name, stores, rel, scratch, one_type = graph_for(a)
    root = Path(a.root)
    od = root / "e" / name
    od.mkdir(parents=True, exist_ok=True)
    for p in tables_of(name, root, a.kinds.split(",")):
        stem = p.stem
        out = od / f"{stem}.npz"
        if out.is_file():
            log(f"{name}: {stem} is already built")
            continue
        t0 = time.time()
        res, secs, sizes = edges_of_table(p, stores, rel, scratch, one_type)
        z = np.load(p, allow_pickle=False)
        try:
            same = np.array_equal(z["qid"], res["qid"])
        finally:
            z.close()
        E = np.diff(res["eoff"])
        bad = []
        if not same:
            bad.append("question ids differ from the table's")
        if res["src"].size and (int(res["src"].min()) < 0 or int(res["dst"].min()) < 0 or int(res["src"].max()) >= int(sizes.max()) or int(res["dst"].max()) >= int(sizes.max())):
            bad.append("an edge end outside its question's rows")
        meta = {"stage": "LRN1 (e) edges", "declared_in": DOC, "module_sha256_16": module_sha(), "set": name, "table": p.name, "questions": int(E.size), "edges": int(E.sum()), "edges_mean": float(E.mean()),
                "edges_max": int(E.max()), "seconds": round(time.time() - t0, 1), "G-E1": "PASS" if not bad else bad, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (od / f"{stem}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        if bad:
            stop(f"{name} {stem}: {bad}")
        tmp = od / f"{stem}.{os.getpid()}.tmp.npz"
        np.savez(tmp, **res)
        os.replace(tmp, out)
        log(f"{name}: {stem}: {E.size} questions, {int(E.sum())} edges (mean {E.mean():.0f}, max {int(E.max())}), {time.time() - t0:.0f} s")
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

def cmd_selftest():
    ok = [0]

    def check(c, msg):
        if not c:
            stop(f"selftest FAILED: {msg}")
        ok[0] += 1

    rng = np.random.default_rng(1)
    n = 60
    stores = []
    for _k in range(3):
        deg = rng.integers(0, 6, size=n)
        ip = np.r_[0, np.cumsum(deg)].astype(np.int64)
        col = rng.integers(0, n, size=int(ip[-1])).astype(np.int64)
        stores.append((ip, col))
    # relation arrays on the typed store: 0 to 3 relation ids per entry out of 5
    ne = stores[TYPED][1].size
    nr = rng.integers(0, 4, size=ne)
    eptr = np.r_[0, np.cumsum(nr)].astype(np.int64)
    erel = rng.integers(0, 5, size=int(eptr[-1])).astype(np.int64)
    RV = rng.standard_normal((5, 4)).astype(np.float32)
    rel = Rel(eptr, erel, 5, stores[TYPED][0], stores[TYPED][1], RV)
    qv = rng.standard_normal(4).astype(np.float32)
    rs = RV @ qv
    ids = rng.permutation(n)[:25].astype(np.int64)
    scratch = np.full(n, -1, dtype=np.int32)
    s, d, f = question_edges(ids, stores, scratch, rel, rs, False, k_in=0)
    check(np.all(scratch == -1), "the scratch is restored")
    # brute force: the pairs, the stores each pair is in, sorted by (dst, src), one edge per pair
    pos = {int(v): i for i, v in enumerate(ids)}
    pairs = {}
    ents = {}
    for k, (ip, col) in enumerate(stores):
        for i, u in enumerate(ids):
            for e in range(int(ip[u]), int(ip[u + 1])):
                v = int(col[e])
                if v in pos and pos[v] != i:
                    pairs.setdefault((pos[v], i), set()).add(k)
                    if k == TYPED:
                        ents.setdefault((pos[v], i), []).append(e)
    want_pairs = sorted(pairs)                                                        # (dst, src)
    check([(int(d[j]), int(s[j])) for j in range(s.size)] == want_pairs, f"one edge per pair, sorted by (dst, src) ({len(want_pairs)} edges)")
    check(all({k for k in range(3) if f[j, k] > 0} == pairs[(int(d[j]), int(s[j]))] for j in range(s.size)), "the store flags of a pair")
    check(f.shape == (len(want_pairs), DE) and f.dtype == np.float16, "edge array shape")
    # the relation numbers of a typed pair that has one entry, by hand
    done = False
    for (j, i), es_ in ents.items():
        r = erel[eptr[es_[0]]:eptr[es_[0] + 1]]
        if len(es_) == 1 and r.size:
            x = [y for y in range(s.size) if int(s[y]) == i and int(d[y]) == j][0]
            want = np.mean(rel.stat[r], axis=0)
            check(np.allclose(f[x, 4:7].astype(np.float32), want, atol=2e-3) and abs(float(f[x, 7]) - float(rs[r].max())) < 2e-3 and abs(float(f[x, 3]) - 0.5 * np.log1p(r.size)) < 2e-3, "typed edge numbers")
            done = True
            break
    check(done, "a typed pair with one entry exists in the fixture")
    # the cap: each dst keeps its smallest src, at most k
    s2, d2, f2 = question_edges(ids, stores, scratch, rel, rs, False, k_in=2)
    want2 = []
    for j in sorted({dd for dd, _ss in want_pairs}):
        want2 += [(j, ss) for dd, ss in want_pairs if dd == j][:2]
    check([(int(d2[y]), int(s2[y])) for y in range(s2.size)] == want2 and s2.size < s.size, f"the cap keeps each node's two first sources ({s2.size} of {s.size} edges)")
    # the relation stat of relation 0, by hand
    es = [(int(u), int(stores[TYPED][1][e])) for u in range(n) for e in range(int(stores[TYPED][0][u]), int(stores[TYPED][0][u + 1])) for x in erel[eptr[e]:eptr[e + 1]] if x == 0]
    cnt = len(es)
    want = [0.1 * np.log1p(cnt), 0.1 * np.log1p(cnt / max(len({a for a, _b in es}), 1)), 0.1 * np.log1p(cnt / max(len({b for _a, b in es}), 1))]
    check(np.allclose(rel.stat[0], want, atol=1e-9), "relation numbers")
    # a one-relation graph: typed entries carry one relation, no name vector
    s4, d4, f4 = question_edges(ids, stores, scratch, None, None, True, k_in=0)
    ty = f4[:, TYPED] > 0
    check(np.all(np.abs(f4[ty, 3].astype(np.float32) - 0.5 * np.log1p(1.0)) < 2e-3) and np.all(f4[:, 4:] == 0) and np.all(f4[~ty, 3] == 0), "one-type edge numbers")
    # no candidates adjacent
    s3, d3, f3 = question_edges(np.asarray([0], dtype=np.int64), stores, scratch, rel, rs, False)
    check(s3.size == 0 or np.all(s3 != d3), "no self loop")
    check(seg_max(np.asarray([1.0, 3.0, 2.0, 5.0]), np.asarray([2, 0, 2])).tolist() == [3.0, 0.0, 5.0], "segment maximum")
    log(f"selftest PASS ({ok[0]} checks)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    for nm in ("probe", "edges"):
        p = sub.add_parser(nm)
        p.add_argument("--ds")
        p.add_argument("--kb")
        p.add_argument("--host", action="store_true")
        p.add_argument("--label", default="eval")                                         # zlrn1b.setup reads it; the graph does not depend on it
        p.add_argument("--n", type=int, default=16)
        p.add_argument("--root", default=str(OUT))
        p.add_argument("--kinds", default="eval,select,dev")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return cmd_selftest()
    if bool(a.ds) == bool(a.kb):
        stop("exactly one of --ds and --kb")
    a.cmd_name = a.cmd
    a.cmd = "rows"                                                                      # zlrn1b.setup: the graph and the stores, no label population
    return cmd_probe(a) if a.cmd_name == "probe" else cmd_edges(a)


if __name__ == "__main__":
    sys.exit(main())
