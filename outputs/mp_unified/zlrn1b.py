"""LRN1 (docs/LRN1_JOINT_MODEL.md) part (b): the candidate tables the joint models read.

No weight is fitted here and nothing of zlrn0.py, zlrn0c.py or the modules they import is edited. For a question it builds the 11 lists of UNI10 and UNI13
exactly as zlrn0.census_range does (the same code path: zbrg1.states, zuni3, zuni6, zuni7, zuni9, zuni13), fuses the set's distinct lists with RRF (k = 60, uncut) and keeps
the first M = 10,000 nodes of that order: the question's CANDIDATES, in the order LRN0 L0 measured (union ALL 97.68 at its end, 96.52 at 5,000, 94.62 at 2,500).

Per candidate the table holds what the models read and nothing that uses a gold at read time:
  pos   its place in the fused order (0-based), ids its node, rk the rank in each of the 11 lists (0 = not in the list; the lists as built, A uncut), cos its e3v cosine with
  the question; and, only in a TRAINING table, lab (1 = a gold of the question) and w (the weight of the row in the loss).
Per question: the e3v question vector, four numbers from the lists alone (top-1 and mean top-5 dense cosine, log1p of the walk's size and of the fused order's size), the number of
golds, the golds inside the first 2,500 / 5,000 / 10,000 candidates, and the golds inside u7n's pool (A Bn Bnq C Dn Dnq E, first 2,500; u7 on a one-type set).

Two kinds of table:
  full     every one of the first M candidates; read questions (development, select, held-out) and any question whose graph a model message-passes over.
  sampled  a training question: every gold among the candidates and a stratified sample of the other candidates, six position bands [0,25) [25,100) [100,500) [500,2500)
           [2500,5000) [5000,10000) with quotas 25, 75, 128, 160, 96, 64; a band with fewer non-gold candidates keeps them all; the weight w of a kept non-gold row is the band's
           non-gold count over the number kept (a gold's is 1), so the weighted sum of a band's rows is its size (gate G-B1). The draw is seeded by (set, question).

    python -E -P -B outputs/mp_unified/zlrn1b.py selftest
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zlrn1b.py build --ds D | --kb K --label eval --chunk-pos 0:3 [--full] --host
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zlrn1b.py build --ds D | --kb K --label fit|select|train|dev --lo A --hi B [--full] --host
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zlrn1b.py rows --ds D | --kb K --host      # the row-level graph table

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
import zlib  # noqa: E402

import numpy as np  # noqa: E402

DOC = "docs/LRN1_JOINT_MODEL.md"
OUT = Path(os.environ["LRN1_OUT"]) if os.environ.get("LRN1_OUT") else ROOT / "outputs" / "lrn1"      # the override is for a trial run outside the record
LISTS = ("A", "B", "C", "D", "Br", "Dr", "Bn", "Dn", "Bnq", "Dnq", "E")                              # zlrn0.LISTS, restated so the selftest runs without the engine
M_MAX = 10000
BANDS = (0, 25, 100, 500, 2500, 5000, 10000)
QUOTA = (25, 75, 128, 160, 96, 64)
QNUM = ("top1_cos", "top5_mean_cos", "log1p_walk_size", "log1p_fused_size")
ROWCOLS = ("log1p_len_s0", "log1p_len_s1", "log1p_len_s2", "log1p_in_degree", "log1p_rel_distinct", "rel_entropy_bits", "rel_top_share")
K_RRF = 60
NBIG = 10 ** 9


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] zlrn1b: {msg}", flush=True)


def stop(msg):
    print(f"zlrn1b: STOP: {msg}", flush=True)
    raise SystemExit(2)


def wjson(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


def rjson(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def atomic_savez(path, **arrs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrs)
    os.replace(tmp, path)


def module_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


# ── the pure part: one question's table ──────────────────────────────────────

def band_of(pos):
    return np.searchsorted(np.asarray(BANDS[1:], dtype=np.int64), np.asarray(pos, dtype=np.int64), side="right")


def rank_matrix(L, cand, scratch):
    """uint16 [len(cand), 11]: the 1-based rank of each candidate in each list (0 = absent, 65,535 = rank 65,535 or beyond). `scratch` is a zero int32 array over the nodes, left zero."""
    cand = np.asarray(cand, dtype=np.int64)
    rk = np.zeros((cand.size, len(LISTS)), dtype=np.uint16)
    for j, x in enumerate(LISTS):
        lst = np.asarray(L[x], dtype=np.int64)
        if lst.size:
            scratch[lst] = np.arange(1, lst.size + 1, dtype=np.int64).clip(max=65535).astype(np.int32)
            rk[:, j] = scratch[cand].astype(np.uint16)
            scratch[lst] = 0
    return rk


def sample_rows(pos_gold, m, rng):
    """The rows a sampled table keeps among m candidates: every gold and, per band, up to QUOTA non-golds. Returns (kept positions in order, weights, non-gold count per band)."""
    is_g = np.zeros(m, dtype=bool)
    is_g[np.asarray(pos_gold, dtype=np.int64)] = True
    keep, wts, bneg = [], [], []
    for b in range(len(QUOTA)):
        lo, hi = BANDS[b], min(BANDS[b + 1], m)
        neg = np.flatnonzero(~is_g[lo:hi]) + lo if hi > lo else np.empty(0, dtype=np.int64)
        bneg.append(int(neg.size))
        if neg.size <= QUOTA[b]:
            pick = neg
        else:
            pick = np.sort(rng.choice(neg, size=QUOTA[b], replace=False))
        keep.append(pick)
        wts.append(np.full(pick.size, neg.size / max(pick.size, 1), dtype=np.float32))
    gp = np.flatnonzero(is_g)
    pos = np.concatenate(keep + [gp])
    w = np.concatenate(wts + [np.ones(gp.size, dtype=np.float32)])
    o = np.argsort(pos, kind="stable")
    return pos[o], w[o], np.asarray(bneg, dtype=np.int64)


def question_table(L, fall, g, cosv, scratch, full, rng):
    """One question's table. L: the 11 lists by name; fall: the fused order (uncut); g: the golds; cosv: the e3v cosine of every node; full: every one of the first M rows."""
    cand = np.asarray(fall[:M_MAX], dtype=np.int64)
    m = int(cand.size)
    g = np.unique(np.asarray(g, dtype=np.int64))
    lab_all = np.isin(cand, g)
    gold_pos = np.flatnonzero(lab_all)
    if full:
        pos = np.arange(m, dtype=np.int64)
        w = np.ones(m, dtype=np.float32)
        bneg = np.bincount(band_of(np.flatnonzero(~lab_all)), minlength=len(QUOTA)).astype(np.int64)
    else:
        pos, w, bneg = sample_rows(gold_pos, m, rng)
    ids = cand[pos]
    rk_all = rank_matrix(L, ids, scratch)
    return {"pos": pos.astype(np.int16), "ids": ids.astype(np.int32), "rk": rk_all, "cos": np.asarray(cosv, dtype=np.float32)[ids].astype(np.float16),
            "lab": lab_all[pos].astype(np.uint8), "w": w, "bneg": bneg, "ng": int(g.size), "cov": np.asarray([int((gold_pos < n).sum()) for n in (2500, 5000, 10000)], dtype=np.int64)}


def q_numbers(cosv, dn, walk_size, fall_size):
    c5 = np.asarray(cosv, dtype=np.float32)[np.asarray(dn[:5], dtype=np.int64)]
    return np.asarray([float(c5[0]), float(c5.mean()), float(np.log1p(walk_size)), float(np.log1p(fall_size))], dtype=np.float32)


def g_b1(tabs, full):
    """G-B1, on a shard's questions: rows sorted and inside M; node ids unique; every row in at least one list; the golds are all kept; a sampled table's weights sum to each
    band's non-gold count; a gold's weight is 1; the golds inside the first 2,500 / 5,000 / 10,000 nest."""
    bad = []
    for i, t in enumerate(tabs):
        pos, ids, rk, lab, w = t["pos"].astype(np.int64), t["ids"], t["rk"], t["lab"], t["w"]
        if pos.size and (np.any(np.diff(pos) <= 0) or pos[0] < 0 or pos[-1] >= M_MAX):
            bad.append(f"q{i}: rows not strictly increasing inside M")
        if np.unique(ids).size != ids.size:
            bad.append(f"q{i}: a node twice")
        if rk.size and not np.all(rk.sum(axis=1, dtype=np.int64) > 0):
            bad.append(f"q{i}: a candidate in no list")
        if int(lab.sum()) != int(t["cov"][2]):
            bad.append(f"q{i}: golds kept {int(lab.sum())} != golds among the candidates {int(t['cov'][2])}")
        if np.any(w[lab == 1] != 1.0):
            bad.append(f"q{i}: a gold's weight is not 1")
        if not (t["cov"][0] <= t["cov"][1] <= t["cov"][2] <= t["ng"]):
            bad.append(f"q{i}: the coverage does not nest")
        if full:
            if not np.array_equal(pos, np.arange(pos.size)):
                bad.append(f"q{i}: a full table with gaps")
        else:
            bw = np.bincount(band_of(pos[lab == 0]), weights=w[lab == 0].astype(np.float64), minlength=len(QUOTA))
            if not np.allclose(bw, t["bneg"].astype(np.float64), rtol=1e-5, atol=1e-4):
                bad.append(f"q{i}: weighted band sizes {bw.tolist()} != {t['bneg'].tolist()}")
        if len(bad) >= 5:
            break
    return bad


def stack(tabs, qids, qvecs, qnums, pool_u7n):
    """The shard's arrays: row arrays concatenated with an offset per question."""
    cat = np.concatenate
    off = np.zeros(len(tabs) + 1, dtype=np.int64)
    off[1:] = np.cumsum([t["ids"].size for t in tabs])
    return {"qid": np.asarray(qids, dtype=np.int32), "off": off, "ids": cat([t["ids"] for t in tabs]) if tabs else np.empty(0, np.int32),
            "pos": cat([t["pos"] for t in tabs]) if tabs else np.empty(0, np.int16),
            "rk": cat([t["rk"] for t in tabs]) if tabs else np.empty((0, len(LISTS)), np.uint16),
            "cos": cat([t["cos"] for t in tabs]) if tabs else np.empty(0, np.float16),
            "lab": cat([t["lab"] for t in tabs]) if tabs else np.empty(0, np.uint8), "w": cat([t["w"] for t in tabs]) if tabs else np.empty(0, np.float32),
            "bneg": np.stack([t["bneg"] for t in tabs]) if tabs else np.empty((0, len(QUOTA)), np.int64), "ng": np.asarray([t["ng"] for t in tabs], dtype=np.int32),
            "cov": np.stack([t["cov"] for t in tabs]).astype(np.int32) if tabs else np.empty((0, 3), np.int32), "qvec": np.stack(qvecs).astype(np.float16) if tabs else np.empty((0, 0), np.float16),
            "qnum": np.stack(qnums).astype(np.float32) if tabs else np.empty((0, len(QNUM)), np.float32), "pool_u7n": np.asarray(pool_u7n, dtype=np.int32)}


def seed_of(name, q):
    return [zlib.crc32(name.encode("utf-8")), int(q)]


# ── the row-level graph table ────────────────────────────────────────────────

def relation_stats(ip, eptr, erel, n, nrel):
    """Per node, over the relation ids of the entries of its row in the typed store: (distinct, entropy in bits, top relation's share). An empty row is (0, 0, 1)."""
    ip = np.asarray(ip, dtype=np.int64)
    eptr = np.asarray(eptr, dtype=np.int64)
    per = np.diff(eptr[ip])                                                          # relation ids per node
    node = np.repeat(np.arange(n, dtype=np.int64), per)
    key = node * np.int64(max(nrel, 1)) + np.asarray(erel, dtype=np.int64)
    u, cnt = np.unique(key, return_counts=True)
    un = u // np.int64(max(nrel, 1))
    tot = per.astype(np.float64)
    p = cnt / tot[un]
    distinct = np.bincount(un, minlength=n).astype(np.float64)
    ent = np.bincount(un, weights=-p * np.log2(p), minlength=n)
    top = np.ones(n, dtype=np.float64)
    if un.size:
        first = np.r_[0, np.flatnonzero(np.diff(un)) + 1]
        top[un[first]] = np.maximum.reduceat(p, first)
    return distinct, ent, top


def row_table(lens, indeg, rel):
    """float16 [n, 7] (ROWCOLS): log1p of the three stores' row lengths and of the in-degree, then the relation columns (distinct as log1p)."""
    n = lens[0].size
    if rel is None:                                                                  # one relation type at most: its row is one type when non-empty
        any_len = (lens[0] + lens[1] + lens[2]) > 0
        distinct, ent, top = any_len.astype(np.float64), np.zeros(n), np.ones(n)
    else:
        distinct, ent, top = rel
    cols = [np.log1p(lens[0]), np.log1p(lens[1]), np.log1p(lens[2]), np.log1p(indeg), np.log1p(distinct), ent, top]
    return np.stack([np.asarray(c, dtype=np.float64) for c in cols], axis=1).astype(np.float16)


# ── the engine side ──────────────────────────────────────────────────────────

def setup(a):
    """(name, op, d, src, fams, plen, st9, rst, RV, plan, one_type, order, crange): zlrn0.cmd_screen's and zlrn0c.cmd_cost's set-up for a source the label names."""
    import zbrg1 as B
    import zdrp1 as D1
    import zgst1 as G
    import zlrn0 as Z0
    import zlrn0c as C0
    import zpl5g as Z5
    import zuni1 as U1
    import zuni9 as U9
    import zuni13 as U13
    if Z0.nb is None:
        stop("numba is not importable: run through zfastx/pylib_run.py on the host")
    order, crange = None, None
    if a.cmd == "rows" or a.label == "eval":
        name, op, src, order, crange, _nch = B.load(a)
    elif a.kb:
        import zstk3 as T3
        name = a.kb
        T3.HOSTMODE = bool(a.host)
        op, src = C0.load_kb_train_source(a.kb, a.label, None)
    else:
        import zpl6g as Z6
        name = a.ds
        Z6.prepare(bool(a.host))
        op, src = C0.load_train_source(a.ds, a.label, None)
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
    rst, rrec = None, None
    if not one_type:
        eptr, erel, rrec = U13.load_rels(name, fams[2], U13.OUT / name)
        rst = U13.RelStores(st9, eptr, erel)
    plan = Z5.Plan5([Z0.CELL, Z0.KCELL])
    return name, op, d, src, fams, plen, st9, rst, RV, plan, one_type, order, crange, pool_f


def lists_for_question(Z0, U3, U6, U7, U9, U13, B, d, fams, plen, st9, rst, RV, op, plan, stt, qv, cosv, q, one_type):
    """The 11 lists of one question: zlrn0.census_range's code, line for line, without the walker and the grades."""
    dn = np.asarray(d.dense[q], dtype=np.int64)
    (wkey,) = list(plan.walks)
    wk = stt.W[wkey]
    a = U6.walk_order(dn, wk.exp, wk.ro["q"])
    layers, cut = U3.expand(dn[:Z0.SEEDS], fams, plen)
    u, s = U3.scores(layers, Z0.STEPS, Z0.ALPHA)
    du, ds = U3.scores(layers, Z0.STEPS, Z0.ALPHA_D)
    L = {"A": a, "B": U3.ranked(u, s)[:Z0.LIST_B], "C": dn[:Z0.LIST_B], "D": U3.ranked(du, ds)[:Z0.LIST_B]}
    lr = U9.wlayers(layers, st9, cosv, "rank")
    L["Br"], L["Dr"] = U9.worder(lr, Z0.ALPHA), U9.worder(lr, Z0.ALPHA_D)
    if one_type:
        L["Bn"], L["Dn"], L["Bnq"], L["Dnq"] = L["B"], L["D"], L["Br"], L["Dr"]
    else:
        rs = (RV @ np.asarray(qv, dtype=np.float32)).astype(np.float64)
        lw = U13.rlayers(layers, rst, Z0.Z1, rs, "uni", True)
        L["Bn"], L["Dn"] = U9.worder(lw, Z0.ALPHA), U9.worder(lw, Z0.ALPHA_D)
        lw = U13.rlayers(layers, rst, cosv, rs, "rank", True)
        L["Bnq"], L["Dnq"] = U9.worder(lw, Z0.ALPHA), U9.worder(lw, Z0.ALPHA_D)
    f = U6.rrf_pool([L["A"], L["B"], L["C"], L["D"]], Z0.K_RRF, Z0.NBIG)
    L["E"], _ec = U7.e_list("fused", Z0.FEED, dn, f, fams, plen)
    return L, dn, a


def build_range(a, ctx, lo, hi, full):
    """The shard's tables for the questions lo..hi. Returns (arrays, gates dict, seconds)."""
    import zbrg1 as B
    import zlrn0 as Z0
    import zpl3g as Z3
    import zuni3 as U3
    import zuni6 as U6
    import zuni7 as U7
    import zuni9 as U9
    import zuni13 as U13
    name, op, d, src, fams, plen, st9, rst, RV, plan, one_type, _o, _c, _pf = ctx
    lu, la = Z0.lists_of(one_type)
    ns = U9.NodeScores(d, lo, hi)
    scratch = np.zeros(int(d.n), dtype=np.int32)
    tabs, qids, qvecs, qnums, pool_u7n = [], [], [], [], []
    a_bad = 0
    t0 = time.time()
    for q, stt, _seeds, qv in B.states(op, d, plan, lo, hi):
        g = np.unique(np.asarray(d.golds[q], dtype=np.int64))
        cosv = ns.row(q)
        L, dn, aorder = lists_for_question(Z0, U3, U6, U7, U9, U13, B, d, fams, plen, st9, rst, RV, op, plan, stt, qv, cosv, q, one_type)
        P = np.zeros(plan.C, dtype=np.int16)
        S = np.zeros(plan.C, dtype=np.int32)
        Z3.grade3(plan, stt, g, P, S)
        a_bad += int(aorder.size != int(S[0]) or int(np.isin(g, aorder).sum()) != int(P[0]) or np.unique(aorder).size != aorder.size)
        fall = U6.rrf_pool([L[x] for x in la], K_RRF, NBIG)
        pool = U6.rrf_pool([L[x] for x in lu], K_RRF, NBIG)[:Z0.N_POOL]
        rng = np.random.default_rng(seed_of(name, q))
        t = question_table(L, fall, g, cosv, scratch, full, rng)
        tabs.append(t)
        qids.append(q)
        qvecs.append(np.asarray(qv, dtype=np.float32))
        qnums.append(q_numbers(cosv, dn, aorder.size, fall.size))
        pool_u7n.append(int(np.isin(g, pool).sum()))
    bad = g_b1(tabs, full)
    gates = {"G-B1": bad or "PASS", "G-F0_questions_differing": int(a_bad)}
    if a_bad:
        gates["G-F0"] = f"{a_bad} questions where A differs from the engine's walk pool"
    return stack(tabs, qids, qvecs, qnums, pool_u7n), gates, time.time() - t0


def g_b0(name, c, arrs):
    """G-B0: against LRN0 L0's own chunk file of the same chunk (when it is here): the golds in u7n's pool, and the golds among the first 2,500 / 5,000 / 10,000 of the fused order."""
    import zlrn0 as Z0
    p = Z0.OUT / name / f"scr_dev_c{c:04d}.npz"
    if not p.is_file():
        return "NO_L0_FILE"
    z = np.load(p, allow_pickle=False)
    try:
        qw, qwc, gw, gwc = z["qw"], [str(x) for x in z["qwcols"]], z["gw"], [str(x) for x in z["gwcols"]]
    finally:
        z.close()
    bad = []
    qi, wi = {x: k for k, x in enumerate(qwc)}, {x: k for k, x in enumerate(gwc)}
    if not np.array_equal(qw[:, qi["q"]], arrs["qid"].astype(np.int64)):
        return "the questions differ"
    if not np.array_equal(qw[:, qi["pool_golds"]], arrs["pool_u7n"].astype(np.int64)):
        bad.append("golds in u7n's pool differ")
    if not np.array_equal(qw[:, qi["ng"]], arrs["ng"].astype(np.int64)):
        bad.append("gold counts differ")
    rf = gw[:, wi["r_fall"]]
    for k, n in enumerate((2500, 5000, 10000)):
        cnt = np.bincount(np.searchsorted(arrs["qid"], gw[rf <= n, wi["q"]]), minlength=arrs["qid"].size)
        if not np.array_equal(cnt, arrs["cov"][:, k].astype(np.int64)):
            bad.append(f"golds among the first {n} candidates differ")
    return bad or "PASS"


def out_dir(name):
    return OUT / "t" / name


def cmd_build(a):
    ctx = setup(a)
    name, op, d, src, fams, plen, st9, rst, RV, plan, one_type, order, crange, pool_f = ctx
    od = out_dir(name)
    full = bool(a.full)
    spans = []
    if a.label == "eval":
        lo_p, hi_p = (int(x) for x in a.chunk_pos.split(":"))
        for pos in range(lo_p, hi_p):
            c = order[pos]
            lo, hi = crange(c, src.nq)
            spans.append((f"eval_c{c:04d}", lo, hi, c))
    else:
        lo, hi = int(a.lo), min(int(a.hi), src.nq)
        if hi <= lo:
            stop(f"{name} {a.label}: the range {a.lo}:{a.hi} is empty ({src.nq} questions)")
        spans.append((f"{a.label}_{lo:05d}_{hi:05d}", lo, hi, None))
    for stem, lo, hi, c in spans:
        path = od / f"{stem}.npz"
        if path.is_file():
            log(f"{name}: {stem} is already built")
            continue
        arrs, gates, secs = build_range(a, ctx, lo, hi, full or a.label == "eval")
        if c is not None:
            gates["G-B0"] = g_b0(name, c, arrs)
        bad = {k: v for k, v in gates.items() if k.startswith("G-") and v not in ("PASS", "NO_L0_FILE") and not k.endswith("questions_differing")}
        meta = {"stage": "LRN1 (b)", "declared_in": DOC, "module_sha256_16": module_sha(), "set": name, "label": a.label, "lo": lo, "hi": hi, "full": bool(full or a.label == "eval"),
                "questions": int(arrs["qid"].size), "rows": int(arrs["ids"].size), "m_max": M_MAX, "lists": list(LISTS), "gates": gates, "seconds": round(secs, 1),
                "seconds_per_question": round(secs / max(arrs["qid"].size, 1), 3), "one_type": bool(one_type), "stores": list(pool_f), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        wjson(od / f"{stem}.json", meta)
        if bad:
            stop(f"{name} {stem}: {bad}")
        atomic_savez(path, **arrs)
        log(f"{name}: {stem}: {arrs['qid'].size} questions, {arrs['ids'].size} rows, gates {gates}, {secs:.0f} s ({secs / max(arrs['qid'].size, 1):.2f} s per question)")
    return 0


def cmd_rows(a):
    import zgst1 as G
    import zlrn0 as Z0
    import zuni13 as U13
    ctx = setup(a)
    name, op, d, src, fams, plen, st9, rst, RV, plan, one_type, order, crange, pool_f = ctx
    n = int(d.n)
    lens = [np.diff(np.asarray(f.indptr)).astype(np.int64) for f in fams]
    indeg = G.in_degree(d, pool_f, n)
    rel = None
    if not one_type:
        eptr, erel, rrec = U13.load_rels(name, fams[2], U13.OUT / name)
        rel = relation_stats(np.asarray(fams[2].indptr), eptr, erel, n, int(rrec["relations"]))
    tab = row_table(lens, indeg, rel)
    od = out_dir(name)
    od.mkdir(parents=True, exist_ok=True)
    tmp = od / f"rowfeat.npy.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, tab)
    os.replace(tmp, od / "rowfeat.npy")
    wjson(od / "rowfeat.json", {"stage": "LRN1 (b) row table", "declared_in": DOC, "module_sha256_16": module_sha(), "set": name, "nodes": n, "columns": list(ROWCOLS), "one_type": bool(one_type),
                                "stores": list(pool_f), "sha256": hashlib.sha256(tab.tobytes()).hexdigest(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log(f"{name}: row table {tab.shape} written")
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

def cmd_selftest(a=None):
    ok = [0]

    def check(cond, msg):
        if not cond:
            stop(f"selftest FAILED: {msg}")
        ok[0] += 1

    rng0 = np.random.default_rng(7)
    n = 40000
    scratch = np.zeros(n, dtype=np.int32)
    fall = rng0.permutation(n)[:12000]
    L = {x: rng0.permutation(fall)[: int(rng0.integers(50, 6000))] for x in LISTS}
    L["Bn"], L["Dn"] = L["B"], L["D"]
    cosv = rng0.standard_normal(n).astype(np.float32) * 0.1
    g = np.concatenate([fall[[3, 40, 700, 2600, 9000]], np.asarray([n - 1]) if (n - 1) not in fall[:10000] else np.asarray([], dtype=np.int64)])
    # rank_matrix: a rank is the list's 1-based place, 0 when absent, and the scratch comes back zero
    cand = fall[:10000]
    rk = rank_matrix(L, cand, scratch)
    check(not scratch.any(), "scratch left dirty")
    j = LISTS.index("C")
    for i in (0, 5, 9999):
        w = np.flatnonzero(L["C"] == cand[i])
        check(rk[i, j] == (int(w[0]) + 1 if w.size else 0), "rank of a candidate in a list")
    check(np.array_equal(rk[:, LISTS.index("Bn")], rk[:, LISTS.index("B")]), "Bn = B when the lists are")
    # a full table keeps all 10,000 rows, labels the golds, and passes G-B1
    t = question_table(L, fall, g, cosv, scratch, True, np.random.default_rng(1))
    check(t["ids"].size == 10000 and t["pos"][-1] == 9999, "full table size")
    check(int(t["lab"].sum()) == 5 and set(cand[t["lab"] == 1].tolist()) == set(g[np.isin(g, cand)].tolist()), "gold labels")
    check(t["cov"].tolist() == [3, 4, 5], f"coverage nesting {t['cov'].tolist()}")
    check(np.array_equal(t["cos"].astype(np.float32), cosv[t["ids"]].astype(np.float16).astype(np.float32)), "cosine column")
    # the L lists in this test cover only part of fall: force every candidate into some list so G-B1's 'in a list' line can hold
    L["A"] = fall.copy()
    t = question_table(L, fall, g, cosv, scratch, True, np.random.default_rng(1))
    check(g_b1([t], True) == [], f"G-B1 on a full table: {g_b1([t], True)}")
    # a sampled table keeps every gold, respects the quotas, and its weights sum to each band's non-gold count
    ts = question_table(L, fall, g, cosv, scratch, False, np.random.default_rng(seed_of("x", 3)))
    check(g_b1([ts], False) == [], f"G-B1 on a sampled table: {g_b1([ts], False)}")
    kept = band_of(ts["pos"][ts["lab"] == 0])
    check(all(int((kept == b).sum()) <= QUOTA[b] for b in range(len(QUOTA))), "quota respected")
    check(int(ts["lab"].sum()) == 5, "every gold kept")
    check(ts["ids"].size <= sum(QUOTA) + 5, "sampled size")
    check(np.allclose(np.bincount(band_of(t["pos"][t["lab"] == 0]), minlength=len(QUOTA)), ts["bneg"]), "band non-gold counts equal the full table's")
    # determinism: the same seed gives the same rows, another seed another sample
    ts2 = question_table(L, fall, g, cosv, scratch, False, np.random.default_rng(seed_of("x", 3)))
    ts3 = question_table(L, fall, g, cosv, scratch, False, np.random.default_rng(seed_of("x", 4)))
    check(np.array_equal(ts["ids"], ts2["ids"]), "deterministic draw")
    check(not np.array_equal(ts["ids"], ts3["ids"]), "another question draws differently")
    # a question with fewer candidates than a band's quota keeps every row
    tiny = question_table({x: fall[:30] for x in LISTS}, fall[:30], fall[[2]], cosv, scratch, False, np.random.default_rng(1))
    check(tiny["ids"].size == 30 and np.all(tiny["w"] == 1.0), "a tiny question keeps all rows at weight 1")
    # the stacked shard and its offsets
    arrs = stack([t, ts, tiny], [5, 6, 7], [np.zeros(8, np.float32)] * 3, [np.zeros(4, np.float32)] * 3, [1, 2, 3])
    check(arrs["off"].tolist() == [0, 10000, 10000 + ts["ids"].size, 10030 + ts["ids"].size], "offsets")
    check(arrs["ids"].shape[0] == arrs["rk"].shape[0] == arrs["w"].shape[0], "row arrays share their length")
    # G-B1 catches a broken table
    broken = dict(ts)
    broken["w"] = ts["w"] * 2
    check(g_b1([broken], False) != [], "G-B1 notices wrong weights")
    broken = dict(ts)
    broken["lab"] = np.zeros_like(ts["lab"])
    check(g_b1([broken], False) != [], "G-B1 notices a lost gold")
    # relation stats on a hand-made store: node 0 has relations [0, 0, 1, 2], node 1 none, node 2 [1]
    ip = np.asarray([0, 2, 2, 3])                                                    # entries: node 0 -> 2 entries, node 1 -> 0, node 2 -> 1
    eptr = np.asarray([0, 2, 4, 5])                                                  # entry 0 has relations erel[0:2], entry 1 erel[2:4], entry 2 erel[4:5]
    erel = np.asarray([0, 0, 1, 2, 1])
    dist, ent, top = relation_stats(ip, eptr, erel, 3, 3)
    check(dist.tolist() == [3.0, 0.0, 1.0], f"distinct {dist.tolist()}")
    p = np.asarray([0.5, 0.25, 0.25])
    check(abs(ent[0] - float(-(p * np.log2(p)).sum())) < 1e-9 and ent[1] == 0 and ent[2] == 0, "entropy")
    check(top.tolist() == [0.5, 1.0, 1.0], f"top share {top.tolist()}")
    rt = row_table([np.asarray([1, 0, 2]), np.asarray([0, 0, 0]), np.asarray([3, 0, 0])], np.asarray([4, 0, 1]), None)
    check(rt.shape == (3, len(ROWCOLS)) and rt.dtype == np.float16 and rt[1, 4] == 0 and rt[0, 4] == np.float16(np.log1p(1.0)) and rt[1, 6] == 1.0, "row table without relation names")
    log(f"selftest PASS ({ok[0]} checks)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("build", "rows"):
        p = sub.add_parser(nm)
        p.add_argument("--ds")
        p.add_argument("--kb")
        p.add_argument("--host", action="store_true")
        p.add_argument("--out", default=None)                                           # a trial run outside the record
        if nm == "build":
            p.add_argument("--label", required=True, choices=("eval", "fit", "select", "train", "dev"))
            p.add_argument("--chunk-pos", default="0:3")
            p.add_argument("--lo", default=0)
            p.add_argument("--hi", default=0)
            p.add_argument("--full", action="store_true")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return cmd_selftest(a)
    if bool(a.ds) == bool(a.kb):
        stop("exactly one of --ds and --kb")
    if a.out:
        global OUT
        OUT = Path(a.out)
    return cmd_build(a) if a.cmd == "build" else cmd_rows(a)


if __name__ == "__main__":
    sys.exit(main())
