"""UNI11 (docs/UNI11_LINK_PRECISION_SPLIT.md): the PPR lists of UNI6's `r4d` with each row's mass split by the precision of its
links instead of evenly, one function of the question and the graph for all ten datasets. No link is added or removed.

LNK1 found the missed golds of the weakest sets reachable but CROWDED: the walk splits a node's mass evenly over its row, so a gold
behind long rows starves. LNK2 found that no gold-free family of added edges lifts the pool, and GP1/GP2 that no universal link
filter keeps 95 percent of reach without keeping 86 to 100 percent of the links. GP1 section 15.8 found the links gold paths need
pointing at tails that rank high among their source's links by the pair dot of the two stored rows (a question-free, source-relative
order). UNI9 split the row by the target's cosine to the question. UNI11 splits it by the link's own precision: the pair cosine.

The pair cosine p(u, t) of a row entry u -> t: the inner product of the e3v rows of u and t (half-precision unit vectors, the rows
d.dvec gives), each product and sum in float64 (four interleaved partial sums), stored as float32. It does not see the question.
It is computed once per set and per store, aligned to the store's `col`, written to outputs/uni11/<set>/pair_<store>.npy with a
record (pairs.json: shapes, the file's sha256, the sha256 of the store's indptr and col, seconds, G-P0), and never committed.
One job computes it (an exclusive lock file); a job that finds the lock waits for the record.

The lists (UNI6's, each cut to its first 5,000 nodes): A = the walk's order; B, D = the PPR orders (five dense seeds, three steps,
alpha 0.15 and 0.05, structural + ner stores, the knn slot empty); C = the dense list. At every step of the split walk a node u
with mass x(u) gives each entry e of its row (every store, in store order, then row order; an entry repeated counts again, as in
the even walk) the share x(u) * w(e) / (sum of w over the row), with
    prank:  w = 1 / r, r = the entry's rank in its row by p(u, t), highest first, ties to the earlier entry;
    pqrank: w = 1 / r, r = the entry's rank by p(u, t) + s(t), s(t) = the cosine of the tail to the question (UNI9's float32
            node scores), the key summed in float64, ties to the earlier entry.
The nodes holding mass after each step are the even walk's (G-Q1, checked on every step). B_m, D_m = the split walk's orders.
Variants (RRF k = 60, first 2,500 nodes): `r4d` = A B C D (G-R1 against UNI6); `qrank` = A Br C Dr (UNI9's rank split by the
question, G-R3 against UNI9); `prank` = A Bp C Dp; `pqrank` = A Bpq C Dpq. Walk-alone reads: pB, pBrank, pBp, pBpq (the first
2,500 of B, Br, Bp, Bpq). The choice is among r4d, qrank, prank, pqrank (UNI1's rule, a tie to r4d). Nothing here names a dataset.
Imports zbrg1.py, zdrp1.py, zgst1.py, zpl2g.py, zpl3g.py, zpl5g.py, zuni1.py, zuni3.py, zuni4.py, zuni6.py and zuni9.py (none edited).

    python -E -P -B outputs/mp_unified/zuni11.py selftest
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zuni11.py screen --ds D | --kb K [--chunks N] [--shard I/K] [--only VARIANT] --host
    python -E -P -B outputs/mp_unified/zuni11.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zuni11.py choose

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
import hashlib  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

try:
    import numba as nb  # noqa: E402
except ImportError:      # the laptop has numba; on the host pylib_run.py puts it on the path
    nb = None

import zbrg1 as B  # noqa: E402
import zdrp1 as D1  # noqa: E402
import zgst1 as G  # noqa: E402
import zpl2g as P2  # noqa: E402
import zpl3g as Z3  # noqa: E402
import zpl5g as Z5  # noqa: E402
import zuni1 as U1  # noqa: E402
import zuni3 as U3  # noqa: E402
import zuni4 as U4  # noqa: E402
import zuni6 as U6  # noqa: E402
import zuni9 as U9  # noqa: E402

DOC = "docs/UNI11_LINK_PRECISION_SPLIT.md"
OUT = ROOT / "outputs" / "uni11"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS = U1.SEEDS
CELL, KCELL = U6.CELL, U6.KCELL
STEPS, ALPHA, ALPHA_D, LIST_B = U6.STEPS, U6.ALPHA, U6.ALPHA_D, U6.LIST_B
K_RRF = 60
N_POOL = 2500
PMODES = ("uni", "prank", "pqrank")                 # this kernel's mode ids 0..2; "uni" (the even split) is for G-Q0 and the self-test
MODES = ("uni", "rank", "prank", "pqrank")          # "rank" = UNI9's question rank split, run by UNI9's own kernel
EMAX = 131072                                       # entries per window of the pair computation (bounds the rows gathered at once)
P0_COMPUTE, P0_LOAD, P0_TOL, P0_SEED = 4096, 1024, 1e-6, 20261130
WAIT_POLL, WAIT_MAX = 60, 4 * 3600                  # a job that finds another job computing the pair cosines waits for its record
# name, mode, lists ("ABCD": RRF of A, B_m, C, D_m; "B": the first N_POOL of B_m)
VARIANTS = (("base", None, None), ("r4d", "uni", "ABCD"), ("qrank", "rank", "ABCD"), ("prank", "prank", "ABCD"), ("pqrank", "pqrank", "ABCD"),
            ("pB", "uni", "B"), ("pBrank", "rank", "B"), ("pBp", "prank", "B"), ("pBpq", "pqrank", "B"))
VN = tuple(v[0] for v in VARIANTS)
RUN = VN[1:]
CHOICE = ("r4d", "qrank", "prank", "pqrank")
R3 = ("qrank", "pB", "pBrank")                      # recomputed from UNI9 and checked against UNI9's files (G-R3)


# ── pair cosines ─────────────────────────────────────────────────────────────

def _pdots_py(Vu, si, VT, ti, out):
    D = Vu.shape[1]
    D4 = D - D % 4
    for k in range(si.shape[0]):
        a = si[k]
        b = ti[k]
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        for j in range(0, D4, 4):
            s0 += np.float64(Vu[a, j]) * np.float64(VT[b, j])
            s1 += np.float64(Vu[a, j + 1]) * np.float64(VT[b, j + 1])
            s2 += np.float64(Vu[a, j + 2]) * np.float64(VT[b, j + 2])
            s3 += np.float64(Vu[a, j + 3]) * np.float64(VT[b, j + 3])
        for j in range(D4, D):
            s0 += np.float64(Vu[a, j]) * np.float64(VT[b, j])
        out[k] = (s0 + s1) + (s2 + s3)


_pdots = nb.njit(cache=False, nogil=True)(_pdots_py) if nb is not None else _pdots_py


def pair_values(dvec, indptr, col):
    """p(u, t) for every entry of one store, aligned to `col` (float32). Windows of EMAX entries; a long row spans windows."""
    ip = np.asarray(indptr, dtype=np.int64)
    col = np.asarray(col)
    m = int(col.size)
    out = np.empty(m, dtype=np.float32)
    for e0 in range(0, m, EMAX):
        e1 = min(e0 + EMAX, m)
        src = np.searchsorted(ip, np.arange(e0, e1, dtype=np.int64), side="right") - 1
        U, si = np.unique(src, return_inverse=True)
        T, ti = np.unique(np.asarray(col[e0:e1], dtype=np.int64), return_inverse=True)
        Vu = np.ascontiguousarray(np.asarray(dvec(U), dtype=np.float32))
        VT = np.ascontiguousarray(np.asarray(dvec(T), dtype=np.float32))
        _pdots(Vu, si.astype(np.int64), VT, ti.astype(np.int64), out[e0:e1])
    return out


def g_p0(dvec, indptr, col, w, k, seed):
    """G-P0: k random entries (every entry of a store with at most k) recomputed as plain float64 inner products of the two rows; the stored value within P0_TOL."""
    ip = np.asarray(indptr, dtype=np.int64)
    col = np.asarray(col)
    m = int(col.size)
    if m == 0:
        return {"checked": 0, "bad": 0, "max_abs_diff": 0.0}
    e = np.arange(m, dtype=np.int64) if m <= k else np.random.default_rng(seed).integers(0, m, size=k)
    u = np.searchsorted(ip, e, side="right") - 1
    t = np.asarray(col[e], dtype=np.int64)
    ok_row = (ip[u] <= e) & (e < ip[u + 1])
    ref = (np.asarray(dvec(u), dtype=np.float64) * np.asarray(dvec(t), dtype=np.float64)).sum(axis=1)
    diff = np.abs(np.asarray(w, dtype=np.float64)[e] - ref)
    return {"checked": int(e.size), "bad": int((diff > P0_TOL).sum() + (~ok_row).sum()), "max_abs_diff": float(diff.max())}


def arr_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def compute_pairs(name, d, pool_f, fams, outd):
    rec = {"stage": "UNI11 pair cosines", "declared_in": DOC, "set": name, "n": int(d.n), "emax": EMAX, "dim": int(np.asarray(d.dvec(np.zeros(1, dtype=np.int64))).shape[1]),
           "definition": "p(u,t) = sum of float64 products of the e3v rows of u and t (four partial sums), stored as float32", "stores": {}}
    t0 = time.time()
    for f, fam in zip(pool_f, fams):
        ip, col = np.asarray(fam.indptr), np.asarray(fam.col)
        r = {"entries": int(col.size), "col_dtype": str(col.dtype), "indptr_sha256": arr_sha(ip), "col_sha256": arr_sha(col), "file": None}
        if col.size:
            t1 = time.time()
            w = pair_values(d.dvec, ip, col)
            r["seconds"] = round(time.time() - t1, 1)
            g = g_p0(d.dvec, ip, col, w, P0_COMPUTE, P0_SEED)
            r["G-P0"] = g
            if g["bad"]:
                stop(f"{name}: G-P0 failed on store {f} at computation: {g}")
            p = outd / f"pair_{f}.npy"
            tmp = outd / f"pair_{f}.npy.part"
            with open(tmp, "wb") as fh:
                np.save(fh, w)
            os.replace(tmp, p)
            r["file"], r["sha256"] = p.name, P2.sha256_file(p)
            r["quantiles"] = [float(x) for x in np.quantile(w, [0.0, 0.1, 0.5, 0.9, 1.0])]
            log(f"{name}: pair cosines of store {f}: {col.size} entries, {r['seconds']} s, G-P0 PASS ({g['checked']} entries, max diff {g['max_abs_diff']:.2e})")
            del w
        rec["stores"][f] = r
    rec["seconds"] = round(time.time() - t0, 1)
    rec["peak_gb"] = P2.peak_gb()
    rec["utc"] = utc()
    wjson(outd / "pairs.json", rec)
    return rec


def load_pairs(name, d, pool_f, fams, outd):
    """The pair arrays in store order, after G-P0: the record names these stores (indptr and col sha256), the file's sha256 is the
    recorded one, and P0_LOAD random entries recompute to the stored value."""
    rec = rjson(outd / "pairs.json")
    out, chk = [], {}
    for f, fam in zip(pool_f, fams):
        r = rec["stores"].get(f)
        ip, col = np.asarray(fam.indptr), np.asarray(fam.col)
        if r is None or r["entries"] != int(col.size) or r["indptr_sha256"] != arr_sha(ip) or r["col_sha256"] != arr_sha(col):
            stop(f"{name}: G-P0 failed: the pair record does not describe store {f} as loaded")
        if not col.size:
            out.append(np.zeros(0, dtype=np.float32))
            continue
        p = outd / r["file"]
        if P2.sha256_file(p) != r["sha256"]:
            stop(f"{name}: G-P0 failed: {p.name} is not the recorded file")
        w = np.load(p)
        if w.dtype != np.float32 or w.shape != (int(col.size),):
            stop(f"{name}: G-P0 failed: {p.name} has shape {w.shape} and dtype {w.dtype}")
        g = g_p0(d.dvec, ip, col, w, P0_LOAD, P0_SEED + 1)
        if g["bad"]:
            stop(f"{name}: G-P0 failed on store {f} at load: {g}")
        chk[f] = g
        out.append(w)
    return out, rec, chk


def ensure_pairs(name, d, pool_f, fams, outd):
    """Load the pair arrays; compute them first when no record exists and no other job holds the lock."""
    outd.mkdir(parents=True, exist_ok=True)
    rec_p, lock = outd / "pairs.json", outd / "pairs.lock"
    t0, said, here = time.time(), False, False
    while not rec_p.is_file():
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.time() - t0 > WAIT_MAX:
                stop(f"{name}: waited {WAIT_MAX} s for another job's pair cosines ({lock.name} is held and no record exists)")
            if not said:
                log(f"{name}: another job is computing the pair cosines; waiting for {rec_p.name}")
                said = True
            time.sleep(WAIT_POLL)
            continue
        try:
            os.write(fd, f"{os.getpid()} {utc()}\n".encode("ascii"))
            os.close(fd)
            if not rec_p.is_file():
                compute_pairs(name, d, pool_f, fams, outd)
                here = True
        finally:
            lock.unlink(missing_ok=True)
    out, rec, chk = load_pairs(name, d, pool_f, fams, outd)
    return out, rec, chk, here


# ── the split step ───────────────────────────────────────────────────────────

def _pstep_py(ipa, ca, wa, ipb, cb, wb, ipc, cc, wc, xn, xm, cosv, mode, acc, cnt, bt, bw, bc):
    for i in range(xn.shape[0]):
        u = xn[i]
        L = 0
        for e in range(ipa[u], ipa[u + 1]):
            bt[L] = ca[e]
            bc[L] = wa[e]
            L += 1
        for e in range(ipb[u], ipb[u + 1]):
            bt[L] = cb[e]
            bc[L] = wb[e]
            L += 1
        for e in range(ipc[u], ipc[u + 1]):
            bt[L] = cc[e]
            bc[L] = wc[e]
            L += 1
        if L == 0:
            continue
        W = 0.0
        if mode == 0:
            for k in range(L):
                bw[k] = 1.0
            W = float(L)
        else:
            if mode == 2:
                for k in range(L):
                    bc[k] = -(bc[k] + np.float64(cosv[bt[k]]))
            else:
                for k in range(L):
                    bc[k] = -bc[k]
            o = np.argsort(bc[:L], kind="mergesort")
            for r in range(L):
                bw[o[r]] = 1.0 / (r + 1.0)
            for k in range(L):
                W += bw[k]
        s = xm[i] / W
        for k in range(L):
            t = bt[k]
            acc[t] += s * bw[k]
            cnt[t] += 1


_pstep = nb.njit(cache=False, nogil=True)(_pstep_py) if nb is not None else _pstep_py


class PairStores:
    """UNI9's Stores (pairs, buffers) with the pair arrays beside each store's col; padded stores get empty arrays."""

    def __init__(self, st9, pairs):
        tr = []
        for k, (ip, col) in enumerate(st9.pairs):
            w = np.asarray(pairs[k], dtype=np.float32) if k < len(pairs) else np.zeros(0, dtype=np.float32)
            if w.size != np.asarray(col).size:
                stop(f"store {k}: {w.size} pair values for {np.asarray(col).size} entries")
            tr.append((ip, col, w))
        self.triples, self.st = tr, st9


def pwlayers(layers, pst, cosv, mode):
    """The split walk over the node sets of the even walk's `layers`: same steps, same cut. Stops (G-Q1) when the nodes reached differ."""
    md = PMODES.index(mode)
    (pa, ca, wa), (pb, cb, wb), (pc, cc, wc) = pst.triples
    st = pst.st
    xn, xm = layers[0]
    out = [(xn, np.asarray(xm, dtype=np.float64).copy())]
    xm = out[0][1]
    for t in range(len(layers) - 1):
        _pstep(pa, ca, wa, pb, cb, wb, pc, cc, wc, xn, xm, cosv, md, st.acc, st.cnt, st.bt, st.bw, st.bc)
        u = np.flatnonzero(st.cnt).astype(np.int64)
        nxt = layers[t + 1][0]
        if not np.array_equal(u, nxt):
            st.acc[u] = 0.0
            st.cnt[u] = 0
            stop(f"G-Q1 failed: step {t + 1} of the {mode} walk reaches {u.size} nodes, the even walk {nxt.size}")
        xn, xm = u, st.acc[u].copy()
        st.acc[u] = 0.0
        st.cnt[u] = 0
        out.append((xn, xm))
    return out


# ── one range of questions ───────────────────────────────────────────────────

def eval_range(op, d, plan, fams, plen, pst, lo, hi, names):
    """Per question: golds and, for the walk alone and every wanted variant, the golds in the pool and the pool size.
    Returns (Q, names, cut questions, questions where A differs from the engine's walk pool, [G-Q0 checked, differing], seconds of node scores, seconds per split)."""
    want = [v for v in VARIANTS if v[0] in names or v[0] == "base"]
    modes = sorted({v[1] for v in want if v[1] and v[1] != "uni"}, key=MODES.index)
    (wkey,) = list(plan.walks)
    ns = U9.NodeScores(d, lo, hi) if set(modes) & {"rank", "pqrank"} else None
    rows, cuts, a_bad, q0 = [], 0, 0, [0, 0]
    t_w = {m: 0.0 for m in modes}
    z1 = np.zeros(1, dtype=np.float32)                 # the even split and prank read no node score
    for q, stt, _seeds, _qv in B.states(op, d, plan, lo, hi):
        g = np.unique(np.asarray(d.golds[q], dtype=np.int64))
        P = np.zeros(plan.C, dtype=np.int16)
        S = np.zeros(plan.C, dtype=np.int32)
        Z3.grade3(plan, stt, g, P, S)
        p0, s0 = int(P[0]), int(S[0])
        dn = np.asarray(d.dense[q], dtype=np.int64)
        wk = stt.W[wkey]
        a = U6.walk_order(dn, wk.exp, wk.ro["q"])
        a_bad += int(a.size != s0 or int(np.isin(g, a).sum()) != p0 or np.unique(a).size != a.size)
        layers, cut = U3.expand(dn[:SEEDS], fams, plen)
        cuts += int(cut)
        u, s = U3.scores(layers, STEPS, ALPHA)
        du, ds = U3.scores(layers, STEPS, ALPHA_D)
        lists_m = {"uni": (U3.ranked(u, s)[:LIST_B], U3.ranked(du, ds)[:LIST_B])}
        if q0[0] < 4:                                  # G-Q0 on the first four questions of the range: this kernel's even split is the engine's walk
            lu = pwlayers(layers, pst, z1, "uni")
            q0[1] += int(not all(np.array_equal(n1, n2) and np.allclose(m1, m2, rtol=1e-9, atol=1e-15) for (n1, m1), (n2, m2) in zip(layers, lu)))
            q0[0] += 1
        cosv = ns.row(q) if ns is not None else z1
        for m in modes:
            t1 = time.time()
            lw = U9.wlayers(layers, pst.st, cosv, "rank") if m == "rank" else pwlayers(layers, pst, cosv if m == "pqrank" else z1, m)
            lists_m[m] = (U9.worder(lw, ALPHA), U9.worder(lw, ALPHA_D))
            t_w[m] += time.time() - t1
        c = dn[:LIST_B]
        ps, ss = [], []
        for spec in want:
            if spec[1] is None:
                p, sz = p0, s0
            else:
                pool = U9.pool_of(spec, a, lists_m, c)
                p, sz = int(np.isin(g, pool).sum()), int(pool.size)
            ps.append(p)
            ss.append(sz)
        rows.append([q, int(g.size)] + ps + ss)
    return np.asarray(rows, dtype=np.int64), [v[0] for v in want], cuts, a_bad, q0, (ns.seconds if ns else 0.0), t_w


def g_f1(Q, order):
    """G-F1: a fused pool has at most N_POOL nodes and at least min(N_POOL, the walk's nodes); a walk-alone pool has at most N_POOL nodes."""
    n = len(order)
    ix = {nm: k for k, nm in enumerate(order)}
    sb = Q[:, 2 + n + ix["base"]]
    bad = []
    for nm, _m, how in VARIANTS[1:]:
        if nm not in ix:
            continue
        s = Q[:, 2 + n + ix[nm]]
        if np.any(s > N_POOL) or (how == "ABCD" and np.any(s < np.minimum(N_POOL, sb))):
            bad.append(nm)
    return bad


def cmd_screen(a):
    if nb is None:
        stop("numba is not importable: run through zfastx/pylib_run.py on the host")
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    st9 = U9.Stores(fams, int(d.n))
    if not np.array_equal(st9.plen, plen):
        stop("the kernel's row lengths differ from zgst1.store_lengths")
    outd = OUT / name
    outd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pw, prec, chk, here = ensure_pairs(name, d, pool_f, fams, outd)
    t_p = time.time() - t0
    pst = PairStores(st9, pw)
    log(f"{name}: pair cosines {'computed here' if here else 'loaded'} ({prec['seconds']} s to compute, {t_p:.0f} s in this job); G-P0 PASS at load on {sorted(chk)}")
    plan = Z5.Plan5([CELL, KCELL])
    names = [a.only] if a.only else list(RUN)
    if any(n not in RUN for n in names):
        stop(f"unknown variant {names}")
    npos = nch if int(a.chunks) == 0 else min(int(a.chunks), nch)
    pos_list = list(range(DEV, nch)) if (a.only and int(a.chunks) == 0) else list(range(npos))
    shard = U1.parse_shard(getattr(a, "shard", None))
    pos_list = [p for p in pos_list if p % shard[1] == shard[0]]
    tag = "dev" if not a.only else a.only
    gate_p = outd / f"gate_{tag}_{shard[0]}of{shard[1]}.json"
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI11 gates", "declared_in": DOC, "set": name, "variants": ["base"] + names, "cell": CELL, "list_b": LIST_B, "steps": STEPS,
                                                    "alpha": ALPHA, "alpha_d": ALPHA_D, "seeds": SEEDS, "k_rrf": K_RRF, "n_pool": N_POOL, "stores": pool_f, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    gates.setdefault("pairs", []).append({"utc": utc(), "computed_here": here, "seconds_in_job": round(t_p, 1), "record_seconds": prec["seconds"], "G-P0_load": chk})
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_{tag}_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, od, cuts, a_bad, q0, t_s, t_w = eval_range(op, d, plan, fams, plen, pst, lo, hi, names)
        bad, bad1 = U1.g_u0(Q, od), g_f1(Q, od)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0": bad, "G-F1": bad1, "G-F0_questions_differing": int(a_bad), "G-Q0_checked": int(q0[0]),
                                   "G-Q0_differing": int(q0[1]), "G-Q1": "PASS", "G-P0": "PASS", "cut_questions": int(cuts), "seconds": round(time.time() - t1, 1),
                                   "seconds_node_scores": round(t_s, 1), "seconds_split_walks": {m: round(x, 1) for m, x in t_w.items()}}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["G-U0"] or v["G-F1"] or v["G-F0_questions_differing"] or v["G-Q0_differing"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or bad1 or a_bad or q0[1]:
            stop(f"{name}: chunk {c}: G-U0 failed for {bad}, G-F1 for {bad1}, G-F0 on {a_bad} questions, G-Q0 on {q0[1]} questions")
        U1.atomic_savez(path, quest=Q, qcols=np.asarray(U1.qcols(od)), variants=np.asarray(od), pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}): G-U0, G-F0, G-F1, G-Q0 and G-Q1 PASS, {Q.shape[0]} questions, {cuts} cut, {time.time() - t1:.0f} s "
            f"(node scores {t_s:.0f} s, split walks {', '.join(f'{m} {x:.0f} s' for m, x in t_w.items())}); {len(gates['chunks'])}/{len(pos_list)} chunks")
    return 0


# ── read and choice ──────────────────────────────────────────────────────────

def load_screen(name):
    out = {}
    for p in sorted((OUT / name).glob("scr_*_c*.npz")):
        z = np.load(p, allow_pickle=False)
        try:
            Q, vn, pos = z["quest"], [str(x) for x in z["variants"]], int(z["pos"])
        finally:
            z.close()
        n = len(vn)
        for k, v in enumerate(vn):
            out.setdefault(v, []).append((Q[:, 0], Q[:, 1], Q[:, 2 + k], Q[:, 2 + n + k], np.full(Q.shape[0], pos)))
    return {v: tuple(np.concatenate([x[i] for x in lst]) for i in range(5)) for v, lst in out.items()}


def same(ref, var, data):
    """The recorded variant `var` of an earlier page (golds in the pool, pool size) equals this page's on every question both hold."""
    if var not in ref or var not in data:
        return {"questions": 0, "equal": None}
    qa, _na, pa, sa, _xa = ref[var]
    qb, _nb, pb, sb, _xb = data[var]
    ia = {int(q): k for k, q in enumerate(qa)}
    com = [(ia[int(q)], k) for k, q in enumerate(qb) if int(q) in ia]
    if not com:
        return {"questions": 0, "equal": None}
    x, y = np.asarray([t[0] for t in com]), np.asarray([t[1] for t in com])
    return {"questions": int(len(com)), "equal": bool(np.array_equal(pa[x], pb[y]) and np.array_equal(sa[x], sb[y]))}


def r3_check(name, data):
    ref = U9.load_screen(name)
    parts = {v: same(ref, v, data) for v in R3}
    return {"parts": parts, "questions": min(p["questions"] for p in parts.values()), "equal": all(p["equal"] for p in parts.values())}


def cmd_read(a):
    name = a.ds or a.kb
    data = load_screen(name)
    if not data:
        stop(f"{name}: no screen files")
    pr = OUT / name / "pairs.json"
    rec = {"stage": "UNI11 read", "declared_in": DOC, "set": name, "utc": utc(), "G-W1": U4.w1_check(name, data), "G-R1": same(U6.load_screen(name), "r4d", data),
           "G-R3": r3_check(name, data), "pairs": (rjson(pr) if pr.is_file() else None), "variants": {}}
    for v in VN:
        if v in data:
            rec["variants"][v] = {"dev": U1.summarize(data[v], lambda x: x < DEV), "heldout": U1.summarize(data[v], lambda x: x >= DEV), "all": U1.summarize(data[v], lambda x: x >= 0)}
    wjson(OUT / f"read_{name}.json", rec)
    log(f"{name}: G-W1 {rec['G-W1']}, G-R1 {rec['G-R1']}, G-R3 {rec['G-R3']['equal']} on {rec['G-R3']['questions']} questions")
    for v, r in rec["variants"].items():
        dv, ho = r["dev"], r["heldout"]
        log(f"{name}: {v}: dev " + (f"{100 * dv['ALL']:.1f} @{dv['mean_nodes']:.0f}" if dv else "-") + "; held-out " + (f"{100 * ho['ALL']:.1f} @{ho['mean_nodes']:.0f} ({ho['questions']} q)" if ho else "-"))
    return 0


def cmd_choose(_a):
    table, g3, gates = {}, {}, {k: {} for k in ("G-W1", "G-R1", "G-R3")}
    for s in SETS:
        p = OUT / f"read_{s}.json"
        if not p.is_file():
            stop(f"{s}: no read file")
        rec = rjson(p)
        table[s] = {v: r["dev"] for v, r in rec["variants"].items() if r.get("dev")}
        for k in gates:
            gates[k][s] = bool(rec[k]["equal"] and rec[k]["questions"] > 0)
        a11, a1 = U3.dev_ids(OUT / s, "scr_dev_c*.npz"), U3.dev_ids(ROOT / "outputs" / "uni1" / s, "scr_dev_c*.npz")
        g3[s] = bool(a11.size and a11.size == a1.size and np.array_equal(a11, a1))
    if not all(g3.values()):
        stop(f"G-V3 failed (the development questions of UNI11 and of UNI1 differ): {g3}")
    for k, gv in gates.items():
        if not all(gv.values()):
            stop(f"{k} failed: {gv}")
    v, rows = U3.choose_rule({s: {k: x for k, x in t.items() if k in CHOICE} for s, t in table.items()}, list(CHOICE))
    wb = [k for k in VN if k.startswith("pB")]
    _vb, rows_b = U3.choose_rule({s: {k: x for k, x in t.items() if k in wb} for s, t in table.items()}, wb)
    diffs = {w: {s: round(100 * (table[s][w]["ALL"] - table[s]["r4d"]["ALL"]), 2) for s in SETS} for w in CHOICE if w != "r4d"}
    wjson(OUT / "choice.json", {"stage": "UNI11 choice", "declared_in": DOC, "utc": utc(), "choice": v, "variants": rows, "walk_alone_reads": rows_b, "minus_r4d_points": diffs,
                                "dev": table, "G-V3": g3, **gates})
    for k, r in list(rows.items()) + list(rows_b.items()):
        log(f"{k}: eligible {r['eligible']}, macro ALL {100 * r['macro_ALL']:.2f}, macro nodes {r['macro_nodes']:.0f}, max nodes {r['max_nodes']:.0f}, min ALL {100 * r['min_ALL']:.1f}, at 0.95 on {r['at_floor']}")
    log(f"choice: {v}")
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

class _F:
    def __init__(self, indptr, col):
        self.indptr, self.col = np.asarray(indptr), np.asarray(col)


class _FakeD:
    def __init__(self, V):
        self.V, self.n = V, V.shape[0]

    def dvec(self, nodes):
        return self.V[np.asarray(nodes, dtype=np.int64)]


def _brute_pairs(V, f):
    ip, col = np.asarray(f.indptr), np.asarray(f.col)
    out = []
    for u in range(ip.size - 1):
        for e in range(int(ip[u]), int(ip[u + 1])):
            out.append(float(np.dot(V[u].astype(np.float64), V[int(col[e])].astype(np.float64))))
    return np.asarray(out, dtype=np.float64)


def _brute_step(fams, pws, xn, xm, cosv, mode):
    """A plain reference of one split step (lists, sorted keys with ties to the earlier entry)."""
    acc = {}
    for u, m in zip(xn.tolist(), xm.tolist()):
        ent, key = [], []
        for f, w in zip(fams, pws):
            ip, col = np.asarray(f.indptr), np.asarray(f.col)
            for e in range(int(ip[u]), int(ip[u + 1])):
                ent.append(int(col[e]))
                key.append(float(w[e]) + (float(cosv[int(col[e])]) if mode == "pqrank" else 0.0))
        if not ent:
            continue
        if mode == "uni":
            wt = [1.0] * len(ent)
        else:
            order = sorted(range(len(ent)), key=lambda k: (-key[k], k))
            wt = [0.0] * len(ent)
            for r, k in enumerate(order):
                wt[k] = 1.0 / (r + 1)
        W = sum(wt)
        for t, wk in zip(ent, wt):
            acc[t] = acc.get(t, 0.0) + m * wk / W
    nodes = np.asarray(sorted(acc), dtype=np.int64)
    return nodes, np.asarray([acc[int(t)] for t in nodes])


def cmd_selftest(_a):
    import tempfile

    import zfastx as FX
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)

    global EMAX, WAIT_POLL, WAIT_MAX
    rng = np.random.default_rng(12)
    good_p = good_p0 = good_uni = good_brute = good_mass = good_sets = True
    trials = 0
    old_emax = EMAX
    try:
        for trial in range(80):
            n = int(rng.integers(5, 300))
            fams = []
            for _k in range(int(rng.integers(1, 4))):
                deg = rng.integers(0, 10, size=n)
                deg[rng.random(n) < 0.25] = 0
                if trial % 5 == 0:
                    deg[int(rng.integers(0, n))] = 40          # a row longer than the window
                ip = np.concatenate([[0], np.cumsum(deg)]).astype(np.int64 if trial % 2 else np.int32)
                col = rng.integers(0, n, size=int(ip[-1])).astype(np.int32 if trial % 3 else np.int64)
                fams.append(_F(ip, col))
            V = rng.normal(size=(n, 16))
            V = (V / np.linalg.norm(V, axis=1, keepdims=True)).astype(np.float16)
            if trial % 11 == 0:
                V[: n // 2] = V[0]                              # equal pair values in many rows (ties)
            fd = _FakeD(V)
            EMAX = int(rng.choice([7, 33, 10 ** 6]))
            pws = [pair_values(fd.dvec, f.indptr, f.col) for f in fams]
            for f, w in zip(fams, pws):
                good_p = good_p and w.dtype == np.float32 and w.size == f.col.size and np.allclose(w, _brute_pairs(V, f), rtol=0, atol=1e-6)
                g = g_p0(fd.dvec, f.indptr, f.col, w, 50, 1)
                good_p0 = good_p0 and g["bad"] == 0
            plen = G.store_lengths(type("D", (), {"fams": {str(i): f for i, f in enumerate(fams)}})(), [str(i) for i in range(len(fams))])
            cosv = rng.uniform(-0.3, 0.9, size=n).astype(np.float32)
            if trial % 7 == 0:
                cosv = np.round(cosv, 1)
            seeds = rng.integers(0, n, size=int(rng.integers(1, 6)))
            cap = int(rng.choice([10 ** 9, 60, 300]))
            layers, _cut = FX.expand(seeds, fams, plen, 3, cap)
            st9 = U9.Stores(fams, n)
            pst = PairStores(st9, pws)
            good_sets = good_sets and np.array_equal(st9.plen, plen)
            lu = pwlayers(layers, pst, np.zeros(1, dtype=np.float32), "uni")
            for (n1, m1), (n2, m2) in zip(layers, lu):
                good_uni = good_uni and np.array_equal(n1, n2) and np.allclose(m1, m2, rtol=1e-12, atol=1e-15)
            for mode in ("prank", "pqrank"):
                lw = pwlayers(layers, pst, cosv, mode)
                for t in range(len(layers) - 1):
                    bn, bm = _brute_step(fams, pws, lw[t][0], lw[t][1], cosv, mode)
                    good_brute = good_brute and np.array_equal(bn, lw[t + 1][0]) and np.array_equal(bn, layers[t + 1][0]) and np.allclose(bm, lw[t + 1][1], rtol=1e-10, atol=1e-14)
                    xn, xm = lw[t]
                    has = st9.plen[xn] > 0
                    good_mass = good_mass and np.isclose(lw[t + 1][1].sum(), xm[has].sum(), rtol=1e-10, atol=1e-14)
            trials += 1
    finally:
        EMAX = old_emax
    check(good_p, f"pair values equal plain float64 inner products within 1e-6 on {trials} random graphs (1 to 3 stores, int32/int64, windows of 7, 33 and all entries; rows longer than a window)")
    check(good_p0, "G-P0 passes on the computed values")
    check(good_sets, "the kernel's row lengths equal zgst1.store_lengths")
    check(good_uni, "the even split of this kernel equals zfastx.expand (so zuni3.expand) node for node, masses within 1e-12 (G-Q0)")
    check(good_brute, "prank and pqrank steps equal a plain reference (sorted keys, ties to the earlier entry) and reach the even walk's nodes (G-Q1)")
    check(good_mass, "every split step keeps the mass of the nodes that have rows")
    # G-P0 flags a wrong value; ties and the question term
    V = rng.normal(size=(6, 8))
    V = (V / np.linalg.norm(V, axis=1, keepdims=True)).astype(np.float16)
    fd = _FakeD(V)
    f6 = _F(np.array([0, 3, 3, 3, 3, 3, 3], dtype=np.int64), np.array([1, 2, 3], dtype=np.int64))
    w6 = pair_values(fd.dvec, f6.indptr, f6.col)
    bad = w6.copy()
    bad[1] += 1e-3
    check(g_p0(fd.dvec, f6.indptr, f6.col, bad, 200, 3)["bad"] > 0, "G-P0 flags a value 1e-3 off")
    f1 = [_F(np.array([0, 3, 3, 3, 3], dtype=np.int64), np.array([1, 2, 3], dtype=np.int64))]
    st1 = PairStores(U9.Stores(f1, 4), [np.array([0.5, 0.5, 0.2], dtype=np.float32)])
    lay = FX.expand(np.array([0]), f1, st1.st.plen, 1, 10 ** 9)[0]
    lr = pwlayers(lay, st1, np.zeros(1, dtype=np.float32), "prank")
    check(np.allclose(lr[1][1], np.array([1.0, 0.5, 1 / 3]) / (1 + 0.5 + 1 / 3)), "prank: entries with equal pair values ranked in entry order")
    lq = pwlayers(lay, st1, np.array([0.0, 0.0, 0.1, 0.9], dtype=np.float32), "pqrank")
    check(np.allclose(lq[1][1], np.array([1 / 3, 0.5, 1.0]) / (1 + 0.5 + 1 / 3)), "pqrank: the question term reorders the row (keys 0.5, 0.6, 1.1)")
    # the record: compute, load, tamper, lock
    with tempfile.TemporaryDirectory() as td:
        outd = Path(td) / "x"
        V = rng.normal(size=(50, 8))
        V = (V / np.linalg.norm(V, axis=1, keepdims=True)).astype(np.float16)
        fd = _FakeD(V)
        deg = rng.integers(0, 6, size=50)
        fa = _F(np.concatenate([[0], np.cumsum(deg)]).astype(np.int64), rng.integers(0, 50, size=int(deg.sum())).astype(np.int32))
        fe = _F(np.zeros(51, dtype=np.int64), np.zeros(0, dtype=np.int64))
        pw, rec, chk, here = ensure_pairs("t", fd, ["knn", "ner"], [fe, fa], outd)
        check(here and pw[0].size == 0 and np.allclose(pw[1], _brute_pairs(V, fa), atol=1e-6) and rec["stores"]["knn"]["file"] is None and chk["ner"]["bad"] == 0,
              "ensure_pairs computes, records and loads (an empty store has no file)")
        _pw2, _r2, _c2, here2 = ensure_pairs("t", fd, ["knn", "ner"], [fe, fa], outd)
        check(not here2, "a second job loads the record without computing")
        fb = _F(fa.indptr, fa.col.copy())
        fb.col[0] = (fb.col[0] + 1) % 50
        try:
            load_pairs("t", fd, ["knn", "ner"], [fe, fb], outd)
            r = False
        except SystemExit:
            r = True
        check(r, "G-P0: a store whose col differs from the recorded one stops the load")
        p = outd / "pair_ner.npy"
        w = np.load(p)
        w[0] += 0.25
        with open(p, "wb") as fh:
            np.save(fh, w)
        try:
            load_pairs("t", fd, ["knn", "ner"], [fe, fa], outd)
            r = False
        except SystemExit:
            r = True
        check(r, "G-P0: a pair file that is not the recorded one stops the load")
        outd2 = Path(td) / "y"
        outd2.mkdir()
        (outd2 / "pairs.lock").write_text("held")
        old = (WAIT_POLL, WAIT_MAX)
        WAIT_POLL, WAIT_MAX = 0, 0
        try:
            try:
                ensure_pairs("t", fd, ["ner"], [fa], outd2)
                r = False
            except SystemExit:
                r = True
        finally:
            WAIT_POLL, WAIT_MAX = old
        check(r and not (outd2 / "pairs.json").exists(), "a held lock with no record makes a job wait, then stop; it never computes beside the holder")
    # variants and choice
    a_ = np.arange(10, 20, dtype=np.int64)
    lm = {"uni": (a_[::-1].copy(), a_), "prank": (a_, a_[::-1].copy())}
    check(U9.pool_of(("prank", "prank", "ABCD"), a_, lm, a_).tolist() == U6.rrf_pool([a_, a_, a_, a_[::-1].copy()], K_RRF, N_POOL).tolist()
          and U9.pool_of(("pBp", "prank", "B"), a_, lm, a_).tolist() == a_.tolist(), "pools: RRF of A, B_m, C, D_m, or the head of B_m")
    check(VN[0] == "base" and len(set(VN)) == len(VN) and set(CHOICE) <= set(VN) and CHOICE[0] == "r4d" and set(R3) <= set(VN), "names distinct; the choice set starts with r4d (a tie goes to r4d)")
    check(not any(s in " ".join(VN) for s in SETS), "no variant names a set (G-V4)")
    c1, _ = U3.choose_rule({s: {v: {"ALL": 0.9, "mean_nodes": 2500.0} for v in CHOICE} for s in SETS}, list(CHOICE))
    check(c1 == "r4d", "choice: a tie goes to r4d")
    c2, _ = U3.choose_rule({s: {v: {"ALL": 0.9 + 0.01 * (v == "pqrank"), "mean_nodes": 2500.0} for v in CHOICE} for s in SETS}, list(CHOICE))
    check(c2 == "pqrank", "choice: a higher macro ALL wins")
    Qx = np.zeros((2, 2 + 2 * len(VN)), dtype=np.int64)
    Qx[:, 1] = 2
    Qx[:, 2 + len(VN):] = 2500
    Qx[:, 2 + len(VN)] = 2000
    check(g_f1(Qx, list(VN)) == [], "g_f1 passes pools of 2,500 nodes")
    Qy = Qx.copy()
    Qy[0, 2 + len(VN) + VN.index("prank")] = 1500
    Qy[0, 2 + len(VN) + VN.index("pBp")] = 1500
    check(g_f1(Qy, list(VN)) == ["prank"], "g_f1 flags a fused pool below min(N, the walk's nodes), not a short walk-alone pool")
    ref = {"r4d": (np.array([5, 6, 7]), np.array([2, 2, 2]), np.array([1, 2, 2]), np.array([2500, 2500, 2400]), np.zeros(3))}
    dat = {"r4d": (np.array([7, 5, 9]), np.array([2, 2, 2]), np.array([2, 1, 0]), np.array([2400, 2500, 2500]), np.zeros(3))}
    check(same(ref, "r4d", dat) == {"questions": 2, "equal": True}, "same(): matched by question id, in any order")
    dat["r4d"][2][0] = 1
    check(same(ref, "r4d", dat)["equal"] is False, "same(): a differing question fails")
    print("numba: " + ("yes" if nb is not None else "no (pure Python kernels)"))
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("choose")
    for c in ("screen", "read"):
        p = sub.add_parser(c)
        p.add_argument("--ds", choices=tuple(s for s in SETS if s not in KBS))
        p.add_argument("--kb", choices=KBS)
        p.add_argument("--host", action="store_true")
        if c == "screen":
            p.add_argument("--chunks", type=int, default=3)
            p.add_argument("--shard", default=None)
            p.add_argument("--only", default=None)
    a = ap.parse_args()
    if a.cmd in ("screen", "read") and bool(a.ds) == bool(a.kb):
        stop("give exactly one of --ds and --kb")
    return {"selftest": cmd_selftest, "choose": cmd_choose, "screen": cmd_screen, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
