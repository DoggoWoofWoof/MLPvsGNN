"""LNK2 (docs/LNK2_SHORTCUT_LINK_SCREEN.md): candidate link families that add shortcuts where LNK1 finds the golds' paths crowded or absent, each built by one gold-free rule on all ten
datasets, placed in the walk's knn slot (empty in the dense-only arm), and judged three ways: what they cost, how many of LNK1's missed golds they bring within a cheap path and how they
compare with the gold links (stage 1), and UNI6's pool `r4d` rebuilt with them (stage 2, development chunks). One family is chosen by one declared rule over the ten sets, or none.

Families (the walk stores S = structural and R = ner, as filed; K = the filed knn store, the one the dense-only arm leaves out):
  sck  : K's edges u -> v kept where S and R already hold a two-step walk u -> m -> v and no direct edge u -> v (K within two steps: a content-chosen shortcut over an existing path).
  co5  : u -> v and v -> u for every two distinct nodes u, v whose rows (S and R) both hold one node m that at most 5 nodes point at (a rarely named node named by both), unless S or R
         already hold u -> v.
  co20 : the same with at most 20.
  scn  : per node the 10 nodes of its two-step neighbourhood (not itself, not its direct neighbours) closest by e3v cosine (declared on the page; its GPU builder comes in an amendment).
A family whose edges outnumber K's on a set exceeds the cost bound there and cannot be chosen (the builder counts before it writes).

Nothing names a dataset; every constant is the same on all ten. Imports zbrg1, zdrp1, zdrp2, zgst1, zlnk1, zpl2g, zpl5g, zuni1, zuni3, zuni6 and zuni7 and edits none of them.

    python -E -P -B outputs/mp_unified/zlnk2.py selftest
    python -E -P -B outputs/mp_unified/zlnk2.py build  --ds D | --kb K --family F [--host]
    python -E -P -B outputs/mp_unified/zlnk2.py links  --ds D | --kb K --family F [--host]          # stage 1 (needs LNK1's census files of the set)
    python -E -P -B outputs/mp_unified/zlnk2.py screen --ds D | --kb K --family F [--chunks 3] [--shard I/K] [--host]   # stage 2
    python -E -P -B outputs/mp_unified/zlnk2.py triage                                              # which families go to stage 2 (and whether the mention family is built)
    python -E -P -B outputs/mp_unified/zlnk2.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zlnk2.py choose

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
import copy  # noqa: E402
import hashlib  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import zbrg1 as B  # noqa: E402
import zdrp1 as D1  # noqa: E402
import zdrp2 as D2  # noqa: E402
import zgst1 as G  # noqa: E402
import zlnk1 as L1  # noqa: E402
import zpl2g as P2  # noqa: E402
import zpl3g as Z3  # noqa: E402
import zpl5g as Z5  # noqa: E402
import zuni1 as U1  # noqa: E402
import zuni3 as U3  # noqa: E402
import zuni6 as U6  # noqa: E402
import zuni7 as U7  # noqa: E402

nb = L1.nb

DOC = "docs/LNK2_SHORTCUT_LINK_SCREEN.md"
OUT = ROOT / "outputs" / "lnk2"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS, POOL, NBIG, TAU = U1.SEEDS, U1.POOL_MAX, U7.NBIG, L1.TAU
CO_L = {"co5": 5, "co20": 20}
SCN_K = 10
FAMILIES = ("sck", "co5", "co20", "scn")
BUILT_HERE = ("sck", "co5", "co20")                  # scn's builder comes in an amendment
G_L0_Q = 16                                          # questions of the first chunk re-run with the empty slot against UNI6's r4d (G-L0)
BOOT_KEY = 600                                       # the paired interval's generator: [zpl2g.BOOT_SEED, 600, set index]; zpl2g.paired's 1,000 resamples


# ── store helpers (pure; self-tested) ────────────────────────────────────────

def union_sorted(stores, n):
    """The union of the stores' rows, each row sorted with no node twice. Returns (indptr int64, col int64, keys = row * n + col sorted)."""
    rows, cols = [], []
    for s in stores:
        ip = np.asarray(s.indptr, dtype=np.int64)
        c = np.asarray(s.col)
        if c.size == 0:
            continue
        rows.append(np.repeat(np.arange(n, dtype=np.int64), np.diff(ip)))
        cols.append(c.astype(np.int64))
    if not rows:
        return np.zeros(n + 1, dtype=np.int64), np.empty(0, np.int64), np.empty(0, np.int64)
    keys = np.unique(np.concatenate(rows) * n + np.concatenate(cols))
    r = keys // n
    ip = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(r, minlength=n), out=ip[1:])
    return ip, keys % n, keys


def transpose_sorted(ip, col, n):
    """The in-rows of a union with sorted unique rows: (indptr, col), each in-row sorted."""
    r = np.repeat(np.arange(n, dtype=np.int64), np.diff(ip))
    keys = np.sort(col * n + r)
    tip = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(keys // n, minlength=n), out=tip[1:])
    return tip, keys % n


def _has(col, lo, hi, v):
    while lo < hi:
        mid = (lo + hi) // 2
        x = col[mid]
        if x == v:
            return True
        if x < v:
            lo = mid + 1
        else:
            hi = mid
    return False


def _sck_py(uip, ucol, kip, kcol, keep, has):
    n = uip.size - 1
    for u in range(n):
        a0, a1 = uip[u], uip[u + 1]
        for e in range(kip[u], kip[u + 1]):
            v = kcol[e]
            if v == u or has(ucol, a0, a1, v):
                continue
            for i in range(a0, a1):
                m = ucol[i]
                if has(ucol, uip[m], uip[m + 1], v):
                    keep[e] = True
                    break


if nb is not None:
    _has_nb = nb.njit(cache=False, nogil=True)(_has)

    @nb.njit(cache=False, nogil=True)
    def _sck_nb(uip, ucol, kip, kcol, keep):
        n = uip.size - 1
        for u in range(n):
            a0, a1 = uip[u], uip[u + 1]
            for e in range(kip[u], kip[u + 1]):
                v = kcol[e]
                if v == u or _has_nb(ucol, a0, a1, v):
                    continue
                for i in range(a0, a1):
                    m = ucol[i]
                    if _has_nb(ucol, uip[m], uip[m + 1], v):
                        keep[e] = True
                        break
else:
    _sck_nb = None


def build_sck(S, R, K, n, use_nb=True):
    """sck: K's edges inside a two-step walk of S and R, no direct edge, no self edge; K's own row order kept. Returns (indptr, col, record)."""
    uip, ucol, _keys = union_sorted([S, R], n)
    kip = np.asarray(K.indptr, dtype=np.int64)
    kcol = np.asarray(K.col).astype(np.int64)
    keep = np.zeros(kcol.size, dtype=np.bool_)
    if use_nb and _sck_nb is not None:
        _sck_nb(uip, ucol, kip, kcol, keep)
    else:
        _sck_py(uip, ucol, kip, kcol, keep, _has)
    r = np.repeat(np.arange(n, dtype=np.int64), np.diff(kip))[keep]
    ip = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(r, minlength=n), out=ip[1:])
    return ip, kcol[keep], {"K_edges": int(kcol.size), "kept": int(keep.sum())}


GUARD = 4                                            # co: more than GUARD x K's edges in pairs before removing repeats is not built (memory guard; the family is then over the bound there)


def build_co(S, R, K, n, lim):
    """co<lim>: u -> v for distinct u, v that both point at one node m with 2 <= in(m) <= lim, unless S or R hold u -> v. Each row is ordered by the smallest in(m) over the
    nodes m the pair shares (the rarest shared node first), then by node id (the walk scores only a row's first 512 entries). Counts first: over GUARD x K's edges it writes nothing;
    the cost bound is on the edges written (at most K's). Returns (indptr, col, record); indptr and col are None when nothing is built."""
    uip, ucol, ukeys = union_sorted([S, R], n)
    tip, tcol = transpose_sorted(uip, ucol, n)
    indeg = np.diff(tip)
    sel = (indeg >= 2) & (indeg <= lim)
    pairs = int((indeg[sel] * (indeg[sel] - 1)).sum())
    kn = int(np.asarray(K.col).size)
    rec = {"K_edges": kn, "pairs_before_dedup": pairs, "middles": int(sel.sum())}
    if pairs > GUARD * kn:
        rec["over_bound"] = True
        rec["not_built"] = f"pairs before removing repeats > {GUARD} x K's edges"
        return None, None, rec
    ks, ss = [], []
    for k in range(2, lim + 1):
        mk = np.flatnonzero(indeg == k)
        if mk.size == 0:
            continue
        X = tcol[tip[mk][:, None] + np.arange(k)[None, :]]
        ii, jj = np.nonzero(~np.eye(k, dtype=np.bool_))
        ks.append((X[:, ii] * n + X[:, jj]).ravel())
        ss.append(np.full(mk.size * ii.size, k, dtype=np.int64))
    if ks:
        keys, s = np.concatenate(ks), np.concatenate(ss)
        o = np.lexsort((s, keys))
        keys, s = keys[o], s[o]
        first = np.ones(keys.size, dtype=np.bool_)
        first[1:] = keys[1:] != keys[:-1]
        keys, s = keys[first], s[first]
        if keys.size and ukeys.size:
            pos = np.minimum(np.searchsorted(ukeys, keys), ukeys.size - 1)
            keep = ukeys[pos] != keys
            keys, s = keys[keep], s[keep]
    else:
        keys, s = np.empty(0, np.int64), np.empty(0, np.int64)
    u, v = keys // n, keys % n
    o = np.lexsort((v, s, u))
    ip = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(u, minlength=n), out=ip[1:])
    rec["over_bound"] = int(keys.size) > kn
    return ip, v[o], rec


class WithK:
    """A Source's families with the knn slot holding a family's store; the other stores are the base's own objects."""

    def __init__(self, base, store):
        self.base, self.store = base, store

    def __getitem__(self, f):
        return self.store if f == "knn" else self.base[f]


def gold_links(golds_by_q, stores, n):
    """Over the questions' gold sets: for the union of `stores`, the out-entries of golds, those that point at another gold of the same question, and the ordered gold pairs linked.
    Returns dict(out_from_golds, to_same_question_golds, pairs, pairs_linked)."""
    ip, col, _k = union_sorted(stores, n)
    out = hit = pairs = linked = 0
    for g in golds_by_q:
        g = np.unique(np.asarray(g, dtype=np.int64))
        for x in g.tolist():
            row = col[ip[x]:ip[x + 1]]
            out += int(row.size)
            hit += int(np.isin(row, g[g != x]).sum())
        pairs += int(g.size * (g.size - 1))
    linked = hit
    return {"out_from_golds": out, "to_same_question_golds": hit, "pairs": pairs, "pairs_linked": linked}


def sha_store(ip, col):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(ip, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(col, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


# ── loading ──────────────────────────────────────────────────────────────────

def base_of(a):
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    return name, op, src, d, order, crange, nch


def store_path(name, fam):
    return OUT / name / f"store_{fam}.npz"


def load_store(name, fam):
    p = store_path(name, fam)
    if not p.is_file():
        stop(f"{name}: no {fam} store (run build first)")
    with np.load(p) as z:
        return P2.CSR(z["indptr"], z["col"])


# ── commands ─────────────────────────────────────────────────────────────────

def cmd_build(a):
    if a.family not in BUILT_HERE:
        stop(f"{a.family} is not built by this module version")
    name, _op, src, d, *_ = base_of(a)
    S, R, K = d.fams["structural"], d.fams["ner"], src.fams["knn"]
    t1 = time.time()
    if a.family == "sck":
        ip, col, rec = build_sck(S, R, K, d.n)
        rec["over_bound"] = False
    else:
        ip, col, rec = build_co(S, R, K, d.n, CO_L[a.family])
    rec.update({"stage": "LNK2 build", "declared_in": DOC, "set": name, "family": a.family, "nodes": int(d.n), "utc": utc(), "seconds": round(time.time() - t1, 1)})
    (OUT / name).mkdir(parents=True, exist_ok=True)
    if ip is not None:
        rec.update({"edges": int(col.size), "edges_per_node": float(col.size / max(d.n, 1)), "nodes_with_edges": int((np.diff(ip) > 0).sum()), "sha16": sha_store(ip, col)})
        if not rec["over_bound"]:
            tmp = store_path(name, a.family).with_name(f"store_{a.family}.part.npz")
            np.savez(tmp, indptr=ip, col=col.astype(np.int64))
            os.replace(tmp, store_path(name, a.family))
    wjson(OUT / name / f"build_{a.family}.json", rec)
    log(f"{name}: {a.family}: " + ("over the cost bound (" + str(rec.get("pairs_before_dedup", rec.get("edges"))) + f" > K {rec['K_edges']})" if rec["over_bound"] else f"{rec['edges']:,} edges ({rec['edges_per_node']:.2f} per node; K {rec['K_edges']:,})") + f", {rec['seconds']} s")
    return 0


def cmd_links(a):
    name, _op, src, d, *_ = base_of(a)
    x = L1.load_census(name)
    if x is None:
        stop(f"{name}: no LNK1 census files")
    Q, Gi, Gf = x
    X = load_store(name, a.family)
    dx = copy.copy(d)
    dx.fams = WithK(d.fams, X)
    S, R = dx.fams["structural"], dx.fams["ner"]
    _f, plen = walk_inputs(dx)
    slots = [dx.fams[f] for f in L1.SLOTS]
    walker = L1.Walker(slots, plen, d.n)
    qcol = {c: i for i, c in enumerate(L1.QCOLS)}
    t1 = time.time()
    after = np.full(Gi.shape[0], -1, dtype=np.int64)
    pa = np.zeros((Gi.shape[0], 2))
    ie_f = [B.in_edges(f, np.unique(Gi[:, 1]), d.n) for f in slots] if Gi.shape[0] else [{}, {}, {}]
    golds_by_q = []
    for r in Q:
        q = int(r[0])
        g = np.unique(np.asarray(d.golds[q], dtype=np.int64))
        golds_by_q.append(g)
        rows = np.flatnonzero(Gi[:, 0] == q)
        if rows.size == 0:
            continue
        missed = Gi[rows, 1]
        ingold = g[~np.isin(g, missed)]
        ie = {int(m): [f.get(int(m), (np.empty(0, np.int64), np.empty(0, np.int64))) for f in ie_f] for m in missed.tolist()}
        dn = np.asarray(d.dense[q], dtype=np.int64)
        ps, _ds, cs = walker.best(dn[:SEEDS], missed, ie)
        if ingold.size:
            pg, _dg, cg = walker.best(ingold, missed, ie)
        else:
            pg, cg = np.zeros(missed.size), False
        for k, i in enumerate(rows.tolist()):
            after[i] = L1.classify(ps[k], pg[k], cs or cg)
            pa[i] = (ps[k], pg[k])
    before = Gi[:, L1.GCOLS.index("cls")]
    w = np.zeros(Gi.shape[0])
    mi = {int(q): int(m) for q, m in zip(Q[:, 0], Q[:, qcol["missed"]])}
    for k in range(Gi.shape[0]):
        w[k] = 1.0 / mi[int(Gi[k, 0])]
    moved = {}
    for i, c in enumerate(L1.CLASSES):
        m = before == i
        moved[c] = {"golds": int(m.sum()), "weighted_to_ORDER": float(w[m & (after == L1.ORDER_C)].sum() / w[m].sum()) if m.any() else None}
    tot = float(w.sum())
    rec = {"stage": "LNK2 links", "declared_in": DOC, "set": name, "family": a.family, "utc": utc(), "questions": int(Q.shape[0]), "missed_golds": int(Gi.shape[0]),
           "moved_by_class": moved, "weighted_ORDER_before": float(w[before == L1.ORDER_C].sum() / tot) if tot else None, "weighted_ORDER_after": float(w[after == L1.ORDER_C].sum() / tot) if tot else None,
           "gold_links_base": gold_links(golds_by_q, [S, R], d.n), "gold_links_family": gold_links(golds_by_q, [X], d.n), "seconds": round(time.time() - t1, 1)}
    (OUT / name).mkdir(parents=True, exist_ok=True)
    np.savez(OUT / name / f"links_{a.family}.npz", after=after, pa=pa, q=Gi[:, 0], g=Gi[:, 1])
    wjson(OUT / name / f"links_{a.family}.json", rec)
    log(f"{name}: {a.family}: weighted ORDER {rec['weighted_ORDER_before']} -> {rec['weighted_ORDER_after']}; gold links base {rec['gold_links_base']}, family {rec['gold_links_family']}")
    return 0


def r4d_range(op, d, plan, fams, plen, lo, hi, limit=None):
    """UNI7's r4d per question (q, golds, golds in the pool, pool size, completion position of F) and the questions where A differs from the engine's walk pool."""
    (wkey,) = list(plan.walks)
    rows, a_bad = [], 0
    for q, st, _s, _v in B.states(op, d, plan, lo, hi, limit):
        g = np.unique(np.asarray(d.golds[q], dtype=np.int64))
        P = np.zeros(plan.C, dtype=np.int16)
        S = np.zeros(plan.C, dtype=np.int32)
        Z3.grade3(plan, st, g, P, S)
        dn = np.asarray(d.dense[q], dtype=np.int64)
        wk = st.W[wkey]
        a = U6.walk_order(dn, wk.exp, wk.ro["q"])
        a_bad += int(a.size != int(S[0]) or int(np.isin(g, a).sum()) != int(P[0]) or np.unique(a).size != a.size)
        layers, _cut = U3.expand(dn[:SEEDS], fams, plen)
        u, s = U3.scores(layers, U7.STEPS, U7.ALPHA)
        b = U3.ranked(u, s)[:U7.LIST_B]
        du, ds_ = U3.scores(layers, U7.STEPS, U7.ALPHA_D)
        dl = U3.ranked(du, ds_)[:U7.LIST_B]
        f = U6.rrf_pool([a, b, dn[:U7.LIST_B], dl], U7.K_RRF, NBIG)
        pool = f[:POOL]
        rows.append([q, int(g.size), int(np.isin(g, pool).sum()), int(pool.size), U7.need(f, g)])
    return np.asarray(rows, dtype=np.int64).reshape(-1, 5), a_bad


def walk_inputs(d):
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    return [d.fams[f] for f in pool_f], G.store_lengths(d, pool_f)


def cmd_screen(a):
    name, op, src, d0, order, crange, nch = base_of(a)
    X = load_store(name, a.family)
    d = copy.copy(d0)
    d.fams = WithK(d0.fams, X)
    fams, plen = walk_inputs(d)
    plan = Z5.Plan5([U7.CELL, U7.KCELL])
    npos = min(int(a.chunks), nch)
    shard = U1.parse_shard(getattr(a, "shard", None))
    pos_list = [p for p in range(npos) if p % shard[1] == shard[0]]
    outd = OUT / name / a.family
    outd.mkdir(parents=True, exist_ok=True)
    gate_p = outd / f"gate_{shard[0]}of{shard[1]}.json"
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "LNK2 gates", "declared_in": DOC, "set": name, "family": a.family, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    if "G-L0" not in gates and pos_list and pos_list[0] == 0:
        lo, hi = crange(order[0], src.nq)
        f0, p0 = walk_inputs(d0)
        Q0, b0 = r4d_range(op, d0, plan, f0, p0, lo, hi, G_L0_Q)
        ref = U6.load_screen(name).get("r4d")
        ok = ref is not None and b0 == 0
        if ok:
            i6 = {int(q): k for k, q in enumerate(ref[0])}
            ok = all(int(r[0]) in i6 and int(ref[2][i6[int(r[0])]]) == int(r[2]) and int(ref[3][i6[int(r[0])]]) == int(r[3]) for r in Q0)
        gates["G-L0"] = {"questions": int(Q0.shape[0]), "equal": bool(ok)}
        wjson(gate_p, gates)
        if not ok:
            stop(f"{name}: G-L0 failed (the empty slot does not give UNI6's r4d)")
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, a_bad = r4d_range(op, d, plan, fams, plen, lo, hi)
        bad = [] if (np.all(Q[:, 2] <= Q[:, 1]) and np.all(Q[:, 3] <= POOL) and np.all((Q[:, 2] == Q[:, 1]) == (Q[:, 4] <= POOL))) else ["G-U0/G-C1"]
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0/G-C1": bad, "G-F0_questions_differing": int(a_bad), "seconds": round(time.time() - t1, 1)}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["G-U0/G-C1"] or v["G-F0_questions_differing"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or a_bad:
            stop(f"{name}: chunk {c}: {bad}, G-F0 on {a_bad} questions")
        U1.atomic_savez(path, quest=Q, pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: {a.family}: chunk {c} (position {pos}): gates PASS, {Q.shape[0]} questions, {time.time() - t1:.0f} s; {len(gates['chunks'])}/{len(pos_list)} chunks")
    return 0


def load_family_screen(name, fam):
    Qs = []
    for p in sorted((OUT / name / fam).glob("scr_c*.npz")):
        with np.load(p, allow_pickle=False) as z:
            Qs.append(z["quest"])
    return np.concatenate(Qs) if Qs else None


def compare(name, Q):
    """Paired with UNI6's recorded r4d on the same development questions: ALL of both, mean pools, the paired interval (zpl2g.paired) and zdrp2's 1.0-point call."""
    ref = U6.load_screen(name).get("r4d")
    if ref is None or Q is None:
        return None
    i6 = {int(q): k for k, q in enumerate(ref[0])}
    k6 = np.asarray([i6[int(q)] for q in Q[:, 0] if int(q) in i6])
    kq = np.asarray([k for k, q in enumerate(Q[:, 0]) if int(q) in i6])
    if k6.size == 0:
        return None
    new = (Q[kq, 2] == Q[kq, 1], Q[kq, 3].astype(np.float64))
    old = (ref[2][k6] == ref[1][k6], ref[3][k6].astype(np.float64))
    pr = P2.paired(new, old, np.random.default_rng([P2.BOOT_SEED, BOOT_KEY, SETS.index(name)]))
    return {"questions": int(kq.size), "ALL": float(new[0].mean()), "ALL_base": float(old[0].mean()), "nodes": float(new[1].mean()), "nodes_base": float(old[1].mean()),
            "paired": pr, "call": D2.gain_call(pr["all_diff_ci"])}


def cmd_read(a):
    name = a.ds or a.kb
    rec = {"stage": "LNK2 read", "declared_in": DOC, "set": name, "utc": utc(), "families": {}}
    for fam in FAMILIES:
        r = {}
        for k, p in (("build", OUT / name / f"build_{fam}.json"), ("links", OUT / name / f"links_{fam}.json")):
            if p.is_file():
                r[k] = rjson(p)
        gp = sorted((OUT / name / fam).glob("gate_*.json")) if (OUT / name / fam).is_dir() else []
        r["gates"] = [rjson(p) for p in gp]
        r["pool"] = compare(name, load_family_screen(name, fam))
        rec["families"][fam] = r
        if r["pool"]:
            pc = r["pool"]
            log(f"{name}: {fam}: ALL {100 * pc['ALL']:.2f} vs {100 * pc['ALL_base']:.2f} ({pc['call']}, CI {[round(100 * x, 2) for x in pc['paired']['all_diff_ci']]}), nodes {pc['nodes']:.0f}")
    wjson(OUT / f"read_{name}.json", rec)
    return 0


MOVE_MIN = 0.02                                      # stage 1 -> stage 2: the weighted share of missed golds at ORDER rises by at least 2 points on at least one set
NOPATH_MIN = 0.02                                    # the relaxed-mention family is built (ING1 amendment A3) only if NO_PATH questions are >= 2 percent of some set's development questions


def triage_rule(builds, links, lnk1_sets):
    """builds[fam][set] = build record, links[fam][set] = links record, lnk1_sets[set] = LNK1's table row. Returns (families for stage 2, whether the relaxed-mention family is
    built, per-family reasons). A family goes on when it is built within the cost bound on every set and moves at least MOVE_MIN of the weighted missed golds to ORDER on one set."""
    go, why = [], {}
    for fam in BUILT_HERE:
        b, lk = builds.get(fam, {}), links.get(fam, {})
        if len(b) < len(SETS) or any(r.get("over_bound") or "edges" not in r for r in b.values()):
            why[fam] = "not built within the cost bound on every set"
            continue
        mv = {s: (r["weighted_ORDER_after"] or 0.0) - (r["weighted_ORDER_before"] or 0.0) for s, r in lk.items()}
        if len(mv) < len(SETS):
            why[fam] = "stage 1 missing on some set"
            continue
        best = max(mv.values())
        if best >= MOVE_MIN:
            go.append(fam)
            why[fam] = f"moves {100 * best:.1f} points of weighted missed golds to ORDER on one set"
        else:
            why[fam] = f"moves at most {100 * best:.1f} points"
    nop = {s: float((r.get("questions_of_class_share_of_all") or {}).get("NO_PATH", 0.0)) for s, r in lnk1_sets.items()}
    return go, bool(nop) and max(nop.values()) >= NOPATH_MIN, why


def cmd_triage(_a):
    builds, links = {}, {}
    for fam in BUILT_HERE:
        for s in SETS:
            for k, dct in (("build", builds), ("links", links)):
                p = OUT / s / f"{k}_{fam}.json"
                if p.is_file():
                    dct.setdefault(fam, {})[s] = rjson(p)
    tp = L1.OUT / "table.json"
    if not tp.is_file():
        stop("no LNK1 table")
    lnk1 = rjson(tp)["sets"]
    if len(lnk1) < len(SETS):
        stop(f"the LNK1 table has {len(lnk1)} sets")
    go, mnr, why = triage_rule(builds, links, lnk1)
    wjson(OUT / "triage.json", {"stage": "LNK2 triage", "declared_in": DOC, "utc": utc(), "stage2": go, "relaxed_mention": mnr, "why": why})
    for f, w in why.items():
        log(f"{f}: {w}")
    log(f"stage 2: {go}; relaxed mention family: {'build through ING1 amendment A3' if mnr else 'not built'}")
    return 0


def choose_rule(table):
    """table[family][set] = {'eligible': bool, 'ALL', 'ALL_base', 'call', 'edges_per_node'}. A family carries when it is eligible on every set, its macro ALL is above the base's macro,
    it is ABOVE on at least one set and BELOW on none. Among those: the largest macro ALL, then the fewer mean edges per node, then the earlier family. Returns (choice or None, rows)."""
    rows = {}
    for fam, per in table.items():
        el = len(per) == len(SETS) and all(v.get("eligible") for v in per.values())
        if not el:
            rows[fam] = {"eligible": False}
            continue
        m = float(np.mean([v["ALL"] for v in per.values()]))
        mb = float(np.mean([v["ALL_base"] for v in per.values()]))
        calls = [v["call"] for v in per.values()]
        rows[fam] = {"eligible": True, "macro_ALL": m, "macro_ALL_base": mb, "above": calls.count("ABOVE"), "below": calls.count("BELOW"),
                     "edges_per_node": float(np.mean([v["edges_per_node"] for v in per.values()]))}
        rows[fam]["carries"] = bool(m > mb and rows[fam]["above"] >= 1 and rows[fam]["below"] == 0)
    car = [f for f in table if rows[f].get("carries")]
    if not car:
        return None, rows
    car.sort(key=lambda f: (-rows[f]["macro_ALL"], rows[f]["edges_per_node"], FAMILIES.index(f)))
    return car[0], rows


def cmd_choose(_a):
    table = {}
    for s in SETS:
        p = OUT / f"read_{s}.json"
        if not p.is_file():
            stop(f"{s}: no read file")
        rec = rjson(p)
        for fam, r in rec["families"].items():
            b, pc = r.get("build") or {}, r.get("pool")
            gates_ok = bool(r["gates"]) and all(g.get("verdict") == "PASS" for g in r["gates"]) and all(g.get("G-L0", {"equal": True})["equal"] for g in r["gates"])
            el = bool(b) and not b.get("over_bound") and pc is not None and gates_ok
            table.setdefault(fam, {})[s] = {"eligible": el, "ALL": pc["ALL"] if pc else None, "ALL_base": pc["ALL_base"] if pc else None, "call": pc["call"] if pc else None,
                                            "edges_per_node": b.get("edges_per_node", 0.0)}
    v, rows = choose_rule(table)
    wjson(OUT / "choice.json", {"stage": "LNK2 choice", "declared_in": DOC, "utc": utc(), "choice": v, "families": rows, "table": table})
    for f, r in rows.items():
        log(f"{f}: {r}")
    log(f"choice: {v}")
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

def _g(rng, n, deg, empty=False):
    ln = np.zeros(n, dtype=np.int64) if empty else rng.integers(0, deg + 1, n)
    ip = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64)
    return SimpleNamespace(indptr=ip, col=rng.integers(0, n, int(ip[-1])).astype(np.int64))


def _rows(st, n):
    return [set(int(x) for x in st.col[st.indptr[u]:st.indptr[u + 1]]) for u in range(n)]


def cmd_selftest(_a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)

    rng = np.random.default_rng(20261130)
    g_u = g_s = g_c = g_t = True
    for _ in range(40):
        n = int(rng.integers(6, 40))
        S, R, K = _g(rng, n, 4), _g(rng, n, 3), _g(rng, n, 5)
        ip, col, keys = union_sorted([S, R], n)
        rs, rr = _rows(S, n), _rows(R, n)
        un = [sorted(rs[u] | rr[u]) for u in range(n)]
        g_u = g_u and all(col[ip[u]:ip[u + 1]].tolist() == un[u] for u in range(n)) and np.all(np.diff(keys) > 0)
        tip, tcol = transpose_sorted(ip, col, n)
        g_t = g_t and all(tcol[tip[v]:tip[v + 1]].tolist() == sorted(u for u in range(n) if v in un[u]) for v in range(n))
        for use_nb in ((False, True) if _sck_nb is not None else (False,)):
            sip, scol, _r = build_sck(S, R, K, n, use_nb=use_nb)
            want = []
            for u in range(n):
                for v in K.col[K.indptr[u]:K.indptr[u + 1]].tolist():
                    if v != u and v not in un[u] and any(v in un[m] for m in un[u]):
                        want.append((u, v))
            got = [(u, int(v)) for u in range(n) for v in scol[sip[u]:sip[u + 1]].tolist()]
            g_s = g_s and got == want
        for lim in (2, 3, 5):
            Kbig = SimpleNamespace(indptr=np.zeros(n + 1, dtype=np.int64), col=np.zeros(10 ** 6, dtype=np.int64))
            cip, ccol, rec = build_co(S, R, Kbig, n, lim)
            innb = {m: [u for u in range(n) if m in un[u]] for m in range(n)}
            want = {}
            for m, us in innb.items():
                if 2 <= len(us) <= lim:
                    for x in us:
                        for y in us:
                            if x != y and y not in un[x]:
                                want[(x, y)] = min(want.get((x, y), 10 ** 9), len(us))
            wrows = [[v for _s, v in sorted((s, y) for (x, y), s in want.items() if x == u)] for u in range(n)]
            got = [ccol[cip[u]:cip[u + 1]].tolist() for u in range(n)]
            g_c = g_c and got == wrows and not rec["over_bound"]
    check(g_u, "union_sorted: every row is the sorted union of the stores' rows with no node twice; the keys are strictly increasing (40 random graphs)")
    check(g_t, "transpose_sorted: every in-row lists exactly the nodes that point at the node, sorted")
    check(g_s, "build_sck (python and numba): exactly K's edges u -> v with a two-step walk u -> m -> v in S and R, no direct edge and no self edge, in K's row order")
    check(g_c, "build_co: exactly the ordered pairs of distinct nodes pointing at one node named by 2..L nodes, minus the pairs S or R already link; each row by the rarest shared node, then id (L = 2, 3, 5)")
    S, R = _g(rng, 30, 6), _g(rng, 30, 6)
    Ksmall = SimpleNamespace(indptr=np.zeros(31, dtype=np.int64), col=np.zeros(3, dtype=np.int64))
    cip, ccol, rec = build_co(S, R, Ksmall, 30, 20)
    Kmid = SimpleNamespace(indptr=np.zeros(31, dtype=np.int64), col=np.zeros(max(1, -(-rec["pairs_before_dedup"] // GUARD)), dtype=np.int64))
    cip2, ccol2, rec2 = build_co(S, R, Kmid, 30, 20)
    check(cip is None and rec["over_bound"] and cip2 is not None and rec2["over_bound"] == (ccol2.size > Kmid.col.size),
          "build_co: more than GUARD x K's edges in pairs writes nothing and is over the bound; under the guard the bound is on the edges written")
    base = {"structural": "S", "ner": "R", "knn": "K"}
    w = WithK(base, "X")
    check(w["knn"] == "X" and w["structural"] == "S" and w["ner"] == "R", "WithK: the knn slot holds the family, the other stores are the base's")
    gl = gold_links([np.array([0, 1]), np.array([2])], [SimpleNamespace(indptr=np.array([0, 2, 3, 3, 3]), col=np.array([1, 3, 0]))], 4)
    check(gl == {"out_from_golds": 3, "to_same_question_golds": 2, "pairs": 2, "pairs_linked": 2}, "gold_links: out-entries of golds, those to a gold of the same question, ordered pairs")
    per = {s: {"eligible": True, "ALL": 0.9, "ALL_base": 0.9, "call": "LEVEL", "edges_per_node": 1.0} for s in SETS}
    t1 = {"sck": dict(per), "co5": {s: dict(v) for s, v in per.items()}}
    t1["sck"][SETS[0]] = {"eligible": True, "ALL": 0.95, "ALL_base": 0.9, "call": "ABOVE", "edges_per_node": 1.0}
    c1, _r1 = choose_rule(t1)
    t2 = {"sck": {s: dict(v) for s, v in t1["sck"].items()}}
    t2["sck"][SETS[1]] = {"eligible": True, "ALL": 0.80, "ALL_base": 0.9, "call": "BELOW", "edges_per_node": 1.0}
    c2, _r2 = choose_rule(t2)
    t3 = {"sck": {s: dict(v) for s, v in t1["sck"].items()}}
    t3["sck"][SETS[2]] = {"eligible": False, "ALL": None, "ALL_base": None, "call": None, "edges_per_node": 0.0}
    c3, _r3 = choose_rule(t3)
    check(c1 == "sck" and c2 is None and c3 is None, "choose_rule: ABOVE on one set and BELOW on none carries; one BELOW, or a set where the family is not eligible, does not")
    bd = {f: {s: {"edges": 10, "over_bound": False} for s in SETS} for f in BUILT_HERE}
    bd["co20"][SETS[3]] = {"over_bound": True}
    lk = {f: {s: {"weighted_ORDER_before": 0.5, "weighted_ORDER_after": 0.51} for s in SETS} for f in BUILT_HERE}
    lk["sck"][SETS[4]] = {"weighted_ORDER_before": 0.5, "weighted_ORDER_after": 0.53}
    lk["co20"][SETS[4]] = {"weighted_ORDER_before": 0.5, "weighted_ORDER_after": 0.9}
    go, mnr, _w = triage_rule(bd, lk, {s: {"questions_of_class_share_of_all": {"NO_PATH": 0.01}} for s in SETS})
    _go2, mnr2, _w2 = triage_rule(bd, lk, {s: {"questions_of_class_share_of_all": {"NO_PATH": 0.03 if s == SETS[5] else 0.0}} for s in SETS})
    check(go == ["sck"] and not mnr and mnr2, "triage_rule: a 3-point move on one set goes on, 1 point does not, over the bound on one set does not; NO_PATH questions >= 2 percent on one set builds the mention family")
    check(not any(s in " ".join(FAMILIES) for s in SETS) and set(BUILT_HERE) <= set(FAMILIES) and SCN_K == 10 and CO_L == {"co5": 5, "co20": 20}, "constants: no family names a set; scn k = 10; co limits 5 and 20")
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("choose")
    sub.add_parser("triage")
    for c in ("build", "links", "screen", "read"):
        p = sub.add_parser(c)
        p.add_argument("--ds", choices=tuple(s for s in SETS if s not in KBS))
        p.add_argument("--kb", choices=KBS)
        p.add_argument("--host", action="store_true")
        if c in ("build", "links", "screen"):
            p.add_argument("--family", required=True, choices=FAMILIES)
        if c == "screen":
            p.add_argument("--chunks", type=int, default=DEV)
            p.add_argument("--shard", default=None)
    a = ap.parse_args()
    if a.cmd not in ("selftest", "choose", "triage") and bool(a.ds) == bool(a.kb):
        stop("give exactly one of --ds and --kb")
    return {"selftest": cmd_selftest, "choose": cmd_choose, "triage": cmd_triage, "build": cmd_build, "links": cmd_links, "screen": cmd_screen, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
