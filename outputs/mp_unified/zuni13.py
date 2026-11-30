"""UNI13 (docs/UNI13_RELATION_NAME_SPLIT.md): the walk's structural share at each node re-divided over the relation types of its links by
the question's closeness to each relation's name, one function of the question and the graph for all ten datasets. No link is added or removed.

LNK1 found the weakest sets CROWDED: the missed gold is reachable but its single best path carries far less than 1/2,500 of the walk's mass,
because a node's mass is split over long rows. UNI9's question rank split helps where the targets' own texts tell the question's targets
apart; on a typed graph a row also says how each target is linked (directed_by, has_genre, also_buy, has_brand, ...), and the question often
names the relation it follows. UNI13 lets the question pick among a row's relation types by their names; nothing else changes.

The relation split (one step of the walk, node u with mass x(u)): the base split gives each entry e of u's row (all stores, in store order,
then row order) the weight b(e): the even split (b = 1) or UNI9's question rank split (b = 1 / the entry's rank in its row by s(target),
highest first, ties to the earlier entry). The entries of the structural store carry relation types (the package's structural edge file:
an entry stands for every edge between its two nodes, in either direction, and carries each of their relations); an entry's type is the one
of its relations whose name is closest to the question (ties to the lower relation id). Let S be the structural entries of the row, P_S the
sum of b over S, and for a type r present in S, P_r the sum of b over its entries. Rank the types present in S by the cosine of the question
to the type's name, highest first (ties to the lower relation id); type r of rank k gets the share pi(r) = (1/k) / sum over the types present
of 1/k'. The structural entry e of type r gets the weight P_S * pi(r) * b(e) / P_r; every other entry keeps b(e). The row's total and the
non-structural entries' shares are unchanged; a row whose structural entries carry one type is the base split.
Relation names: the package's structural vocabulary with every '_' read as a space, runs of spaces collapsed; encoded with e3v (zenc's
load_model and encode_texts on each part at its pinned revision, fused as zenc3v.fuse), the question's vector is the engine's e3v query
vector. A set whose structural vocabulary has at most one name has nothing to split: its relation-split orders are its base orders by
construction (G-L1), so no row runs there and the choice reads UNI10's development record for it.

The lists (each cut to its first 5,000 nodes): A, B, C, D, Br, Dr, E as UNI10 (zuni10.py); Bn, Dn = the relation split of the even walk with
alpha 0.15 and 0.05; Bnq, Dnq = the relation split of UNI9's question rank walk. Variants (RRF k = 60, first 2,500 nodes): r4d, qrank, u7
(recomputed, G-R1 against UNI10); nr4 = A Bn C Dn; nqrank = A Bnq C Dnq; u7n = A Bn Bnq C Dn Dnq E (u7 with each split order replaced by
its relation split; E unchanged); walk-alone reads pB, pBrank (G-R2 against UNI9), pBn, pBnq (the first 2,500 nodes of one list).
The choice is between u7 and u7n (UNI1's rule, a tie to u7). Nothing here names a dataset.
Amendment 1 (the page's section 7): a structural entry that carries no relation of the package (on the STaRK sets the R rule links the layout
puts in the structural store with label 1; on the seven sets none) keeps b(e) as the ner entries do; S, P_S, the types, pi and P_r are taken
over the structural entries that carry a relation. G-L0: the built entries are placed on the store's entries (a self entry the store does not
hold is dropped); a store entry the edge file does not give must be a rule link of the STaRK layout; on the seven sets the store must equal
the built entries. The declared step is kept as _rstep_declared_py for the self-test (equal bit for bit when every entry carries a relation).
Imports zbrg1.py, zdrp1.py, zgst1.py, zpl2g.py, zpl3g.py, zpl5g.py, zuni1.py, zuni3.py, zuni4.py, zuni6.py, zuni7.py, zuni9.py, zuni10.py,
zuni11.py and zworld.py (none edited); `names` also imports zenc.py, zenc3.py and zenc3v.py (none edited).

    python -E -P -B outputs/mp_unified/zuni13.py selftest
    python -B outputs/mp_unified/zuni13.py names --set S [--set S ...]                      (the host CPU env for sets with two or more names)
    python -B outputs/mp_unified/zuni13.py rels  --set S [--set S ...]                      (Amendment 1: the relation arrays only, names kept)
    python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zuni13.py screen --ds D | --kb K [--chunks N] [--shard I/K] [--only VARIANT] --host
    python -E -P -B outputs/mp_unified/zuni13.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zuni13.py choose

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
import re  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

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
import zuni7 as U7  # noqa: E402
import zuni9 as U9  # noqa: E402
import zuni10 as U10  # noqa: E402
import zuni11 as U11  # noqa: E402
import zworld as WD  # noqa: E402

nb = U9.nb

DOC = "docs/UNI13_RELATION_NAME_SPLIT.md"
OUT = ROOT / "outputs" / "uni13"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS = U1.SEEDS
CELL, KCELL = U6.CELL, U6.KCELL
STEPS, ALPHA, ALPHA_D, LIST_B = U6.STEPS, U6.ALPHA, U6.ALPHA_D, U6.LIST_B
K_RRF = 60
N_POOL = 2500
FEED, NBIG = U10.FEED, U10.NBIG
PKG = {"prime": "stark_prime", "mag": "stark_mag", "amazon": "stark_amazon"}   # the package name of a set (the seven keep their own)
REL_STORE = "structural"                            # the store whose entries carry relation types; it is the kernel's third store
WAIT_POLL, WAIT_MAX = 60, 4 * 3600                  # a job that finds another job building the relation arrays waits for its record
# name, the fused lists (in this order; RRF does not depend on the order, ties go to the lower node id); one list = its first N_POOL nodes
VARIANTS = (("base", None), ("r4d", ("A", "B", "C", "D")), ("qrank", ("A", "Br", "C", "Dr")), ("u7", ("A", "B", "Br", "C", "D", "Dr", "E")),
            ("nr4", ("A", "Bn", "C", "Dn")), ("nqrank", ("A", "Bnq", "C", "Dnq")), ("u7n", ("A", "Bn", "Bnq", "C", "Dn", "Dnq", "E")),
            ("pB", ("B",)), ("pBrank", ("Br",)), ("pBn", ("Bn",)), ("pBnq", ("Bnq",)))
VN = tuple(v[0] for v in VARIANTS)
RUN = VN[1:]
CHOICE = ("u7", "u7n")
REF10 = ("r4d", "qrank", "u7")                      # G-R1: UNI10's recorded pools
REF9 = ("pB", "pBrank")                             # G-R2: UNI9's recorded walk-alone pools
SAME_AS = {"nr4": "r4d", "nqrank": "qrank", "u7n": "u7"}   # a set with one relation type: the relation split is the base split (G-L1)


def pool_of(lists, L):
    if len(lists) == 1:
        return np.asarray(L[lists[0]][:N_POOL], dtype=np.int64)
    return U6.rrf_pool([L[x] for x in lists], K_RRF, N_POOL)


# ── relation names ───────────────────────────────────────────────────────────

def clean(name):
    return re.sub(" +", " ", str(name).replace("_", " ")).strip()


def vocab_list(v):
    """The package's vocabulary as a list by relation id (a list, or a dict keyed '0'..'R-1'); None when the package has none."""
    if v is None:
        return None
    if isinstance(v, dict):
        keys = sorted(int(k) for k in v)
        if keys != list(range(len(keys))):
            stop(f"the relation vocabulary's keys are not 0..{len(keys) - 1}")
        return [v[str(k)] if str(k) in v else v[k] for k in keys]
    return list(v)


def set_names(s):
    """(raw names, cleaned names) of a set's structural vocabulary ([] when there is none). G-L2: the cleaned names are distinct."""
    w = WD.load(PKG.get(s, s))
    raw = vocab_list(w.rel_vocab()) or []
    cl = [clean(x) for x in raw]
    if len(set(cl)) != len(cl):
        stop(f"G-L2 failed: {s}: two relation ids share a cleaned name")
    return raw, cl, w


def encode_names(texts, models):
    """e3v vectors (rows x 1152, float16 unit rows) of the texts: each part by zenc.encode_texts at its pinned revision on the CPU, fused by zenc3v.fuse."""
    import zenc as E
    import zenc3 as ZE3   # registers the parts' encoder entries (repo, dim, no prompt, length, budget)
    import zenc3v as V
    blocks = []
    for e in V.PARTS:
        if e not in models:
            models[e] = E.load_model(e, "cpu", revision=ZE3.NEW3[e]["rev"])
        v, _st = E.encode_texts(models[e], e, list(texts), "queries")
        blocks.append(v)
    X = V.fuse(blocks)
    if E.damaged(X):
        stop(f"{E.damaged(X)} damaged relation-name vectors")
    return X, {e: ZE3.NEW3[e]["rev"] for e in V.PARTS}


def cmd_names(a):
    models = {}
    for s in a.set:
        if s not in SETS:
            stop(f"unknown set {s}")
        t0 = time.time()
        raw, cl, _w = set_names(s)
        outd = OUT / s
        outd.mkdir(parents=True, exist_ok=True)
        rec = {"stage": "UNI13 relation names", "declared_in": DOC, "set": s, "package": PKG.get(s, s), "types": len(cl), "one_type": len(cl) <= 1,
               "raw": raw, "names": cl, "utc": utc()}
        if len(cl) >= 2:
            X, revs = encode_names(cl, models)
            p, tmp = outd / "relvec.npy", outd / "relvec.npy.part"
            with open(tmp, "wb") as fh:
                np.save(fh, X)
            os.replace(tmp, p)
            rec.update({"file": p.name, "sha256": P2.sha256_file(p), "shape": list(X.shape), "revisions": revs, "device": "cpu",
                        "fusion": "zenc3v.fuse (sqrt(0.5) gtemodern ; sqrt(0.5) granitesm)", "seconds": round(time.time() - t0, 1)})
        wjson(outd / "names.json", rec)
        log(f"{s}: {len(cl)} relation names" + (" (one type: nothing to split)" if len(cl) <= 1 else f", encoded in {time.time() - t0:.0f} s"))
    models.clear()
    for s in a.set:                                    # second pass, once every set's names are written: the relation arrays where the store is at hand
        rec = rjson(OUT / s / "names.json")
        if rec["one_type"]:
            continue
        fam, how = light_store(s)
        if fam is None:
            log(f"{s}: {how}; the first screen job builds the relation arrays")
            continue
        _e, _r, rr, built = ensure_rels(s, int(np.asarray(fam.indptr).size - 1), fam, OUT / s, int(rec["types"]))
        log(f"{s}: relation arrays {'built' if built else 'found'} against the store {how}: G-L0 PASS, {rr['rows_with_several_types']} rows with several types")
        del fam, _e, _r
    return 0


def light_store(s):
    """The structural store as the engine builds it, without the engine: the seven read zpl2g.load_family's cached files (its order); a STaRK
    set builds it from its layout as zstk3.families_of does. (store, how) or (None, why). The screen's load checks the arrays' sha256."""
    if s in KBS:
        import zstk3 as T3
        import m3a_headroom as M3A
        from types import SimpleNamespace
        if not (T3.kb_dir(s) / "layout.json").is_file():
            return None, "no layout on this machine"
        keys, _lab = layout_struct(s)
        n = int(WD.load(PKG[s]).n)
        sa, sb = T3.struct_arrays(keys, n)
        del keys, _lab
        return M3A.FamilyCSR(SimpleNamespace(n_nodes=n, src=sa, dst=sb, weight=None), REL_STORE), "built from the layout"
    for p in (P2.CSR_DIR / f"{s}_{REL_STORE}.npz", P2.M3B_CSR / f"{s}_{REL_STORE}.npz"):
        if p.is_file():
            with np.load(p) as z:
                return P2.CSR(z["indptr"], z["col"]), f"read from {p.parent.name}/{p.name}"
    return None, "no cached store on this machine"


def layout_struct(kb):
    """Amendment 1: (keys, labels) of a STaRK set's structural store as its layout holds it (label 0 = S, 1 = R rule links), read from the
    layout zstk3.read_layout reads (record PASS, layout.npz sha256 checked) without loading its ner and knn tables."""
    import zstk3 as T3
    rec = rjson(T3.kb_dir(kb) / "layout.json")
    if rec.get("verdict") != "PASS":
        stop(f"{kb}: the layout record is not PASS")
    p = T3.kb_dir(kb) / "layout.npz"
    if P2.sha256_file(p) != rec["layout_npz_sha256"]:
        stop(f"{kb}: layout.npz is not its record's")
    with np.load(p) as z:
        return z["struct_key"], z["struct_label"]


def cmd_rels(a):
    """Amendment 1: the relation arrays of sets whose names records exist, built where the store is at hand (no name is encoded)."""
    for s in a.set:
        if s not in SETS:
            stop(f"unknown set {s}")
        p = OUT / s / "names.json"
        if not p.is_file():
            stop(f"{s}: no names record (run `names` first)")
        rec = rjson(p)
        if rec["one_type"]:
            log(f"{s}: one relation type: no relation arrays")
            continue
        fam, how = light_store(s)
        if fam is None:
            stop(f"{s}: {how}")
        _e, _r, rr, built = ensure_rels(s, int(np.asarray(fam.indptr).size - 1), fam, OUT / s, int(rec["types"]))
        log(f"{s}: relation arrays {'built' if built else 'found'} against the store {how}: G-L0 PASS, {rr['rows_with_several_types']} rows with several types, "
            f"{rr.get('entries_without_relation', 0)} entries without a relation, {rr.get('self_pairs_dropped', 0)} self entries dropped")
        del fam, _e, _r
    return 0


def wait_names(s):
    """The names record, waiting for the names job when it has not written it yet."""
    p, t0, said = OUT / s / "names.json", time.time(), False
    while not p.is_file():
        if time.time() - t0 > WAIT_MAX:
            stop(f"{s}: waited {WAIT_MAX} s for names.json (the names job)")
        if not said:
            log(f"{s}: waiting for the names job's names.json")
            said = True
        time.sleep(WAIT_POLL)
    return load_names(s)


def load_names(s):
    """(names record, relation vectors float32 or None). Checks the vector file against its record."""
    rec = rjson(OUT / s / "names.json")
    if rec.get("one_type"):
        return rec, None
    p = OUT / s / rec["file"]
    if P2.sha256_file(p) != rec["sha256"]:
        stop(f"{s}: relvec.npy is not the recorded file")
    X = np.load(p)
    if list(X.shape) != rec["shape"] or X.shape[0] != rec["types"]:
        stop(f"{s}: relvec.npy has shape {X.shape}, the record {rec['shape']}")
    return rec, np.asarray(X, dtype=np.float32)


# ── the relation types of the structural entries ─────────────────────────────

def entry_relations(src, dst, rel, n, R):
    """Per entry of the undirected store built from (src, dst) (zm3a's FamilyCSR order: by head, then tail, parallel edges collapsed):
    (heads, tails, eptr, erel): the entry's relations are erel[eptr[k]:eptr[k+1]], distinct and ascending."""
    s = np.asarray(src, dtype=np.int64)
    t = np.asarray(dst, dtype=np.int64)
    r = np.asarray(rel, dtype=np.int64)
    if r.size and (r.min() < 0 or r.max() >= R):
        stop(f"relation ids outside 0..{R - 1}")
    k2 = np.concatenate([(s * n + t) * R + r, (t * n + s) * R + r])
    del s, t, r
    k2 = np.unique(k2)
    pk = k2 // R
    erel = (k2 % R).astype(np.int32)
    del k2
    newp = np.ones(pk.size, dtype=bool)
    newp[1:] = pk[1:] != pk[:-1]
    starts = np.flatnonzero(newp)
    del newp
    eptr = np.append(starts, pk.size).astype(np.int64)
    ek = pk[starts]
    del pk, starts
    return (ek // n).astype(np.int64), (ek % n).astype(np.int64), eptr, erel


def store_sha(x):
    """sha256 of a store array as int64 (the engine's caches may keep columns as int32 or int64)."""
    return U11.arr_sha(np.asarray(x, dtype=np.int64))


def g_l0(heads, tails, indptr, col, n):
    """G-L0: the entries built from the package's edge file are the store's entries, in the store's order."""
    ip = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(heads, minlength=n), out=ip[1:])
    return bool(np.array_equal(ip, np.asarray(indptr, dtype=np.int64)) and np.array_equal(tails, np.asarray(col, dtype=np.int64)))


def align_rels(heads, tails, eptr_b, erel_b, indptr, col, n, rkeys):
    """Amendment 1 (G-L0): the entries built from the edge file placed on the store's entries. Every built entry is a store entry, except a
    node's entry with itself that the store does not hold (dropped); a store entry the edge file does not give carries no relation and must be
    a rule link of the STaRK layout (rkeys: its label-1 keys, min * n + max); rkeys None (the seven sets): the store must equal the built entries.
    ((eptr, erel, counts), None) with eptr over the store's entries, or (None, why)."""
    ip = np.asarray(indptr, dtype=np.int64)
    cl = np.asarray(col, dtype=np.int64)
    if ip.size != n + 1 or int(ip[-1]) != cl.size:
        return None, "the store's indptr does not fit its columns"
    sh = np.repeat(np.arange(n, dtype=np.int64), np.diff(ip))
    sk = sh * n + cl
    if sk.size > 1 and not bool(np.all(sk[1:] > sk[:-1])):
        return None, "the store's entries are not in strictly ascending (head, tail) order"
    h = np.asarray(heads, dtype=np.int64)
    t = np.asarray(tails, dtype=np.int64)
    bk = h * n + t
    pos = np.searchsorted(sk, bk)
    hit = np.zeros(bk.size, dtype=bool)
    if sk.size:
        ok = pos < sk.size
        hit[ok] = sk[pos[ok]] == bk[ok]
    selfp = h == t
    stray = int((~hit & ~selfp).sum())
    if stray:
        return None, f"{stray} entries built from the edge file are not store entries"
    nr = np.diff(np.asarray(eptr_b, dtype=np.int64))
    if nr.size and int(nr.min()) < 1:
        return None, "a built entry carries no relation"
    cnt = np.zeros(sk.size, dtype=np.int64)
    cnt[pos[hit]] = nr[hit]
    eptr = np.zeros(sk.size + 1, dtype=np.int64)
    np.cumsum(cnt, out=eptr[1:])
    erel = np.asarray(erel_b)[np.repeat(hit, nr)]
    miss = cnt == 0
    nmiss = int(miss.sum())
    if nmiss:
        if rkeys is None:
            return None, f"{nmiss} store entries are not given by the edge file (the store must equal it here)"
        a, b = sh[miss], cl[miss]
        uk = np.minimum(a, b) * n + np.maximum(a, b)
        bad = int((~np.isin(uk, np.asarray(rkeys, dtype=np.int64))).sum())
        if bad:
            return None, f"{bad} store entries are neither given by the edge file nor rule links of the layout"
    return (eptr, erel, {"self_pairs_dropped": int((~hit & selfp).sum()), "entries_without_relation": nmiss}), None


def build_rels(name, n, fam, outd, R):
    w = WD.load(PKG.get(name, name))
    p = w.edge_file(REL_STORE)
    if p is None:
        stop(f"{name}: the package has no {REL_STORE} edge file")
    t0 = time.time()
    with np.load(p) as z:
        src, dst, rel = z["src"], z["dst"], z["rel"]
    if w.n != n:
        stop(f"{name}: the package has {w.n} nodes, the engine {n}")
    heads, tails, eptr_b, erel_b = entry_relations(src, dst, rel, n, R)
    edges = int(src.size)
    del src, dst, rel
    ip, col = np.asarray(fam.indptr), np.asarray(fam.col)
    rkeys = None
    if name in KBS:                                    # Amendment 1: the layout's rule links (label 1) carry no relation
        keys, lab = layout_struct(name)
        rkeys = np.asarray(keys, dtype=np.int64)[np.asarray(lab) == 1]
        del keys, lab
    res, why = align_rels(heads, tails, eptr_b, erel_b, ip, col, n, rkeys)
    if res is None:
        stop(f"G-L0 failed: {name}: {why} ({heads.size} entries built from {p.name}, {col.size} in the {REL_STORE} store)")
    eptr, erel, al = res
    del heads, tails, eptr_b, erel_b
    nrel = np.diff(eptr)
    p_np = outd / "rels.npz"
    tmp = outd / "rels.part.npz"
    np.savez(tmp, eptr=eptr, erel=erel)
    os.replace(tmp, p_np)
    rec = {"stage": "UNI13 relation arrays", "declared_in": DOC, "set": name, "edge_file": p.name, "edges": edges, "entries": int(col.size),
           "relations": R, "entries_with_several": int((nrel > 1).sum()), "max_relations_per_entry": int(nrel.max(initial=0)),
           "store_indptr_sha256": store_sha(ip), "store_col_sha256": store_sha(col), "file": p_np.name, "sha256": P2.sha256_file(p_np),
           "G-L0": "PASS", "G-L0_rule": "Amendment 1", "self_pairs_dropped": al["self_pairs_dropped"], "entries_without_relation": al["entries_without_relation"],
           "layout_rule_link_pairs": None if rkeys is None else int(rkeys.size), "seconds": round(time.time() - t0, 1), "peak_gb": P2.peak_gb(), "utc": utc()}
    rec["rows_with_several_types"] = rows_several_types(ip, eptr, erel)
    wjson(outd / "rels.json", rec)
    log(f"{name}: relation arrays: {col.size} entries, {rec['entries_with_several']} with several relations, {al['entries_without_relation']} without a relation, "
        f"{al['self_pairs_dropped']} self entries dropped, {rec['rows_with_several_types']} rows with several types, G-L0 PASS, {rec['seconds']} s")
    return rec


def rows_several_types(indptr, eptr, erel):
    """Rows whose entries carry two or more distinct relation ids (counting every relation of every entry)."""
    ip = np.asarray(indptr, dtype=np.int64)
    n = ip.size - 1
    ent_row = np.repeat(np.arange(n, dtype=np.int64), np.diff(ip))
    rel_row = np.repeat(ent_row, np.diff(eptr))
    del ent_row
    if rel_row.size == 0:
        return 0
    key = np.unique(rel_row * (int(erel.max()) + 1) + erel.astype(np.int64))
    rows = key // (int(erel.max()) + 1)
    return int((np.bincount(rows, minlength=n) > 1).sum())


def load_rels(name, fam, outd):
    rec = rjson(outd / "rels.json")
    ip, col = np.asarray(fam.indptr), np.asarray(fam.col)
    if rec["entries"] != int(col.size) or rec["store_indptr_sha256"] != store_sha(ip) or rec["store_col_sha256"] != store_sha(col):
        stop(f"{name}: G-L0 failed: the relation record does not describe the {REL_STORE} store as loaded")
    p = outd / rec["file"]
    if P2.sha256_file(p) != rec["sha256"]:
        stop(f"{name}: G-L0 failed: {p.name} is not the recorded file")
    with np.load(p) as z:
        eptr, erel = z["eptr"], z["erel"]
    if eptr.shape != (int(col.size) + 1,) or int(eptr[-1]) != erel.size or (erel.size and (int(erel.min()) < 0 or int(erel.max()) >= rec["relations"])):
        stop(f"{name}: G-L0 failed: the relation arrays do not fit the store")
    return eptr, erel, rec


def ensure_rels(name, n, fam, outd, R):
    """Load the relation arrays; build them first when no record exists and no other job holds the lock."""
    outd.mkdir(parents=True, exist_ok=True)
    rec_p, lock = outd / "rels.json", outd / "rels.lock"
    t0, said, here = time.time(), False, False
    while not rec_p.is_file():
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.time() - t0 > WAIT_MAX:
                stop(f"{name}: waited {WAIT_MAX} s for another job's relation arrays ({lock.name} is held and no record exists)")
            if not said:
                log(f"{name}: another job is building the relation arrays; waiting for {rec_p.name}")
                said = True
            time.sleep(WAIT_POLL)
            continue
        try:
            os.write(fd, f"{os.getpid()} {utc()}\n".encode("ascii"))
            os.close(fd)
            if not rec_p.is_file():
                build_rels(name, n, fam, outd, R)
                here = True
        finally:
            lock.unlink(missing_ok=True)
    eptr, erel, rec = load_rels(name, fam, outd)
    return eptr, erel, rec, here


# ── the relation split step ──────────────────────────────────────────────────

def _rstep_py(ipa, ca, ipb, cb, ipc, cc, eptr, erel, rs, xn, xm, cosv, base, split, acc, cnt, bt, bw, bc, br, bi):
    """Amendment 1's step: a structural entry with no relation (br = -1) keeps b(e); the split runs over the entries that carry one (bi)."""
    for i in range(xn.shape[0]):
        u = xn[i]
        L = 0
        for e in range(ipa[u], ipa[u + 1]):
            bt[L] = ca[e]
            L += 1
        for e in range(ipb[u], ipb[u + 1]):
            bt[L] = cb[e]
            L += 1
        L0 = L
        for e in range(ipc[u], ipc[u + 1]):
            bt[L] = cc[e]
            if split == 1:
                if eptr[e + 1] == eptr[e]:
                    br[L] = -1
                else:
                    r0 = erel[eptr[e]]
                    v0 = rs[r0]
                    for j in range(eptr[e] + 1, eptr[e + 1]):
                        r = erel[j]
                        if rs[r] > v0:
                            r0 = r
                            v0 = rs[r]
                    br[L] = r0
            L += 1
        if L == 0:
            continue
        W = 0.0
        if base == 0:
            for k in range(L):
                bw[k] = 1.0
            W = float(L)
        else:
            for k in range(L):
                bc[k] = -np.float64(cosv[bt[k]])
            o = np.argsort(bc[:L], kind="mergesort")
            for r in range(L):
                bw[o[r]] = 1.0 / (r + 1.0)
            for k in range(L):
                W += bw[k]
        m = 0
        if split == 1:
            for k in range(L0, L):
                if br[k] >= 0:
                    bi[m] = k
                    m += 1
        if m > 1:
            multi = False
            for j in range(1, m):
                if br[bi[j]] != br[bi[0]]:
                    multi = True
                    break
            if multi:
                PS = 0.0
                for j in range(m):
                    PS += bw[bi[j]]
                for j in range(m):
                    bc[j] = np.float64(br[bi[j]])
                o1 = np.argsort(bc[:m], kind="mergesort")             # by relation id
                for j in range(m):
                    bc[j] = -rs[br[bi[o1[j]]]]
                o2 = np.argsort(bc[:m], kind="mergesort")             # then by the name's cosine, highest first (ties keep the lower id first)
                H = 0.0
                g = 0
                prev = -1
                for j in range(m):
                    k = bi[o1[o2[j]]]
                    if br[k] != prev:
                        g += 1
                        prev = br[k]
                        H += 1.0 / g
                j = 0
                g = 0
                while j < m:
                    rcur = br[bi[o1[o2[j]]]]
                    g += 1
                    j2 = j
                    Pg = 0.0
                    while j2 < m and br[bi[o1[o2[j2]]]] == rcur:
                        Pg += bw[bi[o1[o2[j2]]]]
                        j2 += 1
                    f = PS * ((1.0 / g) / H) / Pg
                    for jj in range(j, j2):
                        kk = bi[o1[o2[jj]]]
                        bw[kk] = bw[kk] * f
                    j = j2
        s = xm[i] / W
        for k in range(L):
            t = bt[k]
            acc[t] += s * bw[k]
            cnt[t] += 1


def _rstep_declared_py(ipa, ca, ipb, cb, ipc, cc, eptr, erel, rs, xn, xm, cosv, base, split, acc, cnt, bt, bw, bc, br):
    """The step as declared (before Amendment 1), kept for the self-test only."""
    for i in range(xn.shape[0]):
        u = xn[i]
        L = 0
        for e in range(ipa[u], ipa[u + 1]):
            bt[L] = ca[e]
            L += 1
        for e in range(ipb[u], ipb[u + 1]):
            bt[L] = cb[e]
            L += 1
        L0 = L
        for e in range(ipc[u], ipc[u + 1]):
            bt[L] = cc[e]
            if split == 1:
                r0 = erel[eptr[e]]
                v0 = rs[r0]
                for j in range(eptr[e] + 1, eptr[e + 1]):
                    r = erel[j]
                    if rs[r] > v0:
                        r0 = r
                        v0 = rs[r]
                br[L] = r0
            L += 1
        if L == 0:
            continue
        W = 0.0
        if base == 0:
            for k in range(L):
                bw[k] = 1.0
            W = float(L)
        else:
            for k in range(L):
                bc[k] = -np.float64(cosv[bt[k]])
            o = np.argsort(bc[:L], kind="mergesort")
            for r in range(L):
                bw[o[r]] = 1.0 / (r + 1.0)
            for k in range(L):
                W += bw[k]
        m = L - L0
        if split == 1 and m > 1:
            multi = False
            for k in range(L0 + 1, L):
                if br[k] != br[L0]:
                    multi = True
                    break
            if multi:
                PS = 0.0
                for k in range(L0, L):
                    PS += bw[k]
                for j in range(m):
                    bc[j] = np.float64(br[L0 + j])
                o1 = np.argsort(bc[:m], kind="mergesort")             # by relation id
                for j in range(m):
                    bc[j] = -rs[br[L0 + o1[j]]]
                o2 = np.argsort(bc[:m], kind="mergesort")             # then by the name's cosine, highest first (ties keep the lower id first)
                H = 0.0
                g = 0
                prev = -1
                for j in range(m):
                    k = L0 + o1[o2[j]]
                    if br[k] != prev:
                        g += 1
                        prev = br[k]
                        H += 1.0 / g
                j = 0
                g = 0
                while j < m:
                    rcur = br[L0 + o1[o2[j]]]
                    g += 1
                    j2 = j
                    Pg = 0.0
                    while j2 < m and br[L0 + o1[o2[j2]]] == rcur:
                        Pg += bw[L0 + o1[o2[j2]]]
                        j2 += 1
                    f = PS * ((1.0 / g) / H) / Pg
                    for jj in range(j, j2):
                        kk = L0 + o1[o2[jj]]
                        bw[kk] = bw[kk] * f
                    j = j2
        s = xm[i] / W
        for k in range(L):
            t = bt[k]
            acc[t] += s * bw[k]
            cnt[t] += 1


_rstep = nb.njit(cache=False, nogil=True)(_rstep_py) if nb is not None else _rstep_py
_rstep_declared = nb.njit(cache=False, nogil=True)(_rstep_declared_py) if nb is not None else _rstep_declared_py


class RelStores:
    """UNI9's Stores (pairs, buffers) with the relation arrays of the third store and two more buffers."""

    def __init__(self, st9, eptr, erel):
        ip, col = st9.pairs[2]
        if np.asarray(eptr).shape != (np.asarray(col).size + 1,):
            stop(f"{np.asarray(eptr).size - 1} relation entries for {np.asarray(col).size} store entries")
        self.st, self.eptr, self.erel = st9, np.asarray(eptr, dtype=np.int64), np.asarray(erel)
        self.br = np.zeros(st9.bt.size, dtype=np.int64)
        self.bi = np.zeros(st9.bt.size, dtype=np.int64)


def rlayers(layers, rst, cosv, rs, base, split, declared=False):
    """The relation split walk over the node sets of the even walk's `layers`: same steps, same cut. Stops (G-Q1) when the nodes reached differ.
    base: 'uni' (the even split) or 'rank' (UNI9's question rank split); split: True applies the relation split. declared: the step as
    declared before Amendment 1 (self-test only)."""
    bd = ("uni", "rank").index(base)
    (pa, ca), (pb, cb), (pc, cc) = rst.st.pairs
    st = rst.st
    xn, xm = layers[0]
    out = [(xn, np.asarray(xm, dtype=np.float64).copy())]
    xm = out[0][1]
    rs64 = np.asarray(rs, dtype=np.float64)
    for t in range(len(layers) - 1):
        if declared:
            _rstep_declared(pa, ca, pb, cb, pc, cc, rst.eptr, rst.erel, rs64, xn, xm, cosv, bd, int(bool(split)), st.acc, st.cnt, st.bt, st.bw, st.bc, rst.br)
        else:
            _rstep(pa, ca, pb, cb, pc, cc, rst.eptr, rst.erel, rs64, xn, xm, cosv, bd, int(bool(split)), st.acc, st.cnt, st.bt, st.bw, st.bc, rst.br, rst.bi)
        u = np.flatnonzero(st.cnt).astype(np.int64)
        nxt = layers[t + 1][0]
        if not np.array_equal(u, nxt):
            st.acc[u] = 0.0
            st.cnt[u] = 0
            stop(f"G-Q1 failed: step {t + 1} of the relation split walk ({base}) reaches {u.size} nodes, the even walk {nxt.size}")
        xn, xm = u, st.acc[u].copy()
        st.acc[u] = 0.0
        st.cnt[u] = 0
        out.append((xn, xm))
    return out


# ── one range of questions ───────────────────────────────────────────────────

def _same_layers(a, b):
    return len(a) == len(b) and all(np.array_equal(n1, n2) and np.allclose(m1, m2, rtol=1e-9, atol=1e-15) for (n1, m1), (n2, m2) in zip(a, b))


def eval_range(op, d, plan, fams, plen, rst, RV, lo, hi, names):
    """Per question: golds and, for the walk alone and every wanted variant, the golds in the pool and the pool size.
    Returns (Q, names, questions with the first search cut, questions with the E search cut, questions where A differs from the engine's
    walk pool, [G-Q0 checked, differing], seconds of node scores, seconds per list family, questions where Bn differs from B, where Bnq differs from Br)."""
    want = [v for v in VARIANTS if v[0] in names or v[0] == "base"]
    need = set().union(*[set(v[1]) for v in want if v[1]])
    (wkey,) = list(plan.walks)
    st = rst.st
    ns = U9.NodeScores(d, lo, hi) if need & {"Br", "Dr", "Bnq", "Dnq"} else None
    rows, cuts, ecuts, a_bad, q0, moved = [], 0, 0, 0, [0, 0], [0, 0]
    t_w = {"rank": 0.0, "rel": 0.0, "relq": 0.0, "E": 0.0}
    z1 = np.zeros(1, dtype=np.float32)
    for q, stt, _seeds, qv in B.states(op, d, plan, lo, hi):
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
        L = {"A": a, "B": U3.ranked(u, s)[:LIST_B], "C": dn[:LIST_B], "D": U3.ranked(du, ds)[:LIST_B]}
        cosv = ns.row(q) if ns is not None else z1
        rs = (RV @ np.asarray(qv, dtype=np.float32)).astype(np.float64)
        lr = None
        if need & {"Br", "Dr"}:
            t1 = time.time()
            lr = U9.wlayers(layers, st, cosv, "rank")
            L["Br"], L["Dr"] = U9.worder(lr, ALPHA), U9.worder(lr, ALPHA_D)
            t_w["rank"] += time.time() - t1
        if q0[0] < 4:                                  # G-Q0: the kernel without the relation split is the engine's walk and UNI9's rank walk
            ok = _same_layers(layers, rlayers(layers, rst, z1, rs, "uni", False))
            if lr is not None:
                ok = ok and _same_layers(lr, rlayers(layers, rst, cosv, rs, "rank", False))
            q0[1] += int(not ok)
            q0[0] += 1
        if need & {"Bn", "Dn"}:
            t1 = time.time()
            lw = rlayers(layers, rst, z1, rs, "uni", True)
            L["Bn"], L["Dn"] = U9.worder(lw, ALPHA), U9.worder(lw, ALPHA_D)
            moved[0] += int(not np.array_equal(L["Bn"], L["B"]))
            t_w["rel"] += time.time() - t1
        if need & {"Bnq", "Dnq"}:
            t1 = time.time()
            lw = rlayers(layers, rst, cosv, rs, "rank", True)
            L["Bnq"], L["Dnq"] = U9.worder(lw, ALPHA), U9.worder(lw, ALPHA_D)
            if "Br" in L:
                moved[1] += int(not np.array_equal(L["Bnq"], L["Br"]))
            t_w["relq"] += time.time() - t1
        if "E" in need:
            t1 = time.time()
            f = U6.rrf_pool([L["A"], L["B"], L["C"], L["D"]], K_RRF, NBIG)
            L["E"], ec = U7.e_list("fused", FEED, dn, f, fams, plen)
            ecuts += int(ec)
            t_w["E"] += time.time() - t1
        ps, ss = [], []
        for _nm, lists in want:
            if lists is None:
                p, sz = p0, s0
            else:
                pool = pool_of(lists, L)
                p, sz = int(np.isin(g, pool).sum()), int(pool.size)
            ps.append(p)
            ss.append(sz)
        rows.append([q, int(g.size)] + ps + ss)
    return np.asarray(rows, dtype=np.int64), [v[0] for v in want], cuts, ecuts, a_bad, q0, (ns.seconds if ns else 0.0), t_w, moved


def g_f1(Q, order):
    """G-F1: every pool has at most N_POOL nodes; a fused pool (A among its lists) at least min(N_POOL, the walk's nodes)."""
    n = len(order)
    ix = {nm: k for k, nm in enumerate(order)}
    lv = dict(VARIANTS)
    sb = Q[:, 2 + n + ix["base"]]
    bad = []
    for nm in order:
        if nm == "base":
            continue
        s = Q[:, 2 + n + ix[nm]]
        if np.any(s > N_POOL) or (len(lv[nm]) > 1 and np.any(s < np.minimum(N_POOL, sb))):
            bad.append(nm)
    return bad


def cmd_screen(a):
    if nb is None:
        stop("numba is not importable: run through zfastx/pylib_run.py on the host")
    name, op, src, order, crange, nch = B.load(a)
    nrec, RV = wait_names(name)
    if nrec.get("one_type"):
        stop(f"{name}: {nrec['types']} relation name(s): the relation split is the base split (G-L1); no row runs here")
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    if pool_f.index(REL_STORE) != 2:
        stop(f"the {REL_STORE} store is not the kernel's third store ({pool_f})")
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    st9 = U9.Stores(fams, int(d.n))
    if not np.array_equal(st9.plen, plen):
        stop("the kernel's row lengths differ from zgst1.store_lengths")
    outd = OUT / name
    t0 = time.time()
    eptr, erel, rrec, built = ensure_rels(name, int(d.n), fams[2], outd, int(nrec["types"]))
    if int(rrec["relations"]) != RV.shape[0]:
        stop(f"{name}: {rrec['relations']} relation ids, {RV.shape[0]} name vectors")
    rst = RelStores(st9, eptr, erel)
    del eptr, erel
    log(f"{name}: relation arrays {'built' if built else 'loaded'} in {time.time() - t0:.0f} s; G-L0 PASS; {RV.shape[0]} relation names")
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
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI13 gates", "declared_in": DOC, "set": name, "variants": ["base"] + names, "cell": CELL, "list_b": LIST_B, "steps": STEPS,
                                                    "alpha": ALPHA, "alpha_d": ALPHA_D, "seeds": SEEDS, "feed": FEED, "k_rrf": K_RRF, "n_pool": N_POOL, "stores": pool_f, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    gates.setdefault("relations", []).append({"utc": utc(), "built_here": built, "names_sha256": nrec["sha256"], "rels_sha256": rrec["sha256"], "G-L0": "PASS",
                                              "types": int(nrec["types"]), "rows_with_several_types": rrec.get("rows_with_several_types")})
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_{tag}_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, od, cuts, ecuts, a_bad, q0, t_s, t_w, moved = eval_range(op, d, plan, fams, plen, rst, RV, lo, hi, names)
        bad, bad1 = U1.g_u0(Q, od), g_f1(Q, od)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0": bad, "G-F1": bad1, "G-F0_questions_differing": int(a_bad), "G-Q0_checked": int(q0[0]),
                                   "G-Q0_differing": int(q0[1]), "G-Q1": "PASS", "cut_questions": int(cuts), "e_cut_questions": int(ecuts),
                                   "questions_Bn_not_B": int(moved[0]), "questions_Bnq_not_Br": int(moved[1]),
                                   "seconds": round(time.time() - t1, 1), "seconds_node_scores": round(t_s, 1), "seconds_lists": {m: round(x, 1) for m, x in t_w.items()}}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["G-U0"] or v["G-F1"] or v["G-F0_questions_differing"] or v["G-Q0_differing"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or bad1 or a_bad or q0[1]:
            stop(f"{name}: chunk {c}: G-U0 failed for {bad}, G-F1 for {bad1}, G-F0 on {a_bad} questions, G-Q0 on {q0[1]} questions")
        U1.atomic_savez(path, quest=Q, qcols=np.asarray(U1.qcols(od)), variants=np.asarray(od), pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}): G-U0, G-F0, G-F1, G-Q0 and G-Q1 PASS, {Q.shape[0]} questions, {cuts} cut, {ecuts} E cut, Bn moved on {moved[0]}, "
            f"Bnq on {moved[1]}, {time.time() - t1:.0f} s (node scores {t_s:.0f} s, {', '.join(f'{m} {x:.0f} s' for m, x in t_w.items())}); {len(gates['chunks'])}/{len(pos_list)} chunks")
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


same = U10.same


def cmd_read(a):
    name = a.ds or a.kb
    data = load_screen(name)
    if not data:
        stop(f"{name}: no screen files")
    r10, r9 = U10.load_screen(name), U9.load_screen(name)
    rec = {"stage": "UNI13 read", "declared_in": DOC, "set": name, "utc": utc(), "G-W1": U4.w1_check(name, data),
           "G-R1": {v: same(r10, v, data) for v in REF10}, "G-R2": {v: same(r9, v, data) for v in REF9}, "variants": {}}
    for v in VN:
        if v in data:
            rec["variants"][v] = {"dev": U1.summarize(data[v], lambda x: x < DEV), "heldout": U1.summarize(data[v], lambda x: x >= DEV), "all": U1.summarize(data[v], lambda x: x >= 0)}
    wjson(OUT / f"read_{name}.json", rec)
    log(f"{name}: G-W1 {rec['G-W1']}, G-R1 {rec['G-R1']}, G-R2 {rec['G-R2']}")
    for v, r in rec["variants"].items():
        dv, ho = r["dev"], r["heldout"]
        log(f"{name}: {v}: dev " + (f"{100 * dv['ALL']:.1f} @{dv['mean_nodes']:.0f}" if dv else "-") + "; held-out " + (f"{100 * ho['ALL']:.1f} @{ho['mean_nodes']:.0f} ({ho['questions']} q)" if ho else "-"))
    return 0


def _ok(g):
    return bool(g["equal"] and g["questions"] > 0)


def table_row(s):
    """(the set's development row over the variants, its gate record): UNI13's read for a set with several relation types; for a set with
    one (G-L1) UNI10's read, each relation-split variant equal to its base variant."""
    nrec = rjson(OUT / s / "names.json")
    if nrec.get("one_type"):
        rec10 = rjson(U10.OUT / f"read_{s}.json")
        t10 = {v: r["dev"] for v, r in rec10["variants"].items() if r.get("dev")}
        row = {v: t10[v] for v in REF10}
        row.update({v: t10[b] for v, b in SAME_AS.items()})
        a10, a1 = U3.dev_ids(U10.OUT / s, "scr_dev_c*.npz"), U3.dev_ids(ROOT / "outputs" / "uni1" / s, "scr_dev_c*.npz")
        return row, {"source": "uni10", "types": nrec["types"], "G-W1": _ok(rec10["G-W1"]), "G-V3": bool(a10.size and a10.size == a1.size and np.array_equal(a10, a1))}
    rec = rjson(OUT / f"read_{s}.json")
    a13, a1 = U3.dev_ids(OUT / s, "scr_dev_c*.npz"), U3.dev_ids(ROOT / "outputs" / "uni1" / s, "scr_dev_c*.npz")
    g = {"source": "uni13", "types": nrec["types"], "G-W1": _ok(rec["G-W1"]), "G-R1": all(_ok(x) for x in rec["G-R1"].values()),
         "G-R2": all(_ok(x) for x in rec["G-R2"].values()), "G-V3": bool(a13.size and a13.size == a1.size and np.array_equal(a13, a1))}
    return {v: r["dev"] for v, r in rec["variants"].items() if r.get("dev")}, g


def cmd_choose(_a):
    table, gates = {}, {}
    for s in SETS:
        table[s], gates[s] = table_row(s)
    bad = {s: g for s, g in gates.items() if not all(v for k, v in g.items() if k.startswith("G-"))}
    if bad:
        stop(f"a gate failed (G-W1, G-R1, G-R2 or G-V3): {bad}")
    v, rows = U3.choose_rule({s: {k: x for k, x in t.items() if k in CHOICE} for s, t in table.items()}, list(CHOICE))
    diffs = {w: {s: round(100 * (table[s][w]["ALL"] - table[s][b]["ALL"]), 2) for s in SETS} for w, b in SAME_AS.items()}
    wjson(OUT / "choice.json", {"stage": "UNI13 choice", "declared_in": DOC, "utc": utc(), "choice": v, "variants": rows, "minus_base_points": diffs, "dev": table, "gates": gates})
    for k, r in rows.items():
        log(f"{k}: eligible {r['eligible']}, macro ALL {100 * r['macro_ALL']:.2f}, macro nodes {r['macro_nodes']:.0f}, max nodes {r['max_nodes']:.0f}, min ALL {100 * r['min_ALL']:.1f}, at 0.95 on {r['at_floor']}")
    log(f"choice: {v}")
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

class _F:
    def __init__(self, indptr, col):
        self.indptr, self.col = np.asarray(indptr), np.asarray(col)


def _brute_step(fams, ents, xn, xm, cosv, rs, base, split):
    """A plain reference of one relation split step from the definition (lists, no kernel). ents: per structural entry its relation set."""
    acc = {}
    for u, m in zip(xn.tolist(), xm.tolist()):
        ent, rel = [], []
        for k, f in enumerate(fams):
            ip, col = np.asarray(f.indptr), np.asarray(f.col)
            for e in range(int(ip[u]), int(ip[u + 1])):
                ent.append(int(col[e]))
                rel.append(max(sorted(ents[e]), key=lambda r: (rs[r], -r)) if k == 2 and ents[e] else None)   # Amendment 1: no relation keeps b(e)
        if not ent:
            continue
        if base == "uni":
            b = [1.0] * len(ent)
        else:
            order = sorted(range(len(ent)), key=lambda k: (-float(cosv[ent[k]]), k))
            b = [0.0] * len(ent)
            for r, k in enumerate(order):
                b[k] = 1.0 / (r + 1)
        w = list(b)
        S = [k for k in range(len(ent)) if rel[k] is not None]
        types = sorted({rel[k] for k in S}, key=lambda r: (-float(rs[r]), r))
        if split and len(types) > 1:
            PS = sum(b[k] for k in S)
            H = sum(1.0 / (i + 1) for i in range(len(types)))
            for i, r in enumerate(types):
                Pr = sum(b[k] for k in S if rel[k] == r)
                for k in S:
                    if rel[k] == r:
                        w[k] = PS * (1.0 / (i + 1)) / H * b[k] / Pr
        W = sum(b)
        for t, wk in zip(ent, w):
            acc[t] = acc.get(t, 0.0) + m * wk / W
    nodes = np.asarray(sorted(acc), dtype=np.int64)
    return nodes, np.asarray([acc[int(t)] for t in nodes])


def cmd_selftest(_a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)

    import zfastx as FX
    print("-- zuni10 self-test (imported) --")
    r10 = U10.cmd_selftest(None)
    print("-- zuni13 --")
    check(r10 == 0, "zuni10's self-test passes (the lists A, B, C, D, Br, Dr, E and the fusions r4d, qrank, u7)")
    rng = np.random.default_rng(13)
    # 1. the relation arrays: built from random edge lists they give FamilyCSR's entries, and each entry's relations are its edges' relations
    import m3a_headroom as M3A
    good_l0, good_sets, good_neg = True, True, True
    for trial in range(60):
        n = int(rng.integers(2, 80))
        E_ = int(rng.integers(0, 400))
        R = int(rng.integers(1, 7))
        src = rng.integers(0, n, size=E_).astype(np.int32)
        dst = rng.integers(0, n, size=E_).astype(np.int32)
        rel = rng.integers(0, R, size=E_)
        fam = M3A.FamilyCSR(type("Gr", (), {"n_nodes": n, "src": src, "dst": dst, "weight": None})(), "structural")
        h, t, eptr, erel = entry_relations(src, dst, rel, n, R)
        good_l0 = good_l0 and g_l0(h, t, fam.indptr, fam.col, n)
        want = {}
        for a_, b_, r_ in zip(src.tolist(), dst.tolist(), rel.tolist()):
            want.setdefault((a_, b_), set()).add(r_)
            want.setdefault((b_, a_), set()).add(r_)
        for k in range(h.size):
            got = erel[eptr[k]:eptr[k + 1]].tolist()
            good_sets = good_sets and got == sorted(want[(int(h[k]), int(t[k]))])
        if E_ > 1:
            col2 = np.asarray(fam.col).copy()
            col2[0] = (col2[0] + 1) % n if n > 1 else col2[0]
            good_neg = good_neg and (n == 1 or not g_l0(h, t, fam.indptr, col2, n))
    check(good_l0, "G-L0: the entries built from random edge lists (self-loops, parallel and reversed edges) are FamilyCSR's, in its order")
    check(good_sets, "every entry carries exactly the distinct relations of the edges between its two nodes, in either direction, ascending")
    check(good_neg, "G-L0 fails when one stored column differs")
    # Amendment 1: align_rels on a store equal to the edge file is the identity; on a STaRK-like store (S + rule links R, no self pairs) the
    # S entries carry their relations, the R entries none, the edge file's self entries are dropped; every other mismatch fails
    good_id = good_kb = good_kneg = True
    for trial in range(60):
        n = int(rng.integers(3, 80))
        E_ = int(rng.integers(1, 300))
        R = int(rng.integers(1, 6))
        src = rng.integers(0, n, size=E_).astype(np.int32)
        dst = rng.integers(0, n, size=E_).astype(np.int32)
        rel = rng.integers(0, R, size=E_)
        fam = M3A.FamilyCSR(type("Gr", (), {"n_nodes": n, "src": src, "dst": dst, "weight": None})(), "structural")
        h, t, eptr, erel = entry_relations(src, dst, rel, n, R)
        res, _why = align_rels(h, t, eptr, erel, fam.indptr, fam.col, n, None)
        good_id = good_id and res is not None and np.array_equal(res[0], eptr) and np.array_equal(res[1], erel) and res[2] == {"self_pairs_dropped": 0, "entries_without_relation": 0}
        # STaRK-like: S pairs (no self) with relations, extra self-loop edges in the file only, rule links R disjoint from S
        a_, b_ = np.minimum(src, dst).astype(np.int64), np.maximum(src, dst).astype(np.int64)
        keep = a_ != b_
        skeys = np.unique(a_[keep] * n + b_[keep])
        allk = np.arange(n, dtype=np.int64)[:, None] * n + np.arange(n, dtype=np.int64)[None, :]
        cand = np.setdiff1d(allk[np.triu_indices(n, 1)], skeys)
        rk = np.sort(rng.choice(cand, size=min(cand.size, int(rng.integers(0, 40))), replace=False)) if cand.size else np.zeros(0, np.int64)
        stk = np.union1d(skeys, rk)
        famk = M3A.FamilyCSR(type("Gr", (), {"n_nodes": n, "src": (stk // n).astype(np.int32), "dst": (stk % n).astype(np.int32), "weight": None})(), "structural")
        loops = rng.integers(0, n, size=int(rng.integers(0, 4)))
        fs = np.concatenate([src[keep], loops.astype(np.int32)])
        fd = np.concatenate([dst[keep], loops.astype(np.int32)])
        fr = np.concatenate([rel[keep], rng.integers(0, R, size=loops.size)])
        h2, t2, ep2, er2 = entry_relations(fs, fd, fr, n, R)
        res, _why = align_rels(h2, t2, ep2, er2, famk.indptr, famk.col, n, rk)
        want = {}
        for x_, y_, r_ in zip(fs.tolist(), fd.tolist(), fr.tolist()):
            if x_ != y_:
                want.setdefault((x_, y_), set()).add(r_)
                want.setdefault((y_, x_), set()).add(r_)
        okk = res is not None and res[2]["self_pairs_dropped"] == int(np.unique(loops).size) and res[2]["entries_without_relation"] == 2 * int(rk.size)
        if res is not None:
            ipk, clk = np.asarray(famk.indptr, np.int64), np.asarray(famk.col, np.int64)
            for u_ in range(n):
                for e_ in range(int(ipk[u_]), int(ipk[u_ + 1])):
                    got = res[1][res[0][e_]:res[0][e_ + 1]].tolist()
                    okk = okk and got == sorted(want.get((u_, int(clk[e_])), set()))
        good_kb = good_kb and okk
        if rk.size:
            good_kneg = good_kneg and align_rels(h2, t2, ep2, er2, famk.indptr, famk.col, n, rk[1:])[0] is None    # a store entry that is no rule link
            good_kneg = good_kneg and align_rels(h2, t2, ep2, er2, famk.indptr, famk.col, n, None)[0] is None      # the seven sets' mode
        if skeys.size:
            fam_s = M3A.FamilyCSR(type("Gr", (), {"n_nodes": n, "src": (skeys[1:] // n).astype(np.int32), "dst": (skeys[1:] % n).astype(np.int32), "weight": None})(), "structural")
            good_kneg = good_kneg and align_rels(h2, t2, ep2, er2, fam_s.indptr, fam_s.col, n, rk)[0] is None    # a built entry the store lacks
    check(good_id, "Amendment 1: on a store equal to the edge file's entries align_rels is the declared arrays, nothing dropped")
    check(good_kb, "Amendment 1: S entries carry their edges' relations, rule links none, the edge file's self entries are dropped, in the store's order")
    check(good_kneg, "Amendment 1: G-L0 fails on a store entry that is no rule link, in the seven sets' mode on any missing entry, and on a built entry the store lacks")
    ip = np.array([0, 2, 3, 3], dtype=np.int64)
    check(rows_several_types(ip, np.array([0, 1, 2, 3]), np.array([0, 1, 1])) == 1 and rows_several_types(ip, np.array([0, 1, 2, 3]), np.array([2, 2, 1])) == 0
          and rows_several_types(ip, np.array([0, 2, 3, 4]), np.array([0, 1, 1, 1])) == 1, "rows with several relation types are counted from every relation of every entry")
    # 2. the step: against the plain reference; without the split it is the even walk and UNI9's rank walk; one type is the base split
    good_brute = good_base = good_one = good_mass = good_ner = good_decl = True
    trials = decl_trials = 0
    for trial in range(80):
        n = int(rng.integers(5, 200))
        fams = []
        for _k in range(3):
            deg = rng.integers(0, 9, size=n)
            deg[rng.random(n) < 0.25] = 0
            ip_ = np.concatenate([[0], np.cumsum(deg)]).astype(np.int64 if trial % 2 else np.int32)
            col = rng.integers(0, n, size=int(ip_[-1])).astype(np.int32 if trial % 3 else np.int64)
            fams.append(_F(ip_, col))
        R = int(rng.integers(1, 6))
        nst = int(np.asarray(fams[2].col).size)
        nrel = rng.integers(0 if trial % 2 else 1, 3, size=nst)          # odd trials: every entry carries a relation; even: some carry none
        ents = [sorted(set(rng.integers(0, R, size=int(c)).tolist())) for c in nrel]
        eptr = np.concatenate([[0], np.cumsum([len(x) for x in ents])]).astype(np.int64)
        erel = np.asarray([r for x in ents for r in x], dtype=np.int64)
        plen = G.store_lengths(type("D", (), {"fams": {str(i): f for i, f in enumerate(fams)}})(), [str(i) for i in range(3)])
        cosv = rng.uniform(-0.3, 0.9, size=n).astype(np.float32)
        rs = rng.uniform(-0.2, 0.8, size=R)
        if trial % 5 == 0:
            rs = np.round(rs, 1)                       # ties between names
        if trial % 11 == 0:
            cosv = np.round(cosv, 1)                   # ties between targets
        seeds = rng.integers(0, n, size=int(rng.integers(1, 6)))
        cap = int(rng.choice([10 ** 9, 60, 300]))
        layers, _cut = FX.expand(seeds, fams, plen, 3, cap)
        st9 = U9.Stores(fams, n)
        rst = RelStores(st9, eptr, erel)
        lu = rlayers(layers, rst, cosv, rs, "uni", False)
        good_base = good_base and _same_layers(layers, lu)
        lr9 = U9.wlayers(layers, st9, cosv, "rank")
        good_base = good_base and _same_layers(lr9, rlayers(layers, rst, cosv, rs, "rank", False))
        for base in ("uni", "rank"):
            lw = rlayers(layers, rst, cosv, rs, base, True)
            for t in range(len(layers) - 1):
                bn, bm = _brute_step(fams, ents, lw[t][0], lw[t][1], cosv, rs, base, True)
                good_brute = good_brute and np.array_equal(bn, lw[t + 1][0]) and np.allclose(bm, lw[t + 1][1], rtol=1e-10, atol=1e-14)
                xn, xm = lw[t]
                has = st9.plen[xn] > 0
                good_mass = good_mass and np.isclose(lw[t + 1][1].sum(), xm[has].sum(), rtol=1e-10, atol=1e-14)
            # one relation everywhere: the split is the base split
            e1 = np.zeros(erel.size, dtype=np.int64)
            r1 = RelStores(st9, eptr, e1)
            good_one = good_one and _same_layers(rlayers(layers, rst, cosv, rs, base, False), rlayers(layers, r1, cosv, rs, base, True))
            if all(len(x) for x in ents):                # Amendment 1: every entry carries a relation: the declared step, bit for bit
                ld = rlayers(layers, rst, cosv, rs, base, True, declared=True)
                good_decl = good_decl and len(ld) == len(lw) and all(np.array_equal(a1[0], a2[0]) and np.array_equal(a1[1], a2[1]) for a1, a2 in zip(ld, lw))
                decl_trials += 1
        trials += 1
    # a row of one node: ner entries keep their base shares, the structural share is re-divided by the names' ranks
    fa = _F(np.zeros(8, dtype=np.int64), np.zeros(0, dtype=np.int64))
    fb = _F(np.array([0, 2, 2, 2, 2, 2, 2, 2], dtype=np.int64), np.array([1, 2], dtype=np.int64))
    fc = _F(np.array([0, 4, 4, 4, 4, 4, 4, 4], dtype=np.int64), np.array([3, 4, 5, 6], dtype=np.int64))
    st1 = U9.Stores([fa, fb, fc], 7)
    r_ = RelStores(st1, np.array([0, 1, 2, 3, 5], dtype=np.int64), np.array([0, 1, 1, 0, 1], dtype=np.int64))
    lay = FX.expand(np.array([0]), [fa, fb, fc], st1.plen, 1, 10 ** 9)[0]
    rsx = np.array([0.5, 0.1])                         # relation 0 ranks first; the entry to node 6 carries both and takes relation 0
    lw1 = rlayers(lay, r_, np.zeros(7, dtype=np.float32), rsx, "uni", True)
    # base: 6 entries at 1/6; the structural 4/6 goes 2/3 to relation 0 (nodes 3, 6) and 1/3 to relation 1 (nodes 4, 5), evenly within each
    want1 = np.array([1 / 6, 1 / 6, 2 / 9, 1 / 9, 1 / 9, 2 / 9])
    good_ner = good_ner and np.array_equal(lw1[1][0], np.arange(1, 7)) and np.allclose(lw1[1][1], want1)
    lw1b = rlayers(lay, r_, np.zeros(7, dtype=np.float32), np.array([0.1, 0.5]), "uni", True)   # relation 1 first: node 6 now takes relation 1
    good_ner = good_ner and np.allclose(lw1b[1][1], [1 / 6, 1 / 6, 4 / 18, 4 / 27, 4 / 27, 4 / 27])
    # Amendment 1, a worked row with a rule link: entries to 3 (relation 0), 4 and 5 (relation 1), 6 (no relation); 6 keeps 1/6, the 3/6 of
    # the entries with a relation goes 2/3 to relation 0 (node 3) and 1/3 to relation 1 (nodes 4, 5)
    r_k = RelStores(st1, np.array([0, 1, 2, 3, 3], dtype=np.int64), np.array([0, 1, 1], dtype=np.int64))
    lwk = rlayers(lay, r_k, np.zeros(7, dtype=np.float32), rsx, "uni", True)
    good_rule = bool(np.array_equal(lwk[1][0], np.arange(1, 7)) and np.allclose(lwk[1][1], [1 / 6, 1 / 6, 1 / 3, 1 / 12, 1 / 12, 1 / 6]))
    check(good_base, f"without the relation split the kernel is the even walk (zfastx.expand) and UNI9's rank walk, node for node, on {trials} random graphs, cut and uncut")
    check(good_brute, "the relation split on the even and the rank base equals the plain reference of the definition on every step (ties between names and targets)")
    check(good_mass, "every relation split step keeps the mass of the nodes that have rows")
    check(good_one, "one relation type in every entry: the relation split is the base split")
    check(good_ner, "a worked row: ner entries keep 1/6 each; the structural 4/6 goes 2/3 to the first-ranked relation, 1/3 to the second; an entry with both takes the closer name")
    check(good_decl and decl_trials > 0, f"Amendment 1: with every entry carrying a relation the amended step is the declared step, bit for bit ({decl_trials} walks)")
    check(good_rule, "Amendment 1, a worked row: a rule link keeps 1/6; the 3/6 of the entries with a relation goes 2/3 to the first-ranked relation, 1/3 to the second")
    # 3. names and variants
    check(clean("author___affiliated_with___institution") == "author affiliated with institution" and clean(" has_genre ") == "has genre" and clean("off-label use") == "off-label use",
          "names: '_' read as a space, runs of spaces collapsed, nothing else changed")
    check(vocab_list({"1": "b", "0": "a"}) == ["a", "b"] and vocab_list(["x", "y"]) == ["x", "y"] and vocab_list(None) is None, "the vocabulary as a list by relation id")
    L = {k: rng.permutation(6000)[:5000].astype(np.int64) for k in ("A", "B", "C", "D", "Br", "Dr", "E", "Bn", "Dn", "Bnq", "Dnq")}
    lv, l10 = dict(VARIANTS), dict(U10.VARIANTS)
    check(all(lv[v] == l10[v] and pool_of(lv[v], L).tolist() == U10.pool_of(l10[v], L).tolist() for v in REF10), "r4d, qrank and u7 are UNI10's (same lists, same fusion)")
    sub = {"Bn": "B", "Dn": "D", "Bnq": "Br", "Dnq": "Dr"}
    check(all(sorted(sub.get(x, x) for x in lv[w]) == sorted(lv[b]) for w, b in SAME_AS.items()), "nr4, nqrank and u7n are r4d, qrank and u7 with each split order replaced by its relation split")
    Ls = dict(L, Bn=L["B"], Dn=L["D"], Bnq=L["Br"], Dnq=L["Dr"])
    check(all(pool_of(lv[w], Ls).tolist() == pool_of(lv[b], Ls).tolist() for w, b in SAME_AS.items()), "with the relation split equal to the base split, each new variant's pool is its base variant's")
    check(pool_of(("Bn",), L).tolist() == L["Bn"][:N_POOL].tolist(), "a walk-alone read is the first 2,500 nodes of its list")
    check(VN[0] == "base" and len(set(VN)) == len(VN) and CHOICE == ("u7", "u7n") and not any(s in " ".join(VN) for s in SETS), "names distinct, no set named, the choice is u7 then u7n")
    c1, _ = U3.choose_rule({s: {v: {"ALL": 0.9, "mean_nodes": 2500.0} for v in CHOICE} for s in SETS}, list(CHOICE))
    c2, _ = U3.choose_rule({s: {v: {"ALL": 0.9 + 0.01 * (v == "u7n"), "mean_nodes": 2500.0} for v in CHOICE} for s in SETS}, list(CHOICE))
    check(c1 == "u7" and c2 == "u7n", "choice: a tie goes to u7, a higher macro ALL wins")
    Qx = np.zeros((2, 2 + 2 * len(VN)), dtype=np.int64)
    Qx[:, 1] = 2
    Qx[:, 2 + len(VN):] = 2500
    Qx[:, 2 + len(VN)] = 2000
    Qx[:, 2 + len(VN) + VN.index("pBn")] = 1800
    check(g_f1(Qx, list(VN)) == [], "g_f1 passes fused pools of 2,500 nodes and a short walk-alone pool")
    Qx[0, 2 + len(VN) + VN.index("u7n")] = 1999
    check(g_f1(Qx, list(VN)) == ["u7n"], "g_f1 flags a fused pool below the walk's nodes")
    print("numba: " + ("yes" if nb is not None else "no (pure Python kernel)"))
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("choose")
    pn = sub.add_parser("names")
    pn.add_argument("--set", action="append", required=True)
    pr = sub.add_parser("rels")
    pr.add_argument("--set", action="append", required=True)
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
    return {"selftest": cmd_selftest, "choose": cmd_choose, "names": cmd_names, "rels": cmd_rels, "screen": cmd_screen, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
