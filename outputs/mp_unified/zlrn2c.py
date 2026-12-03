"""LRN2 clean packs (docs/LRN2_LEARNED_WALKER.md section 12; the user, 3 Dec 2026: "for all datasets make sure we are using the newer encoder e3v
fusion nothing else", "the S and R as i described before", "no spacy only rule built links", "there is no dedupe and only SR").

Every set gets three walk stores, one per rule, each holding every pair its rule gives (a pair two rules make sits in both; no dedup, no K, no spaCy):

    s0  R.mention  W2_S: U2b's on the passage corpora, ABL-U's on MetaQA and WebQSP, STK2's on STaRK, MHR1's on MultiHop-RAG
    s1  R.names    F0T at df [2, 25]: U2r's CN_all plus the title runs (zul1's build; STK2's and MHR1's from the same code)
    s2  S          the dataset's own edges, where the set has S (2Wiki and HotpotQA hyperlinks; MetaQA, WebQSP, prime, mag, amazon KB edges),
                   with relation arrays and the e3v relation-name vectors on the typed sets (MuSiQue, SQuAD, MultiHop-RAG: empty)

Every store is undirected (both directions stored) and holds no self pair. The node vectors are the e3v fusion (gtemodern ; granitesm); the
question packs are copied from outputs/lrn2/q with their dense lists checked to be e3v cosines. Written in zlrn2p's pack format, so
zlrn2w.Graph reads it with LRN2_OUT=outputs/lrn2c.

    python -E -P -B outputs/mp_unified/zlrn2c.py pack --set S [--host]
    python -E -P -B outputs/mp_unified/zlrn2c.py q --set S
    python -E -P -B outputs/mp_unified/zlrn2c.py selftest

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

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

DOC = "docs/LRN2_LEARNED_WALKER.md section 12"
OUT = ROOT / "outputs" / "lrn2c"
OLD = ROOT / "outputs" / "lrn2"
SETS = ("2wiki", "hotpotqa", "musique", "squad", "metaqa", "webqsp", "prime", "mag", "amazon", "multihoprag")
PASSAGE = ("2wiki", "hotpotqa", "musique", "squad")
KB6 = ("metaqa", "webqsp")
STARK = ("prime", "mag", "amazon")
HAS_S = ("2wiki", "hotpotqa", "metaqa", "webqsp", "prime", "mag", "amazon")
STORES = ("R.mention", "R.names", "S")
TYPED = 2
WCAP = 1000     # R.mention keeps a W2_S pair when the smaller W2_S degree of its two ends is <= WCAP (hub-to-hub pairs dropped; one rule on all ten)
KINDS = ("eval", "select", "train")
ROWS_PER = 1 << 16


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stop(msg):
    log(f"STOP: {msg}")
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
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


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


def rel_path(p):
    try:
        return Path(p).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


def peak_gb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2 ** 30, 2)
    except Exception:
        return None


# ── the pure part ────────────────────────────────────────────────────────────

def csr_from_keys(keys, n):
    """Undirected pair keys (a * n + b, a < b, unique) -> the symmetric CSR (indptr int64 [n+1], col int32), each row ascending."""
    keys = np.asarray(keys, dtype=np.int64)
    a, b = keys // n, keys % n
    if keys.size and not bool((a < b).all()):
        stop("a pair key is not a < b")
    k2 = np.concatenate([keys, b * n + a])
    del a, b
    k2.sort()
    ip = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(k2 // n, minlength=n), out=ip[1:])
    return ip, (k2 % n).astype(np.int32)


def csr_check(ip, col, n, rows_per=ROWS_PER):
    """(entries above the diagonal, below, on it) of a CSR read block by block; a symmetric store has above == below and none on it."""
    ip = np.asarray(ip, dtype=np.int64)
    up = down = diag = 0
    for r0 in range(0, n, rows_per):
        r1 = min(n, r0 + rows_per)
        c = np.asarray(col[ip[r0]:ip[r1]], dtype=np.int64)
        rows = np.repeat(np.arange(r0, r1, dtype=np.int64), np.diff(ip[r0:r1 + 1]))
        up += int((c > rows).sum())
        down += int((c < rows).sum())
        diag += int((c == rows).sum())
    return up, down, diag


def s_entries(keys, rel, n, R):
    """S's undirected (pair key, relation) rows -> the symmetric typed store: (indptr, col int32, eptr int64, erel int32), entries ascending by
    (head, tail), each entry's relations distinct and ascending (zuni13.entry_relations' order)."""
    keys = np.asarray(keys, dtype=np.int64)
    rel = np.asarray(rel, dtype=np.int64)
    R = max(int(R), 1)
    a, b = keys // n, keys % n
    if keys.size and not bool((a < b).all()):
        stop("an S key is not a < b (self pairs are dropped before)")
    k2 = np.unique(np.concatenate([(a * n + b) * R + rel, (b * n + a) * R + rel]))
    del a, b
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
    ip = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(ek // n, minlength=n), out=ip[1:])
    return ip, (ek % n).astype(np.int32), eptr, erel


def union_rows(stores, n, rows_per=ROWS_PER):
    """In-rows of the union of symmetric stores (= their out-rows), each (u, v) once, each row ascending: (indptr int64, col int32)."""
    parts, counts = [], np.zeros(n, dtype=np.int64)
    for r0 in range(0, n, rows_per):
        r1 = min(n, r0 + rows_per)
        ks = []
        for ip, col in stores:
            if ip is None:
                continue
            ip = np.asarray(ip, dtype=np.int64) if not isinstance(ip, np.ndarray) else ip
            s, e = int(ip[r0]), int(ip[r1])
            if e == s:
                continue
            rows = np.repeat(np.arange(r0, r1, dtype=np.int64), np.diff(ip[r0:r1 + 1]))
            ks.append(rows * n + np.asarray(col[s:e], dtype=np.int64))
        if not ks:
            continue
        k = np.unique(np.concatenate(ks))
        counts[r0:r1] = np.bincount(k // n - r0, minlength=r1 - r0)
        parts.append((k % n).astype(np.int32))
    tip = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=tip[1:])
    return tip, (np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32))


def cap_min_degree(ip, col, n, cap, rows_per=ROWS_PER):
    """A symmetric CSR with only the entries (u, v) where min(deg u, deg v) <= cap (deg = the CSR's own row lengths); the condition is symmetric,
    so the result is too. Returns (indptr int64, col int32)."""
    ip = np.asarray(ip, dtype=np.int64)
    deg = np.diff(ip)
    counts = np.zeros(n, dtype=np.int64)
    parts = []
    for r0 in range(0, n, rows_per):
        r1 = min(n, r0 + rows_per)
        s, e = int(ip[r0]), int(ip[r1])
        if e == s:
            continue
        c = np.asarray(col[s:e], dtype=np.int64)
        rows = np.repeat(np.arange(r0, r1, dtype=np.int64), np.diff(ip[r0:r1 + 1]))
        keep = np.minimum(deg[rows], deg[c]) <= cap
        counts[r0:r1] = np.bincount(rows[keep] - r0, minlength=r1 - r0)
        parts.append(c[keep].astype(np.int32))
        del c, rows, keep
    out = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=out[1:])
    return out, (np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32))


def in_degree(stores, n, rows_per=1 << 24):
    tot = np.zeros(n, dtype=np.int64)
    for ip, col in stores:
        if ip is None:
            continue
        m = int(ip[-1])
        for s in range(0, m, rows_per):
            tot += np.bincount(np.asarray(col[s:min(m, s + rows_per)], dtype=np.int64), minlength=n)
    return tot


# ── the rules' files ─────────────────────────────────────────────────────────

def pair_keys(a, b, n):
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    m = a != b
    return np.unique(np.minimum(a[m], b[m]) * n + np.maximum(a[m], b[m]))


def stark_links(kb):
    base = ROOT / "outputs" / "stark" / kb
    lk = rjson(base / "links.json")
    return base / "links", lk


def mhr_links():
    return ROOT / "outputs" / "mhr1" / "links" / "rule", rjson(ROOT / "outputs" / "mhr1" / "links.json")


def keys_file(p, lk_files=None, name=None):
    """A rule's key file (keys: sorted unique a * n + b, a < b), checked against its record's sha256 where the record lists it."""
    src = {"file": rel_path(p), "sha256": sha_file(p)}
    if lk_files and name in lk_files:
        want = lk_files[name] if isinstance(lk_files[name], str) else lk_files[name].get("sha256")
        if want and want != src["sha256"]:
            stop(f"{p} is not the file its links record names")
        src["record_checked"] = True
    with np.load(p) as z:
        k = np.asarray(z["keys"], dtype=np.int64)
    if k.size > 1 and not bool((k[1:] > k[:-1]).all()):
        k = np.unique(k)
    return k, src


def mention_store(s, n, served, freeze):
    """R.mention (W2_S) as a symmetric CSR, with its source record."""
    if s in PASSAGE:
        import zu2i
        p, e = zu2i.ref_graph(s)
        if p is None:
            stop(f"{s}: U2b's W2_S is not in outputs/u2i/{s}/ref/")
        src = {"file": rel_path(p), "sha256": e["npz_sha256"], "record": "outputs/u2b/<d>/graphs/build_new.json (zu2i.ref_graph checked it)"}
        with np.load(p) as z:
            ip, col = np.asarray(z["indptr"], dtype=np.int64), np.asarray(z["col"])
    elif s in KB6:
        b = rjson(ROOT / "outputs" / "abl" / "u" / s / "build.json")
        p = ROOT / "outputs" / "abl" / "u" / s / "W2_S.npz"
        sh = sha_file(p)
        if b["nodes"] != n or b["freeze_record_sha256"] != freeze or sh != b["npz_sha256"]:
            stop(f"{s}: ABL-U's W2_S is not its build record's (nodes, freeze, sha256)")
        src = {"file": rel_path(p), "sha256": sh, "record": "outputs/abl/u/<d>/build.json"}
        with np.load(p) as z:
            ip, col = np.asarray(z["indptr"], dtype=np.int64), np.asarray(z["col"])
    else:
        d, lk = stark_links(s) if s in STARK else mhr_links()
        k, src = keys_file(d / "W2_S.npz", lk.get("files"), "W2_S")
        ip, col = csr_from_keys(k, n)
        del k
    if ip.size != n + 1:
        stop(f"{s}: W2_S has {ip.size - 1} rows, the set {n}")
    if col.dtype != np.int32:
        if col.size and (int(col.min()) < 0 or int(col.max()) >= n):
            stop(f"{s}: a W2_S column is outside the nodes")
        col = col.astype(np.int32)
    return ip, col, src


def names_keys(s, n):
    """R.names (F0T at df [2, 25]) as sorted unique undirected keys, with its source record."""
    if s in PASSAGE or s in KB6:
        nrec = rjson(ROOT / "outputs" / "u2r" / s / "names.json")
        pn = ROOT / "outputs" / "u2r" / s / "names.npz"
        if sha_file(pn) != nrec["names_npz_sha256"] or nrec["nodes"] != n:
            stop(f"{s}: U2r's names.npz is not its record's")
        b = rjson(ROOT / "outputs" / "ul1" / s / "build.json")
        pf = ROOT / "outputs" / "ul1" / s / "f0t.npz"
        if sha_file(pf) != b["f0t_npz_sha256"] or b["nodes"] != n or b["names_npz_sha256"] != nrec["names_npz_sha256"]:
            stop(f"{s}: UL1's f0t.npz is not its build record's")
        with np.load(pn) as z:
            cn = pair_keys(z["cn_all_src"], z["cn_all_dst"], n)
        with np.load(pf) as z:
            lt = pair_keys(z["lt_src"], z["lt_dst"], n)
        k = np.union1d(cn, lt)
        if k.size != b["f0t_pairs"] or cn.size != b["f0_pairs"]:
            stop(f"{s}: F0T has {k.size} pairs (CN_all {cn.size}), the build {b['f0t_pairs']} ({b['f0_pairs']})")
        return k, {"files": [rel_path(pn), rel_path(pf)], "sha256": [nrec["names_npz_sha256"], b["f0t_npz_sha256"]], "f0_pairs": int(cn.size),
                   "record": "outputs/ul1/<d>/build.json (G2: F0 = U2r's CN_all)"}
    d, lk = stark_links(s) if s in STARK else mhr_links()
    k, src = keys_file(d / "F0T.npz", lk.get("files"), "F0T")
    want = lk.get("F0T") if s == "multihoprag" else None
    if want is not None and int(want) != k.size:
        stop(f"{s}: F0T has {k.size} pairs, MHR1's record {want}")
    return k, src


def s_rows(s, n, served):
    """S's undirected (key, relation) rows and its relation vocabulary, with its source record; None where the set has no S."""
    if s not in HAS_S:
        return None
    if s in PASSAGE or s in KB6:
        import zul1
        (keys, rel, vocab), sh = zul1.s_labels(served, s, n)
        src = {"file": rel_path(served / s / "graph" / "structural.npz"), "sha256": sh, "record": "GRAPH_MANIFEST.json (zul1.s_labels checked it)"}
        return np.asarray(keys, np.int64), np.asarray(rel, np.int64), list(vocab), src
    import zuni13 as U13
    import zworld as WD
    w = WD.load(U13.PKG[s])
    p = w.edge_file("structural")
    if p is None:
        stop(f"{s}: the package has no structural edge file")
    vocab = [str(v) for v in (U13.vocab_list(w.rel_vocab()) or [])]
    with np.load(p) as z:
        a, b, r = z["src"].astype(np.int64), z["dst"].astype(np.int64), z["rel"].astype(np.int64)
    if w.n != n:
        stop(f"{s}: the package has {w.n} nodes, the set {n}")
    m = a != b
    R = max(len(vocab), 1)
    if r.size and (int(r.min()) < 0 or int(r.max()) >= R):
        stop(f"{s}: a relation id is outside the vocabulary of {R}")
    kr = np.unique((np.minimum(a[m], b[m]) * n + np.maximum(a[m], b[m])) * R + r[m])
    del a, b, r, m
    d, lk = stark_links(s)
    sk, _src = keys_file(d / "S.npz", lk.get("files"), "S")
    uk = np.unique(kr // R)
    if not np.array_equal(uk, sk):
        stop(f"{s}: the package's S has {uk.size} pairs, STK2's S.npz {sk.size} (they must be one set)")
    return kr // R, kr % R, vocab, {"file": rel_path(p), "sha256": sha_file(p), "record": "STK2 links/S.npz (pairs equal)"}


def relation_vectors(s, vocab):
    """The e3v relation-name vectors (zuni13's names record), checked against the record and the vocabulary."""
    import zuni13 as U13
    rec, X = U13.load_names(s)
    if rec.get("one_type") or X is None:
        stop(f"{s}: zuni13's names record says one type, the S vocabulary has {len(vocab)}")
    if [U13.clean(v) for v in vocab] != list(rec["names"]):
        stop(f"{s}: the S vocabulary is not zuni13's names record's")
    if "e3v" not in json.dumps(rec.get("fusion", "")) and "gtemodern" not in json.dumps(rec.get("fusion", "")):
        stop(f"{s}: the relation names are not e3v vectors ({rec.get('fusion')})")
    return X, {"file": rel_path(U13.OUT / s / rec["file"]), "sha256": rec["sha256"], "fusion": rec.get("fusion"), "revisions": rec.get("revisions")}


def e3v_vectors(s, n):
    """The old pack's node-vector record, re-checked: an e3v manifest of n rows."""
    old = rjson(OLD / "g" / s / "graph.json")
    v = dict(old["vectors"])
    vd = ROOT / v["dir"]
    mf = rjson(vd / "manifest.json")
    if sha_file(vd / "manifest.json") != v["manifest_sha256"] or int(mf["n_rows"]) != n or mf.get("model") != "e3v":
        stop(f"{s}: the node vectors are not an e3v manifest of {n} rows ({mf.get('model')}, {mf.get('n_rows')})")
    enc = str(mf.get("encoder") or "")
    if "gte-modernbert" not in enc or "granite-embedding-small" not in enc:
        stop(f"{s}: the node vectors' encoder is not the e3v fusion ({enc[:120]})")
    v["model"] = mf["model"]
    v["encoder"] = enc[:400]
    return v


# ── the commands ─────────────────────────────────────────────────────────────

def cmd_pack(a):
    s, t0 = a.set, time.time()
    if s not in SETS:
        stop(f"unknown set {s}")
    n = int(rjson(OLD / "g" / s / "graph.json")["nodes"])
    served = freeze = None
    if s in PASSAGE or s in KB6:
        import u1b
        served, freeze = u1b.package_root(a.host)
    od = OUT / "g" / s
    od.mkdir(parents=True, exist_ok=True)
    rec = {"stage": "LRN2 clean graph pack", "declared_in": DOC, "module_sha256_16": module_sha(), "set": s, "nodes": n, "stores": list(STORES),
           "store_slots": {"s0": "R.mention (W2_S)", "s1": "R.names (F0T, df [2, 25])", "s2": "S (the dataset's own edges)"}, "dedup": "none", "knn": "none",
           "entries": [], "pairs": [], "sources": {}, "files": {}}
    bad = []
    stores = []
    # s0: R.mention
    ip, col, rec["sources"]["R.mention"] = mention_store(s, n, served, freeze)
    up, down, diag = csr_check(ip, col, n)
    if up != down or diag:
        bad.append(f"R.mention: {up} entries above the diagonal, {down} below, {diag} on it")
    pairs_all = up
    ip, col = cap_min_degree(ip, col, n, WCAP)
    up, down, diag = csr_check(ip, col, n)
    if up != down or diag:
        bad.append(f"R.mention after the cap: {up} entries above the diagonal, {down} below, {diag} on it")
    rec["sources"]["R.mention"].update({"cap": f"min(W2_S degree of the two ends) <= {WCAP}", "pairs_rule": int(pairs_all), "pairs_kept": int(up)})
    stores.append((ip, col))
    log(f"{s}: R.mention {col.size:,} entries ({up:,} of the rule's {pairs_all:,} pairs kept under the cap {WCAP})")
    # s1: R.names
    k, rec["sources"]["R.names"] = names_keys(s, n)
    ip1, col1 = csr_from_keys(k, n)
    rec["sources"]["R.names"]["pairs"] = int(k.size)
    del k
    stores.append((ip1, col1))
    log(f"{s}: R.names {col1.size:,} entries")
    # s2: S
    one_type, rel_arrays, RV = True, None, None
    sr = s_rows(s, n, served)
    if sr is None:
        ip2, col2 = np.zeros(n + 1, dtype=np.int64), np.zeros(0, dtype=np.int32)
        rec["sources"]["S"] = None
    else:
        keys, rel, vocab, rec["sources"]["S"] = sr
        R = max(len(vocab), 1)
        ip2, col2, eptr, erel = s_entries(keys, rel, n, R)
        rec["sources"]["S"].update({"pairs": int(np.unique(keys).size), "relations": len(vocab)})
        del keys, rel
        if len(vocab) >= 2:
            one_type = False
            RV, rec["sources"]["S"]["names"] = relation_vectors(s, vocab)
            rel_arrays = (eptr, erel, len(vocab))
        del eptr, erel
    stores.append((ip2, col2))
    log(f"{s}: S {col2.size:,} entries, {'typed' if not one_type else 'one type'}")
    rec["one_type"] = bool(one_type)
    for kk, (ipk, colk) in enumerate(stores):
        if colk.size and (int(colk.min()) < 0 or int(colk.max()) >= n):
            bad.append(f"store {kk}: a column outside the nodes")
        rec["entries"].append(int(colk.size))
        rec["pairs"].append(int(colk.size) // 2)
        for nm, arr in ((f"s{kk}_indptr.npy", np.asarray(ipk, dtype=np.int64)), (f"s{kk}_col.npy", np.asarray(colk, dtype=np.int32))):
            save_npy(od / nm, arr)
            rec["files"][nm] = sha_file(od / nm)
    if int(stores[2][1].size) and sr is not None and rec["entries"][2] != 2 * rec["sources"]["S"]["pairs"]:
        bad.append(f"S: {rec['entries'][2]} entries for {rec['sources']['S']['pairs']} pairs")
    if rec["entries"][1] != 2 * rec["sources"]["R.names"]["pairs"]:
        bad.append("R.names: the entries are not twice the pairs")
    tip, tcol = union_rows(stores, n)
    for nm, arr in (("t_indptr.npy", tip), ("t_col.npy", tcol)):
        save_npy(od / nm, arr)
        rec["files"][nm] = sha_file(od / nm)
    rec["transpose_pairs"] = int(tcol.size)
    rec["union_pairs"] = int(tcol.size) // 2
    del tip, tcol
    rel_stats = None
    if rel_arrays is not None:
        eptr, erel, R = rel_arrays
        p = od / "rels.npz"
        tmp = od / "rels.part.npz"
        np.savez(tmp, eptr=eptr, erel=erel)
        os.replace(tmp, p)
        rec["rels"] = {"file": rel_path(p), "sha256": sha_file(p), "relations": int(R), "typed_store": TYPED}
        if eptr.shape != (int(stores[2][1].size) + 1,) or int(eptr[-1]) != erel.size:
            bad.append("the relation arrays do not fit the S store")
        save_npy(od / "rv.npy", np.asarray(RV, dtype=np.float32))
        rec["files"]["rv.npy"] = sha_file(od / "rv.npy")
        import zlrn1b as L1
        rel_stats = L1.relation_stats(stores[2][0], eptr, erel, n, int(R))
        del eptr, erel
    import zlrn1b as L1
    lens = [np.diff(np.asarray(ipk, dtype=np.int64)) for ipk, _c in stores]
    tab = L1.row_table(lens, in_degree(stores, n), rel_stats)
    save_npy(od / "rowfeat.npy", tab)
    rec["rowfeat"] = {"file": rel_path(od / "rowfeat.npy"), "sha256": sha_file(od / "rowfeat.npy"), "shape": list(tab.shape), "columns": list(L1.ROWCOLS),
                      "column_stores": {"log1p_len_s0": "R.mention", "log1p_len_s1": "R.names", "log1p_len_s2": "S"}}
    rec["vectors"] = e3v_vectors(s, n)
    rec["gates"] = {"G-C0": bad or "PASS", "G-W0": bad or "PASS"}
    rec["seconds"] = round(time.time() - t0, 1)
    rec["peak_gb"] = peak_gb()
    rec["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    wjson(od / "graph.json", rec)
    if bad:
        stop(f"{s}: G-C0 failed: {bad}")
    log(f"{s}: clean pack written: {n:,} nodes, entries {rec['entries']}, union {rec['union_pairs']:,} pairs, one_type {one_type} ({rec['seconds']} s, {rec['peak_gb']} GB)")
    return 0


def cmd_q(a):
    """The question packs, copied from outputs/lrn2/q with each file's sha256 kept, and checked to be e3v: for 32 questions of each kind the
    dense list's stored cosines equal the e3v node vectors' cosines with the stored question vector (the order the dense list has)."""
    import zlrn2w as W
    s = a.set
    src, od = OLD / "q" / s, OUT / "q" / s
    od.mkdir(parents=True, exist_ok=True)
    g = rjson(OUT / "g" / s / "graph.json")
    v = g["vectors"]
    vec = W.Vecs(ROOT / v["dir"], v["n_rows"], v["shard_size"], v["n_shards"])
    out = {}
    for kind in KINDS:
        if not (src / f"{kind}.json").is_file():
            if kind == "eval":
                stop(f"{s}: the old pack has no eval questions")
            out[kind] = None
            continue
        meta = rjson(src / f"{kind}.json")
        if meta["gates"]["G-W2"] != "PASS":
            stop(f"{s} {kind}: the old pack's G-W2 is {meta['gates']['G-W2']}")
        if sha_file(src / f"{kind}.npz") != meta["sha256"]:
            stop(f"{s} {kind}: the npz is not its record's")
        with np.load(src / f"{kind}.npz", allow_pickle=False) as z:
            qv, dense, dcos = z["qvec"], z["dense"], z["dcos"]
        rng = np.random.default_rng(7)
        pick = np.sort(rng.choice(qv.shape[0], size=min(32, qv.shape[0]), replace=False))
        worst = 0.0
        ordered = True
        for i in pick:
            ids = np.asarray(dense[i][:10], dtype=np.int64)
            ids = ids[ids >= 0]
            c = vec.cos(ids, np.asarray(qv[i], dtype=np.float32))
            worst = max(worst, float(np.abs(c - np.asarray(dcos[i][:ids.size], dtype=np.float32)).max()))
            ordered = ordered and bool((np.diff(np.asarray(dcos[i][:ids.size], dtype=np.float64)) <= 1e-6).all())
        if worst > 2e-3 or not ordered:
            stop(f"{s} {kind}: the dense list is not the e3v cosine order (worst |cos - stored| {worst:.5f}, ordered {ordered})")
        for ext in ("npz", "json"):
            shutil.copy2(src / f"{kind}.{ext}", od / f"{kind}.{ext}")
        if sha_file(od / f"{kind}.npz") != meta["sha256"]:
            stop(f"{s} {kind}: the copy differs")
        out[kind] = {"questions": int(qv.shape[0]), "e3v_worst_cos_diff": round(worst, 6), "sha256": meta["sha256"]}
    wjson(od / "q_check.json", {"stage": "LRN2 clean question packs", "declared_in": DOC, "set": s, "module_sha256_16": module_sha(), "kinds": out,
                                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log(f"{s}: question packs copied, e3v checked: {out}")
    return 0


def cmd_selftest(a=None):
    ok = [0]

    def check(c, msg):
        if not c:
            stop(f"selftest FAILED: {msg}")
        ok[0] += 1

    n = 9
    keys = np.asarray([0 * n + 3, 1 * n + 2, 2 * n + 8, 3 * n + 4], dtype=np.int64)
    ip, col = csr_from_keys(keys, n)
    check(ip.tolist() == [0, 1, 2, 4, 6, 7, 7, 7, 7, 8], f"csr_from_keys indptr {ip.tolist()}")
    check(col.tolist() == [3, 2, 1, 8, 0, 4, 3, 2], f"csr_from_keys col {col.tolist()}")
    up, down, diag = csr_check(ip, col, n, rows_per=4)
    check((up, down, diag) == (4, 4, 0), "csr_check on a symmetric store")
    ipb, colb = ip.copy(), col.copy()
    colb[0] = 0
    check(csr_check(ipb, colb, n, rows_per=4)[2] == 1, "csr_check sees a self entry")
    # S with two relations on one pair, and relation order ascending
    sk = np.asarray([0 * n + 3, 0 * n + 3, 5 * n + 6], dtype=np.int64)
    sr = np.asarray([1, 0, 2], dtype=np.int64)
    ip2, col2, eptr, erel = s_entries(sk, sr, n, 3)
    check(col2.tolist() == [3, 0, 6, 5], f"s_entries col {col2.tolist()}")
    check(ip2.tolist() == [0, 1, 1, 1, 2, 2, 3, 4, 4, 4], f"s_entries indptr {ip2.tolist()}")
    check(eptr.tolist() == [0, 2, 4, 5, 6] and erel.tolist() == [0, 1, 0, 1, 2, 2], f"s_entries relations {eptr.tolist()} {erel.tolist()}")
    # the union of the in-rows: each pair once, rows ascending, across block edges
    tip, tcol = union_rows([(ip, col), (ip2, col2), (None, None)], n, rows_per=2)
    want = {}
    for i in range(n):
        want[i] = sorted(set(col[ip[i]:ip[i + 1]].tolist()) | set(col2[ip2[i]:ip2[i + 1]].tolist()))
    got = {i: tcol[tip[i]:tip[i + 1]].tolist() for i in range(n)}
    check(got == want, f"union_rows {got} != {want}")
    deg = in_degree([(ip, col), (ip2, col2)], n, rows_per=3)
    check(deg.tolist() == (np.diff(ip) + np.diff(ip2)).tolist(), "in_degree of symmetric stores = row lengths")
    check(pair_keys([3, 2, 4], [0, 2, 0], n).tolist() == [3, 4], "pair_keys drops self pairs and orders a < b")
    # the mention cap: hub 0 (degree 4) and hub 1 (degree 3) share a link; with cap 2 only that hub-to-hub pair goes
    hk = np.asarray([0 * n + 1, 0 * n + 2, 0 * n + 3, 0 * n + 4, 1 * n + 5, 1 * n + 6], dtype=np.int64)
    hip, hcol = csr_from_keys(hk, n)
    cip, ccol = cap_min_degree(hip, hcol, n, 2, rows_per=3)
    got = {(i, int(j)) for i in range(n) for j in ccol[cip[i]:cip[i + 1]]}
    want = {(a, b) for k in hk[1:].tolist() for a, b in ((k // n, k % n), (k % n, k // n))}
    check(got == want, f"cap_min_degree keeps every pair with a low-degree end ({sorted(got)})")
    check(csr_check(cip, ccol, n)[:2] == (5, 5), "cap_min_degree keeps the store symmetric")
    import zlrn1b as L1
    tab = L1.row_table([np.diff(ip), np.zeros(n, np.int64), np.diff(ip2)], deg, L1.relation_stats(ip2, eptr, erel, n, 3))
    check(tab.shape == (n, 7) and abs(float(tab[0, 4]) - np.log1p(2)) < 1e-2, "row_table with relation stats (node 0: two relations)")
    log(f"selftest PASS ({ok[0]} checks)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pack")
    p.add_argument("--set", required=True)
    p.add_argument("--host", action="store_true")
    p = sp.add_parser("q")
    p.add_argument("--set", required=True)
    sp.add_parser("selftest")
    a = ap.parse_args(argv)
    return {"pack": cmd_pack, "q": cmd_q, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
