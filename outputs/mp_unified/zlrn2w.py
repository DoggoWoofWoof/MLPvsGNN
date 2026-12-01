"""LRN2 (docs/LRN2_LEARNED_WALKER.md): the learned walker. It starts from a question's dense top 1,000 and walks the S+R graph itself.

Each round it scores its set with two heads (r: is the node an answer; e: does expanding it lead to an answer not yet in the set), expands the unexpanded nodes its e head ranks
first (at most KMAX nodes and EBUD store entries a round), scores the nodes reached together with the set, keeps the BR best of them by r and the next BE best by e, and goes on.
After ROUNDS rounds the set (at most N0 + ROUNDS * (BR + BE) = 10,000 nodes) is ordered by r: its first 2,500 nodes are the pool and the order is the ranking. No rule-walk list,
no fused order and no rule pool is an input; the dense list is the only start. Nothing here names a dataset.

Families: wm (no message passing: the score reads a node's own numbers, the numbers of how the walk reached it, and the question) and wg (the same inputs, its own encoder, then
two rounds of question-gated message passing over the walk's own edges, zlrn1g.Layer). Arms: true; shuf (each training question walks to another question's golds of the same
set); fixfront (wm: the frontier and the e part of the keep by e3v cosine, not learned); noedge (wg: the walk's edges removed).

    python -E -P -B outputs/mp_unified/zlrn2w.py selftest
    python -E -P -B outputs/mp_unified/zlrn2w.py train --family wm|wg --arm A --seed S [--fold in] [--threads T] [--epochs N] [--qepoch N] [--sets a,b] [--read-limit N] [--out DIR]
    python -E -P -B outputs/mp_unified/zlrn2w.py time --family wm --set S [--n 16]          # seconds per question of an untrained walk (a trial, no record)
    python -E -P -B outputs/mp_unified/zlrn2w.py report [--fold in]

Run from the workspace root.
"""
import argparse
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
import zlib  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import zlrn1d as D  # noqa: E402
import zlrn1e as E  # noqa: E402
import zlrn1g as G  # noqa: E402
import zlrn1m as M  # noqa: E402

DOC = "docs/LRN2_LEARNED_WALKER.md"
OUT = Path(os.environ["LRN2_OUT"]) if os.environ.get("LRN2_OUT") else ROOT / "outputs" / "lrn2"     # the override is for a trial run outside the record
N0, ROUNDS, KMAX, EBUD, BR, BE = 1000, 3, 512, 20000, 2000, 1000      # section 3
DBUD = 2_000_000                                                        # in-row entries a label search reads per depth (training labels only)
DXW, DQW = 22, 3
H1, QP, HC, H2 = 128, 32, 64, 64
LR = {"wm": 2e-3, "wg": 1e-3}
BATCH_Q, Q_EPOCH, EPOCHS, PATIENCE, SELECT_Q = 8, 3000, 12, 3, 48
BETA0 = 0.5
CK_EVERY = 25                                                           # optimizer steps between checkpoints (200 walks)
_TEST_STOP = None                                                       # selftest only: (epoch, step) at which a run stops as if the host restarted
DEV = torch.device("cpu")                                               # where the model and its tensors live (--device); the walk itself is numpy on the CPU either way


def set_device(name):
    global DEV
    if name == "cuda" and not torch.cuda.is_available():
        stop("--device cuda but torch sees no card")
    DEV = torch.device(name)


ARMS ={"wm": ("true", "shuf", "fixfront"), "wg": ("true", "shuf", "noedge")}
SEEDS = {"true": (0, 1, 2), "shuf": (0,), "fixfront": (0,), "noedge": (0,)}
KS = D.KS
LOG1001 = float(np.log(1001.0))
SALT = 20261201


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] zlrn2w: {msg}", flush=True)


def stop(msg):
    print(f"zlrn2w: STOP: {msg}", flush=True)
    raise SystemExit(2)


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


# ── the graph and the questions, as zlrn2p packed them ───────────────────────

class Vecs:
    """The e3v node vectors: fp16 shards of one directory, memory-mapped (zpl2g.VecStore's layout)."""

    def __init__(self, d, n_rows, shard_size, n_shards):
        self.dir, self.n_rows, self.shard_size, self.n_shards = Path(d), int(n_rows), int(shard_size), int(n_shards)
        self._mm = {}

    def _shard(self, k):
        if k not in self._mm:
            self._mm[k] = np.load(self.dir / f"shard_{k:05d}.npy", mmap_mode="r")
        return self._mm[k]

    def cos(self, idx, qv):
        """float32 [len(idx)]: the float32 dot of each node's stored vector with the question vector (zuni9.NodeScores' arithmetic)."""
        idx = np.asarray(idx, dtype=np.int64)
        out = np.zeros(idx.size, dtype=np.float32)
        if not idx.size:
            return out
        o = np.argsort(idx, kind="stable")
        si = idx[o]
        sh, off = si // self.shard_size, si % self.shard_size
        cut = np.flatnonzero(np.diff(sh)) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, si.size]):
            V = np.asarray(self._shard(int(sh[a]))[off[a:b]], dtype=np.float32)
            out[o[a:b]] = V @ qv
        return out


class Graph:
    """One set's walk stores, in-rows of their union, relation arrays, node vectors and row table, from outputs/lrn2/g/<set>/ (gate G-W0 of the pack)."""

    def __init__(self, name, root=None, check_sha=True):
        gd = (Path(root) if root else OUT) / "g" / name
        rec = rjson(gd / "graph.json")
        if rec["gates"]["G-W0"] != "PASS":
            stop(f"{name}: the graph pack's G-W0 is {rec['gates']['G-W0']}")
        self.name, self.n, self.one_type, self.rec = name, int(rec["nodes"]), bool(rec["one_type"]), rec
        self.stores = []
        for k, e in enumerate(rec["entries"]):
            if e == 0:
                self.stores.append((None, None))
            else:
                self.stores.append((np.load(gd / f"s{k}_indptr.npy", mmap_mode="r"), np.load(gd / f"s{k}_col.npy", mmap_mode="r")))
        self.rowlen = np.zeros(self.n, dtype=np.int64)
        for ip, _c in self.stores:
            if ip is not None:
                self.rowlen += np.diff(np.asarray(ip, dtype=np.int64))
        self.tip, self.tcol = np.load(gd / "t_indptr.npy", mmap_mode="r"), np.load(gd / "t_col.npy", mmap_mode="r")
        self.rel = None
        if not self.one_type:
            rp = ROOT / rec["rels"]["file"]
            if check_sha and sha_file(rp) != rec["rels"]["sha256"]:
                stop(f"{name}: {rp} is not the recorded relation file")
            with np.load(rp) as z:
                eptr, erel = z["eptr"], z["erel"]
            RV = np.load(gd / "rv.npy")
            ip2, col2 = self.stores[E.TYPED]
            self.rel = E.Rel(eptr, erel, int(rec["rels"]["relations"]), np.asarray(ip2), np.asarray(col2), RV)
        v = rec["vectors"]
        self.vec = Vecs(ROOT / v["dir"], v["n_rows"], v["shard_size"], v["n_shards"])
        if self.vec.n_rows != self.n:
            stop(f"{name}: {self.vec.n_rows} node vectors for {self.n} nodes")
        self.rf = np.load(ROOT / rec["rowfeat"]["file"], mmap_mode="r")
        self.pos = np.full(self.n, -1, dtype=np.int32)
        self.dist = np.full(self.n, 255, dtype=np.uint8)

    def entry_feats(self, k, ent, rs):
        """float32 [len(ent), 8]: zlrn1e's edge numbers of store k's entries `ent` (store one-hot; 0.5 log(1 + relation ids); the mean of the three relation numbers; the largest
        question-name cosine)."""
        f = np.zeros((ent.size, E.DE), dtype=np.float32)
        f[:, k] = 1.0
        if k == E.TYPED and ent.size:
            rel = self.rel
            if rel is not None:
                nr = rel.eptr[ent + 1] - rel.eptr[ent]
                tr = int(nr.sum())
                f[:, 3] = 0.5 * np.log1p(nr)
                if tr:
                    cr = np.cumsum(nr) - nr
                    ir = np.repeat(rel.eptr[ent] - cr, nr) + np.arange(tr, dtype=np.int64)
                    r = rel.erel[ir]
                    own = np.repeat(np.arange(ent.size, dtype=np.int64), nr)
                    den = np.maximum(nr, 1).astype(np.float64)
                    for c in range(3):
                        f[:, 4 + c] = np.bincount(own, weights=rel.stat[r, c], minlength=ent.size) / den
                    if rs is not None:
                        f[:, 7] = E.seg_max(np.asarray(rs, dtype=np.float64)[r], nr)
            elif self.one_type:
                f[:, 3] = 0.5 * np.log1p(1.0)
        return f

    def to_golds(self, missing, depth):
        """{node: hops to the nearest of `missing` along the stores' edges} for hops <= depth, as self.dist (255 elsewhere); returns the touched nodes (reset them after use) and
        whether a depth was cut at DBUD in-row entries."""
        missing = np.asarray(missing, dtype=np.int64)
        self.dist[missing] = 0
        touched, front, cut = [missing], missing, False
        for h in range(1, depth + 1):
            if not front.size:
                break
            s = np.asarray(self.tip[front], dtype=np.int64)
            ln = np.asarray(self.tip[front + 1], dtype=np.int64) - s
            tot = int(ln.sum())
            if tot > DBUD:
                cut = True
                break
            if not tot:
                break
            idx = np.repeat(s - (np.cumsum(ln) - ln), ln) + np.arange(tot, dtype=np.int64)
            nb = np.unique(np.asarray(self.tcol[idx], dtype=np.int64))
            nb = nb[self.dist[nb] == 255]
            self.dist[nb] = h
            touched.append(nb)
            front = nb
        return np.concatenate(touched), cut


class QSet:
    """One population of a set: question ids, vectors, dense top 1,000 and their cosines, golds (outputs/lrn2/q/<set>/<kind>.npz, gate G-W2)."""

    def __init__(self, name, kind, root=None):
        qd = (Path(root) if root else OUT) / "q" / name
        meta = rjson(qd / f"{kind}.json")
        if meta["gates"]["G-W2"] != "PASS":
            stop(f"{name} {kind}: the pack's G-W2 is {meta['gates']['G-W2']}")
        with np.load(qd / f"{kind}.npz", allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        self.name, self.kind = name, kind
        self.qid, self.qvec, self.dense, self.dcos, self.goff, self.gids = a["qid"], a["qvec"], a["dense"], a["dcos"], a["goff"], a["gids"]
        self.pool_u7n = a.get("pool_u7n")
        self.ng = np.diff(self.goff).astype(np.int64)
        self.nq = int(self.qid.size)

    def golds(self, i):
        return np.asarray(self.gids[self.goff[i]:self.goff[i + 1]], dtype=np.int64)


# ── one question's walk ──────────────────────────────────────────────────────

class Walk:
    """The set S of one question's walk and its numbers. Rows are positions in S; `inP` marks the kept set P (S = P plus the nodes the last expansion reached)."""

    def __init__(self, g, qv, dense):
        self.g = g
        self.qv = np.asarray(qv, dtype=np.float32)
        self.rs = (np.asarray(g.rel.RV, dtype=np.float32) @ self.qv).astype(np.float64) if g.rel is not None else None
        ids = np.asarray(dense[:N0], dtype=np.int64)
        ids = ids[ids >= 0]                                                 # a graph of fewer than N0 nodes: the pack pads its dense list with -1
        m = ids.size
        self.ids = ids
        self.cos = g.vec.cos(ids, self.qv)
        self.dflag = np.ones(m, dtype=np.float32)
        self.drank = (np.log1p(np.arange(1, m + 1, dtype=np.float64)) / LOG1001).astype(np.float32)
        self.hop = np.zeros(m, dtype=np.int64)
        self.cnt = np.zeros((m, 4), dtype=np.float32)
        self.pcos = np.zeros(m, dtype=np.float32)
        self.pdf = np.zeros(m, dtype=np.float32)
        self.qrel = np.zeros(m, dtype=np.float32)
        self.expd = np.zeros(m, dtype=bool)
        self.inP = np.ones(m, dtype=bool)
        self.es = np.zeros(0, dtype=np.int64)
        self.ed = np.zeros(0, dtype=np.int64)
        self.ef = np.zeros((0, E.DE), dtype=np.float32)
        self.top = (float(self.cos[0]) if m else 0.0, float(self.cos[:5].mean()) if m else 0.0)
        self.entries = 0
        self.expanded = 0

    def features(self):
        m = self.ids.size
        X = np.zeros((m, DXW), dtype=np.float32)
        X[:, 0] = self.cos
        X[:, 1] = self.dflag
        X[:, 2] = np.where(self.dflag > 0, self.drank, 1.0)
        X[np.arange(m), 3 + np.minimum(self.hop, 3)] = 1.0
        X[:, 7:14] = np.asarray(self.g.rf[self.ids], dtype=np.float32) * D.ROW_SCALE
        X[:, 14:18] = np.log1p(self.cnt) / 5.0
        X[:, 18] = self.pcos
        X[:, 19] = self.pdf
        X[:, 20] = self.qrel
        X[:, 21] = self.expd
        return X

    def qnum(self, t):
        return np.asarray([self.top[0], self.top[1], t / float(ROUNDS)], dtype=np.float32)

    def frontier(self, score):
        """The positions to expand: unexpanded nodes of P with at least one store entry, by `score` (ties to the lower position), at most KMAX of them and EBUD entries in all (a
        node whose row does not fit the budget left is passed over and stays unexpanded)."""
        cand = np.flatnonzero(self.inP & ~self.expd)
        if not cand.size:
            return cand
        o = cand[np.argsort(-np.asarray(score, dtype=np.float64)[cand], kind="stable")]
        rl = self.g.rowlen[self.ids[o]]
        take, budget = [], EBUD
        for j, L in zip(o.tolist(), rl.tolist()):
            if len(take) >= KMAX or budget <= 0:
                break
            if L == 0 or L > budget:
                continue
            take.append(j)
            budget -= L
        return np.asarray(take, dtype=np.int64)

    def expand(self, F, t):
        """Expand the positions F (round t): every store entry of each; the reached nodes not in S join S (not kept yet); every reached node's walk numbers grow."""
        g = self.g
        self.expd[F] = True
        self.expanded += int(F.size)
        if not F.size:
            return
        fid = self.ids[F]
        kids, par, efs = [], [], []
        for k, (ip, col) in enumerate(g.stores):
            if ip is None:
                continue
            s = np.asarray(ip[fid], dtype=np.int64)
            ln = np.asarray(ip[fid + 1], dtype=np.int64) - s
            tot = int(ln.sum())
            if not tot:
                continue
            ent = np.repeat(s - (np.cumsum(ln) - ln), ln) + np.arange(tot, dtype=np.int64)
            child = np.asarray(col[ent], dtype=np.int64)
            pp = np.repeat(F, ln)
            keep = child != self.ids[pp]
            child, pp, ent = child[keep], pp[keep], ent[keep]
            kids.append(child)
            par.append(pp)
            efs.append(g.entry_feats(k, ent, self.rs))
        if not kids:
            return
        child, pp, ef = np.concatenate(kids), np.concatenate(par), np.concatenate(efs)
        self.entries += int(child.size)
        m = self.ids.size
        g.pos[self.ids] = np.arange(m, dtype=np.int32)
        cp = g.pos[child].astype(np.int64)
        g.pos[self.ids] = -1
        new = cp < 0
        nu, inv = np.unique(child[new], return_inverse=True)
        cp[new] = m + inv
        c = nu.size
        if c:
            self.ids = np.concatenate([self.ids, nu])
            self.cos = np.concatenate([self.cos, g.vec.cos(nu, self.qv)])
            self.dflag = np.concatenate([self.dflag, np.zeros(c, np.float32)])
            self.drank = np.concatenate([self.drank, np.ones(c, np.float32)])
            self.hop = np.concatenate([self.hop, np.full(c, t, np.int64)])
            self.cnt = np.concatenate([self.cnt, np.zeros((c, 4), np.float32)])
            self.pcos = np.concatenate([self.pcos, np.zeros(c, np.float32)])
            self.pdf = np.concatenate([self.pdf, np.zeros(c, np.float32)])
            self.qrel = np.concatenate([self.qrel, np.zeros(c, np.float32)])
            self.expd = np.concatenate([self.expd, np.zeros(c, bool)])
            self.inP = np.concatenate([self.inP, np.zeros(c, bool)])
        M_ = self.ids.size
        sk = np.argmax(ef[:, :3], axis=1)
        self.cnt[:, 0] += np.bincount(cp, minlength=M_).astype(np.float32)
        for k in range(3):
            self.cnt[:, 1 + k] += np.bincount(cp[sk == k], minlength=M_).astype(np.float32)
        np.maximum.at(self.pcos, cp, self.cos[pp])
        np.maximum.at(self.pdf, cp, self.dflag[pp])
        np.maximum.at(self.qrel, cp, ef[:, 7])
        es, ed, ef2 = E.cap_edges(np.concatenate([self.es, pp]), np.concatenate([self.ed, cp]), np.concatenate([self.ef, ef]), M_, 0)
        self.es, self.ed, self.ef = es.astype(np.int64), ed.astype(np.int64), ef2.astype(np.float32)

    def keep(self, r, e, forced=None):
        """The kept set: P, the BR nodes of S outside P with the highest r, the next BE by e, and `forced` (training rollouts of the oracle only). Returns the mask over S."""
        out = np.flatnonzero(~self.inP)
        mask = self.inP.copy()
        if out.size:
            o = out[np.argsort(-np.asarray(r, dtype=np.float64)[out], kind="stable")]
            mask[o[:BR]] = True
            rest = o[BR:]
            if rest.size:
                o2 = rest[np.argsort(-np.asarray(e, dtype=np.float64)[rest], kind="stable")]
                mask[o2[:BE]] = True
            if forced is not None and forced.size:
                mask[forced] = True
        return mask

    def compact(self, mask):
        newpos = np.cumsum(mask) - 1
        for k in ("ids", "cos", "dflag", "drank", "hop", "cnt", "pcos", "pdf", "qrel", "expd"):
            setattr(self, k, getattr(self, k)[mask])
        ke = mask[self.es] & mask[self.ed]
        self.es, self.ed, self.ef = newpos[self.es[ke]], newpos[self.ed[ke]], self.ef[ke]
        self.inP = np.ones(self.ids.size, dtype=bool)

    def labels(self, golds, kept_ids, depth):
        """(y, ye): y = the node is a gold; ye = the node is within `depth` hops of a gold not among kept_ids (depth 0: ye is all False)."""
        y = np.isin(self.ids, golds)
        if depth <= 0:
            return y, np.zeros(self.ids.size, dtype=bool), False
        missing = np.setdiff1d(golds, kept_ids)
        if not missing.size:
            return y, np.zeros(self.ids.size, dtype=bool), False
        touched, cut = self.g.to_golds(missing, depth)
        ye = self.g.dist[self.ids] <= depth
        self.g.dist[touched] = 255
        return y, ye, cut


# ── the model ────────────────────────────────────────────────────────────────

class WNet(nn.Module):
    """(r, e) = f(x, c): x a node's 22 numbers, c = (question projection, three question numbers, graph vector) gating the node's hidden units; wg adds zlrn1g's message rounds over the
    walk's edges (both ways, each with its 8 numbers and its direction)."""

    def __init__(self, layers):
        super().__init__()
        if G.H1 != H1 or G.HC != HC:
            stop("zlrn1g's widths differ from the walker's")
        self.x = nn.Linear(DXW, H1)
        self.qp = nn.Linear(1152, QP)
        self.c = nn.Linear(QP + DQW + D.DG, HC)
        self.film = nn.Linear(HC, 2 * H1)
        self.layers = nn.ModuleList([G.Layer() for _ in range(layers)])
        self.h2 = nn.Linear(H1, H2)
        self.o = nn.Linear(H2, 2)

    def forward(self, X, qv, qn, g, src, dst, ef):
        ctx = torch.cat([self.qp(qv[None, :]), qn[None, :], g[None, :]], dim=1)
        c = torch.relu(self.c(ctx))
        gb = self.film(c)
        h = torch.relu(torch.relu(self.x(X)) * (1.0 + gb[:, :H1]) + gb[:, H1:])
        if len(self.layers):
            c_row = c.expand(X.shape[0], -1)
            if src.numel():
                s, t = torch.cat([src, dst]), torch.cat([dst, src])
                z, o = torch.zeros(ef.shape[0], 1, device=ef.device), torch.ones(ef.shape[0], 1, device=ef.device)
                e2 = torch.cat([torch.cat([ef, z], dim=1), torch.cat([ef, o], dim=1)], dim=0)
            else:
                s = t = torch.zeros(0, dtype=torch.long, device=X.device)
                e2 = torch.zeros(0, E.DE + 1, device=X.device)
            for L in self.layers:
                h = L(h, c_row, s, t, e2)
        out = self.o(torch.relu(self.h2(h)))
        return out[:, 0], out[:, 1]


def n_weights(net):
    return int(sum(p.numel() for p in net.parameters()))


def run_net(net, st, gvec):
    return net(*(torch.from_numpy(st[k]).to(DEV) for k in ("X", "qv", "qn")), gvec, *(torch.from_numpy(st[k]).to(DEV) for k in ("es", "ed", "ef")))


# ── a rollout: the walk of one question under the current model ──────────────

def rollout(net, g, qv, dense, gvec, family, arm, golds=None, oracle=False, record=False, rounds=None):
    """Walk one question. Returns (final ids in order, states, stats). With `record` (training) each state's numbers and labels are kept for the loss; the labels need `golds`.
    `oracle` (training only): the frontier takes the nodes with ye first and the keep keeps every gold and ye node the expansion reached."""
    rounds = ROUNDS if rounds is None else rounds
    W = Walk(g, qv, dense)
    edges = family == "wg" and arm != "noedge"
    learned_front = arm != "fixfront"
    states, cut_any = [], False
    order = None
    for t in range(rounds + 1):
        X = W.features()
        qn = W.qnum(t)
        st = {"X": X, "qv": W.qv, "qn": qn, "es": W.es if edges else np.zeros(0, np.int64), "ed": W.ed if edges else np.zeros(0, np.int64),
              "ef": W.ef if edges else np.zeros((0, E.DE), np.float32)}
        with torch.no_grad():
            r, e = run_net(net, st, gvec)
        r, e = r.cpu().numpy(), e.cpu().numpy()
        front_score = e if learned_front else W.cos
        forced = None
        if t > 0 and oracle:
            y0, ye0, c0 = W.labels(golds, W.ids[W.inP], rounds - t)
            cut_any |= c0
            forced = np.flatnonzero((y0 | ye0) & ~W.inP)
        mask = W.keep(r, front_score, forced) if t > 0 else np.ones(W.ids.size, dtype=bool)
        ye = None
        if record:
            y, ye, c1 = W.labels(golds, W.ids[mask], rounds - t)
            cut_any |= c1
            st.update({"y": y, "ye": ye, "me": ~W.expd, "t": t})
            states.append(st)
        W.compact(mask)
        r, e, front_score = r[mask], e[mask], front_score[mask]
        if ye is not None:
            ye = ye[mask]
        if t == rounds:
            order = W.ids[np.argsort(-r.astype(np.float64), kind="stable")]
            break
        if oracle and ye is not None and learned_front:
            front_score = np.where(ye, 1e6 + front_score, front_score)
        F = W.frontier(front_score)
        W.expand(F, t + 1)
    stats = {"P": int(W.ids.size), "expanded": W.expanded, "entries": W.entries, "label_cut": bool(cut_any),
             "hop_of": W.hop}
    return order, W.ids, states, stats


def state_loss(net, st, gvec, use_e):
    """(rank, pool, expand) of one recorded state; None for a term without a positive."""
    r, e = run_net(net, st, gvec)
    y = torch.from_numpy(st["y"].astype(np.float32)).to(DEV)
    out = [None, None, None]
    if st["y"].any():
        rk, pl = M.question_loss(r, y, torch.ones_like(y))
        out[0], out[1] = rk, pl
    if use_e:
        me = st["me"]
        pos = st["ye"] & me
        if pos.any():
            ee = e[torch.from_numpy(me).to(DEV)]
            lse = torch.logsumexp(ee, dim=0)
            out[2] = -(e[torch.from_numpy(pos).to(DEV)] - lse).mean()
    return out


def batch_grads(net, batch, gvt, use_e, tl=None, cnt=None):
    """The gradients of a batch of recorded walks, state by state: each state's terms over len(batch) go backward on their own, so the gradients add up to the batch loss's
    (sum over questions and states, over len(batch)) while only one state's graph is held. Adds each term to tl/cnt; returns the number of terms."""
    nterm = 0
    for s, states in batch:
        for st in states:
            tot = None
            for j, x in enumerate(state_loss(net, st, gvt[s], use_e and st["t"] < ROUNDS)):
                if x is not None:
                    tot = x if tot is None else tot + x
                    nterm += 1
                    if tl is not None:
                        tl[j] += float(x.detach())
                        cnt[j] += 1
            if tot is not None:
                (tot / len(batch)).backward()
    return nterm


def hits_of(order, golds):
    """Golds inside the first K of the walk's order for K in KS (the order holds at most 10,000 nodes; a gold outside it is not found)."""
    hit = np.cumsum(np.isin(order, golds).astype(np.int64))
    return np.asarray([int(hit[min(k, hit.size) - 1]) if hit.size else 0 for k in KS], dtype=np.int64)


# ── training and reads ───────────────────────────────────────────────────────

def fold_sets(fold, have_train):
    if fold != "in":
        stop("only the in fold is declared (section 6)")
    return [s for s in D.SETS if s in have_train], list(D.SETS)


def trainable(qs):
    return np.flatnonzero(qs.ng > 0)


def select_subset(qs):
    idx = trainable(qs)
    rng = np.random.default_rng([SALT, zlib.crc32(qs.name.encode("utf-8"))])
    return np.sort(rng.permutation(idx)[:SELECT_Q])


def shuffled_golds(qs, seed):
    """shuf: question i walks to the golds of question perm[i] of the same set (a random cyclic order: no question keeps its own)."""
    idx = trainable(qs)
    rng = np.random.default_rng([int(seed), 7919, zlib.crc32(qs.name.encode("utf-8"))])
    o = rng.permutation(idx)
    perm = {int(o[i]): int(o[(i + 1) % o.size]) for i in range(o.size)}
    return perm


def read_qset(net, g, qs, gvec, family, arm, limit=None):
    n = qs.nq if limit is None else min(qs.nq, limit)
    hits = np.zeros((n, len(KS)), dtype=np.int64)
    extra = np.zeros((n, 6), dtype=np.float64)                                    # |P|, expanded, entries, golds in dense 1,000, golds found by the walk, seconds
    net.eval()
    for i in range(n):
        t0 = time.time()
        order, ids, _s, stt = rollout(net, g, qs.qvec[i], qs.dense[i], gvec, family, arm)
        gl = qs.golds(i)
        hits[i] = hits_of(order, gl)
        inP = np.isin(ids, gl)
        extra[i] = (stt["P"], stt["expanded"], stt["entries"], int(np.isin(gl, qs.dense[i][:N0]).sum()), int((inP & (stt["hop_of"] > 0)).sum()), time.time() - t0)
    return hits, extra


def all_at(hits, ng, k):
    return float((hits[:, KS.index(k)] >= np.maximum(ng, 1)).mean()) * 100.0


def cmd_train(a):
    set_device(getattr(a, "device", "cpu"))
    torch.set_num_threads(int(a.threads))
    torch.manual_seed(int(a.seed))
    rng = np.random.default_rng([int(a.seed), SALT])
    fam, arm = a.family, a.arm
    if arm not in ARMS[fam]:
        stop(f"arm {arm} is not declared for family {fam}")
    have_train = [s for s in D.SETS if (OUT / "q" / s / "train.json").is_file()]
    train_sets, read_sets = fold_sets(a.fold, have_train)
    if a.sets:
        keep = a.sets.split(",")
        train_sets = [s for s in train_sets if s in keep]
        read_sets = [s for s in read_sets if s in keep]
    gv = D.graph_vectors(train_sets if len(train_sets) > 1 else D.SETS)
    gvt = {s: torch.from_numpy(gv[s]).to(DEV) for s in D.SETS}
    out = Path(a.out) if a.out else OUT / fam / a.fold / f"{arm}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    graphs = {s: Graph(s) for s in sorted(set(train_sets) | set(read_sets))}
    tr = {s: QSet(s, "train") for s in train_sets}
    sel = {s: QSet(s, "select") for s in train_sets if (OUT / "q" / s / "select.json").is_file()}
    sel_idx = {s: select_subset(q) for s, q in sel.items()}
    trn = {s: trainable(q) for s, q in tr.items()}
    names = [s for s in train_sets if trn[s].size]
    perm = {s: shuffled_golds(tr[s], a.seed) for s in names} if arm == "shuf" else None
    net = WNet(2 if fam == "wg" else 0).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=LR[fam])
    log(f"{fam} {a.fold} {arm} s{a.seed} on {DEV}: {n_weights(net)} weights; train {names} ({sum(trn[s].size for s in names)} questions), select {list(sel)}, read {read_sets}; "
        f"module {module_sha()}; loaded in {time.time() - t0:.0f} s")
    use_e = arm != "fixfront"
    epochs, qep = int(a.epochs), int(a.qepoch)
    nsteps = max(qep // BATCH_Q, 1)
    ck = out / "ckpt.pt"
    state = {"ep": 0, "step": 0, "best": -1.0, "best_ep": -1, "bad": 0, "hist": [], "tl": [0.0, 0.0, 0.0], "cnt": [0, 0, 0], "cuts": 0, "secs": 0.0, "done": False}
    if ck.exists():                                                         # a rerun of the same row resumes where its last checkpoint left it
        c = torch.load(ck, map_location="cpu", weights_only=False)          # a row saved on the card resumes on the CPU and back
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        rng.bit_generator.state = c["rng"]
        torch.set_rng_state(c["trng"])
        state = c["state"]
        log(f"resumed from the checkpoint: epoch {state['ep']}, step {state['step']} of {nsteps}{' (training done)' if state['done'] else ''}")

    def save_ck():
        tmp = out / "ckpt.pt.tmp"
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state, "trng": torch.get_rng_state(), "state": state}, tmp)
        os.replace(tmp, ck)

    while not state["done"]:
        ep = state["ep"]
        beta = BETA0 ** (ep + 1)
        te = time.time()
        while state["step"] < nsteps:
            batch = []
            net.eval()
            for _ in range(BATCH_Q):
                s = names[int(rng.integers(len(names)))]
                i = int(trn[s][int(rng.integers(trn[s].size))])
                gi = perm[s][i] if perm is not None else i
                gl = tr[s].golds(gi)
                oracle = bool(rng.random() < beta)
                _o, _ids, states, stt = rollout(net, graphs[s], tr[s].qvec[i], tr[s].dense[i], gvt[s], fam, arm, golds=gl, oracle=oracle, record=True)
                state["cuts"] += int(stt["label_cut"])
                batch.append((s, states))
            net.train()
            opt.zero_grad()
            if batch_grads(net, batch, gvt, use_e, state["tl"], state["cnt"]):
                opt.step()
            state["step"] += 1
            if _TEST_STOP is not None and (state["ep"], state["step"]) == _TEST_STOP:
                save_ck()
                raise RuntimeError("selftest: stopped on purpose")
            if state["step"] % CK_EVERY == 0:
                state["secs"] += time.time() - te
                te = time.time()
                save_ck()
        state["secs"] += time.time() - te
        tl = np.asarray(state["tl"]) / np.maximum(np.asarray(state["cnt"]), 1)
        net.eval()
        tsel = time.time()
        macro = float(np.mean([all_at(*read_select(net, graphs[s], sel[s], sel_idx[s], gvt[s], fam, arm), 2500) for s in sel])) if sel else float("nan")
        state["hist"].append({"epoch": ep, "beta": beta, "rank": float(tl[0]), "pool": float(tl[1]), "expand": float(tl[2]), "label_cuts": int(state["cuts"]),
                              "select_ALL2500_macro": macro, "train_seconds": round(state["secs"]), "select_seconds": round(time.time() - tsel), "device": str(DEV)})
        log(f"epoch {ep}: rank {tl[0]:.4f} pool {tl[1]:.4f} expand {tl[2]:.4f} (beta {beta:.3f}, label cuts {state['cuts']}) select ALL@2500 {macro:.2f} "
            f"({state['secs']:.0f} s training, {time.time() - tsel:.0f} s select)")
        if not sel or macro > state["best"]:
            state["best"], state["best_ep"], state["bad"] = macro, ep, 0
            torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, out / "model.pt.tmp")
            os.replace(out / "model.pt.tmp", out / "model.pt")
        else:
            state["bad"] += 1
        state.update({"ep": ep + 1, "step": 0, "tl": [0.0, 0.0, 0.0], "cnt": [0, 0, 0], "cuts": 0, "secs": 0.0})
        state["done"] = state["bad"] >= PATIENCE or state["ep"] >= epochs
        save_ck()
    net.load_state_dict(torch.load(out / "model.pt", map_location="cpu"))
    rec = {"family": fam, "fold": a.fold, "arm": arm, "seed": int(a.seed), "weights": n_weights(net), "best_epoch": state["best_ep"], "select_ALL2500_macro": state["best"],
           "history": state["hist"], "module": module_sha(), "train_sets": names, "read_sets": read_sets, "doc": DOC,
           "constants": {"N0": N0, "ROUNDS": ROUNDS, "KMAX": KMAX, "EBUD": EBUD, "BR": BR, "BE": BE}}
    for s in read_sets:
        qs = QSet(s, "eval")
        rp = out / f"read_{s}.npz"
        if rp.exists():                                                     # read before a restart: kept (written whole or not at all)
            with np.load(rp) as z:
                hits, ng, extra = z["hits"], z["ng"], z["extra"]
            n = hits.shape[0]
        else:
            hits, extra = read_qset(net, graphs[s], qs, gvt[s], fam, arm, a.read_limit)
            n = hits.shape[0]
            ng = qs.ng[:n]
            np.savez(out / f"read_{s}.tmp.npz", qid=qs.qid[:n], hits=hits, ng=ng, extra=extra, u7n=(qs.pool_u7n[:n].astype(np.int64) >= ng).astype(np.float64),
                     dense1000=(extra[:, 3] >= ng).astype(np.float64))
            os.replace(out / f"read_{s}.tmp.npz", rp)
        rec[s] = {"questions": n, "ALL2500": all_at(hits, ng, 2500), "ALL5000": all_at(hits, ng, 5000), "ALL10000": all_at(hits, ng, 10000),
                  "u7n": float((qs.pool_u7n[:n] >= ng).mean() * 100), "dense1000": float((extra[:, 3] >= ng).mean() * 100),
                  "seconds_per_question": float(extra[:, 5].mean()), "P_mean": float(extra[:, 0].mean())}
        log(f"read {s}: ALL@2500 {rec[s]['ALL2500']:.2f} (u7n {rec[s]['u7n']:.2f}, dense 1,000 {rec[s]['dense1000']:.2f}); @10000 {rec[s]['ALL10000']:.2f}; "
            f"{rec[s]['seconds_per_question']:.2f} s a question")
    rec["seconds"] = round(time.time() - t0)
    (out / "record.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log(f"done ({time.time() - t0:.0f} s)")
    return 0


def read_select(net, g, qs, idx, gvec, family, arm):
    hits = np.zeros((idx.size, len(KS)), dtype=np.int64)
    for j, i in enumerate(idx):
        order, _ids, _s, _st = rollout(net, g, qs.qvec[i], qs.dense[i], gvec, family, arm)
        hits[j] = hits_of(order, qs.golds(i))
    return hits, qs.ng[idx]


def cmd_time(a):
    """Seconds per question of an untrained walk and of one recorded training rollout on a set's training questions (a trial for the page's budget; writes nothing)."""
    set_device(getattr(a, "device", "cpu"))
    torch.set_num_threads(int(a.threads))
    torch.manual_seed(0)
    g = Graph(a.set)
    qs = QSet(a.set, "train")
    gv = torch.from_numpy(D.graph_vectors(D.SETS)[a.set]).to(DEV)
    net = WNet(2 if a.family == "wg" else 0).to(DEV)
    idx = trainable(qs)[: int(a.n)]
    rows = []
    for i in idx:
        t0 = time.time()
        order, ids, _s, stt = rollout(net, g, qs.qvec[i], qs.dense[i], gv, a.family, "true")
        t1 = time.time()
        _o, _i, states, stt2 = rollout(net, g, qs.qvec[i], qs.dense[i], gv, a.family, "true", golds=qs.golds(i), oracle=True, record=True)
        t2 = time.time()
        loss = sum(x for st in states for x in state_loss(net, st, gv, st["t"] < ROUNDS) if x is not None)
        if torch.is_tensor(loss):
            loss.backward()
        t3 = time.time()
        rows.append((t1 - t0, t2 - t1, t3 - t2, stt["P"], stt["expanded"], stt["entries"], int(np.isin(qs.golds(i), ids).sum()), int(qs.ng[i]), int(stt2["label_cut"])))
    R_ = np.asarray(rows, dtype=np.float64)
    print(json.dumps({"set": a.set, "family": a.family, "questions": int(R_.shape[0]), "read_s": float(R_[:, 0].mean()), "record_s": float(R_[:, 1].mean()), "loss_s": float(R_[:, 2].mean()),
                      "P": float(R_[:, 3].mean()), "expanded": float(R_[:, 4].mean()), "entries": float(R_[:, 5].mean()), "golds_in_P_untrained": float(R_[:, 6].sum() / max(R_[:, 7].sum(), 1)),
                      "label_cuts": int(R_[:, 8].sum())}, indent=1), flush=True)
    return 0


# ── the report: the calls of section 6 ───────────────────────────────────────

def load_reads(fam, fold, arm, seeds, sets):
    out = {}
    for s in sets:
        zs = []
        for sd in seeds:
            p = OUT / fam / fold / f"{arm}_s{sd}" / f"read_{s}.npz"
            if not p.exists():
                return None
            with np.load(p) as z:
                zs.append({k: z[k] for k in z.files})
        for z in zs[1:]:
            if not np.array_equal(z["qid"], zs[0]["qid"]):
                stop(f"{fam}/{fold}/{arm} {s}: the seeds read different questions")
        ng = np.maximum(zs[0]["ng"], 1)
        out[s] = {"qid": zs[0]["qid"], "ng": zs[0]["ng"], "u7n": zs[0]["u7n"], "dense1000": zs[0]["dense1000"],
                  "all": {k: np.mean([(z["hits"][:, KS.index(k)] >= ng) for z in zs], axis=0) for k in KS},
                  "pr": {k: np.mean([np.minimum(z["hits"][:, KS.index(k)] / ng, 1.0) for z in zs], axis=0) for k in (5, 20)},
                  "sec": float(np.mean([z["extra"][:, 5].mean() for z in zs]))}
    return out


def lrn1_reference(fam1, s, qid):
    """LRN1's model of record of a family (m = MLP, g = GNN), fold in, arm true: its seeds' mean ALL@2500 flag per question; None until its three reads exist or when it read
    other questions. A comparison beside the calls, not part of the carry."""
    zs = []
    for sd in (0, 1, 2):
        p = ROOT / "outputs" / "lrn1" / fam1 / "in" / f"true_s{sd}" / f"read_{s}.npz"
        if not p.exists():
            return None
        with np.load(p) as z:
            if not np.array_equal(z["qid"], qid):
                return None
            zs.append((z["hits"][:, KS.index(2500)] >= np.maximum(z["ng"], 1)).astype(np.float64))
    return np.mean(zs, axis=0)


ROOM = 99.0          # a set has room when u7n's ALL@2500 on the development chunks is at most 99.0 (a model has at least a point to gain there)


def diff_row(d):
    m, lo, hi = D.paired_boot(d)
    return {"diff": m, "lo": lo, "hi": hi, "call": D.call_of(lo, hi)}


def report_family(fam, fold):
    """Per set and macro: each arm's reads; true against u7n; each control against true; LRN1's MLP and GNN beside; the carry of section 6.3."""
    R = {arm: load_reads(fam, fold, arm, SEEDS[arm], D.SETS) for arm in ARMS[fam]}
    R = {k: v for k, v in R.items() if v is not None}
    if "true" not in R:
        return None
    F = {"arms": {k: list(SEEDS[k]) for k in R}, "sets": {}}
    macro = {}
    for s in D.SETS:
        t = R["true"][s]
        u = float(t["u7n"].mean() * 100)
        row = {"questions": int(t["qid"].size), "u7n": u, "dense1000": float(t["dense1000"].mean() * 100), "room": bool(u <= ROOM), "seconds_per_question": t["sec"], "arms": {}}
        for arm, rr in R.items():
            if not np.array_equal(rr[s]["qid"], t["qid"]):
                stop(f"{fam}/{fold}: arm {arm} read other questions of {s}")
            row["arms"][arm] = {f"ALL{k}": float(rr[s]["all"][k].mean() * 100) for k in KS}
            row["arms"][arm].update({f"PR{k}": float(rr[s]["pr"][k].mean() * 100) for k in (5, 20)})
        macro[s] = {"true_vs_u7n": t["all"][2500] - t["u7n"]}
        for arm in R:
            if arm != "true":
                macro[s][f"{arm}_vs_true"] = R[arm][s]["all"][2500] - t["all"][2500]
        for k, v in macro[s].items():
            row[k] = diff_row(v)
        for f1, nm in (("m", "lrn1_mlp"), ("g", "lrn1_gnn")):
            l1 = lrn1_reference(f1, s, t["qid"])
            if l1 is not None:
                row[f"true_vs_{nm}"] = diff_row(t["all"][2500] - l1)
        F["sets"][s] = row
    F["macro"] = {}
    for k in macro[D.SETS[0]]:
        m, lo, hi = D.macro_boot({s: macro[s][k] for s in D.SETS})
        F["macro"][k] = {"diff": m, "lo": lo, "hi": hi, "call": D.call_of(lo, hi)}
    for k in ("u7n", "dense1000"):
        F["macro"][k] = float(np.mean([F["sets"][s][k] for s in D.SETS]))
    for arm in R:
        for k in [f"ALL{x}" for x in KS] + ["PR5", "PR20"]:
            F["macro"][f"{arm}_{k}"] = float(np.mean([F["sets"][s]["arms"][arm][k] for s in D.SETS]))
    c1 = F["macro"]["true_vs_u7n"]["diff"] >= 1.0
    c2 = all(F["sets"][s]["true_vs_u7n"]["diff"] >= -1.0 for s in D.SETS)
    c3 = all(F["sets"][s]["shuf_vs_true"]["call"] == "BELOW" for s in D.SETS if F["sets"][s]["room"]) if "shuf" in R else None
    F["carry"] = {"macro_at_least_1_above_u7n": bool(c1), "no_set_more_than_1_below_u7n": bool(c2), "shuffled_below_true_on_every_set_with_room": (None if c3 is None else bool(c3)),
                  "sets_without_room": [s for s in D.SETS if not F["sets"][s]["room"]], "carries": (None if c3 is None else bool(c1 and c2 and c3))}
    return F


def cmd_report(a):
    fold = a.fold
    rep = {"fold": fold, "doc": DOC, "module": module_sha(), "families": {}}
    for fam in ("wm", "wg"):
        F = report_family(fam, fold)
        if F is None:
            continue
        rep["families"][fam] = F
        mt = F["macro"]["true_vs_u7n"]
        log(f"{fam}: macro ALL@2500 {F['macro']['true_ALL2500']:.2f} vs u7n {F['macro']['u7n']:.2f} ({mt['diff']:+.2f} [{mt['lo']:+.2f}, {mt['hi']:+.2f}] {mt['call']}); "
            f"carry {F['carry']}")
    p = OUT / f"report_{fold}.json"
    p.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    log(f"wrote {p}")
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

def _toy(root):
    """A toy pack: 30 nodes, two stores (ner, typed), 1152-dim vectors in two shards, three relations, two questions per population."""
    rng = np.random.default_rng(3)
    n = 30
    gd, qd = root / "g" / "toy", root / "q" / "toy"
    gd.mkdir(parents=True, exist_ok=True)
    qd.mkdir(parents=True, exist_ok=True)
    vd = root / "vec"
    vd.mkdir(parents=True, exist_ok=True)
    V = rng.standard_normal((n, 1152)).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    V = V.astype(np.float16)
    np.save(vd / "shard_00000.npy", V[:16])
    np.save(vd / "shard_00001.npy", V[16:])
    (vd / "manifest.json").write_text(json.dumps({"n_rows": n, "shard_size": 16, "n_shards": 2}), encoding="utf-8")
    # store 1 (ner): a chain 0->10->20 and 1->11; store 2 (typed): 10->21->25 and 2->12, 12->22, 22->29; 5 has a long row (a hub)
    s1 = {0: [10], 1: [11], 10: [20]}
    s2 = {10: [21], 21: [25], 2: [12], 12: [22], 22: [29], 5: list(range(13, 20))}
    def csr(rows):
        ip = np.zeros(n + 1, dtype=np.int64)
        for u, vs in rows.items():
            ip[u + 1] = len(vs)
        ip = np.cumsum(ip)
        col = np.concatenate([np.asarray(rows[u], dtype=np.int32) for u in sorted(rows)]) if rows else np.zeros(0, np.int32)
        return ip, col
    ip1, c1 = csr(s1)
    ip2, c2 = csr(s2)
    for k, (ip, col) in ((1, (ip1, c1)), (2, (ip2, c2))):
        np.save(gd / f"s{k}_indptr.npy", ip)
        np.save(gd / f"s{k}_col.npy", col)
    import zlrn2p as P
    tip, tcol = P.transpose_union([(None, None), (ip1, c1), (ip2, c2)], n)
    np.save(gd / "t_indptr.npy", tip)
    np.save(gd / "t_col.npy", tcol)
    nrel = 3
    eptr = np.arange(c2.size + 1, dtype=np.int64)
    erel = (np.arange(c2.size) % nrel).astype(np.int32)
    np.savez(root / "rels.npz", eptr=eptr, erel=erel)
    RV = rng.standard_normal((nrel, 1152)).astype(np.float32)
    np.save(gd / "rv.npy", RV)
    rf = np.zeros((n, 7), dtype=np.float16)
    np.save(root / "rowfeat.npy", rf)
    rel_root = lambda p: Path(os.path.relpath(p, ROOT)).as_posix()  # noqa: E731
    rec = {"nodes": n, "one_type": False, "entries": [0, int(c1.size), int(c2.size)], "gates": {"G-W0": "PASS"},
           "rels": {"file": rel_root(root / "rels.npz"), "sha256": sha_file(root / "rels.npz"), "relations": nrel},
           "vectors": {"dir": rel_root(vd), "n_rows": n, "shard_size": 16, "n_shards": 2}, "rowfeat": {"file": rel_root(root / "rowfeat.npy")}}
    (gd / "graph.json").write_text(json.dumps(rec), encoding="utf-8")
    dense = np.asarray([[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]], dtype=np.int32)
    for kind in ("train", "select", "eval"):
        arrs = {"qid": np.asarray([0, 1], np.int32), "qvec": V[[0, 1]].astype(np.float16), "dense": dense, "dcos": np.zeros((2, 6), np.float16),
                "goff": np.asarray([0, 2, 3], np.int64), "gids": np.asarray([20, 25, 29], np.int32)}
        if kind == "eval":
            arrs["pool_u7n"] = np.asarray([1, 0], np.int32)
        np.savez(qd / f"{kind}.npz", **arrs)
        (qd / f"{kind}.json").write_text(json.dumps({"gates": {"G-W2": "PASS"}}), encoding="utf-8")
    return V


def rjson_ck(od):
    return torch.load(Path(od) / "ckpt.pt", map_location="cpu", weights_only=False)


def cmd_selftest(a=None):
    import shutil
    import tempfile
    global OUT, N0, ROUNDS, KMAX, EBUD, BR, BE
    ok = [0]

    def check(c, msg):
        if not c:
            stop(f"selftest: {msg}")
        ok[0] += 1

    saved = (OUT, N0, ROUNDS, KMAX, EBUD, BR, BE)
    tmp = Path(tempfile.mkdtemp(prefix="zlrn2w_", dir=str(ROOT / "outputs")))
    try:
        OUT, N0, ROUNDS, KMAX, EBUD, BR, BE = tmp, 6, 3, 2, 5, 2, 1
        V = _toy(tmp)
        g = Graph("toy")
        qs = QSet("toy", "train")
        check(g.rowlen[5] == 7 and g.rowlen[10] == 2 and g.rowlen[0] == 1, f"row lengths {g.rowlen[:12].tolist()}")
        qv = np.asarray(qs.qvec[0], dtype=np.float32)
        c = g.vec.cos(np.asarray([17, 3, 20]), qv)
        check(np.allclose(c, V[[17, 3, 20]].astype(np.float32) @ qv, atol=1e-6), "the cosine across shards")
        W = Walk(g, qs.qvec[0], qs.dense[0])
        check(W.ids.tolist() == [0, 1, 2, 3, 4, 5] and W.inP.all(), "the start set")
        Wp = Walk(g, qs.qvec[0], np.asarray([4, 2, 0, -1, -1, -1], dtype=np.int32))
        check(Wp.ids.tolist() == [4, 2, 0] and Wp.features().shape == (3, DXW), "a short dense list padded with -1")
        # frontier: by score 5 (row 7 > budget 5: passed over), then 0 (1 entry), then 1 (1 entry): KMAX 2 stops there
        F = W.frontier(np.asarray([5.0, 4.0, 1.0, 0.0, 0.0, 9.0]))
        check(F.tolist() == [0, 1], f"frontier {F.tolist()}")
        W.expand(F, 1)
        check(W.ids.tolist() == [0, 1, 2, 3, 4, 5, 10, 11] and W.inP.tolist() == [True] * 6 + [False, False], f"expansion {W.ids.tolist()}")
        check(W.hop.tolist()[-2:] == [1, 1] and W.cnt[6, 0] == 1 and W.cnt[6, 2] == 1 and W.expd[:2].all(), "walk numbers after one round")
        check(W.es.tolist() == [0, 1] and W.ed.tolist() == [6, 7], f"walk edges {W.es.tolist()} {W.ed.tolist()}")
        # labels: golds 20, 25; none in S; depth 2: 10 reaches 20 (1 hop) and 25 (2 hops), 0 reaches 20 in 2 hops; 11 reaches nothing
        y, ye, cut = W.labels(qs.golds(0), W.ids, 2)
        check(not y.any() and ye.tolist() == [True, False, False, False, False, False, True, False] and not cut, f"labels {ye.tolist()}")
        check((g.dist == 255).all(), "the label search leaves its scratch clean")
        mask = W.keep(np.asarray([0, 0, 0, 0, 0, 0, 1.0, 2.0]), np.zeros(8), None)
        check(mask.tolist() == [True] * 8, "keep under the budget keeps all")
        W.compact(mask)
        X = W.features()
        check(X.shape == (8, DXW) and X[6, 4] == 1.0 and X[6, 1] == 0.0 and X[6, 2] == 1.0 and X[0, 21] == 1.0, "features")
        # second round from 10 (2 entries): 20 and 21 join; BR 2 by r, BE 1 by e among the rest
        F2 = W.frontier(np.asarray([0, 0, 0, 0, 0, 0, 5.0, 0.0]))
        check(F2.tolist() == [6, 2], f"second frontier {F2.tolist()}")
        W.expand(F2, 2)
        check(sorted(W.ids[8:].tolist()) == [12, 20, 21], f"second expansion {W.ids.tolist()}")
        r = np.zeros(W.ids.size)
        e = np.zeros(W.ids.size)
        r[W.ids == 20], r[W.ids == 12], e[W.ids == 21] = 3.0, 2.0, 1.0
        mask2 = W.keep(r, e, None)
        check(set(W.ids[mask2].tolist()) == set(range(6)) | {10, 11, 12, 20, 21}, "keep by r then e")
        r2 = np.zeros(W.ids.size)
        r2[W.ids == 12] = 3.0
        mask3 = W.keep(r2, np.zeros(W.ids.size), None)
        check(set(W.ids[mask3].tolist()) == set(range(6)) | {10, 11, 12, 20, 21}, "BR 2 + BE 1 over three reached")
        BR, BE = 1, 0
        mask4 = W.keep(r2, np.zeros(W.ids.size), np.flatnonzero(W.ids == 20))
        check(set(W.ids[mask4].tolist()) == set(range(6)) | {10, 11, 12, 20}, "forced keep (oracle)")
        BR, BE = 2, 1
        W.compact(mask4)
        check(W.ids.size == 10 and (W.ed < W.ids.size).all() and (W.es < W.ids.size).all(), "compaction remaps the edges")
        # the model, both families, and a training step
        torch.manual_seed(0)
        gv = torch.zeros(D.DG)
        for fam, layers in (("wm", 0), ("wg", 2)):
            net = WNet(layers)
            order, ids, states, stt = rollout(net, g, qs.qvec[0], qs.dense[0], gv, fam, "true", golds=qs.golds(0), oracle=True, record=True)
            check(len(states) == ROUNDS + 1 and order.size == ids.size and np.unique(order).size == order.size, f"{fam}: a rollout")
            check(ids.size <= N0 + ROUNDS * (BR + BE) + 2, f"{fam}: the set's size {ids.size}")
            check(np.isin([20, 25], ids).all(), f"{fam}: the oracle rollout finds both golds ({sorted(ids.tolist())})")
            opt = torch.optim.Adam(net.parameters(), lr=1e-2)
            loss = sum(x for st in states for x in state_loss(net, st, gv, st["t"] < ROUNDS) if x is not None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            check(all(p.grad is not None for p in net.parameters()), f"{fam}: every weight has a gradient")
            o2, ids2, _s, _st = rollout(net, g, qs.qvec[1], qs.dense[1], gv, fam, "fixfront" if fam == "wm" else "noedge")
            check(o2.size == ids2.size, f"{fam}: the control arm walks")
        check(n_weights(WNet(0)) == 70178 and n_weights(WNet(2)) == 70178 + 2 * 60001, f"weights {n_weights(WNet(0))} {n_weights(WNet(2))}")
        # a step's gradients taken state by state equal those of the batch loss taken whole
        for fam, layers in (("wm", 0), ("wg", 2)):
            net = WNet(layers)
            batch = [("toy", rollout(net, g, qs.qvec[qi], qs.dense[qi], gv, fam, "true", golds=qs.golds(qi), oracle=True, record=True)[2]) for qi in (0, 1)]
            net.zero_grad()
            whole = sum(x for _s, sts in batch for st in sts for x in state_loss(net, st, gv, st["t"] < ROUNDS) if x is not None) / len(batch)
            whole.backward()
            g1 = [None if p.grad is None else p.grad.clone() for p in net.parameters()]
            net.zero_grad()
            nt = batch_grads(net, batch, {"toy": gv}, True)
            same = all((a1 is None and p.grad is None) or (a1 is not None and p.grad is not None and torch.allclose(a1, p.grad, rtol=1e-5, atol=1e-7))
                       for a1, p in zip(g1, net.parameters()))
            check(nt > 0 and same and any(a1 is not None and bool(a1.abs().sum() > 0) for a1 in g1), f"{fam}: state-by-state gradients equal the whole batch's")
        if torch.cuda.is_available():                                       # on a host with a card: one rollout's losses and gradients on the card equal the CPU's
            import copy
            for fam, layers in (("wm", 0), ("wg", 2)):
                net = WNet(layers)
                sts = rollout(net, g, qs.qvec[0], qs.dense[0], gv, fam, "true", golds=qs.golds(0), oracle=True, record=True)[2]
                lc = [float(x) for st in sts for x in state_loss(net, st, gv, st["t"] < ROUNDS) if x is not None]
                net.zero_grad()
                sum(x for st in sts for x in state_loss(net, st, gv, st["t"] < ROUNDS) if x is not None).backward()
                gc = [p.grad.clone() for p in net.parameters() if p.grad is not None]
                try:
                    set_device("cuda")
                    netg = copy.deepcopy(net).to(DEV)
                    netg.zero_grad()
                    gvg = gv.to(DEV)
                    lg = [float(x) for st in sts for x in state_loss(netg, st, gvg, st["t"] < ROUNDS) if x is not None]
                    sum(x for st in sts for x in state_loss(netg, st, gvg, st["t"] < ROUNDS) if x is not None).backward()
                    gg = [p.grad.cpu() for p in netg.parameters() if p.grad is not None]
                finally:
                    set_device("cpu")
                check(np.allclose(lc, lg, rtol=1e-4, atol=1e-5) and len(gc) == len(gg) and all(torch.allclose(x, y, rtol=1e-3, atol=1e-5) for x, y in zip(gc, gg)),
                      f"{fam}: the card's losses and gradients equal the CPU's")
        h = hits_of(np.asarray([7, 20, 3, 25]), np.asarray([20, 25]))
        check(h.tolist() == [2, 2, 2, 2, 2], f"hits {h.tolist()}")
        h2 = hits_of(np.asarray([7, 3]), np.asarray([20]))
        check(h2.tolist() == [0, 0, 0, 0, 0], "a gold outside the order")
        perm = shuffled_golds(qs, 0)
        check(all(k != v for k, v in perm.items()) and sorted(perm) == sorted(perm.values()), "shuf: a derangement")
        # the report: true finds every gold on all sets, shuf none, u7n half: carry holds on the sets with room
        rr = np.random.default_rng(5)
        nq = 40
        ngs = {s: rr.integers(1, 4, size=nq) for s in D.SETS}
        for arm, seeds, full in (("true", (0, 1, 2), True), ("shuf", (0,), False)):
            for sd in seeds:
                od = OUT / "wm" / "in" / f"{arm}_s{sd}"
                od.mkdir(parents=True, exist_ok=True)
                for s in D.SETS:
                    ng = ngs[s]
                    hits = np.repeat(ng[:, None], len(KS), axis=1) if full else np.zeros((nq, len(KS)), np.int64)
                    u7n = (np.arange(nq) % 2).astype(np.float64) if s != "squad" else np.ones(nq)
                    np.savez(od / f"read_{s}.npz", qid=np.arange(nq) + 10 ** 7, hits=hits, ng=ng, extra=np.zeros((nq, 6)), u7n=u7n, dense1000=np.zeros(nq))
        F = report_family("wm", "in")
        check(abs(F["macro"]["true_vs_u7n"]["diff"] - 45.0) < 1e-9 and F["sets"]["squad"]["room"] is False and F["carry"]["carries"] is True, f"report {F['carry']}")
        check(F["sets"]["metaqa"]["shuf_vs_true"]["call"] == "BELOW" and abs(F["macro"]["true_ALL2500"] - 100.0) < 1e-9, "report: the control's call")
        # training end to end on the toy, and a run stopped mid-epoch then resumed ends with the same weights as one never stopped
        global _TEST_STOP, CK_EVERY
        sets0, gv0, ck0 = D.SETS, D.graph_vectors, CK_EVERY
        try:
            D.SETS, CK_EVERY = ("toy",), 1
            D.graph_vectors = lambda ts, root=None: {"toy": np.zeros(D.DG, dtype=np.float32)}

            def run(od, stop_at=None):
                global _TEST_STOP
                _TEST_STOP = stop_at
                ns = argparse.Namespace(family="wg", arm="true", seed=0, fold="in", threads=1, epochs=2, qepoch=24, sets="", read_limit=None, out=str(od))
                try:
                    cmd_train(ns)
                    return True
                except RuntimeError:
                    return False
                finally:
                    _TEST_STOP = None

            check(run(tmp / "runA"), "an unbroken training run")
            ra = rjson(tmp / "runA" / "record.json")
            check(len(ra["history"]) == 2 and ra["toy"]["questions"] == 2 and (tmp / "runA" / "read_toy.npz").exists(), f"the record {ra.get('history')}")
            check(not run(tmp / "runB", (1, 2)), "the stop on purpose")
            check(rjson_ck(tmp / "runB")["state"]["step"] == 2 and not (tmp / "runB" / "record.json").exists(), "a checkpoint at the stop")
            check(run(tmp / "runB"), "the resumed run")
            sa, sb = torch.load(tmp / "runA" / "model.pt"), torch.load(tmp / "runB" / "model.pt")
            check(all(torch.equal(sa[k], sb[k]) for k in sa), "resumed weights equal the unbroken run's")
            ca, cb = rjson_ck(tmp / "runA"), rjson_ck(tmp / "runB")
            check(all(torch.equal(ca["net"][k], cb["net"][k]) for k in ca["net"]) and ca["state"]["hist"][1]["rank"] == cb["state"]["hist"][1]["rank"], "the last epochs agree")
        finally:
            D.SETS, D.graph_vectors, CK_EVERY = sets0, gv0, ck0
    finally:
        OUT, N0, ROUNDS, KMAX, EBUD, BR, BE = saved
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"zlrn2w selftest PASS ({ok[0]} checks); module {module_sha()}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    p = sub.add_parser("train")
    p.add_argument("--family", required=True, choices=("wm", "wg"))
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold", default="in")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--qepoch", type=int, default=Q_EPOCH)
    p.add_argument("--sets", default="")
    p.add_argument("--read-limit", type=int, default=None)
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p = sub.add_parser("time")
    p.add_argument("--family", default="wm", choices=("wm", "wg"))
    p.add_argument("--set", required=True)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p = sub.add_parser("report")
    p.add_argument("--fold", default="in")
    a = ap.parse_args(argv)
    return {"selftest": cmd_selftest, "train": cmd_train, "time": cmd_time, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
