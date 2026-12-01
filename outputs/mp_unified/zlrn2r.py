"""LRN2 version 3 (docs/LRN2_LEARNED_WALKER.md section 11): the final ranker.

A saved walker of zlrn2w (its model.pt, walking under version 2's cost-aware frontier with version 3's budgets WALK3) walks each question; its final kept set is
fixed, and a second model, the final ranker, orders it; the first 2,500 of the ranker's order are the pool. The ranker passes messages over the walk's edges, so it
belongs to the GNN family only.

- Inputs per node of the final set: the walker's 22 node numbers at its final state (as its r saw them); 10 set numbers (set_numbers): the cosine standardised and
  ranked within the set; in and out degree over the walk's edges; the neighbours' cosine (mean, max, standardised max); the best in-edge (parent cosine + the edge's
  question-relation score); a relation path score (dense nodes 0, then along walk edges adding the edge's question-relation score, best of 3 steps) and that score per
  hop. Amendment 2 (section 11.2): the walker's own r is not an input (NRIN = 0; it was 2 numbers, r_feats, standardised within the set / 3 and log rank /
  log 10,001): on the questions the walker trained on, its r is an in-sample score.
- Context as zlrn2w.WNet: FiLM by (question projection, 3 question numbers, graph vector); LAYERS rounds of zlrn1g message passing over the walk's edges (both ways, the
  8 edge numbers and the direction); one score.
- Start: the walker's own weights (init_from_walker): every weight of its r path; the input weights of the NEXT + NRIN new numbers start at zero; the output is its r row.
- Loss: zlrn1m.question_loss (rank + pool) on the final set's gold marks.
- Data: the final sets of NTRAIN fixed random trainable training questions a set (dump). Amendment 2: the pick questions are whole gold-sharing groups (questions
  joined when they share a gold, gold_components), drawn in a fixed seeded order while they fit VAL_FRAC of the set's dumped questions, at most VAL_CAP (pick_split);
  the rest fit. EPOCHS epochs of Adam (LR), BATCH questions a step, questions in a seeded random order; the picked epoch has the best ALL@2500 + 0.01 R@20 macro over
  the pick questions.
- Read: every development-chunk question; read_<set>.npz as zlrn2w writes it (the report of zlrn2w reads it; extra's expanded and entries columns are 0 here).
Arms: true (seeds 0, 1, 2); shuf (seed 0): a training question's marks are the golds of another trainable training question of its set (zlrn2w.shuffled_golds) found
in its final set; a question without such a gold adds no loss.
Rows write to outputs/lrn2/v3/<walker tag>/wg/in/<arm>_s<seed>/ (model.pt, ckpt.pt, record.json, read_<set>.npz); dumps to outputs/lrn2/v3/<walker tag>/dump/.

    python -E -B outputs/mp_unified/zlrn2r.py selftest
    python -E -B outputs/mp_unified/zlrn2r.py dump --walker DIR --set S [--device cpu|cuda]
    python -E -B outputs/mp_unified/zlrn2r.py train --walker DIR --arm true|shuf --seed S [--device cpu|cuda]
    python -E -B outputs/mp_unified/zlrn2r.py report --walker DIR

Run from the workspace root.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import zlrn2v as V  # noqa: E402
import zlrn2w as Z  # noqa: E402

G, M, D, E = Z.G, Z.M, Z.D, Z.E
V3_DIR = "v3"
WALK3 = {"KMAX": 768, "EBUD": 30000, "BR": 3000, "BE": 1500}       # the walker's walk in version 3 (N0, ROUNDS and the frontier as version 2); amended 2 Dec from KMAX 1024, EBUD 40000
NTRAIN = 1000
VAL_FRAC, VAL_CAP = 0.2, 200       # amendment 2: the pick set is whole gold-sharing components, VAL_FRAC of a set's dumped training questions, at most VAL_CAP (was the last 50)
LAYERS, EPOCHS, LR, BATCH = 2, 8, 3e-4, 8
NEXT, NRIN = 10, 0                  # amendment 2: the walker's r is no longer an input (NRIN was 2): it is in-sample on the questions the walker trained on
DSALT = 20261202
ARMS3 = ("true", "shuf")


def module_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def replace_retry(src, dst, tries=20, wait=1.0):
    """os.replace, retried while Windows holds either file (WinError 5 or 32: a scanner or a reader that has the fresh file open); the last failure is raised."""
    for k in range(tries):
        try:
            return os.replace(src, dst)
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(wait)


def walker_tag(wdir):
    """outputs/lrn2/wg/in/true_s0 -> wg-in-true_s0; outputs/lrn2/v2/wg/in/true_s0 -> v2-wg-in-true_s0."""
    p = Path(wdir).resolve().relative_to((Z.OUT).resolve())
    return "-".join(p.parts)


def root3(wdir):
    return Z.OUT / V3_DIR / walker_tag(wdir)


def load_walker(wdir):
    rec = json.loads((Path(wdir) / "record.json").read_text(encoding="utf-8"))
    if rec["family"] != "wg":
        Z.stop("version 3 ranks the walks of a wg walker")
    net = Z.WNet(2)
    net.load_state_dict(torch.load(Path(wdir) / "model.pt", map_location="cpu"))
    return net.to(Z.DEV).eval(), rec


# ── the walk's final set ─────────────────────────────────────────────────────

def walk_final(net, g, qv, dense, gvec):
    """zlrn2w.rollout of a wg walker without the training parts. Returns (walk after the final keep, X of the kept rows before the final keep, the walker's r of them,
    the final question numbers)."""
    Wk = Z.Walk(g, qv, dense)
    for t in range(Z.ROUNDS + 1):
        X = Wk.features()
        st = {"X": X, "qv": Wk.qv, "qn": Wk.qnum(t), "es": Wk.es, "ed": Wk.ed, "ef": Wk.ef}
        with torch.no_grad():
            r, e = Z.run_net(net, st, gvec)
        r, e = r.cpu().numpy(), e.cpu().numpy()
        mask = Wk.keep(r, e) if t > 0 else np.ones(Wk.ids.size, dtype=bool)
        Xk = X[mask]
        Wk.compact(mask)
        r, e = r[mask], e[mask]
        if t == Z.ROUNDS:
            return Wk, Xk, r, Wk.qnum(t)
        Wk.expand(Wk.frontier(e), t + 1)


def set_numbers(X, es, ed, ef):
    """The 10 set numbers of each node (module docstring)."""
    m = X.shape[0]
    cos = X[:, 0].astype(np.float64)
    mu, sd = cos.mean(), cos.std() + 1e-6
    z = (cos - mu) / sd
    rk = np.empty(m)
    rk[np.argsort(-cos, kind="stable")] = np.arange(m)
    rk = np.log1p(rk) / np.log1p(10000.0)
    es, ed = es.astype(np.int64), ed.astype(np.int64)
    q = ef[:, 7].astype(np.float64) if ef.shape[0] else np.zeros(0)
    indeg = np.bincount(ed, minlength=m).astype(np.float64)
    outdeg = np.bincount(es, minlength=m).astype(np.float64)
    deg = indeg + outdeg
    nbs = np.bincount(ed, weights=cos[es], minlength=m) + np.bincount(es, weights=cos[ed], minlength=m)
    nbm = np.where(deg > 0, nbs / np.maximum(deg, 1), 0.0)
    nbx = np.full(m, -1.0)
    if es.size:
        np.maximum.at(nbx, ed, cos[es])
        np.maximum.at(nbx, es, cos[ed])
    inq = np.full(m, -1.0)
    if es.size:
        np.maximum.at(inq, ed, cos[es] + q)
    hop = np.argmax(X[:, 3:7].astype(np.float64), axis=1)
    ps = np.where(X[:, 1] > 0, 0.0, -np.inf)
    for _ in range(3):
        if es.size:
            np.maximum.at(ps, ed, ps[es] + q)
    psf = np.where(np.isfinite(ps), ps, -1.0)
    out = np.stack([z / 3.0, rk, np.log1p(indeg) / 5.0, np.log1p(outdeg) / 5.0, nbm, nbx, np.where(nbx > -1, (nbx - mu) / sd / 3.0, -1.0), inq, psf,
                    psf / np.maximum(hop, 1)], axis=1)
    return out.astype(np.float32)


def dump_set(net, s, kind, gvec, od):
    """Walk a population's questions (train: NTRAIN fixed random trainable ones; eval: all) and write <set>_<kind>.npz; returns its summary."""
    t0 = time.time()
    g = Z.Graph(s)
    qs = Z.QSet(s, kind)
    if kind == "train":
        idx = Z.trainable(qs)
        rng = np.random.default_rng([DSALT, zlib.crc32(s.encode("utf-8"))])
        idx = np.sort(rng.permutation(idx)[:NTRAIN])
    else:
        idx = np.arange(qs.nq)
    A = {k: [] for k in ("X", "r", "y", "ids", "es", "ed", "ef")}
    noff, eoff, qn, ng, u7n, h2500, cover = [0], [0], [], [], [], [], []
    for i in idx.tolist():
        Wk, X, r, q = walk_final(net, g, qs.qvec[i], qs.dense[i], gvec)
        gl = qs.golds(i)
        A["X"].append(X.astype(np.float16))
        A["r"].append(r.astype(np.float32))
        A["y"].append(np.isin(Wk.ids, gl))
        A["ids"].append(Wk.ids.astype(np.int32))
        A["es"].append(Wk.es.astype(np.int32))
        A["ed"].append(Wk.ed.astype(np.int32))
        A["ef"].append(Wk.ef.astype(np.float16))
        noff.append(noff[-1] + Wk.ids.size)
        eoff.append(eoff[-1] + Wk.es.size)
        qn.append(q)
        ng.append(gl.size)
        if kind == "eval":
            u7n.append(bool(qs.pool_u7n[i] >= gl.size))
        order = Wk.ids[np.argsort(-r.astype(np.float64), kind="stable")]
        h2500.append(int(Z.hits_of(order, gl)[Z.KS.index(2500)]))
        cover.append(bool(np.isin(gl, Wk.ids).all()))
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in A.items()}
    ng_a = np.asarray(ng, dtype=np.int64)
    od.mkdir(parents=True, exist_ok=True)
    tmp = od / f"{s}_{kind}.tmp.npz"
    np.savez_compressed(tmp, noff=np.asarray(noff, np.int64), eoff=np.asarray(eoff, np.int64), qvec=qs.qvec[idx].astype(np.float16), qn=np.asarray(qn, np.float32), ng=ng_a,
             qidx=idx, u7n=np.asarray(u7n, bool), **out)
    replace_retry(tmp, od / f"{s}_{kind}.npz")
    return {"questions": int(idx.size), "ALL2500_walker_r": float((np.asarray(h2500) >= np.maximum(ng_a, 1)).mean() * 100) if idx.size else None,
            "cover": float(np.mean(cover) * 100) if idx.size else None, "u7n": float(np.mean(u7n) * 100) if u7n else None,
            "set_mean": float(np.mean(np.diff(noff))) if idx.size else None, "MB": round((od / f"{s}_{kind}.npz").stat().st_size / 1e6, 1), "seconds": round(time.time() - t0)}


def apply_walk():
    """Set zlrn2w's walk budgets to version 3's (WALK3)."""
    for k, v in WALK3.items():
        setattr(Z, k, int(v))


def cmd_dump(a):
    V.install()
    apply_walk()
    Z.set_device(a.device)
    torch.set_num_threads(int(a.threads))
    net, wrec = load_walker(a.walker)
    have_train = [s for s in D.SETS if (Z.OUT / "q" / s / "train.json").is_file()]
    gv = D.graph_vectors(have_train if len(have_train) > 1 else D.SETS)
    od = root3(a.walker) / "dump"
    rec = {"set": a.set, "walker": str(Path(a.walker).as_posix()), "walker_model_sha256": Z.sha_file(Path(a.walker) / "model.pt"), "walker_record_module": wrec.get("module"),
           "module": module_sha(), "zlrn2w": Z.module_sha(), "zlrn2v": V.module_sha(), "NTRAIN": NTRAIN, "DSALT": DSALT,
           "constants": {"N0": Z.N0, "ROUNDS": Z.ROUNDS, "KMAX": Z.KMAX, "EBUD": Z.EBUD, "BR": Z.BR, "BE": Z.BE, "LAMF": V.LAMF}}
    for kind in ("eval", "train"):
        rec[kind] = dump_set(net, a.set, kind, torch.from_numpy(gv[a.set]).to(Z.DEV), od)
        Z.log(f"dump {a.set} {kind}: {json.dumps(rec[kind])}")
    (od / f"{a.set}_dump.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    Z.log("dump done")
    return 0


# ── the ranker ───────────────────────────────────────────────────────────────

class Ranker(nn.Module):
    """zlrn2w.WNet's r path on 22 + NEXT inputs: FiLM by (question projection, 3 question numbers, graph vector); `layers` zlrn1g rounds over the walk's edges; one score."""

    def __init__(self, layers=LAYERS, dx=Z.DXW + NEXT + NRIN):
        super().__init__()
        self.x = nn.Linear(dx, Z.H1)
        self.qp = nn.Linear(1152, Z.QP)
        self.c = nn.Linear(Z.QP + Z.DQW + D.DG, Z.HC)
        self.film = nn.Linear(Z.HC, 2 * Z.H1)
        self.layers = nn.ModuleList([G.Layer() for _ in range(layers)])
        self.h2 = nn.Linear(Z.H1, Z.H2)
        self.o = nn.Linear(Z.H2, 1)

    def forward(self, X, qv, qn, g, src, dst, ef):
        c = torch.relu(self.c(torch.cat([self.qp(qv[None, :]), qn[None, :], g[None, :]], dim=1)))
        gb = self.film(c)
        h = torch.relu(torch.relu(self.x(X)) * (1.0 + gb[:, :Z.H1]) + gb[:, Z.H1:])
        if len(self.layers):
            c_row = c.expand(X.shape[0], -1)
            if src.numel():
                s, t = torch.cat([src, dst]), torch.cat([dst, src])
                z0, o1 = torch.zeros(ef.shape[0], 1, device=ef.device), torch.ones(ef.shape[0], 1, device=ef.device)
                e2 = torch.cat([torch.cat([ef, z0], dim=1), torch.cat([ef, o1], dim=1)], dim=0)
            else:
                s = t = torch.zeros(0, dtype=torch.long, device=X.device)
                e2 = torch.zeros(0, E.DE + 1, device=X.device)
            for L in self.layers:
                h = L(h, c_row, s, t, e2)
        return self.o(torch.relu(self.h2(h)))[:, 0]


def r_feats(r):
    """The walker's own r as NRIN inputs: standardised within the set / 3, and its log rank / log 10,001."""
    r = np.asarray(r, dtype=np.float64)
    z = (r - r.mean()) / (r.std() + 1e-6)
    rk = np.empty(r.size)
    rk[np.argsort(-r, kind="stable")] = np.arange(r.size)
    return np.stack([z / 3.0, np.log1p(rk) / np.log1p(10000.0)], axis=1).astype(np.float32)


def init_from_walker(net, wdir):
    """The ranker starts from the walker's weights: its first 22 input columns, the new ones at zero, its r output row, every other weight as is (shapes must match)."""
    ws = torch.load(Path(wdir) / "model.pt", map_location="cpu")
    sd = net.state_dict()
    for k, v in ws.items():
        if k == "x.weight":
            sd[k].zero_()
            sd[k][:, :v.shape[1]] = v
        elif k in ("o.weight", "o.bias"):
            sd[k] = v[:1].clone()
        elif k in sd and sd[k].shape == v.shape:
            sd[k] = v.clone()
        else:
            Z.stop(f"init from the walker: {k} {tuple(v.shape)} has no place in the ranker")
    net.load_state_dict(sd)
    return net


def load_dump(od, s, kind):
    """{X list (22 + NEXT + NRIN, float16), y list, ids list, r list, es/ed/ef lists, ng, qvec, qn, qidx, u7n} of one dump file."""
    with np.load(od / f"{s}_{kind}.npz") as z:
        a = {k: z[k] for k in z.files}
    no, eo = a["noff"], a["eoff"]
    d = {k: [] for k in ("X", "y", "ids", "r", "es", "ed", "ef")}
    for j in range(no.size - 1):
        X = a["X"][no[j]:no[j + 1]].astype(np.float32)
        es, ed, ef = a["es"][eo[j]:eo[j + 1]], a["ed"][eo[j]:eo[j + 1]], a["ef"][eo[j]:eo[j + 1]]
        parts = [X, set_numbers(X, es, ed, ef.astype(np.float32))]
        if NRIN:
            parts.append(r_feats(a["r"][no[j]:no[j + 1]]))
        d["X"].append(np.concatenate(parts, axis=1).astype(np.float16))
        d["y"].append(a["y"][no[j]:no[j + 1]])
        d["ids"].append(a["ids"][no[j]:no[j + 1]])
        d["r"].append(a["r"][no[j]:no[j + 1]])
        d["es"].append(es)
        d["ed"].append(ed)
        d["ef"].append(ef)
    d.update({"ng": a["ng"], "qvec": a["qvec"].astype(np.float32), "qn": a["qn"], "qidx": a["qidx"], "u7n": a["u7n"]})
    return d


def tens(d, j, gv):
    f = lambda x, dt=torch.float32: torch.from_numpy(np.ascontiguousarray(x)).to(Z.DEV, dtype=dt)  # noqa: E731
    return f(d["X"][j]), f(d["qvec"][j]), f(d["qn"][j]), gv, f(d["es"][j], torch.long), f(d["ed"][j], torch.long), f(d["ef"][j])


def q_all_r20(score, y, ng):
    o = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
    rk = np.flatnonzero(y[o]) + 1
    ng = max(int(ng), 1)
    return float((rk <= 2500).sum() >= ng), float((rk <= 20).sum()) / ng


def val_key(net, val, gvs):
    """(ALL@2500 macro, R@20 macro) over the pick questions, in percent."""
    net.eval()
    a, r = [], []
    with torch.no_grad():
        for s, d in val.items():
            if not d["X"]:
                continue                       # a set whose questions form one gold-sharing component has no pick questions
            rows = [q_all_r20(net(*tens(d, j, gvs[s])).cpu().numpy(), d["y"][j], d["ng"][j]) for j in range(len(d["X"]))]
            a.append(np.mean([x[0] for x in rows]) * 100)
            r.append(np.mean([x[1] for x in rows]) * 100)
    return float(np.mean(a)), float(np.mean(r))


def take(d, pos):
    """The dump's questions at positions `pos` (per-question lists and arrays; an array that is not per question, such as a train dump's empty u7n, is kept)."""
    n = len(d["X"])
    return {k: ([v[int(i)] for i in pos] if isinstance(v, list) else (v[np.asarray(pos, dtype=np.int64)] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v))
            for k, v in d.items()}


def gold_components(golds_list):
    """Each question's component label: questions that share a gold are joined (union-find)."""
    par = list(range(len(golds_list)))

    def root(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    owner = {}
    for i, gl in enumerate(golds_list):
        for gid in np.asarray(gl).tolist():
            j = owner.setdefault(int(gid), i)
            a_, b_ = root(i), root(j)
            if a_ != b_:
                par[a_] = b_
    return np.asarray([root(i) for i in range(len(golds_list))], dtype=np.int64)


def pick_split(s, golds_list, frac=None, cap=None):
    """(fit positions, pick positions) of a set's dumped training questions: whole gold-sharing components join the pick set in a fixed random order (seeded by the
    set's name) while they fit under frac * n (at most cap; at least 1 when n > 1). If no component fits, the smallest component that leaves a question to fit."""
    frac = VAL_FRAC if frac is None else frac
    cap = VAL_CAP if cap is None else cap
    n = len(golds_list)
    if n < 2:
        return np.arange(n), np.zeros(0, dtype=np.int64)
    target = min(int(cap), max(1, int(round(frac * n))))
    comp = gold_components(golds_list)
    labels, sizes = np.unique(comp, return_counts=True)
    rng = np.random.default_rng([DSALT, 7, zlib.crc32(s.encode("utf-8"))])
    val = []
    for k in rng.permutation(labels.size):
        if len(val) + sizes[k] <= target:
            val.extend(np.flatnonzero(comp == labels[k]).tolist())
        if len(val) >= target:
            break
    if not val:
        small = [k for k in np.argsort(sizes, kind="stable") if sizes[k] < n]
        if small:
            val = np.flatnonzero(comp == labels[small[0]]).tolist()
    val = np.sort(np.asarray(val, dtype=np.int64))
    return np.setdiff1d(np.arange(n), val), val


def cmd_train(a):
    Z.set_device(a.device)
    torch.set_num_threads(int(a.threads))
    if a.arm not in ARMS3:
        Z.stop(f"arm {a.arm} is not declared for version 3")
    torch.manual_seed(int(a.seed))
    rng = np.random.default_rng([int(a.seed), DSALT])
    r3 = root3(a.walker)
    od = r3 / "dump"
    out = Path(a.out) if a.out else r3 / "wg" / "in" / f"{a.arm}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sets = [s for s in (a.sets.split(",") if a.sets else D.SETS)]
    miss = [s for s in sets if not (od / f"{s}_train.npz").is_file() or not (od / f"{s}_eval.npz").is_file()]
    if miss:
        Z.stop(f"no dump for {miss}")
    wsha = Z.sha_file(Path(a.walker) / "model.pt")
    for s in sets:
        dj = json.loads((od / f"{s}_dump.json").read_text(encoding="utf-8")) if (od / f"{s}_dump.json").is_file() else {}
        walk = {k: dj.get("constants", {}).get(k) for k in WALK3}
        if walk != WALK3 or dj.get("walker_model_sha256") != wsha:
            Z.stop(f"{s}: the dump was walked under {walk} by walker {str(dj.get('walker_model_sha256'))[:16]}, not WALK3 {WALK3} by {wsha[:16]}")
    have_train =[s for s in D.SETS if (Z.OUT / "q" / s / "train.json").is_file()]
    gv = D.graph_vectors(have_train if len(have_train) > 1 else D.SETS)
    gvs = {s: torch.from_numpy(gv[s]).to(Z.DEV) for s in sets}
    fit, val, npick = {}, {}, {}
    for s in sets:
        d = load_dump(od, s, "train")
        qs = Z.QSet(s, "train")
        fpos, vpos = pick_split(s, [qs.golds(int(i)) for i in d["qidx"].tolist()])
        if a.arm == "shuf":
            perm = Z.shuffled_golds(qs, a.seed)
            d["y"] = [np.isin(d["ids"][j], qs.golds(perm[int(i)])) for j, i in enumerate(d["qidx"].tolist())]
        fit[s], val[s] = take(d, fpos), take(d, vpos)
        npick[s] = int(vpos.size)
    if not any(npick.values()):
        Z.stop("no set has pick questions")
    items = [(s, j) for s, d in fit.items() for j in range(len(d["X"])) if d["y"][j].any()]
    net = init_from_walker(Ranker(), a.walker).to(Z.DEV)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    Z.log(f"v3 ranker {a.arm} s{a.seed} on {Z.DEV}: walker {walker_tag(a.walker)}, {Z.n_weights(net)} weights, {len(items)} training questions with a mark, "
          f"held out {sum(len(v['X']) for v in val.values())}; module {module_sha()}; loaded in {time.time() - t0:.0f} s")
    ck = out / "ckpt.pt"
    state = {"ep": 0, "best": -1.0, "best_ep": -1, "hist": [], "done": False}
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        rng.bit_generator.state = c["rng"]
        torch.set_rng_state(c["trng"])
        state = c["state"]
        state["done"] = state["ep"] >= int(a.epochs)
        Z.log(f"resumed from the checkpoint: epoch {state['ep']}")

    def save_ck():
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state, "trng": torch.get_rng_state(), "state": state}, out / "ckpt.pt.tmp")
        replace_retry(out / "ckpt.pt.tmp", ck)

    while not state["done"]:
        ep = state["ep"]
        te = time.time()
        net.train()
        perm = rng.permutation(len(items))
        tot, n = 0.0, 0
        for b in range(0, perm.size, BATCH):
            opt.zero_grad()
            for k in perm[b:b + BATCH]:
                s, j = items[int(k)]
                sc = net(*tens(fit[s], j, gvs[s]))
                y = torch.from_numpy(fit[s]["y"][j].astype(np.float32)).to(Z.DEV)
                rk, pl = M.question_loss(sc, y, torch.ones_like(y))
                lo = (rk + pl) / BATCH
                lo.backward()
                tot += float(lo.detach()) * BATCH
                n += 1
            opt.step()
        va, vr = val_key(net, val, gvs)
        key = va + 0.01 * vr
        state["hist"].append({"epoch": ep, "loss": tot / max(n, 1), "val_ALL2500": va, "val_R20": vr, "seconds": round(time.time() - te)})
        Z.log(f"epoch {ep}: loss {tot / max(n, 1):.4f} val ALL@2500 {va:.2f} R@20 {vr:.2f} ({time.time() - te:.0f} s)")
        if key > state["best"]:
            state["best"], state["best_ep"] = key, ep
            torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, out / "model.pt.tmp")
            replace_retry(out / "model.pt.tmp", out / "model.pt")
        state["ep"] = ep + 1
        state["done"] = state["ep"] >= int(a.epochs)
        save_ck()
    net.load_state_dict(torch.load(out / "model.pt", map_location="cpu"))
    net.eval()
    rec = {"version": 3, "family": "wg", "fold": "in", "arm": a.arm, "seed": int(a.seed), "walker": walker_tag(a.walker), "weights": Z.n_weights(net),
           "best_epoch": state["best_ep"], "history": state["hist"], "module": module_sha(), "zlrn2w": Z.module_sha(), "doc": Z.DOC, "doc_section": 11,
           "pick_questions": npick,
           "constants": {"NTRAIN": NTRAIN, "VAL_FRAC": VAL_FRAC, "VAL_CAP": VAL_CAP, "LAYERS": LAYERS, "EPOCHS": int(a.epochs), "LR": LR, "BATCH": BATCH, "NEXT": NEXT, "NRIN": NRIN,
                         "init": "walker", "walk": WALK3}, "sets": sets}
    for s in sets:
        d = load_dump(od, s, "eval")
        qs = Z.QSet(s, "eval")
        n = len(d["X"])
        hits = np.zeros((n, len(Z.KS)), dtype=np.int64)
        extra = np.zeros((n, 6), dtype=np.float64)
        with torch.no_grad():
            for j in range(n):
                tq = time.time()
                sc = net(*tens(d, j, gvs[s])).cpu().numpy()
                i = int(d["qidx"][j])
                gl = qs.golds(i)
                ids = d["ids"][j].astype(np.int64)
                order = ids[np.argsort(-sc.astype(np.float64), kind="stable")]
                hits[j] = Z.hits_of(order, gl)
                hop = np.argmax(d["X"][j][:, 3:7].astype(np.float32), axis=1)
                extra[j] = (ids.size, 0, 0, int(np.isin(gl, qs.dense[i][:Z.N0]).sum()), int((np.isin(ids, gl) & (hop > 0)).sum()), time.time() - tq)
        ng = qs.ng[d["qidx"]]
        if not np.array_equal(ng, d["ng"]):
            Z.stop(f"{s}: the dump's gold counts differ from the pack's")
        np.savez(out / f"read_{s}.tmp.npz", qid=qs.qid[d["qidx"]], hits=hits, ng=ng, extra=extra, u7n=d["u7n"].astype(np.float64),
                 dense1000=(extra[:, 3] >= ng).astype(np.float64))
        replace_retry(out / f"read_{s}.tmp.npz", out / f"read_{s}.npz")
        ng1 = np.maximum(ng, 1)
        rec[s] = {"questions": n, "ALL2500": Z.all_at(hits, ng, 2500), "ALL10000": Z.all_at(hits, ng, 10000), "u7n": float(d["u7n"].mean() * 100),
                  "R5": float(np.mean(np.minimum(hits[:, Z.KS.index(5)] / ng1, 1)) * 100), "R20": float(np.mean(np.minimum(hits[:, Z.KS.index(20)] / ng1, 1)) * 100)}
        Z.log(f"read {s}: ALL@2500 {rec[s]['ALL2500']:.2f} (u7n {rec[s]['u7n']:.2f}, {rec[s]['ALL2500'] - rec[s]['u7n']:+.2f}); @10000 {rec[s]['ALL10000']:.2f}; "
              f"R@5 {rec[s]['R5']:.2f} R@20 {rec[s]['R20']:.2f}")
    rec["macro"] = {k: float(np.mean([rec[s][k] for s in sets])) for k in ("ALL2500", "ALL10000", "u7n", "R5", "R20")}
    rec["seconds"] = round(time.time() - t0)
    (out / "record.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    m = rec["macro"]
    Z.log(f"macro ALL@2500 {m['ALL2500']:.2f} vs u7n {m['u7n']:.2f} ({m['ALL2500'] - m['u7n']:+.2f}); done ({time.time() - t0:.0f} s)")
    return 0


def cmd_report(a):
    Z.OUT = root3(a.walker)
    a.fold = "in"
    return Z.cmd_report(a)


# ── self-test ────────────────────────────────────────────────────────────────

def cmd_selftest(a=None):
    import shutil
    import tempfile
    global NTRAIN
    ok = [0]

    def check(c, msg):
        if not c:
            Z.stop(f"selftest v3: {msg}")
        ok[0] += 1

    saved = (Z.OUT, Z.N0, Z.ROUNDS, Z.KMAX, Z.EBUD, Z.BR, Z.BE)
    sv = NTRAIN
    w3 = dict(WALK3)
    sets0, gv0 = D.SETS, D.graph_vectors
    tmp = Path(tempfile.mkdtemp(prefix="zlrn2r_", dir=str(Z.ROOT / "outputs")))
    try:
        Z.OUT, Z.N0, Z.ROUNDS, Z.KMAX, Z.EBUD, Z.BR, Z.BE = tmp, 6, 3, 3, 6, 3, 2
        WALK3.clear()
        WALK3.update({"KMAX": 2, "EBUD": 5, "BR": 2, "BE": 1})
        NTRAIN = 2
        Z._toy(tmp)
        D.SETS = ("toy",)
        D.graph_vectors = lambda ts, root=None: {"toy": np.zeros(D.DG, dtype=np.float32)}
        V.install()
        # 1. set numbers on a hand case: 3 nodes, edges 0->1 (q 0.5), 1->2 (q 0.25); node 0 dense, 1 and 2 not; hops 0, 1, 2
        X = np.zeros((3, Z.DXW), dtype=np.float32)
        X[:, 0] = [0.9, 0.5, 0.1]
        X[0, 1] = 1.0
        X[0, 3], X[1, 4], X[2, 5] = 1.0, 1.0, 1.0
        ef = np.zeros((2, E.DE), dtype=np.float32)
        ef[:, 7] = [0.5, 0.25]
        sn = set_numbers(X, np.asarray([0, 1]), np.asarray([1, 2]), ef)
        check(sn.shape == (3, NEXT), "set numbers' shape")
        check(np.allclose(sn[:, 2] * 5, np.log1p([0, 1, 1])) and np.allclose(sn[:, 3] * 5, np.log1p([1, 1, 0])), "degrees")
        check(np.allclose(sn[:, 8], [0.0, 0.5, 0.75]) and np.allclose(sn[:, 9], [0.0, 0.5, 0.375]), f"path scores {sn[:, 8].tolist()} {sn[:, 9].tolist()}")
        check(np.allclose(sn[:, 7], [-1.0, 1.4, 0.75]), f"best in-edge {sn[:, 7].tolist()}")
        check(np.allclose(sn[:, 5], [0.5, 0.9, 0.5]), "neighbours' max cosine")
        # 2. the dump's final walk is the rollout's: the same final set, and ordering it by the stored r gives the rollout's order
        torch.manual_seed(1)
        net = Z.WNet(2)
        wdir = tmp / "wg" / "in" / "true_s0"
        wdir.mkdir(parents=True)
        torch.save(net.state_dict(), wdir / "model.pt")
        (wdir / "record.json").write_text(json.dumps({"family": "wg", "module": "toy"}), encoding="utf-8")
        check(walker_tag(wdir) == "wg-in-true_s0", f"walker tag {walker_tag(wdir)}")
        net.eval()
        cmd_dump(argparse.Namespace(walker=str(wdir), set="toy", device="cpu", threads=1))
        check((Z.KMAX, Z.EBUD, Z.BR, Z.BE) == (2, 5, 2, 1), "the dump walks under WALK3")
        od = root3(wdir) / "dump"
        g = Z.Graph("toy")
        qs = Z.QSet("toy", "eval")
        gvt = torch.zeros(D.DG)
        with np.load(od / "toy_eval.npz") as z:
            no, ids_all, r_all = z["noff"], z["ids"], z["r"]
        for i in range(qs.nq):
            order, ids, _s, _st = Z.rollout(net, g, qs.qvec[i], qs.dense[i], gvt, "wg", "true")
            ids_d = ids_all[no[i]:no[i + 1]].astype(np.int64)
            o_d = ids_d[np.argsort(-r_all[no[i]:no[i + 1]].astype(np.float64), kind="stable")]
            check(np.array_equal(np.sort(ids), np.sort(ids_d)) and np.array_equal(order, o_d), f"question {i}: the dump's walk is the rollout's")
        dj = json.loads((od / "toy_dump.json").read_text(encoding="utf-8"))
        check(dj["constants"]["LAMF"] == V.LAMF and dj["train"]["questions"] == 2 and dj["eval"]["questions"] == 2, "the dump's record")
        # 3. every weight of the ranker gets a gradient
        d = load_dump(od, "toy", "train")
        check(d["X"][0].shape[1] == Z.DXW + NEXT + NRIN, "the ranker's inputs")
        rf = r_feats(np.asarray([0.5, 2.0, -1.0]))
        check(np.allclose(rf[:, 1] * np.log1p(10000.0), np.log1p([1, 0, 2])) and np.argmax(rf[:, 0]) == 1 and abs(rf[:, 0].mean()) < 1e-6, "the walker's r as inputs")
        rk_net = init_from_walker(Ranker(), wdir)
        ws = net.state_dict()
        rs = rk_net.state_dict()
        check(torch.equal(rs["x.weight"][:, :Z.DXW], ws["x.weight"]) and not rs["x.weight"][:, Z.DXW:].any() and torch.equal(rs["o.weight"], ws["o.weight"][:1])
              and torch.equal(rs["o.bias"], ws["o.bias"][:1]) and all(torch.equal(rs[k], ws[k]) for k in ws if k not in ("x.weight", "o.weight", "o.bias")),
              "the ranker starts from the walker's weights")
        y = torch.from_numpy(d["y"][0].astype(np.float32))
        if y.sum() == 0:
            y[0] = 1.0
        a1, b1 = M.question_loss(rk_net(*tens(d, 0, gvt)), y, torch.ones_like(y))
        (a1 + b1).backward()
        check(all(p.grad is not None for p in rk_net.parameters()), "every ranker weight has a gradient")
        # 4. training end to end; the read files carry zlrn2w's keys; a run stopped after its first epoch and resumed ends equal to an unbroken run
        ns = argparse.Namespace(walker=str(wdir), arm="true", seed=0, device="cpu", threads=1, epochs=2, sets="", out=str(tmp / "runA"))
        cmd_train(ns)
        with np.load(tmp / "runA" / "read_toy.npz") as z:
            keys = set(z.files)
            hits = z["hits"]
        check(keys == {"qid", "hits", "ng", "extra", "u7n", "dense1000"} and hits.shape == (2, len(Z.KS)), f"read keys {sorted(keys)}")
        ra = json.loads((tmp / "runA" / "record.json").read_text(encoding="utf-8"))
        check(len(ra["history"]) == 2 and ra["doc_section"] == 11, "the record")
        nsb = argparse.Namespace(**{**vars(ns), "out": str(tmp / "runB"), "epochs": 1})
        cmd_train(nsb)
        nsb.epochs = 2
        cmd_train(nsb)
        wa = torch.load(tmp / "runA" / "ckpt.pt", map_location="cpu", weights_only=False)["net"]
        wb = torch.load(tmp / "runB" / "ckpt.pt", map_location="cpu", weights_only=False)["net"]
        check(all(torch.allclose(wa[k], wb[k]) for k in wa), "a resumed run ends where an unbroken run does")
        # 5. shuf marks come from another question's golds
        trq = Z.QSet("toy", "train")
        perm = Z.shuffled_golds(trq, 0)
        check(all(perm[i] != i for i in perm), "shuf: no question keeps its own golds")
        cmd_train(argparse.Namespace(**{**vars(ns), "arm": "shuf", "out": str(tmp / "runS")}))
        check((tmp / "runS" / "read_toy.npz").exists(), "the shuf arm runs")
        (tmp / "a.tmp").write_text("x", encoding="utf-8")
        (tmp / "b.txt").write_text("y", encoding="utf-8")
        replace_retry(tmp / "a.tmp", tmp / "b.txt")
        check((tmp / "b.txt").read_text(encoding="utf-8") == "x" and not (tmp / "a.tmp").exists(), "the retried rename replaces the target")
        # 7. the pick set: whole gold-sharing components, disjoint from the fit, about VAL_FRAC of the questions
        gls = [np.asarray([1, 2]), np.asarray([3]), np.asarray([2, 4]), np.asarray([5]), np.asarray([4]), np.asarray([6]), np.asarray([7, 3])]
        cp = gold_components(gls)
        check(cp[0] == cp[2] == cp[4] and cp[1] == cp[6] and len({cp[0], cp[1], cp[3], cp[5]}) == 4, f"gold components {cp.tolist()}")
        fp, vp = pick_split("toyset", gls, frac=0.3, cap=200)
        whole = all(set(np.flatnonzero(cp == c).tolist()) <= set(vp.tolist()) for c in set(cp[vp].tolist()))
        check(whole and not set(fp.tolist()) & set(vp.tolist()) and len(fp) + len(vp) == len(gls) and 1 <= len(vp) <= 2, f"pick split {vp.tolist()}")
        fp2, vp2 = pick_split("toyset", gls, frac=0.3, cap=200)
        check(np.array_equal(vp, vp2), "the pick split is fixed")
        fp3, vp3 = pick_split("toyset", [np.asarray([1]), np.asarray([1, 2]), np.asarray([2])], frac=0.3, cap=200)
        check(vp3.size == 0 and fp3.size == 3, "one component: nothing to pick, everything fits")
        # 6. a dump walked under another budget is refused
        WALK3["EBUD"] = 6
        try:
            cmd_train(argparse.Namespace(**{**vars(ns), "out": str(tmp / "runW")}))
            refused = False
        except SystemExit:
            refused = True
        WALK3["EBUD"] = 5
        check(refused and not (tmp / "runW" / "read_toy.npz").exists(), "train refuses a dump walked under another budget")
    finally:
        V.uninstall()
        Z.OUT, Z.N0, Z.ROUNDS, Z.KMAX, Z.EBUD, Z.BR, Z.BE = saved
        WALK3.clear()
        WALK3.update(w3)
        NTRAIN = sv
        D.SETS, D.graph_vectors = sets0, gv0
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"zlrn2r selftest PASS ({ok[0]} checks); module {module_sha()}; zlrn2w {Z.module_sha()}; zlrn2v {V.module_sha()}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    p = sub.add_parser("dump")
    p.add_argument("--walker", required=True)
    p.add_argument("--set", required=True)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--threads", type=int, default=2)
    p = sub.add_parser("train")
    p.add_argument("--walker", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--sets", default="")
    p.add_argument("--out", default="")
    p = sub.add_parser("report")
    p.add_argument("--walker", required=True)
    a = ap.parse_args(argv)
    return {"selftest": cmd_selftest, "dump": cmd_dump, "train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
