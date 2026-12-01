"""LRN1 L1a, the GNN (docs/LRN1_JOINT_MODEL.md, section 5): the same score as the MLP, with message passing over the edges among a question's candidates.

The GNN reads a candidate row's 31 numbers and its question's 83 exactly as the MLP does (zlrn1m.Net's first stage), then passes hidden states over the edges of zlrn1e (both ways, each edge
carrying its 8 numbers and its direction), two rounds, each message gated by the question; the score reads the final state. The arm `noedge` deletes the edges: the same network without message
passing, the control that separates the two families. Nothing here names a dataset.

    python -E -P -B outputs/mp_unified/zlrn1g.py selftest
    python -E -P -B outputs/mp_unified/zlrn1g.py train --fold in|logo-SET|stress --arm true|shuf|nograph|swap|noedge --seed S [--epochs N] [--steps N] [--out DIR]
    python -E -P -B outputs/mp_unified/zlrn1g.py report --fold in|logo|stress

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

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import zlrn1d as D  # noqa: E402
import zlrn1e as E  # noqa: E402
import zlrn1m as M  # noqa: E402

DOC = "docs/LRN1_JOINT_MODEL.md"
OUT = D.OUT / "g"
ROOT_G = ROOT / "outputs" / "lrn1g"                                              # the GNN's training tables (full) and their edges
H1, HC, HG, LAYERS = 128, 64, 32, 2
LR, BATCH, STEPS, EPOCHS, PATIENCE = 1e-3, 4, 1000, 12, 3
ARMS = ("true", "shuf", "nograph", "swap", "noedge")
SEEDS = {"true": (0, 1, 2), "noedge": (0, 1, 2), "shuf": (0,), "nograph": (0,), "swap": (0,)}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
stop = M.stop


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] zlrn1g: {msg}", flush=True)


def module_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


# ── the model ────────────────────────────────────────────────────────────────

class Layer(nn.Module):
    """One round: a question-gated, normalised sum of the neighbours' messages, added to the node's state."""

    def __init__(self):
        super().__init__()
        self.gu = nn.Linear(H1, HG, bias=False)
        self.gv = nn.Linear(H1, HG, bias=False)
        self.ge = nn.Linear(E.DE + 1, HG)
        self.gc = nn.Linear(HC, HG, bias=False)
        self.ga = nn.Linear(HG, 1)
        self.m = nn.Linear(H1, H1)
        self.o = nn.Linear(2 * H1, H1)

    def forward(self, h, c_row, s, t, ef):
        """h [N,H1] states; c_row [N,HC] the node's question context; s, t [Ed] directed ends (message from s to t); ef [Ed, DE+1]."""
        if s.numel() == 0:
            return torch.relu(h + self.o(torch.cat([h, torch.zeros_like(h)], dim=1)))
        a = torch.sigmoid(self.ga(torch.relu(self.gu(h)[s] + self.gv(h)[t] + self.ge(ef) + self.gc(c_row)[t]))).squeeze(1)
        msg = a[:, None] * self.m(h)[s]
        agg = torch.zeros_like(h).index_add_(0, t, msg)
        den = torch.zeros(h.shape[0], device=h.device, dtype=h.dtype).index_add_(0, t, a)
        return torch.relu(h + self.o(torch.cat([h, agg / (1.0 + den)[:, None]], dim=1)))


class GNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.x = nn.Linear(D.DX, H1)
        self.qp = nn.Linear(1152, M.QP)
        self.c = nn.Linear(M.QP + D.DQN + D.DG, HC)
        self.film = nn.Linear(HC, 2 * H1)
        self.layers = nn.ModuleList([Layer() for _ in range(LAYERS)])
        self.h2 = nn.Linear(H1, M.H2)
        self.o = nn.Linear(M.H2, 1)

    def forward(self, X, lens, qvec, qn, g, src, dst, ef):
        """X [N,31]; lens [Q]; qvec [Q,1152]; qn [Q,4]; g [Q,47]; src, dst [E] edge ends (rows of X); ef [E,8]. Returns [N] scores."""
        ctx = torch.cat([self.qp(qvec), qn, g], dim=1)
        c = torch.relu(self.c(ctx))
        gb = self.film(c)
        qi = torch.repeat_interleave(torch.arange(len(lens), device=X.device), torch.as_tensor(lens, device=X.device))
        h = torch.relu(torch.relu(self.x(X)) * (1.0 + gb[qi, :H1]) + gb[qi, H1:])
        c_row = c[qi]
        if src.numel():
            s = torch.cat([src, dst])
            t = torch.cat([dst, src])
            e2 = torch.cat([torch.cat([ef, torch.zeros(ef.shape[0], 1, device=ef.device, dtype=ef.dtype)], dim=1),
                            torch.cat([ef, torch.ones(ef.shape[0], 1, device=ef.device, dtype=ef.dtype)], dim=1)], dim=0)
        else:
            s = t = torch.zeros(0, dtype=torch.long, device=X.device)
            e2 = torch.zeros(0, E.DE + 1, device=X.device)
        for L in self.layers:
            h = L(h, c_row, s, t, e2)
        return self.o(torch.relu(self.h2(h))).squeeze(1)


# ── data ─────────────────────────────────────────────────────────────────────

class GSet:
    """One set's full tables and their edges: X float16 [N,31]; edges src/dst int16 and ef float16 per question (eoff offsets)."""

    def __init__(self, name, kind, root, gvec, arm="true", seed=0):
        t = D.load_tab(name, kind, root)
        if t is None:
            stop(f"no {kind} table for {name} under {Path(root) / 't' / name}")
        if not np.all(t["w"] == 1.0):
            stop(f"{name} {kind}: not a full table (weights differ from 1)")
        self.name, self.kind, self.t = name, kind, t
        files = D.tab_files(name, kind, root)
        S, T, F, eoff = [], [], [], [0]
        for p in files:
            z = np.load(Path(root) / "e" / name / f"{p.stem}.npz", allow_pickle=False)
            try:
                S.append(z["src"])
                T.append(z["dst"])
                F.append(z["ef"])
                eoff += list(int(eoff[-1]) + z["eoff"][1:])
            finally:
                z.close()
        self.src, self.dst, self.ef = np.concatenate(S), np.concatenate(T), np.concatenate(F)
        self.eoff = np.asarray(eoff, dtype=np.int64)
        if self.eoff.size != t["off"].size:
            stop(f"{name} {kind}: {self.eoff.size - 1} edge records for {t['off'].size - 1} questions")
        if arm == "noedge":
            self.eoff = np.zeros_like(self.eoff)
            self.src, self.dst, self.ef = self.src[:0], self.dst[:0], self.ef[:0]
        self.X = torch.from_numpy(D.features(t, D.rowfeat(name)))
        lab = t["lab"]
        if arm == "shuf" and kind == "train":
            lab, _w = D.shuffled_labels(t, seed)
        self.lab = torch.from_numpy(lab.astype(np.float32))
        self.w = torch.ones_like(self.lab)
        self.off = t["off"]
        self.qvec = torch.from_numpy(t["qvec"])
        self.qn = torch.from_numpy(D.qnumbers(t))
        self.g = torch.from_numpy(np.asarray(gvec, dtype=np.float32))
        self.nq = self.off.size - 1
        self.ng = t["ng"].astype(np.int64)
        self.trainable = np.flatnonzero(np.add.reduceat(self.lab.numpy(), self.off[:-1]) > 0) if self.nq else np.zeros(0, dtype=np.int64)

    def batch(self, qs):
        xs, lens, S, T, F, ys, base = [], [], [], [], [], [], 0
        for q in qs:
            a, b = int(self.off[q]), int(self.off[q + 1])
            ea, eb = int(self.eoff[q]), int(self.eoff[q + 1])
            xs.append(self.X[a:b])
            ys.append(self.lab[a:b])
            lens.append(b - a)
            S.append(torch.from_numpy(self.src[ea:eb].astype(np.int64) + base))
            T.append(torch.from_numpy(self.dst[ea:eb].astype(np.int64) + base))
            F.append(torch.from_numpy(self.ef[ea:eb].astype(np.float32)))
            base += b - a
        d = DEV
        return (torch.cat(xs).float().to(d), lens, self.qvec[qs].float().to(d), self.qn[qs].to(d), self.g[None, :].expand(len(qs), -1).to(d),
                torch.cat(S).to(d), torch.cat(T).to(d), torch.cat(F).to(d), torch.cat(ys).to(d))


def read_set(net, gs, chunk=2):
    """Golds inside the first K of the score's order for every question: int64 [nq, len(KS)]."""
    net.eval()
    hits = np.zeros((gs.nq, len(D.KS)), dtype=np.int64)
    with torch.no_grad():
        for lo in range(0, gs.nq, chunk):
            qs = list(range(lo, min(lo + chunk, gs.nq)))
            X, lens, qv, qn, g, s, t, ef, y = gs.batch(qs)
            sc = net(X, lens, qv, qn, g, s, t, ef).cpu().numpy()
            yy = y.cpu().numpy().astype(np.int64)
            st = 0
            for q, n in zip(qs, lens):
                hits[q] = D.read_question(sc[st:st + n], yy[st:st + n], int(gs.ng[q]))
                st += n
    return hits


# ── training ─────────────────────────────────────────────────────────────────

def cmd_train(a):
    torch.manual_seed(int(a.seed))
    rng = np.random.default_rng([int(a.seed), M.READ_SEED_SALT])
    train_sets, read_sets = M.fold_sets(a.fold)
    if a.sets:
        train_sets = [s for s in train_sets if s in a.sets.split(",")]
        read_sets = [s for s in read_sets if s in a.sets.split(",")]
    gv = D.graph_vectors(train_sets)
    out = Path(a.out) if a.out else OUT / a.fold / f"{a.arm}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    log(f"fold {a.fold} arm {a.arm} seed {a.seed} on {DEV}: train on {len(train_sets)} sets, read {read_sets}; module {module_sha()}; zlrn1e {E.module_sha()}; zlrn1d {D.module_sha()}")
    t0 = time.time()
    tr = {s: GSet(s, "train", ROOT_G, M.graph_for(a.arm, s, gv), a.arm, a.seed) for s in train_sets}
    sel = {s: GSet(s, "select", D.OUT, M.graph_for(a.arm, s, gv), a.arm, 0) for s in train_sets if D.tab_files(s, "select")}
    log(f"loaded {sum(d.nq for d in tr.values())} training questions, {sum(d.nq for d in sel.values())} select questions in {len(sel)} sets ({time.time() - t0:.0f} s)")
    net = GNet().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    best, best_ep, bad, hist = -1.0, -1, 0, []
    names = [s for s in train_sets if tr[s].trainable.size]
    for ep in range(int(a.epochs)):
        net.train()
        tl = np.zeros(2)
        for _ in range(int(a.steps)):
            pk = []
            for s in rng.choice(len(names), size=BATCH):
                gs = tr[names[int(s)]]
                pk.append((gs, int(rng.choice(gs.trainable))))
            loss, nq = 0.0, 0
            for gs, q in pk:
                X, lens, qv, qn, g, sr, ds, ef, y = gs.batch([q])
                sc = net(X, lens, qv, qn, g, sr, ds, ef)
                r, p = M.question_loss(sc, y, torch.ones_like(y))
                loss = loss + r + p
                tl += (float(r.detach()), float(p.detach()))
                nq += 1
            loss = loss / nq
            opt.zero_grad()
            loss.backward()
            opt.step()
        tl /= int(a.steps) * BATCH
        macro = float(np.mean([M.all_at(read_set(net, sel[s]), sel[s].ng, 2500) for s in sel])) if sel else float("nan")
        hist.append({"epoch": ep, "rank": float(tl[0]), "pool": float(tl[1]), "select_ALL2500_macro": macro, "seconds": round(time.time() - t0)})
        log(f"epoch {ep}: rank {tl[0]:.4f} pool {tl[1]:.4f} select ALL@2500 {macro:.2f} ({time.time() - t0:.0f} s)")
        if not sel or macro > best:
            best, best_ep, bad = macro, ep, 0
            torch.save(net.state_dict(), out / "model.pt")
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(torch.load(out / "model.pt"))
    del tr, sel
    rec = {"fold": a.fold, "arm": a.arm, "seed": int(a.seed), "family": "gnn", "best_epoch": best_ep, "select_ALL2500_macro": best, "history": hist, "module": module_sha(), "zlrn1e": E.module_sha(),
           "zlrn1d": D.module_sha(), "zlrn1m": M.module_sha(), "train_sets": train_sets, "read_sets": read_sets, "doc": DOC, "seconds": round(time.time() - t0)}
    for s in read_sets:
        gs = GSet(s, "eval", D.OUT, M.graph_for(a.arm, s, gv), a.arm, 0)
        hits = read_set(net, gs)
        c = D.ceilings(gs.t)
        np.savez(out / f"read_{s}.npz", qid=gs.t["qid"], hits=hits, ng=gs.ng, u7n=c["u7n"], c2500=c["c2500"], c5000=c["c5000"], c10000=c["c10000"])
        rec[s] = {"questions": int(gs.nq), "ALL2500": M.all_at(hits, gs.ng, 2500), "ALL5000": M.all_at(hits, gs.ng, 5000), "ALL10000": M.all_at(hits, gs.ng, 10000), "u7n": float(c["u7n"].mean() * 100),
                  "fused2500": float(c["c2500"].mean() * 100)}
        log(f"read {s}: ALL@2500 {rec[s]['ALL2500']:.2f} (u7n {rec[s]['u7n']:.2f}, fused {rec[s]['fused2500']:.2f}); @5000 {rec[s]['ALL5000']:.2f}; @10000 {rec[s]['ALL10000']:.2f}")
    (out / "record.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log(f"done ({time.time() - t0:.0f} s)")
    return 0


# ── the report ───────────────────────────────────────────────────────────────

def cmd_report(a):
    keep = M.OUT
    M.OUT = OUT
    try:
        if a.fold == "in":
            rep = M.report_fold("in", ARMS, SEEDS, list(D.SETS))
        elif a.fold == "stress":
            rep = M.report_fold("stress", ("true", "shuf"), {"true": [0], "shuf": [0]}, list(M.STRESS))
        else:
            rep = {"fold": "logo", "sets": {}}
            for s in D.SETS:
                r = M.report_fold(f"logo-{s}", ("true", "shuf"), {"true": [0], "shuf": [0]}, [s])
                if r:
                    rep["sets"][s] = r["sets"][s]
        if rep is None or not rep.get("sets"):
            stop(f"no reads for fold {a.fold}")
        if a.fold == "in":
            sets = list(D.SETS)
            M.OUT = D.OUT / "m"
            ml = M.load_reads("in", "true", (0, 1, 2), sets)
            M.OUT = OUT
            gl = M.load_reads("in", "true", SEEDS["true"], sets)
            if ml and gl:
                diffs = {s: gl[s]["all"][2500] - ml[s]["all"][2500] for s in sets}
                for s in sets:
                    rep["sets"][s]["gnn_vs_mlp"] = M.diff_row(diffs[s])
                m, lo, hi = D.macro_boot(diffs)
                rep["macro"]["gnn_vs_mlp"] = {"diff": m, "lo": lo, "hi": hi, "call": D.call_of(lo, hi)}
        p = OUT / f"report_{a.fold}.json"
        p.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        log(f"wrote {p}")
        for s, r in rep["sets"].items():
            t = r["arms"].get("true", {})
            log(f"{s:12s} u7n {r['u7n']:6.2f} fused {r['fused2500']:6.2f} true {t.get('ALL2500', float('nan')):6.2f} ({r['true_vs_u7n']['diff']:+.2f} {r['true_vs_u7n']['call']}) ceiling {r['ceiling10000']:6.2f}")
        if "macro" in rep:
            log(f"macro: u7n {rep['macro']['u7n']:.2f} true {rep['macro']['true_ALL2500']:.2f} diff {rep['macro']['true_vs_u7n']['diff']:+.2f}; carry {rep['carry']}")
    finally:
        M.OUT = keep
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

def cmd_selftest():
    ok = [0]

    def check(c, msg):
        if not c:
            stop(f"selftest FAILED: {msg}")
        ok[0] += 1

    torch.manual_seed(0)
    net = GNet().to(DEV)
    net.eval()
    N = 7
    X = torch.randn(N, D.DX, device=DEV)
    qv, qn, g = torch.randn(1, 1152, device=DEV), torch.randn(1, D.DQN, device=DEV), torch.randn(1, D.DG, device=DEV)
    src = torch.tensor([0, 1, 3, 5], device=DEV)
    dst = torch.tensor([1, 2, 2, 6], device=DEV)
    ef = torch.rand(4, E.DE, device=DEV)
    with torch.no_grad():
        s = net(X, [N], qv, qn, g, src, dst, ef)
        s0 = net(X, [N], qv, qn, g, src[:0], dst[:0], ef[:0])
        check(s.shape == (N,) and s0.shape == (N,), "score shape")
        # a node with no edge, in or out (4), scores the same with and without the edges
        check(torch.allclose(s[4], s0[4], atol=1e-5), "a node with no edge is the same node")
        # a node that is a source only (0) is reached through the reverse direction: its score moves
        check(not torch.allclose(s[0], s0[0], atol=1e-6) and not torch.allclose(s[2], s0[2], atol=1e-6), "message passing moves the nodes with edges")
        # permuting the nodes permutes the scores
        perm = torch.randperm(N, device=DEV)
        inv = torch.argsort(perm)
        sp = net(X[perm], [N], qv, qn, g, inv[src], inv[dst], ef)
        check(torch.allclose(sp, s[perm], atol=1e-5), "the scores follow a permutation of the nodes")
        # two questions in one batch score as they do alone
        s2 = net(torch.cat([X, X]), [N, N], torch.cat([qv, qv]), torch.cat([qn, qn]), torch.cat([g, g]), torch.cat([src, src + N]), torch.cat([dst, dst + N]), torch.cat([ef, ef]))
        check(torch.allclose(s2[:N], s, atol=1e-5) and torch.allclose(s2[N:], s, atol=1e-5), "a batch scores each question as it scores alone")
        # the question gates the messages
        s3 = net(X, [N], qv + 2.0, qn, g, src, dst, ef)
        check(not torch.allclose(s3, s, atol=1e-6), "the question moves the scores")
    # gradient reaches the gate weights
    net.train()
    sc = net(X, [N], qv, qn, g, src, dst, ef)
    y = torch.zeros(N, device=DEV)
    y[2] = 1.0
    r, p = M.question_loss(sc, y, torch.ones(N, device=DEV))
    (r + p).backward()
    check(all(p_.grad is not None and torch.isfinite(p_.grad).all() for p_ in net.layers[0].ga.parameters()), "the gate gets a gradient")
    # arms
    check(SEEDS["true"] == (0, 1, 2) and SEEDS["noedge"] == (0, 1, 2) and set(ARMS) == set(SEEDS), "seeds per arm")
    n_par = sum(p_.numel() for p_ in net.parameters())
    log(f"selftest PASS ({ok[0]} checks; {n_par} parameters; device {DEV})")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    t = sub.add_parser("train")
    t.add_argument("--fold", required=True)
    t.add_argument("--arm", required=True, choices=ARMS)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=EPOCHS)
    t.add_argument("--steps", type=int, default=STEPS)
    t.add_argument("--sets", default="")
    t.add_argument("--out", default="")
    r = sub.add_parser("report")
    r.add_argument("--fold", required=True, choices=("in", "logo", "stress"))
    a = ap.parse_args()
    if a.cmd == "selftest":
        return cmd_selftest()
    if a.cmd == "report":
        return cmd_report(a)
    return cmd_train(a)


if __name__ == "__main__":
    sys.exit(main())
