"""LRN1 L1a, the MLP (docs/LRN1_JOINT_MODEL.md, section 3): one score per candidate that both picks a question's 2,500 nodes out of the 10,000 candidates and orders them.

The MLP scores one candidate row from its own numbers and its question's numbers (the question vector's projection, the four list numbers, the graph's vector). It has no node state, no
message passing and no read-time normalisation over the question's other candidates. Its loss has a rank term and a pool term (section 3.2). Nothing here names a dataset.

    python -E -P -B outputs/mp_unified/zlrn1m.py selftest
    python -E -P -B outputs/mp_unified/zlrn1m.py train --fold in|logo-SET|stress --arm true|shuf|nograph|swap --seed S [--epochs N] [--steps N] [--sets a,b] [--threads T] [--out DIR]
    python -E -P -B outputs/mp_unified/zlrn1m.py report [--fold ...]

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

DOC = "docs/LRN1_JOINT_MODEL.md"
OUT = D.OUT / "m"
H1, QP, HC, H2 = 128, 32, 64, 64            # the widths of section 3.1
LR, BATCH, STEPS, EPOCHS, PATIENCE = 2e-3, 64, 800, 12, 3
LOG2500 = float(np.log(2500.0))
ARMS = ("true", "shuf", "nograph", "swap")
STRESS = ("metaqa", "webqsp")
READ_SEED_SALT = 20261201


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] zlrn1m: {msg}", flush=True)


def stop(msg):
    print(f"zlrn1m: STOP: {msg}", flush=True)
    raise SystemExit(2)


def module_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


# ── the model ────────────────────────────────────────────────────────────────

class Net(nn.Module):
    """s = f(x, c): x = the row's 31 numbers, c = (question projection, four list numbers, graph vector). The question gates the row's hidden units (a scale and a shift)."""

    def __init__(self):
        super().__init__()
        self.x = nn.Linear(D.DX, H1)
        self.qp = nn.Linear(1152, QP)
        self.c = nn.Linear(QP + D.DQN + D.DG, HC)
        self.film = nn.Linear(HC, 2 * H1)
        self.h2 = nn.Linear(H1, H2)
        self.o = nn.Linear(H2, 1)

    def forward(self, X, lens, qvec, qn, g):
        """X [N,31] rows of the batch's questions in order; lens [Q] their row counts; qvec [Q,1152], qn [Q,4], g [Q,47]. Returns [N] scores."""
        ctx = torch.cat([self.qp(qvec), qn, g], dim=1)
        gb = self.film(torch.relu(self.c(ctx)))                                    # [Q, 2*H1]
        qi = torch.repeat_interleave(torch.arange(len(lens)), torch.as_tensor(lens))
        h = torch.relu(self.x(X))
        z = torch.relu(h * (1.0 + gb[qi, :H1]) + gb[qi, H1:])
        return self.o(torch.relu(self.h2(z))).squeeze(1)


def question_loss(s, y, w):
    """(rank, pool) of one question. s scores, y labels (1 = gold), w weights (gold 1; a sampled non-gold its band's non-gold count over the number kept)."""
    gm = y > 0
    sg, sn, wn = s[gm], s[~gm], w[~gm]
    m = s.detach().max()
    den = torch.log(torch.exp(sg - m).sum() + (wn * torch.exp(sn - m)).sum())
    rank = -(sg - m - den).mean()
    C = (wn[None, :] * torch.sigmoid(sn[None, :] - sg[:, None])).sum(1)           # the soft count of non-golds above each gold, in the full table's units
    pool = torch.relu(torch.log1p(C) - LOG2500).mean()
    return rank, pool


# ── data ─────────────────────────────────────────────────────────────────────

class SetData:
    """One set's table held as tensors: X float16 [N,31], lab, w, off, qvec float16 [nq,1152], qn float32 [nq,4]."""

    def __init__(self, name, kind, gvec, arm="true", seed=0):
        t = D.load_tab(name, kind)
        if t is None:
            stop(f"no {kind} table for {name} under {D.OUT / 't' / name}")
        self.name, self.kind, self.t = name, kind, t
        rf = D.rowfeat(name)
        self.X = torch.from_numpy(D.features(t, rf))
        lab, w = t["lab"], t["w"]
        if arm == "shuf" and kind == "train":
            lab, w = D.shuffled_labels(t, seed)
        self.lab = torch.from_numpy(lab.astype(np.float32))
        self.w = torch.from_numpy(np.asarray(w, dtype=np.float32))
        self.off = t["off"]
        self.qvec = torch.from_numpy(t["qvec"])
        self.qn = torch.from_numpy(D.qnumbers(t))
        self.g = torch.from_numpy(np.asarray(gvec, dtype=np.float32))
        self.nq = self.off.size - 1
        self.ng = t["ng"].astype(np.int64)
        has = np.add.reduceat(self.lab.numpy(), self.off[:-1]) > 0 if self.nq else np.zeros(0, bool)
        self.trainable = np.flatnonzero(has)                                       # the questions with a gold among their candidates

    def batch(self, qs):
        a = [int(self.off[q]) for q in qs]
        b = [int(self.off[q + 1]) for q in qs]
        X = torch.cat([self.X[x:y] for x, y in zip(a, b)]).float()
        lens = [y - x for x, y in zip(a, b)]
        return X, lens, self.qvec[qs].float(), self.qn[qs], self.g[None, :].expand(len(qs), -1), \
            torch.cat([self.lab[x:y] for x, y in zip(a, b)]), torch.cat([self.w[x:y] for x, y in zip(a, b)])


def graph_for(arm, name, gv):
    """The graph vector a set's rows are given in an arm: its own (true, shuf), zeros (nograph) or the next set's (swap)."""
    if arm == "nograph":
        return np.zeros(D.DG, dtype=np.float32)
    if arm == "swap":
        return gv[D.SETS[(D.SETS.index(name) + 1) % len(D.SETS)]]
    return gv[name]


def fold_sets(fold):
    """(train sets, read sets) of a fold, in D.SETS order."""
    if fold == "in":
        return list(D.SETS), list(D.SETS)
    if fold == "stress":
        return [s for s in D.SETS if s not in STRESS], list(STRESS)
    if fold.startswith("logo-"):
        h = fold[5:]
        if h not in D.SETS:
            stop(f"unknown set {h}")
        return [s for s in D.SETS if s != h], [h]
    stop(f"unknown fold {fold}")


def score_table(net, sd, chunk=48):
    """The scores of every row of a full table, a flat float32 array in table order."""
    out = np.zeros(sd.X.shape[0], dtype=np.float32)
    net.eval()
    with torch.no_grad():
        for lo in range(0, sd.nq, chunk):
            qs = list(range(lo, min(lo + chunk, sd.nq)))
            X, lens, qv, qn, g, _y, _w = sd.batch(qs)
            s = net(X, lens, qv, qn, g)
            out[int(sd.off[qs[0]]):int(sd.off[qs[-1] + 1])] = s.numpy()
    return out


def read_set(net, sd):
    """Golds inside the first K of the score's order for every question of a full table: int64 [nq, len(KS)]."""
    s = score_table(net, sd)
    hits = np.zeros((sd.nq, len(D.KS)), dtype=np.int64)
    lab = sd.lab.numpy().astype(np.int64)
    for q in range(sd.nq):
        a, b = int(sd.off[q]), int(sd.off[q + 1])
        hits[q] = D.read_question(s[a:b], lab[a:b], int(sd.ng[q]))
    return hits


def all_at(hits, ng, k):
    return float((hits[:, D.KS.index(k)] >= np.maximum(ng, 1)).mean()) * 100.0


# ── training ─────────────────────────────────────────────────────────────────

def cmd_train(a):
    torch.set_num_threads(int(a.threads))
    torch.manual_seed(int(a.seed))
    rng = np.random.default_rng([int(a.seed), READ_SEED_SALT])
    train_sets, read_sets = fold_sets(a.fold)
    if a.sets:
        train_sets = [s for s in train_sets if s in a.sets.split(",")]
        read_sets = [s for s in read_sets if s in a.sets.split(",")]
    gv = D.graph_vectors(train_sets)
    out = Path(a.out) if a.out else OUT / a.fold / f"{a.arm}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    log(f"fold {a.fold} arm {a.arm} seed {a.seed}: train on {len(train_sets)} sets, read {read_sets}; module {module_sha()}; zlrn1d {D.module_sha()}")
    t0 = time.time()
    tr = {s: SetData(s, "train", graph_for(a.arm, s, gv), a.arm, a.seed) for s in train_sets}
    sel = {}
    for s in train_sets:
        if D.tab_files(s, "select"):
            sel[s] = SetData(s, "select", graph_for(a.arm, s, gv), "true", 0)
    log(f"loaded {sum(d.nq for d in tr.values())} training questions ({sum(d.X.shape[0] for d in tr.values())} rows), {len(sel)} select tables ({time.time() - t0:.0f} s)")
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    steps = int(a.steps)
    best, best_ep, bad, hist = -1.0, -1, 0, []
    names = [s for s in train_sets if tr[s].trainable.size]
    for ep in range(int(a.epochs)):
        net.train()
        tl = np.zeros(2)
        for _ in range(steps):
            picks = {}
            for s in rng.choice(len(names), size=BATCH):
                picks.setdefault(names[int(s)], []).append(int(rng.choice(tr[names[int(s)]].trainable)))
            loss = 0.0
            nq = 0
            for s, qs in picks.items():
                X, lens, qv, qn, g, y, w = tr[s].batch(qs)
                sc = net(X, lens, qv, qn, g)
                st = 0
                for n in lens:
                    r, p = question_loss(sc[st:st + n], y[st:st + n], w[st:st + n])
                    loss = loss + r + p
                    tl += (float(r.detach()), float(p.detach()))
                    st += n
                    nq += 1
            loss = loss / nq
            opt.zero_grad()
            loss.backward()
            opt.step()
        tl /= steps * BATCH
        macro = float(np.mean([all_at(read_set(net, sel[s]), sel[s].ng, 2500) for s in sel])) if sel else float("nan")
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
    rec = {"fold": a.fold, "arm": a.arm, "seed": int(a.seed), "best_epoch": best_ep, "select_ALL2500_macro": best, "history": hist, "module": module_sha(), "zlrn1d": D.module_sha(), "train_sets": train_sets,
           "read_sets": read_sets, "doc": DOC, "seconds": round(time.time() - t0)}
    for s in read_sets:
        sd = SetData(s, "eval", graph_for(a.arm, s, gv), "true", 0)
        hits = read_set(net, sd)
        c = D.ceilings(sd.t)
        np.savez(out / f"read_{s}.npz", qid=sd.t["qid"], hits=hits, ng=sd.ng, u7n=c["u7n"], c2500=c["c2500"], c5000=c["c5000"], c10000=c["c10000"])
        rec[s] = {"questions": int(sd.nq), "ALL2500": all_at(hits, sd.ng, 2500), "ALL5000": all_at(hits, sd.ng, 5000), "ALL10000": all_at(hits, sd.ng, 10000),
                  "u7n": float(c["u7n"].mean() * 100), "fused2500": float(c["c2500"].mean() * 100), "fused5000": float(c["c5000"].mean() * 100), "fused10000": float(c["c10000"].mean() * 100)}
        log(f"read {s}: ALL@2500 {rec[s]['ALL2500']:.2f} (u7n {rec[s]['u7n']:.2f}, fused {rec[s]['fused2500']:.2f}); @5000 {rec[s]['ALL5000']:.2f}; @10000 {rec[s]['ALL10000']:.2f}")
    (out / "record.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log(f"done ({time.time() - t0:.0f} s)")
    return 0


# ── the report: the calls of section 3.5 ─────────────────────────────────────

def load_reads(fold, arm, seeds, sets):
    """{set: dict of arrays}: the arm's reads of a fold, the per-question ALL flags at each K averaged over the seeds (a value in 0..1), the questions' own columns once."""
    out = {}
    for s in sets:
        zs = []
        for sd in seeds:
            p = OUT / fold / f"{arm}_s{sd}" / f"read_{s}.npz"
            if not p.exists():
                return None
            z = np.load(p)
            zs.append({k: z[k] for k in z.files})
            z.close()
        for z in zs[1:]:
            if not np.array_equal(z["qid"], zs[0]["qid"]):
                stop(f"{fold}/{arm} {s}: the seeds read different questions")
        ng = np.maximum(zs[0]["ng"], 1)
        out[s] = {"qid": zs[0]["qid"], "ng": zs[0]["ng"], "u7n": zs[0]["u7n"], "c2500": zs[0]["c2500"], "c5000": zs[0]["c5000"], "c10000": zs[0]["c10000"],
                  "all": {k: np.mean([(z["hits"][:, D.KS.index(k)] >= ng) for z in zs], axis=0) for k in D.KS},
                  "pr": {k: np.mean([np.minimum(z["hits"][:, D.KS.index(k)] / ng, 1.0) for z in zs], axis=0) for k in (5, 20)}}
    return out


def diff_row(d):
    m, lo, hi = D.paired_boot(d)
    return {"diff": m, "lo": lo, "hi": hi, "call": D.call_of(lo, hi)}


def report_fold(fold, arms, seeds_of, sets):
    """Per set and macro: ALL at 2,500 of each arm, u7n and the fused order; the differences with the paired intervals and calls."""
    R = {a: load_reads(fold, a, seeds_of[a], sets) for a in arms}
    R = {a: r for a, r in R.items() if r is not None}
    if "true" not in R:
        return None
    rep = {"fold": fold, "arms": {a: list(seeds_of[a]) for a in R}, "sets": {}}
    macro = {}
    for s in sets:
        t = R["true"][s]
        row = {"questions": int(t["qid"].size), "u7n": float(t["u7n"].mean() * 100), "fused2500": float(t["c2500"].mean() * 100), "fused5000": float(t["c5000"].mean() * 100),
               "ceiling10000": float(t["c10000"].mean() * 100), "arms": {}, "room": bool(t["c10000"].mean() * 100 - t["u7n"].mean() * 100 >= 1.0)}
        for a, r in R.items():
            x = r[s]
            if not np.array_equal(x["qid"], t["qid"]):
                stop(f"{fold}: arm {a} read different questions of {s}")
            row["arms"][a] = {"ALL2500": float(x["all"][2500].mean() * 100), "ALL5000": float(x["all"][5000].mean() * 100), "ALL10000": float(x["all"][10000].mean() * 100),
                              "ALL5": float(x["all"][5].mean() * 100), "ALL20": float(x["all"][20].mean() * 100), "PR5": float(x["pr"][5].mean() * 100), "PR20": float(x["pr"][20].mean() * 100)}
        row["true_vs_u7n"] = diff_row(t["all"][2500] - t["u7n"])
        row["true_vs_fused"] = diff_row(t["all"][2500] - t["c2500"])
        for a in R:
            if a != "true":
                row[f"{a}_vs_true"] = diff_row(R[a][s]["all"][2500] - t["all"][2500])
        rep["sets"][s] = row
        macro[s] = {"true_vs_u7n": t["all"][2500] - t["u7n"], "true_vs_fused": t["all"][2500] - t["c2500"]}
        for a in R:
            if a != "true":
                macro[s][f"{a}_vs_true"] = R[a][s]["all"][2500] - t["all"][2500]
    rep["macro"] = {}
    for k in macro[sets[0]]:
        m, lo, hi = D.macro_boot({s: macro[s][k] for s in sets})
        rep["macro"][k] = {"diff": m, "lo": lo, "hi": hi, "call": D.call_of(lo, hi)}
    for k in ("u7n", "fused2500", "fused5000", "ceiling10000"):
        rep["macro"][k] = float(np.mean([rep["sets"][s][k] for s in sets]))
    for a in R:
        for k in ("ALL2500", "ALL5000", "ALL10000", "ALL5", "ALL20", "PR5", "PR20"):
            rep["macro"][f"{a}_{k}"] = float(np.mean([rep["sets"][s]["arms"][a][k] for s in sets]))
    c1 = rep["macro"]["true_vs_u7n"]["diff"] >= 1.0
    c2 = all(rep["sets"][s]["true_vs_u7n"]["diff"] >= -1.0 for s in sets)
    c3 = all(rep["sets"][s]["shuf_vs_true"]["call"] == "BELOW" for s in sets if rep["sets"][s]["room"]) if "shuf" in R else None
    rep["carry"] = {"macro_at_least_1_above_u7n": bool(c1), "no_set_more_than_1_below_u7n": bool(c2), "shuffled_below_true_on_every_set_with_room": (None if c3 is None else bool(c3)),
                    "carries": (None if c3 is None else bool(c1 and c2 and c3))}
    return rep


def cmd_report(a):
    seeds = [int(x) for x in a.seeds.split(",")]
    seeds_of = {"true": seeds, "shuf": seeds, "nograph": seeds, "swap": seeds}
    if a.fold == "in":
        rep = report_fold("in", ARMS, seeds_of, list(D.SETS))
    else:
        sets = list(STRESS) if a.fold == "stress" else None
        if a.fold == "logo":
            rep = {"fold": "logo", "sets": {}}
            for s in D.SETS:
                r = report_fold(f"logo-{s}", ("true", "shuf"), {"true": [0], "shuf": [0]}, [s])
                if r:
                    rep["sets"][s] = r["sets"][s]
            if not rep["sets"]:
                stop("no logo reads yet")
        else:
            rep = report_fold("stress", ("true", "shuf"), {"true": [0], "shuf": [0]}, sets)
    if rep is None:
        stop(f"no reads for fold {a.fold}")
    p = OUT / f"report_{a.fold}.json"
    p.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    log(f"wrote {p}")
    for s, r in rep["sets"].items():
        t = r["arms"].get("true", {})
        log(f"{s:12s} u7n {r['u7n']:6.2f} fused {r['fused2500']:6.2f} true {t.get('ALL2500', float('nan')):6.2f} ({r['true_vs_u7n']['diff']:+.2f} {r['true_vs_u7n']['call']}) ceiling {r['ceiling10000']:6.2f}")
    if "macro" in rep:
        log(f"macro: u7n {rep['macro']['u7n']:.2f} true {rep['macro']['true_ALL2500']:.2f} diff {rep['macro']['true_vs_u7n']['diff']:+.2f} [{rep['macro']['true_vs_u7n']['lo']:+.2f}, {rep['macro']['true_vs_u7n']['hi']:+.2f}]; carry {rep['carry']}")
    return 0


# ── self-test ────────────────────────────────────────────────────────────────

def cmd_selftest():
    ok = [0]

    def check(c, msg):
        if not c:
            stop(f"selftest FAILED: {msg}")
        ok[0] += 1

    torch.manual_seed(0)
    net = Net()
    X = torch.randn(7, D.DX)
    qv, qn, g = torch.randn(2, 1152), torch.randn(2, D.DQN), torch.randn(2, D.DG)
    s = net(X, [3, 4], qv, qn, g)
    check(s.shape == (7,), "score shape")
    # no message passing and no read-time normalisation: a row's score does not change when another row of its question changes
    X2 = X.clone()
    X2[1] += 5.0
    s2 = net(X2, [3, 4], qv, qn, g)
    check(torch.allclose(s[[0, 2, 3, 4, 5, 6]], s2[[0, 2, 3, 4, 5, 6]]), "a row's score reads no other row")
    # the question gates: a different question vector moves the score
    s3 = net(X, [3, 4], qv + 1.0, qn, g)
    check(not torch.allclose(s, s3), "the question moves the score")
    # the listwise loss and the pool term
    sc = torch.tensor([3.0, 0.0, 0.0, 0.0], requires_grad=True)
    y = torch.tensor([1.0, 0.0, 0.0, 0.0])
    w = torch.tensor([1.0, 1000.0, 1000.0, 1000.0])
    r, p = question_loss(sc, y, w)
    ref = -(3.0 - np.log(np.exp(3.0) + 3000.0))
    check(abs(float(r) - ref) < 1e-5, f"rank term {float(r)} vs {ref}")
    C = 3000.0 * (1.0 / (1.0 + np.exp(3.0)))
    check(abs(float(p) - max(0.0, np.log1p(C) - LOG2500)) < 1e-5, "pool term")
    (r + p).backward()
    check(float(sc.grad[0]) < 0 and float(sc.grad[1]) > 0, "gradient raises the gold and lowers the others")
    sc2 = torch.tensor([30.0, 0.0, 0.0, 0.0])
    r2, p2 = question_loss(sc2, y, w)
    check(float(p2) == 0.0 and float(r2) < 1e-3, "a gold far above has no pool penalty")
    # folds
    tr, rd = fold_sets("logo-webqsp")
    check("webqsp" not in tr and rd == ["webqsp"] and len(tr) == 9, "logo fold")
    tr, rd = fold_sets("stress")
    check(set(rd) == set(STRESS) and not (set(tr) & set(STRESS)), "stress fold")
    # arms
    gv = D.graph_vectors(D.SETS)
    check(np.all(graph_for("nograph", "musique", gv) == 0), "nograph arm")
    check(np.allclose(graph_for("swap", "musique", gv), gv[D.SETS[(D.SETS.index("musique") + 1) % 10]]) and not np.allclose(graph_for("swap", "musique", gv), gv["musique"]), "swap arm")
    check(np.allclose(graph_for("true", "musique", gv), gv["musique"]), "true arm")
    # the report on synthetic reads: two sets, one seed, the four arms
    import tempfile
    global OUT
    keep = OUT
    try:
        with tempfile.TemporaryDirectory() as td:
            OUT = Path(td)
            n = 400
            for s, tb in (("musique", 390), ("squad", 399)):
                for arm, nok in (("true", tb), ("shuf", 360), ("nograph", tb - 2), ("swap", tb - 1)):
                    d = OUT / "in" / f"{arm}_s0"
                    d.mkdir(parents=True, exist_ok=True)
                    hits = np.zeros((n, len(D.KS)), dtype=np.int64)
                    hits[:, D.KS.index(2500)] = np.where(np.arange(n) < nok, 2, 1)
                    hits[:, D.KS.index(5000)] = 2
                    hits[:, D.KS.index(10000)] = 2
                    hits[:, D.KS.index(5)] = 1
                    hits[:, D.KS.index(20)] = 2
                    np.savez(d / f"read_{s}.npz", qid=np.arange(n), hits=hits, ng=np.full(n, 2), u7n=(np.arange(n) < 380).astype(float), c2500=(np.arange(n) < 360).astype(float),
                             c5000=(np.arange(n) < 390).astype(float), c10000=(np.arange(n) < 396).astype(float))
            rep = report_fold("in", ARMS, {a: [0] for a in ARMS}, ["musique", "squad"])
            r = rep["sets"]["musique"]
            check(abs(r["true_vs_u7n"]["diff"] - 2.5) < 1e-9 and r["true_vs_u7n"]["call"] in ("ABOVE", "LEVEL"), f"true vs u7n {r['true_vs_u7n']}")
            check(abs(r["arms"]["true"]["ALL2500"] - 97.5) < 1e-9 and abs(r["arms"]["true"]["ALL20"] - 100.0) < 1e-9 and abs(r["arms"]["true"]["ALL5"] - 0.0) < 1e-9, "arm reads")
            check(abs(r["arms"]["true"]["PR5"] - 50.0) < 1e-9, "PR at 5")
            check(r["room"] and abs(r["ceiling10000"] - 99.0) < 1e-9 and abs(r["u7n"] - 95.0) < 1e-9, "room = the ceiling at 10,000 at least 1.0 above u7n")
            check(rep["sets"]["musique"]["shuf_vs_true"]["call"] == "BELOW" and rep["carry"]["shuffled_below_true_on_every_set_with_room"] is True, "the shuffled arm is BELOW on the set with room")
            check(rep["carry"]["macro_at_least_1_above_u7n"] is True and rep["carry"]["carries"] is True, f"carry {rep['carry']}")
    finally:
        OUT = keep
    n_par = sum(p.numel() for p in net.parameters())
    log(f"selftest PASS ({ok[0]} checks; {n_par} parameters)")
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
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--out", default="")
    r = sub.add_parser("report")
    r.add_argument("--fold", required=True, choices=("in", "logo", "stress"))
    r.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return cmd_selftest()
    if a.cmd == "report":
        return cmd_report(a)
    return cmd_train(a)


if __name__ == "__main__":
    sys.exit(main())
