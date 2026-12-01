"""LRN2 version 2 (docs/LRN2_LEARNED_WALKER.md section 10): the learned walker of zlrn2w.py with three changes, everything else as declared there.

1. Cost-aware frontier: the unexpanded nodes are taken by  score - LAMF * log(1 + row length)  (LAMF = 0.5), in every walk (reads, select reads and training walks).
2. Gain label for the expansion head: a node is an e positive when it is unexpanded and its expansion reaches at least one node the kept set does not hold that lies
   within (rounds left - 1) hops of a gold the kept set does not hold (0 hops: the gold itself). The declared label (within the rounds left of such a gold) marks a node even
   when every useful node it reaches is already held. The loss, the oracle's frontier (positives first) and the oracle's forced keep read this label as they read ye.
3. Select: 128 fixed questions per set (was 48), so the best epoch is picked on a less noisy macro.

A row may start from a version-1 model of its own family and arm (--init model.pt); its record names the file and its sha. Rows write to outputs/lrn2/v2/<family>/in/<arm>_s<seed>/.

    python -E -B outputs/mp_unified/zlrn2v.py selftest
    python -E -B outputs/mp_unified/zlrn2v.py train --family wm|wg --arm A --seed S [--init PATH] [--device cpu|cuda] [--threads T] [...]   (zlrn2w.py train's options)
    python -E -B outputs/mp_unified/zlrn2v.py report [--fold in]

Run from the workspace root.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import zlrn2w as Z  # noqa: E402

LAMF = 0.5                 # frontier cost per log(1 + row length)
GBUD = 4_000_000           # store entries a state's gain label reads at most (candidates by ascending row length; the rest count as no gain and the state as cut)
SELECT_Q2 = 128
V2_DIR = "v2"
_INIT = [None]


def module_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def frontier_v2(self, score):
    """zlrn2w.Walk.frontier with the score lowered by LAMF * log(1 + row length); the two budgets as declared."""
    cand = np.flatnonzero(self.inP & ~self.expd)
    if not cand.size:
        return cand
    rl_c = self.g.rowlen[self.ids[cand]].astype(np.float64)
    adj = np.asarray(score, dtype=np.float64)[cand] - LAMF * np.log1p(rl_c)
    o = cand[np.argsort(-adj, kind="stable")]
    rl = self.g.rowlen[self.ids[o]]
    take, budget = [], Z.EBUD
    for j, L in zip(o.tolist(), rl.tolist()):
        if len(take) >= Z.KMAX or budget <= 0:
            break
        if L == 0 or L > budget:
            continue
        take.append(j)
        budget -= L
    return np.asarray(take, dtype=np.int64)


def labels_v2(self, golds, kept_ids, depth):
    """(y, ye, cut): y = the node is a gold; ye = the gain label (module docstring, change 2) over S; cut = a label search stopped at a budget."""
    g = self.g
    m = self.ids.size
    y = np.isin(self.ids, golds)
    none = np.zeros(m, dtype=bool)
    if depth <= 0:
        return y, none, False
    missing = np.setdiff1d(golds, kept_ids)
    if not missing.size:
        return y, none, False
    if getattr(g, "held", None) is None:
        g.held = np.zeros(g.n, dtype=bool)
    kept_ids = np.asarray(kept_ids, dtype=np.int64)
    touched, cut = g.to_golds(missing, depth - 1)
    g.held[kept_ids] = True
    try:
        cand = np.flatnonzero(~self.expd)
        rl = g.rowlen[self.ids[cand]]
        ok = (rl > 0) & (rl <= Z.EBUD)
        cand, rl = cand[ok], rl[ok]
        o = np.argsort(rl, kind="stable")
        cs = np.cumsum(rl[o])
        if cs.size and cs[-1] > GBUD:
            cut = True
            o = o[cs <= GBUD]
        cand = cand[o]
        gain = np.zeros(cand.size, dtype=np.int64)
        fid = self.ids[cand]
        for ip, col in g.stores:
            if ip is None or not fid.size:
                continue
            s = np.asarray(ip[fid], dtype=np.int64)
            ln = np.asarray(ip[fid + 1], dtype=np.int64) - s
            tot = int(ln.sum())
            if not tot:
                continue
            ent = np.repeat(s - (np.cumsum(ln) - ln), ln) + np.arange(tot, dtype=np.int64)
            child = np.asarray(col[ent], dtype=np.int64)
            own = np.repeat(np.arange(fid.size), ln)
            use = (child != fid[own]) & ~g.held[child] & (g.dist[child] <= depth - 1)
            gain += np.bincount(own[use], minlength=fid.size)
        ye = none.copy()
        ye[cand[gain > 0]] = True
    finally:
        g.held[kept_ids] = False
        g.dist[touched] = 255
    return y, ye, bool(cut)


class WNetInit(Z.WNet):
    """zlrn2w.WNet that starts from --init's weights when given (a checkpoint, when the row has one, replaces them afterwards as in zlrn2w)."""

    def __init__(self, layers):
        super().__init__(layers)
        if _INIT[0] is not None:
            self.load_state_dict(torch.load(_INIT[0], map_location="cpu"))


_ORIG = {}


def install():
    """Switch zlrn2w to version 2 in this process."""
    if _ORIG:
        return
    _ORIG.update({"frontier": Z.Walk.frontier, "labels": Z.Walk.labels, "SELECT_Q": Z.SELECT_Q, "WNet": Z.WNet})
    Z.Walk.frontier = frontier_v2
    Z.Walk.labels = labels_v2
    Z.SELECT_Q = SELECT_Q2
    Z.WNet = WNetInit


def uninstall():
    if not _ORIG:
        return
    Z.Walk.frontier, Z.Walk.labels, Z.SELECT_Q, Z.WNet = _ORIG["frontier"], _ORIG["labels"], _ORIG["SELECT_Q"], _ORIG["WNet"]
    _ORIG.clear()


def cmd_train(a):
    install()
    _INIT[0] = a.init or None
    if not a.out:
        a.out = str(Z.OUT / V2_DIR / a.family / a.fold / f"{a.arm}_s{a.seed}")
    rc = Z.cmd_train(a)
    rp = Path(a.out) / "record.json"
    rec = json.loads(rp.read_text(encoding="utf-8"))
    rec["v2"] = {"module": module_sha(), "LAMF": LAMF, "GBUD": GBUD, "SELECT_Q": SELECT_Q2, "init": a.init or None,
                 "init_sha256": (Z.sha_file(a.init) if a.init else None), "doc_section": 10}
    rp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rc


def cmd_report(a):
    Z.OUT = Z.OUT / V2_DIR
    return Z.cmd_report(a)


def cmd_selftest(a=None):
    import shutil
    import tempfile
    ok = [0]

    def check(c, msg):
        if not c:
            Z.stop(f"selftest v2: {msg}")
        ok[0] += 1

    saved = (Z.OUT, Z.N0, Z.ROUNDS, Z.KMAX, Z.EBUD, Z.BR, Z.BE)
    global GBUD
    gb0 = GBUD
    tmp = Path(tempfile.mkdtemp(prefix="zlrn2v_", dir=str(Z.ROOT / "outputs")))
    try:
        Z.OUT, Z.N0, Z.ROUNDS, Z.KMAX, Z.EBUD, Z.BR, Z.BE = tmp, 6, 3, 2, 5, 2, 1
        Z._toy(tmp)
        install()
        g = Z.Graph("toy")
        qs = Z.QSet("toy", "train")
        W = Z.Walk(g, qs.qvec[0], qs.dense[0])
        # the cost-aware frontier: as zlrn2w's on the declared case (5 passed over, then 0 and 1)
        F = W.frontier(np.asarray([5.0, 4.0, 1.0, 0.0, 0.0, 9.0]))
        check(F.tolist() == [0, 1], f"frontier {F.tolist()}")
        W.expand(F, 1)
        # the gain label after round 1 (S = 0..5, 10, 11; 0 and 1 expanded), golds 20, 25, depth 2: only 10 reaches a useful node not held (20 at 0 hops, 21 at 1);
        # 0 lies within 2 hops of 20 (zlrn2w's ye) but is expanded and everything it reaches (10) is held; 5's row (7) is over EBUD; 2 reaches 12, no gold within 1 hop
        y, ye, cut = W.labels(qs.golds(0), W.ids, 2)
        check(not y.any() and ye.tolist() == [False] * 6 + [True, False] and not cut, f"gain labels {ye.tolist()}")
        _y1, ye1, _c1 = _ORIG["labels"](W, qs.golds(0), W.ids, 2)
        check(ye1.tolist() == [True, False, False, False, False, False, True, False], "the declared label marks the expanded 0 as well")
        check((g.dist == 255).all() and not g.held.any(), "the label search leaves its scratch clean")
        # depth 1: a useful node must be a gold itself: 10 reaches 20
        _y, ye_d1, _c = W.labels(qs.golds(0), W.ids, 1)
        check(ye_d1.tolist() == [False] * 6 + [True, False], f"depth 1 {ye_d1.tolist()}")
        # a held gold is not a gain: with 20 and 25 in the kept set nothing is missing
        _y, ye_h, _c = W.labels(qs.golds(0), np.concatenate([W.ids, [20, 25]]), 2)
        check(not ye_h.any(), "nothing to gain when every gold is held")
        # the gain budget: a state over GBUD marks itself cut and keeps the short rows
        GBUD = 1
        _y, ye_b, cut_b = W.labels(qs.golds(0), W.ids, 2)
        check(cut_b and not ye_b.any(), "a gain label over its budget is cut")
        GBUD = gb0
        # the cost changes the order: 0 (row 1) at 1.0 against 10 (row 2) at 1.2: 1.0 - 0.5 log 2 = 0.653 > 1.2 - 0.5 log 3 = 0.651
        W2 = Z.Walk(g, qs.qvec[0], qs.dense[0])
        W2.expand(np.asarray([1]), 1)
        W2.inP[:] = True
        Z.KMAX = 1
        sc = np.zeros(W2.ids.size)
        sc[0], sc[np.flatnonzero(W2.ids == 11)[0]] = 1.0, 1.2
        rl11 = int(g.rowlen[11])
        F2 = W2.frontier(sc)
        check(rl11 == 0 and F2.tolist() == [0], f"a node without entries is never taken {F2.tolist()}")
        W3 = Z.Walk(g, qs.qvec[0], np.asarray([0, 10, 2, 3, 4, 5], dtype=np.int32))
        sc3 = np.asarray([1.0, 1.2, 0, 0, 0, 0])
        check(W3.frontier(sc3).tolist() == [0] and _ORIG["frontier"](W3, sc3).tolist() == [1], "the cost turns the order (zlrn2w's frontier takes 10)")
        Z.KMAX = 2
        # rollouts and gradients for both families under version 2 (the oracle reads the gain label)
        torch.manual_seed(0)
        gv = torch.zeros(Z.D.DG)
        for fam, layers in (("wm", 0), ("wg", 2)):
            net = Z.WNet(layers)
            order, ids, states, stt = Z.rollout(net, g, qs.qvec[0], qs.dense[0], gv, fam, "true", golds=qs.golds(0), oracle=True, record=True)
            check(len(states) == Z.ROUNDS + 1 and np.isin([20, 25], ids).all(), f"{fam}: the oracle rollout under the gain label finds both golds ({sorted(ids.tolist())})")
            loss = sum(x for st in states for x in Z.state_loss(net, st, gv, st["t"] < Z.ROUNDS) if x is not None)
            loss.backward()
            check(all(p.grad is not None for p in net.parameters()), f"{fam}: every weight has a gradient")
        # training end to end from an --init file: the first weights are the file's; the record names it
        sets0, gv0, ck0 = Z.D.SETS, Z.D.graph_vectors, Z.CK_EVERY
        try:
            Z.D.SETS, Z.CK_EVERY = ("toy",), 1
            Z.D.graph_vectors = lambda ts, root=None: {"toy": np.zeros(Z.D.DG, dtype=np.float32)}
            torch.manual_seed(7)
            base = _ORIG["WNet"](2)
            ip = tmp / "init.pt"
            torch.save(base.state_dict(), ip)
            _INIT[0] = str(ip)
            netc = Z.WNet(2)
            check(all(torch.equal(netc.state_dict()[k], base.state_dict()[k]) for k in base.state_dict()), "--init: the net starts from the file")
            _INIT[0] = None
            ns = argparse.Namespace(family="wg", arm="true", seed=0, fold="in", threads=1, epochs=2, qepoch=24, sets="", read_limit=None, out=str(tmp / "runV"), init=str(ip),
                                    device="cpu")
            cmd_train(ns)
            rv = json.loads((tmp / "runV" / "record.json").read_text(encoding="utf-8"))
            check(rv["v2"]["init"] == str(ip) and rv["v2"]["LAMF"] == LAMF and len(rv["history"]) == 2 and (tmp / "runV" / "read_toy.npz").exists(), f"the v2 record {rv.get('v2')}")
        finally:
            Z.D.SETS, Z.D.graph_vectors, Z.CK_EVERY = sets0, gv0, ck0
            _INIT[0] = None
        uninstall()
        check(Z.Walk.frontier is not frontier_v2 and Z.Walk.labels is not labels_v2 and Z.WNet is not WNetInit and Z.SELECT_Q == 48, "uninstall restores zlrn2w")
    finally:
        uninstall()
        GBUD = gb0
        Z.OUT, Z.N0, Z.ROUNDS, Z.KMAX, Z.EBUD, Z.BR, Z.BE = saved
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"zlrn2v selftest PASS ({ok[0]} checks); module {module_sha()}; zlrn2w {Z.module_sha()}")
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
    p.add_argument("--epochs", type=int, default=Z.EPOCHS)
    p.add_argument("--qepoch", type=int, default=Z.Q_EPOCH)
    p.add_argument("--sets", default="")
    p.add_argument("--read-limit", type=int, default=None)
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--init", default="")
    p = sub.add_parser("report")
    p.add_argument("--fold", default="in")
    a = ap.parse_args(argv)
    return {"selftest": cmd_selftest, "train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
