"""UNI4 (docs/UNI4_WALK_PLUS_PPR_POOLS.md): the walk's pool (UNI1's `bfh3fu`) joined with the top of a truncated personalised PageRank from the dense seeds, one function of the question and the graph for all ten datasets.

UNI3 found PPR pools and the walk's pool win on different graphs. A union cannot lose a gold the walk holds, so UNI4 measures what the extras cost (nodes) and buy (question-level ALL):
the pool of a variant = the walk's pool (dense top 200 + the three-hop budget-following expansion, UNI1's cell) plus the first K nodes of the PPR order (UNI3's `dA` setting: 3 steps, alpha 0.15).
`hM` adds the first M nodes of the PPR order (M = 100, 200, 350, 700, 2000); `fill` adds the fewest first nodes that bring the pool to UNI3's 2,100 distinct nodes (none when the walk already holds 2,100).
The walk's pool is never built as a set: the engine's own grading (zpl3g.grade3) answers "how many of these nodes are in the pool" and "how large is the pool", and the union follows by counting.
Nothing here names a dataset; every constant is the same on all ten. Imports zbrg1.py, zdrp1.py, zpl2g.py, zpl3g.py, zpl5g.py, zuni1.py and zuni3.py (none edited).

    python -E -P -B outputs/mp_unified/zuni4.py selftest
    python -E -P -B outputs/mp_unified/zuni4.py screen --ds D | --kb K [--chunks N] [--shard I/K] [--only VARIANT] [--host]     # N = 0 with --only: every chunk outside the development ones
    python -E -P -B outputs/mp_unified/zuni4.py read   --ds D | --kb K
    python -E -P -B outputs/mp_unified/zuni4.py choose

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
import time  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import zbrg1 as B  # noqa: E402
import zdrp1 as D1  # noqa: E402
import zgst1 as G  # noqa: E402
import zpl2g as P2  # noqa: E402
import zpl3g as Z3  # noqa: E402
import zpl5g as Z5  # noqa: E402
import zuni1 as U1  # noqa: E402
import zuni3 as U3  # noqa: E402

DOC = "docs/UNI4_WALK_PLUS_PPR_POOLS.md"
OUT = ROOT / "outputs" / "uni4"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS, KBS, DEV = U1.SETS, U1.KBS, U1.DEV
SEEDS = U1.SEEDS
CELL = U1.CELLS[U1.SHORT.index("bfh3fu")]       # the walk's pool: UNI1's declared choice
STEPS, ALPHA = 3, 0.15                          # UNI3's `dA`
N_POOL = U3.N_POOL
# name, extras: a number M = the first M nodes of the PPR order, "fill" = the fewest that bring the pool to N_POOL nodes, None = the walk alone
VARIANTS = (("base", None), ("h100", 100), ("h200", 200), ("h350", 350), ("h700", 700), ("h2000", 2000), ("fill", "fill"))
VN = tuple(v[0] for v in VARIANTS)
EXTRA = dict(VARIANTS)
CHAIN = tuple(v[0] for v in VARIANTS if isinstance(v[1], int))      # the fixed-M variants, in increasing M


def member(plan, st, x):
    """(nodes of x in the walk's pool, the pool's size) from the engine's own grading; x = any node ids."""
    P = np.zeros(1, dtype=np.int16)
    S = np.zeros(1, dtype=np.int32)
    Z3.grade3(plan, st, np.unique(np.asarray(x, dtype=np.int64)), P, S)
    return int(P[0]), int(S[0])


def hybrid(plan, st, g, order, k, base):
    """(golds, size) of the walk's pool joined with order[:k]. g = the question's unique golds; base = (golds, size) of the walk's pool alone; order = distinct nodes."""
    p0, s0 = base
    x = np.asarray(order[:k], dtype=np.int64)
    ov, _ = member(plan, st, x)
    gm = g[np.isin(g, x)]
    both, _ = member(plan, st, gm)
    return p0 + int(gm.size) - both, s0 + int(x.size) - ov


def fill_k(plan, st, order, s0, n=N_POOL):
    """The fewest first nodes of the order that bring the joined pool to n distinct nodes (0 when the walk holds n already; every scored node when the order is too short)."""
    if s0 >= n:
        return 0
    hi = min(n, int(order.size))

    def size(k):
        return s0 + k - member(plan, st, order[:k])[0]
    if size(hi) < n:
        return hi
    lo = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if size(mid) >= n:
            hi = mid
        else:
            lo = mid
    return hi


def eval_range(op, d, plan, fams, plen, lo, hi, names):
    """Per question: golds and, for the walk alone and every wanted variant, the golds in the pool and the pool size. Returns (Q, names, questions whose PPR search was cut)."""
    want = [v for v in VARIANTS if v[0] in names or v[0] == "base"]
    rows, cuts = [], 0
    for q, st, _seeds, _qv in B.states(op, d, plan, lo, hi):
        g = np.unique(np.asarray(d.golds[q], dtype=np.int64))
        base = member(plan, st, g)
        dn = np.asarray(d.dense[q], dtype=np.int64)
        layers, cut = U3.expand(dn[:SEEDS], fams, plen)
        cuts += int(cut)
        u, s = U3.scores(layers, STEPS, ALPHA)
        order = U3.ranked(u, s)
        ps, ss = [], []
        for nm, ex in want:
            if ex is None:
                p, sz = base
            else:
                k = fill_k(plan, st, order, base[1]) if ex == "fill" else int(ex)
                p, sz = hybrid(plan, st, g, order, k, base)
            ps.append(int(p))
            ss.append(int(sz))
        rows.append([q, int(g.size)] + ps + ss)
    return np.asarray(rows, dtype=np.int64), [v[0] for v in want], cuts


def g_h1(Q, order):
    """G-H1: a joined pool holds at least the walk's golds and nodes and at most the walk's nodes plus its M; the fixed-M variants are non-decreasing in M in golds and nodes; `fill` has at most max(walk, N_POOL) nodes."""
    n = len(order)
    ix = {nm: k for k, nm in enumerate(order)}
    pb, sb = Q[:, 2 + ix["base"]], Q[:, 2 + n + ix["base"]]
    bad = []
    for nm in order:
        if nm == "base":
            continue
        p, s = Q[:, 2 + ix[nm]], Q[:, 2 + n + ix[nm]]
        top = EXTRA[nm]
        if np.any(p < pb) or np.any(s < sb) or (isinstance(top, int) and np.any(s > sb + top)) or (top == "fill" and np.any(s > np.maximum(sb, N_POOL))):
            bad.append(nm)
    prev = None
    for nm in CHAIN:
        if nm not in ix:
            continue
        p, s = Q[:, 2 + ix[nm]], Q[:, 2 + n + ix[nm]]
        if prev is not None and (np.any(p < prev[0]) or np.any(s < prev[1])) and nm not in bad:
            bad.append(nm)
        prev = (p, s)
    return bad


def cmd_screen(a):
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    for x in U1.D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    h1, h2 = Z5.REG3["FULL"]
    pool_f = sorted(set(h1) | set(h2))
    fams = [d.fams[f] for f in pool_f]
    plen = G.store_lengths(d, pool_f)
    plan = Z5.Plan5([CELL])
    names = [a.only] if a.only else list(VN[1:])
    if any(n not in VN[1:] for n in names):
        stop(f"unknown variant {names}")
    npos = nch if int(a.chunks) == 0 else min(int(a.chunks), nch)
    pos_list = list(range(DEV, nch)) if (a.only and int(a.chunks) == 0) else list(range(npos))
    shard = U1.parse_shard(getattr(a, "shard", None))
    pos_list = [p for p in pos_list if p % shard[1] == shard[0]]
    outd = OUT / name
    outd.mkdir(parents=True, exist_ok=True)
    tag = "dev" if not a.only else a.only
    gate_p = outd / f"gate_{tag}_{shard[0]}of{shard[1]}.json"
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI4 gates", "declared_in": DOC, "set": name, "variants": ["base"] + names, "cell": CELL, "n_pool": N_POOL, "steps": STEPS, "alpha": ALPHA, "seeds": SEEDS, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_{tag}_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, od, cuts = eval_range(op, d, plan, fams, plen, lo, hi, names)
        bad, bad1 = U1.g_u0(Q, od), g_h1(Q, od)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0": bad, "G-H1": bad1, "cut_questions": int(cuts), "seconds": round(time.time() - t1, 1)}
        done = len(gates["chunks"]) == len(pos_list)
        failed = any(v["G-U0"] or v["G-H1"] for v in gates["chunks"].values())
        gates["verdict"] = "FAIL" if failed else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad or bad1:
            stop(f"{name}: chunk {c}: G-U0 failed for {bad}, G-H1 for {bad1}")
        U1.atomic_savez(path, quest=Q, qcols=np.asarray(U1.qcols(od)), variants=np.asarray(od), pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}): G-U0 and G-H1 PASS, {Q.shape[0]} questions, {cuts} cut, {time.time() - t1:.0f} s; {len(gates['chunks'])}/{len(pos_list)} chunks")
    return 0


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


def w1_check(name, data):
    """G-W1: the walk-alone column recomputed here equals UNI1's recorded `bfh3fu` (golds and nodes) on every question that both hold."""
    ref = U1.load_screen(name).get("bfh3fu")
    if ref is None or "base" not in data:
        return {"questions": 0, "equal": False}
    q1, _ng1, p1, s1, _pos1 = ref
    q4, _ng4, p4, s4, _pos4 = data["base"]
    i1 = {int(q): k for k, q in enumerate(q1)}
    common = [(i1[int(q)], k) for k, q in enumerate(q4) if int(q) in i1]
    if not common:
        return {"questions": 0, "equal": False}
    a, b = np.asarray([x[0] for x in common]), np.asarray([x[1] for x in common])
    return {"questions": int(len(common)), "equal": bool(np.array_equal(p1[a], p4[b]) and np.array_equal(s1[a], s4[b]))}


def cmd_read(a):
    name = a.ds or a.kb
    data = load_screen(name)
    if not data:
        stop(f"{name}: no screen files")
    rec = {"stage": "UNI4 read", "declared_in": DOC, "set": name, "utc": utc(), "G-W1": w1_check(name, data), "variants": {}}
    for v in VN:
        if v in data:
            rec["variants"][v] = {"dev": U1.summarize(data[v], lambda x: x < DEV), "heldout": U1.summarize(data[v], lambda x: x >= DEV), "all": U1.summarize(data[v], lambda x: x >= 0)}
    wjson(OUT / f"read_{name}.json", rec)
    log(f"{name}: G-W1 {rec['G-W1']}")
    for v, r in rec["variants"].items():
        dv, ho = r["dev"], r["heldout"]
        log(f"{name}: {v}: dev " + (f"{100 * dv['ALL']:.1f} @{dv['mean_nodes']:.0f}" if dv else "-") + "; held-out " + (f"{100 * ho['ALL']:.1f} @{ho['mean_nodes']:.0f} ({ho['questions']} q)" if ho else "-"))
    return 0


def cmd_choose(_a):
    table, g3, w1 = {}, {}, {}
    for s in SETS:
        p = OUT / f"read_{s}.json"
        if not p.is_file():
            stop(f"{s}: no read file")
        rec = rjson(p)
        table[s] = {v: r["dev"] for v, r in rec["variants"].items() if r.get("dev")}
        w1[s] = bool(rec["G-W1"]["equal"] and rec["G-W1"]["questions"] > 0)
        a4, a1 = U3.dev_ids(OUT / s, "scr_dev_c*.npz"), U3.dev_ids(ROOT / "outputs" / "uni1" / s, "scr_dev_c*.npz")
        g3[s] = bool(a4.size and a4.size == a1.size and np.array_equal(a4, a1))
    if not all(g3.values()):
        stop(f"G-V3 failed (the development questions of UNI4 and UNI1 differ): {g3}")
    if not all(w1.values()):
        stop(f"G-W1 failed (the recomputed walk differs from UNI1's bfh3fu): {w1}")
    v, rows = U3.choose_rule(table, VN)
    ref3 = rjson(ROOT / "outputs" / "uni3" / "choice.json") if (ROOT / "outputs" / "uni3" / "choice.json").is_file() else None
    wjson(OUT / "choice.json", {"stage": "UNI4 choice", "declared_in": DOC, "utc": utc(), "choice": v, "variants": rows, "dev": table, "G-V3": g3, "G-W1": w1, "uni3_choice": (ref3 or {}).get("choice")})
    for k, r in rows.items():
        log(f"{k}: eligible {r['eligible']}, macro ALL {100 * r['macro_ALL']:.2f}, macro nodes {r['macro_nodes']:.0f}, max nodes {r['max_nodes']:.0f}, min ALL {100 * r['min_ALL']:.1f}, at 0.95 on {r['at_floor']}")
    log(f"choice: {v}")
    return 0


def cmd_selftest(_a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)

    plan = Z5.Plan5([CELL])
    (wkey,) = list(plan.walks)
    (ln,) = list(plan.walks[wkey]["G"])
    bs = int(plan.walks[wkey]["G"][ln][1][0])
    check(bs == 200 and not plan.walks[wkey]["K"], "the walk's cell is a union cell on the dense top 200")
    check(len(VN) == 7 and len(set(VN)) == 7 and VN[0] == "base", "seven distinct names, the first is the walk alone")
    check(not any(s in " ".join(VN) for s in SETS), "no variant names a set")
    check(CHAIN == ("h100", "h200", "h350", "h700", "h2000"), "the fixed-M chain is in increasing M")
    rng = np.random.default_rng(7)
    n_nodes = 6000
    sizes_ok, hyb_ok, fill_ok, rows_ok = True, True, True, True
    for trial in range(40):
        lst = rng.permutation(n_nodes)[:int(rng.integers(150, 600))]
        exp = np.unique(rng.integers(0, n_nodes, size=int(rng.integers(0, 3000))))
        st = types.SimpleNamespace(L={ln: P2.Lst(np.asarray(lst, dtype=np.int64))}, W={wkey: types.SimpleNamespace(exp=np.asarray(exp, dtype=np.int64))})
        pool = set(lst[:bs].tolist()) | set(exp.tolist())
        order = rng.permutation(n_nodes)[:int(rng.integers(50, 4000))].astype(np.int64)
        g = np.unique(rng.integers(0, n_nodes, size=int(rng.integers(1, 9))))
        x = rng.integers(0, n_nodes, size=int(rng.integers(0, 500)))
        got = member(plan, st, x)
        sizes_ok = sizes_ok and got[0] == len(set(np.unique(x).tolist()) & pool) and got[1] == len(pool)
        base = member(plan, st, g)
        for k in (0, 1, 100, 350, 2000, 5000):
            pg, sz = hybrid(plan, st, g, order, k, base)
            un = pool | set(order[:k].tolist())
            hyb_ok = hyb_ok and sz == len(un) and pg == len(set(g.tolist()) & un)
        k = fill_k(plan, st, order, base[1])
        if base[1] >= N_POOL:
            fill_ok = fill_ok and k == 0
        else:
            un = pool | set(order[:k].tolist())
            cur, ref_k = set(pool), int(order.size)
            for j, v in enumerate(order.tolist(), 1):
                cur.add(v)
                if len(cur) >= N_POOL:
                    ref_k = j
                    break
            fill_ok = fill_ok and k == ref_k and (len(un) == N_POOL or k == order.size)
        rows_ok = rows_ok and base[1] == len(pool) and base[0] == len(set(g.tolist()) & pool)
    check(sizes_ok, "member() equals a brute-force set count of x in the pool and the pool's size (40 random pools)")
    check(rows_ok, "the walk alone: golds in the pool and the pool's size equal the brute-force set")
    check(hyb_ok, "hybrid() equals the brute-force union (golds and nodes) for k = 0, 1, 100, 350, 2000, 5000 on 40 random pools")
    check(fill_ok, "fill_k() is the fewest first nodes that reach N_POOL distinct nodes (brute force), 0 when the walk holds N_POOL, every scored node when the order is short")
    od = list(VN)
    Q = np.zeros((2, 2 + 2 * len(od)), dtype=np.int64)
    Q[:, 1] = 3
    for k, nm in enumerate(od):
        top = EXTRA[nm]
        Q[:, 2 + k] = [2, 3] if nm != "base" else [1, 2]
        Q[:, 2 + len(od) + k] = np.array([1000, 1500]) + (0 if nm == "base" else (top if isinstance(top, int) else 100))
    check(g_h1(Q, od) == [], "g_h1 passes a consistent table")
    Q2 = Q.copy()
    Q2[0, 2 + 2] = 0
    check("h200" in g_h1(Q2, od), "g_h1 flags a joined pool with fewer golds than the walk")
    Q3 = Q.copy()
    Q3[0, 2 + len(od) + 1] = 1000 + 101
    check("h100" in g_h1(Q3, od), "g_h1 flags a joined pool larger than the walk plus M")
    Q4 = Q.copy()
    Q4[:, 2 + 3] = [1, 1]
    check(any(x in g_h1(Q4, od) for x in ("h350", "h200")), "g_h1 flags a chain that decreases in golds")

    def tab(spec):
        return {s: {v: {"ALL": a, "mean_nodes": nn} for v, (a, nn) in spec.items()} for s in SETS}
    c1, _ = U3.choose_rule(tab({"base": (0.8, 2000.0), "h100": (0.85, 2400.0), "h200": (0.85, 2400.0)}), VN)
    check(c1 == "h100", "choice: a tie on ALL and on the pool goes to the earlier variant")
    t2 = tab({"base": (0.8, 2000.0), "h2000": (0.99, 2000.0)})
    t2[SETS[0]]["h2000"]["mean_nodes"] = 2600.0
    c2, r2 = U3.choose_rule(t2, VN)
    check(c2 == "base" and not r2["h2000"]["eligible"], "choice: a set over 2,500 nodes makes a variant ineligible however high its ALL")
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
