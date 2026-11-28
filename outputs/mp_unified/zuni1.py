"""UNI1 (docs/UNI1_UNIVERSAL_CELL_AND_REACH.md): one walk configuration for all ten datasets, chosen on pooled development chunks and read on the others, and the share of golds no walk can reach.

Imports zbrg1.py, zbrg9.py (frozen; not edited) and the pool engine (zpl3g, zpl5g). No cell, store, budget or rule is keyed by the dataset's name: every variant is one cell string run on every dataset, over the
same stores (structural + ner; the knn store is empty, as in DRP1's `both` arm) from the dense-only first stage (top 5 as seeds, top 200 as the head). The length rule (L = 50, H = 3) is an option of a variant.
Nothing is fitted; the only choice is among the 16 variants by the rule of section 4 of the page, made once over the ten sets.

    python -E -P -B outputs/mp_unified/zuni1.py selftest
    python -E -P -B outputs/mp_unified/zuni1.py screen --ds D | --kb K [--chunks N] [--shard I/K] [--only VARIANT] [--smoke M] [--host]     # N = 0: every chunk; default 3 (development)
    python -E -P -B outputs/mp_unified/zuni1.py reach  --ds D | --kb K [--chunks N] [--shard I/K] [--host]
    python -E -P -B outputs/mp_unified/zuni1.py read   --ds D | --kb K        # outputs/uni1/read_<set>.json
    python -E -P -B outputs/mp_unified/zuni1.py choose                         # the one variant, from the ten read files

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

import numpy as np  # noqa: E402
import zbrg1 as B  # noqa: E402
import zbrg9 as Z9  # noqa: E402
import zdrp1 as D1  # noqa: E402
import zdrp2 as D2  # noqa: E402
import zpl2g as P2  # noqa: E402
import zpl3g as Z3  # noqa: E402
import zpl5g as Z5  # noqa: E402

DOC = "docs/UNI1_UNIVERSAL_CELL_AND_REACH.md"
OUT = ROOT / "outputs" / "uni1"
log, stop, rjson, wjson, utc = P2.log, P2.stop, P2.rjson, P2.wjson, P2.utc
SETS = ("2wiki", "hotpotqa", "metaqa", "multihoprag", "musique", "squad", "webqsp", "prime", "mag", "amazon")
KBS = ("prime", "mag", "amazon")
DEV = 3                      # chunks at positions 0..2 of a set's seeded order: the development part; the others are read once
HEAD = 200
SEEDS = 5
HOPS_REACH = 5               # the columns of a reach file (hop distances 0 to 5)
REACH_DEFAULT = 3            # Amendment 2: the depth a reach run searches by default (the five-hop search did not finish a chunk of 128 questions in 28 minutes on three sets)
RL = (50, 3)                 # the length rule of BRG10's common pair: a row of at most 50 entries whole, a longer one cut at 3
POOL_MAX = 2500
FLOOR = 0.95
# the eight cells: first stage dense_top200, stores structural + ner (FULL; knn empty), visited budget 2,000; per-row-cap walks and budget-following walks, two and three hops
CELLS = ("dense_top200+FULL:h2_c25~cs-vr", "dense_top200+FULL:h3_c25_v2000~cs-vr", "dense_top200+FULL:h2_c100_v2000~cs-vr",
         "dense_top200+FULL:h2_bf_v2000~cs-vr", "dense_top200+FULL:h2_bf_v2000~cs-vr-rr", "dense_top200+FULL:h2_bf_v2000~cs-fu",
         "dense_top200+FULL:h3_bf_v2000~cs-vr", "dense_top200+FULL:h3_bf_v2000~cs-fu")
SHORT = ("c25h2", "c25h3", "c100h2", "bfh2vr", "bfh2rr", "bfh2fu", "bfh3vr", "bfh3fu")
WIDE_BASE = "rrf1000_b800"       # Amendment 1: the first stage's head 800 deep instead of 200 (the dense-only arm's fused list: the SPLADE list is the dense list)
VARIANTS = tuple((s, c, False) for s, c in zip(SHORT, CELLS)) + tuple((s + "_rl", c, True) for s, c in zip(SHORT, CELLS))
VARIANTS = VARIANTS + tuple((n + "_w800", c.replace("dense_top200", WIDE_BASE, 1), rl) for n, c, rl in VARIANTS)
VN = tuple(v[0] for v in VARIANTS)
BASE16 = VN[:16]


def qcols(names):
    return ("q", "ng") + tuple(f"p{i}" for i in range(len(names))) + tuple(f"s{i}" for i in range(len(names)))


def parse_shard(txt):
    if not txt:
        return 0, 1
    i, k = txt.split("/")
    i, k = int(i), int(k)
    if not (0 <= i < k):
        stop(f"bad shard {txt}")
    return i, k


def positions(npos, shard):
    i, k = shard
    return [p for p in range(npos) if p % k == i]


def eval_range(op, d, lo, hi, names, limit=None):
    """Per question: golds, and for every wanted variant the golds in the pool and the pool size. Two passes (plain cells, then the same cells under the length rule), each with one plan."""
    want = [v for v in VARIANTS if v[0] in names]
    cols = {}
    for rl in (False, True):
        vs = [v for v in want if v[2] == rl]
        if not vs:
            continue
        plan = Z5.Plan5([v[1] for v in vs])
        ctx = Z9.Rule(*RL) if rl else None
        if ctx is not None:
            ctx.__enter__()
        try:
            rows = []
            for q, st, _seeds, _qv in B.states(op, d, plan, lo, hi, limit):
                P = np.zeros(len(vs), dtype=np.int16)
                S = np.zeros(len(vs), dtype=np.int32)
                Z3.grade3(plan, st, d.golds[q], P, S)
                rows.append((q, int(np.unique(d.golds[q]).size), P.copy(), S.copy()))
        finally:
            if ctx is not None:
                ctx.__exit__()
        cols[rl] = (vs, rows)
    first = next(iter(cols.values()))[1]
    nq = len(first)
    Q = np.zeros((nq, 2 + 2 * len(want)), dtype=np.int64)
    order = [v[0] for v in want]
    for rl, (vs, rows) in cols.items():
        if len(rows) != nq or any(rows[i][0] != first[i][0] for i in range(nq)):
            raise RuntimeError("a pass did not give the same questions")
        for j, v in enumerate(vs):
            k = order.index(v[0])
            for i, r in enumerate(rows):
                Q[i, 0], Q[i, 1] = r[0], r[1]
                Q[i, 2 + k], Q[i, 2 + len(want) + k] = r[2][j], r[3][j]
    return Q, order


def atomic_savez(path, **arrs):
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez(f, **arrs)
    os.replace(tmp, path)


def g_u0(Q, order):
    """G-U0: golds in the pool never exceed the question's golds, and every pool is non-empty."""
    n = len(order)
    ng = Q[:, 1]
    bad = []
    for k in range(n):
        if np.any(Q[:, 2 + k] > ng) or np.any(Q[:, 2 + k] < 0) or np.any(Q[:, 2 + n + k] <= 0):
            bad.append(order[k])
    return bad


def shard_args(a):
    return parse_shard(getattr(a, "shard", None))


def cmd_screen(a):
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    for x in D2.arm_fails(src, d, "both"):
        stop(f"G-D1 failed: {x}")
    if a.only == "w800":
        names = [n for n in VN if n.endswith("_w800")]
    else:
        names = [a.only] if a.only else list(BASE16)
    if any(n not in VN for n in names):
        stop(f"unknown variant {names}")
    npos = nch if int(a.chunks) == 0 else min(int(a.chunks), nch)
    if a.only and int(a.chunks) == 0:
        pos_list = [p for p in range(DEV, nch)]          # a single variant is read on the part the choice did not see
    else:
        pos_list = list(range(npos))
    shard = shard_args(a)
    pos_list = [p for p in pos_list if p % shard[1] == shard[0]]
    t0 = time.time()
    if a.smoke:
        lo, hi = crange(order[0], src.nq)
        Q, od = eval_range(op, d, lo, hi, names, limit=int(a.smoke))
        Q2, _ = eval_range(op, d, lo, hi, names, limit=int(a.smoke))
        same = bool(np.array_equal(Q, Q2))
        bad = g_u0(Q, od)
        n = len(od)
        print(f"smoke {name}: {Q.shape[0]} questions, repeat identical {same}, G-U0 bad {bad}; ALL "
              + str({od[k]: round(float((Q[:, 2 + k] == Q[:, 1]).mean()), 3) for k in range(n)}) + "; nodes " + str({od[k]: round(float(Q[:, 2 + n + k].mean())) for k in range(n)}) + f"; {time.time() - t0:.1f} s")
        return 0 if same and not bad else 3
    outd = OUT / name
    outd.mkdir(parents=True, exist_ok=True)
    tag = "dev" if not a.only else a.only
    gate_p = outd / f"gate_{tag}_{shard[0]}of{shard[1]}.json"
    gates = rjson(gate_p) if gate_p.is_file() else {"stage": "UNI1 gates", "declared_in": DOC, "set": name, "variants": names, "shard": list(shard), "chunks": {}}
    gates["positions"] = pos_list
    for pos in pos_list:
        c = order[pos]
        path = outd / f"scr_{tag}_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        Q, od = eval_range(op, d, lo, hi, names)
        bad = g_u0(Q, od)
        gates["chunks"][str(c)] = {"position": pos, "questions": int(Q.shape[0]), "G-U0": bad, "seconds": round(time.time() - t1, 1)}
        done = len(gates["chunks"]) == len(pos_list)
        gates["verdict"] = "FAIL" if any(v["G-U0"] for v in gates["chunks"].values()) else ("PASS" if done else "RUNNING")
        gates["utc"] = utc()
        wjson(gate_p, gates)
        if bad:
            stop(f"{name}: chunk {c}: G-U0 failed for {bad}")
        atomic_savez(path, quest=Q, qcols=np.asarray(qcols(od)), variants=np.asarray(od), pos=np.asarray(pos), chunk=np.asarray(c))
        log(f"{name}: chunk {c} (position {pos}; questions {lo}-{hi}): G-U0 PASS, {Q.shape[0]} questions, {time.time() - t1:.0f} s ({P2.peak_gb()} GB); {len(gates['chunks'])}/{len(pos_list)} chunks")
    return 0


# ── reach: where the golds are, in hops from the seeds, over the structural and ner stores ──────────────────

RCOLS = ("q", "ng", "head") + tuple(f"d{h}" for h in range(HOPS_REACH + 1)) + ("dinf", "cut")


def reach_row(q, golds, dense_q, fams1, fams2, buf, hops=HOPS_REACH):
    """One question: golds (unique, sorted), those in the dense head, and for the others the count at each hop distance from the seeds (0 = a seed), then the count not reached within HOPS_REACH hops; cut = 1 when the search stopped at BFS_CAP."""
    g = np.unique(np.asarray(golds, dtype=np.int64))
    head = np.isin(g, np.asarray(dense_q[:HEAD], dtype=np.int64))
    seeds = np.asarray(dense_q[:SEEDS], dtype=np.int64)
    reached, cut = B.bfs_dist(seeds, fams1, fams2, hops, buf)
    try:
        dist = buf[g].astype(np.int64)
    finally:
        buf[reached] = 255
    row = np.zeros(len(RCOLS), dtype=np.int64)
    row[0], row[1], row[2] = q, g.size, int(head.sum())
    rest = dist[~head]
    for h in range(HOPS_REACH + 1):
        row[3 + h] = int((rest == h).sum())
    row[3 + HOPS_REACH + 1] = int((rest == 255).sum())
    row[-1] = int(bool(cut))
    return row


def reach_range(d, lo, hi, fams1, fams2, buf, hops=HOPS_REACH):
    dense = np.asarray(d.dense[lo:hi], dtype=np.int64)
    return np.asarray([reach_row(lo + j, d.golds[lo + j], dense[j], fams1, fams2, buf, hops) for j in range(hi - lo)])


def cmd_reach(a):
    name, op, src, order, crange, nch = B.load(a)
    d = D1.variant(src, "both")
    h1, h2 = Z5.REG3["FULL"]
    fams1, fams2 = [d.fams[f] for f in h1], [d.fams[f] for f in h2]
    npos = nch if int(a.chunks) == 0 else min(int(a.chunks), nch)
    shard = shard_args(a)
    outd = OUT / name
    outd.mkdir(parents=True, exist_ok=True)
    buf = np.full(d.n, 255, dtype=np.uint8)
    for pos in [p for p in range(npos) if p % shard[1] == shard[0]]:
        c = order[pos]
        path = outd / f"rch_c{c:04d}.npz"
        if path.is_file():
            continue
        lo, hi = crange(c, src.nq)
        t1 = time.time()
        R = reach_range(d, lo, hi, fams1, fams2, buf, int(a.hops))
        atomic_savez(path, rows=R, cols=np.asarray(RCOLS), pos=np.asarray(pos), chunk=np.asarray(c), maxhop=np.asarray(int(a.hops)))
        log(f"{name}: reach chunk {c} (position {pos}): {R.shape[0]} questions, {time.time() - t1:.0f} s, cut {int(R[:, -1].sum())}")
    return 0


# ── read and choose ───────────────────────────────────────────────────────────

def load_screen(name):
    """{variant: (quest rows q, p, s, pos)} over every chunk file of the set; a variant appears in dev files (all 16) and, for the chosen one, in the held-out files."""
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


def summarize(rows, sel):
    q, ng, p, s, pos = rows
    m = sel(pos)
    if not m.any():
        return None
    return {"questions": int(m.sum()), "ALL": float((p[m] == ng[m]).mean()), "golds_in_pool": float(p[m].sum() / ng[m].sum()), "mean_nodes": float(s[m].mean())}


def cmd_read(a):
    name = a.ds or a.kb
    data = load_screen(name)
    if not data:
        stop(f"{name}: no screen files")
    rec = {"stage": "UNI1 read", "declared_in": DOC, "set": name, "utc": utc(), "variants": {}}
    for v in VN:
        if v not in data:
            continue
        rec["variants"][v] = {"dev": summarize(data[v], lambda x: x < DEV), "heldout": summarize(data[v], lambda x: x >= DEV), "all": summarize(data[v], lambda x: x >= 0)}
    rch = sorted((OUT / name).glob("rch_c*.npz"))
    if rch:
        R, P, M = [], [], []
        for p in rch:
            z = np.load(p, allow_pickle=False)
            try:
                R.append(z["rows"])
                P.append(np.full(z["rows"].shape[0], int(z["pos"])))
                M.append(np.full(z["rows"].shape[0], int(z["maxhop"]) if "maxhop" in z.files else HOPS_REACH))
            finally:
                z.close()
        R, P, M = np.concatenate(R), np.concatenate(P), np.concatenate(M)

        def reach(sel):
            m = sel(P)
            x = R[m]
            if x.shape[0] == 0:
                return None
            hr = int(M[m].min())                  # the depth every selected chunk was searched to
            ng = x[:, 1].sum()
            out = {"questions": int(x.shape[0]), "golds": int(ng), "searched_hops": hr, "head": float(x[:, 2].sum() / ng), "cut_questions": int(x[:, -1].sum())}
            for H in range(0, hr + 1):
                cov = x[:, 2] + x[:, 3:4 + H].sum(axis=1)
                out[f"golds_within_{H}"] = float(cov.sum() / ng)
                out[f"complete_within_{H}"] = float((cov == x[:, 1]).mean())
            out["not_reached"] = 1.0 - out[f"golds_within_{hr}"]
            return out
        rec["reach"] = {"dev": reach(lambda x: x < DEV), "all": reach(lambda x: x >= 0)}
    wjson(OUT / f"read_{name}.json", rec)
    for v, r in rec["variants"].items():
        dv, ho = r["dev"], r["heldout"]
        log(f"{name}: {v}: dev " + (f"{100 * dv['ALL']:.1f} @{dv['mean_nodes']:.0f}" if dv else "-") + "; held-out " + (f"{100 * ho['ALL']:.1f} @{ho['mean_nodes']:.0f} ({ho['questions']} q)" if ho else "-"))
    return 0


def choose_rule(table, names=None):
    """table: {set: {variant: dev summary}}. Eligible = mean pool at most POOL_MAX on every set; the choice = the largest macro mean of ALL over the ten sets; ties: the smaller macro mean pool, then the variant's place in VN."""
    best = None
    rows = {}
    for v in (names or VN):
        if not all(table.get(s, {}).get(v) for s in SETS):
            continue
        x = [table[s][v] for s in SETS]
        ok = all(t["mean_nodes"] <= POOL_MAX for t in x)
        mall = float(np.mean([t["ALL"] for t in x]))
        mn = float(np.mean([t["mean_nodes"] for t in x]))
        rows[v] = {"eligible": ok, "macro_ALL": mall, "macro_nodes": mn, "min_ALL": float(min(t["ALL"] for t in x)), "at_floor": int(sum(t["ALL"] >= FLOOR for t in x)), "max_nodes": float(max(t["mean_nodes"] for t in x))}
        if ok:
            key = (mall, -mn, -VN.index(v))
            if best is None or key > best[0]:
                best = (key, v)
    return (best[1] if best else None), rows


def cmd_choose(a):
    table = {}
    for s in SETS:
        p = OUT / f"read_{s}.json"
        if not p.is_file():
            stop(f"{s}: no read file")
        table[s] = {v: r["dev"] for v, r in rjson(p)["variants"].items() if r.get("dev")}
    wide = getattr(a, "pool", "16") == "32"
    v, rows = choose_rule(table, VN if wide else BASE16)
    rec = {"stage": "UNI1 choice" + (" (32 variants, Amendment 1)" if wide else ""), "pool": 32 if wide else 16, "declared_in": DOC, "utc": utc(), "choice": v, "variants": rows, "dev": table}
    wjson(OUT / ("choice32.json" if wide else "choice.json"), rec)
    for k, r in rows.items():
        log(f"{k}: eligible {r['eligible']}, macro ALL {100 * r['macro_ALL']:.2f}, macro nodes {r['macro_nodes']:.0f}, max nodes {r['max_nodes']:.0f}, min ALL {100 * r['min_ALL']:.1f}, at 0.95 on {r['at_floor']}")
    log(f"choice: {v}")
    return 0


# ── self-test ─────────────────────────────────────────────────────────────────

def cmd_selftest(_a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + msg)
        ok = ok and bool(c)
    for c in CELLS:
        try:
            Z5.parse5(c)
            good = True
        except Exception:
            good = False
        check(good, f"cell parses: {c}")
    check(len(VARIANTS) == 32 and len(set(VN)) == 32 and VN[:16] == BASE16, "32 distinct variants, the first 16 as declared")
    check(all(Z5.parse5(v[1])[0] == "G" for v in VARIANTS), "every variant string parses")
    check(all("dataset" not in c and not any(s in c for s in SETS) for c in CELLS), "no cell names a dataset")
    # shards cover the positions once
    for k in (1, 2, 3, 5):
        got = sorted(sum((positions(11, (i, k)) for i in range(k)), []))
        check(got == list(range(11)), f"shards {k}: every position once")
    # the length rule restores the engine's functions after a block and after an error
    o4, o5 = Z9.Z4.capped_parts, Z9.Z5.capped_parts5
    with Z9.Rule(*RL):
        inside = Z9.Z4.capped_parts is not o4
    check(inside and Z9.Z4.capped_parts is o4 and Z9.Z5.capped_parts5 is o5, "the length rule is restored after a block")
    try:
        with Z9.Rule(*RL):
            raise ValueError("x")
    except ValueError:
        pass
    check(Z9.Z4.capped_parts is o4 and Z9.Z5.capped_parts5 is o5, "the length rule is restored after an error")

    # reach on a toy graph: a path 0-1-2-3-4-5-6-7 (both directions) in one family
    class Fam:
        def __init__(self, n, edges):
            adj = [[] for _ in range(n)]
            for u, v in edges:
                adj[u].append(v)
                adj[v].append(u)
            self.indptr = np.cumsum([0] + [len(x) for x in adj]).astype(np.int64)
            self.col = np.asarray([y for x in adj for y in x], dtype=np.int64)
    n = 9
    fam = Fam(n, [(i, i + 1) for i in range(7)])          # node 8 isolated
    buf = np.full(n, 255, dtype=np.uint8)
    dense = np.array([0, 8, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)       # head of 200 covers all; seeds = first 5
    row = reach_row(7, np.array([0, 3, 7, 8]), np.array([0, 5, 6, 7, 8]), [fam], [fam], buf)
    # head = first HEAD of dense_q = [0,5,6,7,8] -> golds 0, 7, 8 in head; 3 not: seeds 0,5,6,7,8; node 3 is at distance 3 from node 0, 2 from node 5
    check(row[2] == 3 and row[3 + 2] == 1 and row[3 + HOPS_REACH + 1] == 0, "reach: head count and hop of a non-head gold")
    check(bool((buf == 255).all()), "reach: the buffer is reset")
    row1 = reach_row(7, np.array([0, 3, 7, 8]), np.array([0, 5, 6, 7, 8]), [fam], [fam], buf, 1)
    check(row1[2] == 3 and row1[9] == 1 and row1[5] == 0, "reach: a one-hop search leaves the gold at distance 2 not reached")
    row1b = reach_row(7, np.array([0, 4]), np.array([0, 5, 6, 7, 8]), [fam], [fam], buf, 1)
    check(row1b[2] == 1 and row1b[4] == 1 and row1b[9] == 0, "reach: a one-hop search places the gold at distance 1")
    check(bool((buf == 255).all()), "reach: the buffer is reset after a shallow search")
    row2 = reach_row(1, np.array([4, 8]), np.array([0, 8, 8, 8, 8]), [fam], [fam], buf)
    check(row2[2] == 1 and row2[3 + 4] == 1, "reach: a gold four hops from a seed is placed at hop 4")
    # choose rule on a synthetic table
    t = {s: {"a": {"ALL": 0.9, "mean_nodes": 2000.0}, "b": {"ALL": 0.95, "mean_nodes": 2400.0}, "c": {"ALL": 0.99, "mean_nodes": 2600.0}} for s in SETS}
    old = VN
    globals()["VN"] = ("a", "b", "c")
    try:
        v, rows = choose_rule(t)
    finally:
        globals()["VN"] = old
    check(v == "b" and not rows["c"]["eligible"], "choose: the best eligible variant, not the best one")
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("choose").add_argument("--pool", choices=("16", "32"), default="16")
    for c in ("screen", "reach", "read"):
        p = sub.add_parser(c)
        p.add_argument("--ds", choices=tuple(s for s in SETS if s not in KBS))
        p.add_argument("--kb", choices=KBS)
        p.add_argument("--host", action="store_true")
        if c != "read":
            p.add_argument("--chunks", type=int, default=3)
            p.add_argument("--shard", default=None)
        if c == "reach":
            p.add_argument("--hops", type=int, default=REACH_DEFAULT, choices=range(1, HOPS_REACH + 1))
        if c == "screen":
            p.add_argument("--only", default=None)
            p.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    if a.cmd in ("screen", "reach", "read") and bool(a.ds) == bool(a.kb):
        stop("give exactly one of --ds and --kb")
    return {"selftest": cmd_selftest, "choose": cmd_choose, "screen": cmd_screen, "reach": cmd_reach, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
