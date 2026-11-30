# LNK2: shortcut and bridge link families, each one gold-free rule on all ten datasets, screened for missed golds, gold links and the pool

Declared 30 Nov 2026 12:04 IST, before any row of this page. One smoke run on MultiHop-RAG was made before this page was committed: two families built, stage 1 run, and stage 2 run on one development chunk. It printed only whether each step ran, the gate verdicts and the seconds. Every step ran and G-L0 and the chunk gates held. No count, share or edge number was printed, and its files were removed.

Module: `outputs/mp_unified/zlnk2.py` (new; sha256 prefix `00f582418b4bb28b`; self-test PASS on the laptop, 10 checks; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zdrp2.py`, `zgst1.py`, `zlnk1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni6.py` and `zuni7.py` and edits none of them.

## 1. Why

The user, 30 Nov: "for the link improvement see the bridge work etc and think about how we can get it done", then "Yes, declare both". "Both" means this screen and the census LNK1 (`docs/LNK1_MISSED_GOLD_CENSUS.md`).

The standing rulings this page follows:
- Rules are universal: one configuration on all ten sets, no rule that names or detects a dataset (29 Nov).
- Links are added, never removed (28 Nov).
- Every edge carries the label of the rule that made it (25 Nov).
- The arm is dense-only without K (27 Nov).
- The name rule at question time is out (28 Nov).

Earlier link work closed the levers on the existing links: no universal filter (UL3, UL4, GP1 to GP3), no walk setting (BRG3, BRG11, BRG12), no universal one-hop rule (UL4). What is left is **adding** links where the golds' paths are long or crowded. LNK1 says, per set, how many missed golds sit behind crowded paths (CROWDED), behind no path (NO_PATH), or on a cheap path the order leaves out (ORDER). This page builds the candidate families and screens them, cheapest read first.

## 2. The families

Notation:
- S = the structural store, R = the ner store, as filed.
- K = the filed knn store (e3v), the one the dense-only arm leaves out.
- "u points at m" = m is in u's row of S or R.
- in(m) = the number of nodes that point at m.

| family | label | rule | needs at ingest |
| --- | --- | --- | --- |
| `sck` | SCK | K's edges u -> v kept only where S and R already hold a two-step walk u -> m -> v and no direct edge u -> v (and v is not u); K's own row order (by cosine) | K's neighbour search, as now |
| `co5` | CO5 | u -> v for every two distinct nodes u, v that point at one node m with 2 <= in(m) <= 5, unless S or R already hold u -> v (both directions come out of the rule) | S and R only |
| `co20` | CO20 | the same with in(m) <= 20 | S and R only |
| `scn` | SCN | per node, the 10 nodes of its two-step neighbourhood over S and R (not itself, not its direct neighbours) closest to it by e3v cosine, ties to the lower id | a cosine search inside each two-step neighbourhood (GPU) |

- **What the families do.**
  - `sck` is K narrowed to shortcuts over an existing path.
  - `co5` and `co20` are bridges. Two nodes that name the same rarely named node get a direct edge, which skips that node's row, however long it is. This is not a name rule: it reads only the filed S and R, at ingest.
  - `scn` is a shortcut chosen by content inside the two-step neighbourhood.
- **Row order.** The walk scores only the first 512 entries of a row (`zpl5g`, best by cosine within them), so the order of a long row matters.
  - `sck` keeps K's own order.
  - A `co` row is ordered by the smallest in(m) over the nodes the pair shares (the rarest shared node first), then by node id.
- **The scn builder** comes in an implementation-only amendment before any `scn` row. Its store is built once, and its file's sha is recorded; the rows read that file.
- **Slot and labels.**
  - Each family is placed alone in the walk's knn slot, which is empty in the dense-only arm. The walk (A) and both PPR orders (B, D) of the pool read it, because the FULL regime walks all three slots.
  - Each family is its own store file under `outputs/lnk2/<set>/store_<family>.npz`, so every added edge keeps its family's label.
  - No filed edge is removed or changed.
- **The cost bound.** A family's written edges may not outnumber K's edges on a set, because the dense-only arm dropped K partly for its size. Over the bound on any set, the family cannot be chosen.
  - `co` counts its pairs before removing repeats. Over 4 x K's edges, it writes nothing on that set: a memory guard, and the family is then over the bound there.
  - `sck` is inside K by construction.
- **The relaxed mention family** (a looser title and alias match for R, aimed at NO_PATH) is declared here but built only through ING1 amendment A3, and only if the triage (section 4) triggers it. It is an ingest-time link rule, not the question-time name rule the user ruled out.

Nothing names a dataset; every constant is the same on all ten.

## 3. Gates

- **G-L0.** With the knn slot empty, the first 16 development questions of the first chunk give UNI6's recorded `r4d` exactly (golds in the pool and pool size). The stage-2 screen stops otherwise.
- **G-F0.** A is the engine's walk pool on every question (UNI7's G-F0), with the family in the slot.
- **G-U0/G-C1.** On every chunk: golds in the pool <= golds; pool <= 2,500; complete exactly when F's completion position is within 2,500.
- **G-V.** The self-test checks the following, and no constant names a dataset:
  - the union and transpose against brute force on 40 random graphs;
  - `sck` (Python and numba) and `co` (with row order) against brute force;
  - the guard and the bound;
  - the slot wrapper;
  - the gold-link counts;
  - the triage rule and the choice rule.

## 4. Stage 1: cost, missed golds and gold links (development chunks; reads golds; cheap)

Per set and family:
- **Cost:**
  - edges written;
  - edges per node;
  - nodes with an edge;
  - K's edges;
  - pairs before removing repeats (`co`);
  - over the bound or not.
- **Missed golds.** LNK1's walk (`zlnk1.Walker`, three steps, the third read over in-edges) is re-run with the family in the knn slot and the row lengths it brings. It runs over LNK1's missed golds (its census files), from the five dense seeds and from the pool's golds. It reports:
  - per LNK1 class (ORDER, CROWDED, NO_PATH, CUT), the share of missed golds that end at ORDER (p >= 1 / 2,500), weighted per incomplete question as in LNK1;
  - the weighted share at ORDER before and after.

  Longer rows thin the mass on old paths, so golds can also leave ORDER; the ORDER row shows how many stay.
- **Gold links (recall and precision against the gold).** Over the development questions, for the base (S and R) and for the family:
  - the entries in gold nodes' rows;
  - how many of them point at another gold of the same question;
  - the ordered gold pairs of the questions.

  The family's precision is its share of gold-to-same-question-gold entries beside the base's. Its recall of the gold links is the pairs it links over the pairs.

**Triage** (`zlnk2.py triage`, after LNK1's table and stage 1 on all ten):
- A family goes to stage 2 when it is within the cost bound on every set and raises the weighted share of missed golds at ORDER by at least 2 points on at least one set.
- The relaxed mention family is built when LNK1's NO_PATH questions are at least 2 percent of some set's development questions (`questions_of_class_share_of_all`).

## 5. Stage 2: the pool (development chunks)

- **What runs.** UNI6's pool `r4d` (F's first 2,500 nodes, F = reciprocal rank fusion with k = 60 of the walk order, PPR alpha 0.15, the dense list and PPR alpha 0.05, each cut to 5,000) is rebuilt with the family in the knn slot. It runs on the three development chunks of every set, with UNI7's functions and constants.
- **The comparison.** It is paired with UNI6's recorded `r4d` on the same questions:
  - ALL and mean pool of both;
  - the paired interval of the ALL difference: `zpl2g.paired`, 1,000 resamples, generator `[zpl2g.BOOT_SEED, 600, set index]`;
  - `zdrp2.gain_call`: ABOVE if the lower end is above +1.0 point, BELOW if the upper end is below -1.0 point, else LEVEL.

**The choice** (`zlnk2.py choose`):
- A family is eligible when it is built within the bound on all ten and every gate passes.
- It carries when its macro development ALL over the ten sets is above the base's macro, it is ABOVE on at least one set and BELOW on none.
- Among the carriers, the largest macro ALL wins; ties go to fewer edges per node, then to the earlier family in the order `sck`, `co5`, `co20`, `scn`.
- The chosen family's held-out read comes by an amendment after the choice.
- If none carries, the verdict is **NO_LINK_FAMILY**. The link set stays base, and the user may declare it final (PL8), with `r4d` the baseline of the learned stage.

## 6. Priors (written before any row)

- **M1.** G-L0, G-F0 and G-U0/G-C1 hold on every set and family screened.
- **M2.** `co5` is within the cost bound on all ten sets; `co20` is over it on at least one.
- **M3.** `sck` keeps between 10 and 60 percent of K's edges on every set.
- **M4.** In stage 1 on MuSiQue, at least one family raises the weighted share of missed golds at ORDER by at least 5 points.
- **M5.** Every built family's share of gold-to-same-question-gold entries is above the base's on at least seven of the ten sets.
- **M6.** At least one family goes to stage 2.
- **M7.** No family carries (NO_LINK_FAMILY): a family that helps the sets with crowded or missing paths is BELOW on a set with long rows.
- **M8.** The relaxed mention family is triggered (NO_PATH questions at least 2 percent on some set).

## 7. Rows

1. **`build`** of `sck`, `co5` and `co20` on all ten sets: detached `rx run` jobs on the host, MultiHop-RAG on the laptop.
2. **`links`** per set and family, once that set's LNK1 census is complete.
3. **`triage`**, after LNK1's `table`.
4. **`screen`** of the families that go on, on the development chunks, through `zfastx.py run` (the bit-identical PPR search; MAG in three shards by chunk position).
5. **`read`** per set, then **`choose`**.

The `scn` builder and the relaxed mention family come only through the amendments named above. PL8 stays undeclared.

## 8. Results

Read 13:06, after `build` of `sck`, `co5` and `co20` and `links` of the two built within the bound on all ten sets, `triage`, the stage-2 `screen` of the family it passed on the three development chunks of every set (through `zfastx.py run`; MAG in three shards; MultiHop-RAG on the laptop), `read` per set and `choose` (`outputs/lnk2/choice.json`; module sha256 prefix `00f582418b4bb28b`).

### 8.1 Gates

- **G-L0** (the first 16 development questions of the rebuilt pool without the family equal UNI6's recorded `r4d`): holds on every set (12 shard records).
- **G-F0** and **G-U0/G-C1** on every screened chunk: every gate file PASS (12 gate files over the ten sets).

### 8.2 Cost (stage 1)

Edges each family writes, beside K's (the cost bound). `co20` stops at the guard when its pairs before removing repeats exceed four times K's edges; the column gives that multiple.

| set | nodes | K's edges | `sck` edges | per node | share of K | `co5` edges | per node | within bound | `co20` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 2Wiki | 5,989,847 | 27,286,126 | 12,390,688 | 2.07 | 45.4 | 5,680,136 | 0.95 | yes | not built: 11.1 x K in pairs |
| HotpotQA | 5,233,329 | 23,892,578 | 9,492,094 | 1.81 | 39.7 | 5,457,772 | 1.04 | yes | not built: 10.5 x K in pairs |
| MetaQA | 43,234 | 195,840 | 22,882 | 0.53 | 11.7 | 103,638 | 2.40 | yes | not built: 7.3 x K in pairs |
| MultiHop-RAG | 609 | 526 | 508 | 0.83 | 96.6 | 16 | 0.03 | yes | not built: 5.2 x K in pairs |
| MuSiQue | 117,534 | 530,732 | 204,964 | 1.74 | 38.6 | 40,776 | 0.35 | yes | not built: 10.5 x K in pairs |
| SQuAD | 20,233 | 85,938 | 18,738 | 0.93 | 21.8 | 2,136 | 0.11 | yes | not built: 4.2 x K in pairs |
| WebQSP | 2,592,894 | 12,941,040 | 4,423,690 | 1.71 | 34.2 | 2,010,472 | 0.78 | yes | not built: 5.3 x K in pairs |
| Prime | 129,375 | 405,782 | 222,966 | 1.72 | 54.9 | 244,806 | 1.89 | yes | not built: 8.5 x K in pairs |
| MAG | 1,872,968 | 7,314,156 | 2,756,424 | 1.47 | 37.7 | 2,576,342 | 1.38 | yes | not built: 11.8 x K in pairs |
| Amazon | 1,035,542 | 3,100,934 | 2,301,238 | 2.22 | 74.2 | 816,088 | 0.79 | yes | not built: 20.6 x K in pairs |

### 8.3 Missed golds that reach ORDER (stage 1)

LNK1's walk re-run with the family in the knn slot over LNK1's missed golds of `r4d`: the weighted share at ORDER (best single path at least 1/2,500 of a walk's mass) before and after, in percent; then the share of CROWDED missed golds that end at ORDER.

| set | missed golds | ORDER before | after `sck` | change | after `co5` | change | CROWDED to ORDER, `sck` | `co5` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2Wiki | 10 | 40.0 | 40.0 | +0.0 | 40.0 | +0.0 | 0.0 | 0.0 |
| HotpotQA | 5 | 100.0 | 100.0 | +0.0 | 100.0 | +0.0 | - | - |
| MetaQA | 482 | 71.9 | 69.3 | -2.6 | 62.8 | -9.1 | 2.6 | 10.8 |
| MultiHop-RAG | 0 | - | - | - | - | - | - | - |
| MuSiQue | 81 | 38.2 | 39.7 | +1.5 | 38.2 | +0.0 | 2.4 | 0.0 |
| SQuAD | 2 | 0.0 | 0.0 | +0.0 | 0.0 | +0.0 | 0.0 | 0.0 |
| WebQSP | 699 | 30.0 | 35.9 | +5.9 | 23.4 | -6.6 | 15.6 | 2.3 |
| Prime | 70 | 17.4 | 19.1 | +1.7 | 17.4 | +0.0 | 4.3 | 3.2 |
| MAG | 37 | 50.9 | 50.9 | +0.0 | 50.9 | +0.0 | 0.0 | 0.0 |
| Amazon | 125 | 16.5 | 29.1 | +12.5 | 14.6 | -1.9 | 17.4 | 0.0 |

### 8.4 Gold links: precision and recall against the gold

Over the development questions. Precision: of the entries in gold nodes' rows, the share that point at another gold of the same question. Recall: of the ordered gold pairs of the questions, the share the store links. Percent; the base is S and R together.

| set | gold pairs | base precision | `sck` precision | `co5` precision | base recall | `sck` recall | `co5` recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2Wiki | 1,578 | 1.66 | 0.70 | 0.07 | 46.8 | 0.6 | 0.1 |
| HotpotQA | 768 | 0.96 | 0.00 | 0.01 | 81.2 | 0.0 | 0.3 |
| MetaQA | 88,672 | 0.01 | 13.39 | 0.38 | 0.1 | 0.3 | 1.0 |
| MultiHop-RAG | 1,838 | 1.75 | 0.58 | 0.00 | 83.7 | 0.2 | 0.0 |
| MuSiQue | 3,072 | 0.46 | 1.53 | 0.00 | 19.9 | 0.9 | 0.0 |
| SQuAD | 0 | 0.00 | 0.00 | 0.00 | - | - | - |
| WebQSP | 622,434 | 0.02 | 10.09 | 0.18 | 0.1 | 0.1 | 0.1 |
| Prime | 3,254 | 0.21 | 13.49 | 1.09 | 36.6 | 6.9 | 1.8 |
| MAG | 5,468 | 2.45 | 9.28 | 3.86 | 25.4 | 4.9 | 1.9 |
| Amazon | 17,188 | 6.05 | 13.45 | 1.07 | 20.9 | 3.4 | 0.1 |

### 8.5 Triage

- `sck`: moves 12.5 points of weighted missed golds to ORDER on one set.
- `co5`: moves at most 0.0 points.
- `co20`: not built within the cost bound on every set.
- Stage 2: `sck`. The relaxed mention family is not triggered (LNK1's NO_PATH questions are below 2 percent of every set's development questions).

### 8.6 Stage 2: the pool `r4d` with the family in the knn slot

`sck` against UNI6's recorded `r4d` on the same development questions: ALL in percent, the paired difference in points with its interval, the call of the 1.0-point line, and the mean pool.

| set | questions | `r4d` | with `sck` | difference | interval | call | mean pool |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 2Wiki | 384 | 97.40 | 97.92 | +0.52 | [+0.00, +1.30] | LEVEL | 2,500 |
| HotpotQA | 384 | 98.70 | 98.96 | +0.26 | [+0.00, +0.79] | LEVEL | 2,500 |
| MetaQA | 384 | 91.41 | 90.62 | -0.78 | [-1.56, +0.00] | LEVEL | 2,500 |
| MultiHop-RAG | 384 | 100.00 | 100.00 | +0.00 | [+0.00, +0.00] | LEVEL | 609 |
| MuSiQue | 384 | 82.29 | 81.77 | -0.52 | [-1.56, +0.52] | LEVEL | 2,500 |
| SQuAD | 384 | 99.48 | 99.48 | +0.00 | [+0.00, +0.00] | LEVEL | 2,500 |
| WebQSP | 384 | 91.15 | 89.58 | -1.56 | [-3.12, -0.26] | LEVEL | 2,500 |
| Prime | 369 | 89.43 | 89.43 | +0.00 | [-1.08, +1.08] | LEVEL | 2,500 |
| MAG | 384 | 95.05 | 95.31 | +0.26 | [-0.78, +1.30] | LEVEL | 2,500 |
| Amazon | 384 | 86.46 | 87.50 | +1.04 | [+0.00, +2.34] | LEVEL | 2,496 |
| **macro** | | 93.14 | 93.06 | -0.08 | | ABOVE 0, BELOW 0 | |

### 8.7 The choice

- `sck`: eligible; macro ALL 93.06 against the base's 93.14; ABOVE on 0 sets, BELOW on 0; does not carry.
- `co5`: not eligible (not built within the bound, or not screened, on every set).
- `co20`: not eligible (not built within the bound, or not screened, on every set).
- `scn`: not eligible (not built within the bound, or not screened, on every set).
- **Verdict: NO_LINK_FAMILY.** The link set stays base (S and R; the knn slot empty). PL8 is the user's to declare.

### 8.8 Priors

| prior | called | the number |
| --- | --- | --- |
| M1 G-L0, G-F0 and G-U0/G-C1 hold on every set and family screened | held | 12 gate files |
| M2 `co5` within the bound on all ten; `co20` over it on at least one | held | `co5` within on 10 sets; `co20` over on 10 |
| M3 `sck` keeps 10 to 60 percent of K's edges on every set | not held | 11.7 to 96.6 percent |
| M4 on MuSiQue some family raises the weighted ORDER share by 5 points or more | not held | largest +1.5 points |
| M5 every built family's precision above the base's on at least seven sets | not held | `sck` 6, `co5` 4 sets |
| M6 at least one family goes to stage 2 | held | sck |
| M7 no family carries | held | NO_LINK_FAMILY |
| M8 the relaxed mention family is triggered | not held | NO_PATH questions at most 1.3 percent (WebQSP) |

### 8.9 Reading

- **No link family carries (NO_LINK_FAMILY).** `sck` is the only family the triage passes. In the pool it is LEVEL on every set, with a macro of 93.06 against 93.14 (-0.08). Its largest gains are Amazon +1.04 and 2Wiki +0.52; its largest losses are WebQSP -1.56, MetaQA -0.78 and MuSiQue -0.52.
- **The census and the pool disagree on WebQSP.** `sck` moves 5.9 points of WebQSP's weighted missed golds to ORDER, yet the pool loses 1.56 points. The census follows only the golds `r4d` missed, so it cannot see golds the pool already held. The new edges add 1.71 entries to an average row, and every row's mass is split over more entries, including the rows on the paths to those held golds.
- **The shortcut edges are precise but rare.** From gold nodes, 9 to 13 percent of `sck`'s entries point at another gold of the same question on the five knowledge-graph sets, against 0.01 to 6 percent for S and R. But `sck` links at most 6.9 percent of the gold pairs (Prime), and under 1 percent on MuSiQue. A few precise edges cannot lift golds that sit behind rows of hundreds of entries.
- **The bridge families fail on cost or reach.** Pairs through a shared node grow fast. `co20` exceeds four times K's edges before removing repeats on every set. `co5` is within the bound, but it moves no missed gold to ORDER on any set and lowers ORDER on MetaQA (-9.1) and WebQSP (-6.6).
- **Where this leaves links.** LNK1 found that few golds lack a path; here, no gold-free family of shortcut or bridge edges, added on all ten sets, is ABOVE the base pool on any set. The missed golds are behind crowded rows, and more edges spread a walk's mass further. What concentrates the mass on the right entries is the question, which a walk weighted by the question reads and a link rule does not. The link set stays base (S and R, the knn slot empty). Declaring it final (PL8) is the user's decision.


## Amendment 1 (30 Nov 2026 12:12 IST; cost and implementation only, no gold read)

1. **`scn` is over the cost bound on MultiHop-RAG, so it cannot be chosen, and its builder is not written.** The count of the edges `scn` would write was made without vectors: per node, the smaller of 10 and its two-step candidates over S and R, excluding itself and its direct neighbours. On MultiHop-RAG it is 6,080 edges (609 nodes, one with fewer than 10 candidates), against K's 526. The cost bound needs every set, so no `scn` row runs, and the GPU builder named in section 2 is dropped.
2. **The host builds run through a small driver outside the repository.** For each host set, it loads the set's stores once and calls `zlnk2.cmd_build` for `sck`, `co5` and `co20` in turn (jobs `l2b-<set>`). The build records and store files are the module's own. MultiHop-RAG was built on the laptop with the module's own command. There, `co20` stopped at the memory guard: its pairs before removing repeats are more than 4 x K's edges. It is therefore over the bound on that set and cannot be chosen.
