# UNI9: the PPR orders with each node's mass split by the question, one function for all ten datasets

Declared 30 Nov 2026 14:11 IST, before any question-level number of this page. One smoke run of six MultiHop-RAG development questions was made on the laptop to time the module and check its gates; it printed the gate counts, the seconds and the pool sizes only (no gold counts, no ALL) and wrote no file. Development on the three screen chunks of every set (the chunks of UNI1 to UNI8); nothing is adopted. Module: `outputs/mp_unified/zuni9.py` (new; sha256 prefix `6bf69591134ce6cf`; self-test PASS on the laptop, 15 checks; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py` and `zuni6.py` and edits none of them. Rows run through `zfastx.py` (5811c36c), as UNI7 and UNI8 did.

## 1. Why

The user's rulings stand: parameter-free work is exhausted before the learned walk, pool and ranking stage, which is not started (30 Nov); nothing is a rule for one dataset (29 Nov); link work goes on until the unreachable golds are few and the links are precise (29 Nov); the question guides the walk (25 Nov), with SEM2's lessons carried into semantic walks (27 Nov). PL8 stays undeclared until the user says so.

The findings this page acts on:

- **LNK1 (section 7).** The missed golds of the weakest sets are not cut off. NO_PATH holds at most 1.3 percent of a set's questions. CROWDED holds 62 to 80 percent of the weighted missed golds on MuSiQue, WebQSP, Prime and Amazon: a path from the seeds exists, but the best single path carries 5 to 200 times less than one 2,500th of the walk's mass.
- **LNK2 (section 8).** No gold-free family of added edges lifts the pool (NO_LINK_FAMILY). `sck`'s edges from golds are precise (9 to 13 percent on the knowledge graphs) but reach at most 6.9 percent of gold pairs. More entries in a row spread its mass further: WebQSP lost 1.56 points.
- **UNI7 (section 7).** Under the fused order F the misses of MuSiQue, Amazon and Prime are mostly golds in none of the four lists.
- **SEM2 R8 (section 16).** Question cosine finishes 14 to 61 percent of the completable questions, against 1.5 to 21.5 percent for a random pick of the same size.

The two PPR orders of `r4d` (B and D) split a node's mass evenly over its row, so a gold behind a long row starves however good its link is. The walk's own order (A) already ranks its expansion by cosine to the question, but the PPR orders ignore the question when they split mass. This page keeps the links as they are and changes one thing: the split. Each entry of a row gets mass in proportion to a weight of its target that depends on the question. The function is parameter-free in the sense of UNI1 to UNI8: nothing is fitted, and the one constant of the exponential weight is SEM2 R1's, not tuned here.

## 2. What runs

**The lists** (UNI6's, each cut to its first 5,000 nodes):
- A, the walk's order: the dense top 200 in dense rank, then the nodes of UNI1's `bfh3fu` expansion in descending cosine to the question (G-F0).
- B: UNI3's `dA` PPR order (five dense seeds, uniform on the distinct seeds, three steps, alpha 0.15, the structural and ner stores, the knn slot empty, 40-million-entry cap per step, ties to the lower node id).
- C: the dense list.
- D: the same walk's mass with alpha 0.05.

**The question-weighted walk, mode m.** It uses the same seeds, steps, stores and cut as B's walk. At every step a node u with mass x(u) gives each entry e of its row the share x(u) · w_m(e) / Σ_row w_m. The row is every store, in store order, then row order; an entry that appears twice counts twice, as in the even walk. The score s(v) is the inner product of the unit question vector with the unit vector of the entry's target v (e3v, float32). The three weights:
- `lin`: w = max(s(v), 0); a row whose weights are all 0 is split evenly.
- `exp`: w = exp((s(v) − the row's largest s) / 0.05). The temperature is SEM2 R1's and is not tuned here.
- `rank`: w = 1 / r, where r is the entry's rank in its row by s, highest first, ties to the earlier entry.

The nodes that hold mass after each step are the even walk's (G-Q1), so the cut and the reach are unchanged; only the mass moves. B_m and D_m are the weighted walk's scores with alpha 0.15 and 0.05; a node whose weighted score is 0 is left out of their order.

The node scores of a question are computed for every node at once: 32 questions per pass, in blocks of 65,536 node rows.

| variant | the pool | N |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed here (G-W1) | its own |
| `r4d` | RRF (k = 60) of A, B, C, D, first N (UNI6's choice, recomputed here, G-R1) | 2,500 |
| `qlin` | RRF of A, B_lin, C, D_lin, first N | 2,500 |
| `qexp` | RRF of A, B_exp, C, D_exp, first N | 2,500 |
| `qrank` | RRF of A, B_rank, C, D_rank, first N | 2,500 |
| `pB` | the first N of B (the even walk alone) | 2,500 |
| `pBlin`, `pBexp`, `pBrank` | the first N of B_lin, B_exp, B_rank | 2,500 |

The four `pB` rows read the walk without the fusion; they are not candidates for the choice.

Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (384 questions; Prime 369).

## 3. Gates

- **G-U0.** The golds in a pool are between 0 and the question's golds, and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, with no node twice, on every question.
- **G-F1.** A fused pool has at most N nodes and at least min(N, the walk's nodes); a `pB` pool has at most N nodes; on every question.
- **G-Q0.** The kernel's even split equals the engine's walk (`zuni3.expand` through `zfastx`): the same nodes at every step and masses within 1e-9, on the first four questions of every chunk. The self-test checks the same on 80 random graphs.
- **G-Q1.** At every step of every weighted walk, the nodes reached are those of the even walk; the stream stops otherwise.
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1.** This page's `r4d` equals UNI6's recorded `r4d` (golds and nodes) on every development question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions are exactly UNI1's (same ids). `choose` stops when they differ, or when G-W1 or G-R1 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over `r4d`, `qlin`, `qexp`, `qrank`, in that order:
- eligible means a mean pool of at most 2,500 nodes on every set;
- among the eligible, the largest macro mean of ALL over the ten sets wins;
- ties go to the smaller macro mean pool, then to the earlier variant, so a tie goes to `r4d`.

The result is written to `outputs/uni9/choice.json`. If the choice is `r4d`, nothing more is run here. Otherwise the chosen variant alone, with the walk beside it, runs on every other chunk under an amendment declared after the choice. UNI7's `fm50` (93.48) is shown beside the choice as a reference; it is not a candidate here. Combining the feedback seeds of `fm50` with a weighted split would be a new variant on a new page.

**Read (description; it chooses nothing).**
- Per set: ALL and mean pool of every variant on the development chunks, beside `base` and `r4d`, as differences; the macro row.
- The walk alone: `pB` against `pBlin`, `pBexp`, `pBrank` per set.
- Seconds per chunk: the node scores and the weighted walks apart, beside UNI6's development seconds.
- Beside these, GST1's per-set features and LNK1's per-set CROWDED share, as description.

## 5. Priors (written before any row)

- **Q1.** G-U0, G-F0, G-F1, G-Q0, G-Q1, G-W1, G-R1, G-D1 and G-V3 hold on all ten sets.
- **Q2.** The choice is a weighted variant (`qlin`, `qexp` or `qrank`).
- **Q3.** The choice's macro development ALL is at least 0.5 points above `r4d`'s 93.14.
- **Q4.** The choice is above `r4d` on at least three of the four crowded sets (MuSiQue, WebQSP, Prime, Amazon).
- **Q5.** On MetaQA, whose misses are mostly order (LNK1), the choice is within 1 point of `r4d`.
- **Q6.** `qexp` has a higher macro development ALL than `qlin`, because the sharper split concentrates more mass.
- **Q7.** `pBexp` is above `pB` on at least seven of the ten sets.
- **Q8.** A development chunk takes at most three times UNI6's development seconds on every host set.

## 6. Rows

`screen --chunks 3` runs on the three development chunks of the ten sets:
- MAG: three shards by chunk position;
- every other host set: one shard;
- MultiHop-RAG: on the laptop.

The streams run beside UNI6 Amendment 1's MAG held-out stream and UNI7 Amendment 2's held-out streams. Then `read` runs per set, then `choose`. All variants share one walk, one even PPR search and three weighted searches per question. No link is changed here.

## 7. Results

Read 15:40 IST, after the development screens of all ten sets (MultiHop-RAG on the laptop), `read` per set and `choose` (`outputs/uni9/choice.json`; module sha256 prefix `6bf69591134ce6cf`). Development = three chunks of 128 questions per set (384; Prime 369), 3,825 questions.

**Gates.** All hold:
- G-U0, G-F0, G-F1 and G-Q1 on every chunk of every set;
- G-Q0 on the first four questions of each of the 32 chunks, with no question differing;
- G-W1 and G-R1 on all 3,825 questions (the walk alone equals UNI1's `bfh3fu`, and `r4d` equals UNI6's, question by question);
- G-V3 and G-D1 on all ten sets.

**The choice is `qrank`:** macro ALL 93.46 against `r4d`'s 93.14 (+0.32 points), at the same 2,311 nodes. It reaches 0.95 on four sets against `r4d`'s five, because MAG falls from 95.1 to 94.5. It is level with UNI7's `fm50` (93.48), the reference.

Development ALL (percent of questions with every gold in the pool) and mean pool; in brackets the difference from `r4d` in points:

| set | `base` | `r4d` | `qlin` | `qexp` | `qrank` | best − `r4d` | `fm50` (UNI7, reference) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 @2126 | 97.4 @2500 | 97.4 (+0.0) | 97.4 (+0.0) | 97.4 (+0.0) | qlin +0.0 | 97.9 |
| HotpotQA | 97.9 @2122 | 98.7 @2500 | 99.0 (+0.3) | 99.0 (+0.3) | 99.2 (+0.5) | qrank +0.5 | 99.2 |
| MetaQA | 81.5 @2124 | 91.4 @2500 | 91.7 (+0.3) | 81.5 (-9.9) | 88.0 (-3.4) | qlin +0.3 | 91.4 |
| MultiHop-RAG | 100.0 @608 | 100.0 @609 | 100.0 (+0.0) | 100.0 (+0.0) | 100.0 (+0.0) | qlin +0.0 | 100.0 |
| MuSiQue | 78.6 @2042 | 82.3 @2500 | 82.6 (+0.3) | 84.4 (+2.1) | 84.1 (+1.8) | qexp +2.1 | 82.3 |
| SQuAD | 99.5 @2036 | 99.5 @2500 | 99.5 (+0.0) | 99.5 (+0.0) | 99.7 (+0.3) | qrank +0.3 | 99.5 |
| WebQSP | 87.0 @2095 | 91.1 @2500 | 91.7 (+0.5) | 91.7 (+0.5) | 91.7 (+0.5) | qlin +0.5 | 92.7 |
| Prime | 85.6 @2070 | 89.4 @2500 | 89.7 (+0.3) | 90.8 (+1.4) | 91.3 (+1.9) | qrank +1.9 | 90.8 |
| MAG | 90.9 @2042 | 95.1 @2500 | 95.1 (+0.0) | 94.3 (-0.8) | 94.5 (-0.5) | qlin +0.0 | 95.6 |
| Amazon | 79.4 @2065 | 86.5 @2496 | 86.7 (+0.3) | 88.8 (+2.3) | 88.5 (+2.1) | qexp +2.3 | 85.4 |
| **macro** | 89.76 | **93.14** @2311 | **93.32** @2311 | **92.72** @2311 | **93.46** @2311 | | 93.48 |

The choice table (UNI1 section 4's rule; the four `pB` rows are walk-alone reads, not candidates):

| variant | eligible | macro ALL | macro nodes | min ALL | sets at 0.95 |
| --- | --- | --- | --- | --- | --- |
| `r4d` | True | 93.14 | 2311 | 82.3 | 5 |
| `qlin` | True | 93.32 | 2311 | 82.6 | 5 |
| `qexp` | True | 92.72 | 2311 | 81.5 | 4 |
| `qrank` | True | 93.46 | 2311 | 84.1 | 4 |
| `pB` | True | 86.72 | 2310 | 53.6 | 3 |
| `pBlin` | True | 87.35 | 2310 | 55.5 | 3 |
| `pBexp` | True | 89.00 | 2310 | 65.9 | 2 |
| `pBrank` | True | 91.24 | 2310 | 74.2 | 4 |

The PPR order alone, first 2,500 nodes; in brackets the difference from the even split `pB`:

| set | `pB` | `pBlin` | `pBexp` | `pBrank` |
| --- | --- | --- | --- | --- |
| 2Wiki | 92.4 @2500 | 92.4 (+0.0) | 92.4 (+0.0) | 93.8 (+1.3) |
| HotpotQA | 95.3 @2500 | 95.8 (+0.5) | 97.1 (+1.8) | 97.9 (+2.6) |
| MetaQA | 95.1 @2500 | 95.1 (+0.0) | 83.9 (-11.2) | 91.1 (-3.9) |
| MultiHop-RAG | 100.0 @608 | 100.0 (+0.0) | 100.0 (+0.0) | 100.0 (+0.0) |
| MuSiQue | 53.6 @2500 | 55.5 (+1.8) | 65.9 (+12.2) | 74.2 (+20.6) |
| SQuAD | 90.6 @2500 | 91.7 (+1.0) | 94.8 (+4.2) | 95.3 (+4.7) |
| WebQSP | 91.7 @2500 | 92.7 (+1.0) | 93.5 (+1.8) | 93.0 (+1.3) |
| Prime | 87.8 @2500 | 88.3 (+0.5) | 90.8 (+3.0) | 91.1 (+3.3) |
| MAG | 91.1 @2500 | 91.7 (+0.5) | 93.5 (+2.3) | 95.3 (+4.2) |
| Amazon | 69.5 @2494 | 70.3 (+0.8) | 78.1 (+8.6) | 80.7 (+11.2) |

Seconds per development chunk (MultiHop-RAG on the laptop):

| set | UNI6 s / chunk | UNI9 s / chunk | node scores | weighted walks | ratio |
| --- | --- | --- | --- | --- | --- |
| 2Wiki | 738 | 1412 | 192 | 813 | 1.91 |
| HotpotQA | 514 | 904 | 162 | 497 | 1.76 |
| MetaQA | 56 | 37 | 1 | 4 | 0.66 |
| MultiHop-RAG | 4 | 13 | 0 | 2 | 3.31 |
| MuSiQue | 483 | 223 | 3 | 76 | 0.46 |
| SQuAD | 201 | 93 | 1 | 16 | 0.47 |
| WebQSP | 724 | 998 | 82 | 600 | 1.38 |
| Prime | 511 | 210 | 4 | 81 | 0.41 |
| MAG | 1446 | 2888 | 63 | 1764 | 2.00 |
| Amazon | 403 | 377 | 30 | 208 | 0.94 |

**What the weighting does.**
- **On the walk alone, it is the largest single lift of the parameter-free stage.** The PPR order with the rank split (`pBrank`) holds every gold of 91.24 percent of questions against 86.72 for the even split, at the same nodes. The lift is large on the crowded sets: MuSiQue +20.6 points (53.6 to 74.2) and Amazon +11.2, then SQuAD +4.7, MAG +4.2, Prime +3.3, HotpotQA +2.6 and 2Wiki +1.3. LNK1 found the golds reachable but starved of mass; sending a row's mass toward the entries nearest the question feeds them.
- **In the fusion, most of that lift is already there.** The walk's order (A) ranks its expansion by cosine to the question, and the dense list (C) is the question's nearest nodes. So the weighted PPR orders mostly re-rank golds that A or C already hold. The fused gain is 0.32 points of macro ALL against 4.52 on the walk alone. On the crowded sets it is still clear: MuSiQue +1.8, Prime +1.9, Amazon +2.1, WebQSP +0.5.
- **MetaQA goes the other way.** Its even PPR order alone holds more (95.1) than the fused `r4d` (91.4). Every weighting lowers it: −3.9 with the rank split and −11.2 with the exponential split, and −3.4 and −9.9 once fused. MetaQA's nodes are short entity names (UNI8: the fewest words per node, beside WebQSP). The reading, not tested here: an answer entity's name shares few words with the question, so a split by similarity moves mass away from the answers. MAG loses 0.5 points fused, though its walk alone gains 4.2.
- **The rank split beats the other two in the fusion.** Its weights fall as 1/r, so the first entry of a row of L gets at most L times the last one's share. The exponential split concentrates far more sharply, which helps the walk alone on the text sets (MuSiQue +12.2) but costs MetaQA 11.2 points. The linear split is too flat to move much (+0.63 macro alone).
- **`qrank` and `fm50` lift different sets.** They reach the same macro by different routes. `fm50` lifts 2Wiki, WebQSP and MAG (+0.5, +1.6 and +0.5 points over `r4d`), where `qrank` gives 0.0, +0.5 and −0.5. `qrank` lifts MuSiQue and Amazon (+1.8 and +2.1), where `fm50` gives 0.0 and −1.1. Both lift Prime (+1.9 and +1.4).
- **Cost.** A development chunk took 0.41 to 2.0 times UNI6's development seconds on the host sets; UNI6's development chunks ran before `zfastx`. The three weighted walks are 55 to 61 percent of a chunk on 2Wiki, HotpotQA, WebQSP and MAG; the node scores take at most 18 percent (HotpotQA).

**Priors.**

| prior | held? | the reading |
| --- | --- | --- |
| Q1 gates hold on all ten sets | held | see above |
| Q2 the choice is a weighted variant | held | `qrank` |
| Q3 the choice is ≥ 0.5 points above `r4d` | not held | +0.32 |
| Q4 the choice is above `r4d` on ≥ 3 of the 4 crowded sets | held | 4 of 4 (MuSiQue +1.8, WebQSP +0.5, Prime +1.9, Amazon +2.1) |
| Q5 MetaQA within 1 point of `r4d` | not held | −3.4 |
| Q6 `qexp` above `qlin` (macro) | not held | 92.72 against 93.32 |
| Q7 `pBexp` above `pB` on ≥ 7 sets | held | 7 |
| Q8 a chunk ≤ 3x UNI6's seconds on every host set | held | at most 2.0 (MAG) |

Five of eight held. The weighted split lifts all four crowded sets in the fusion, but it is not the 0.5-point step Q3 asked for: A and C already carry the question, and it costs MetaQA.

## 8. Amendment 1 (30 Nov 2026 15:42 IST, declared after the choice of section 7 and before any held-out chunk): the held-out run of `qrank`

Section 4 puts the held-out run of a chosen variant other than `r4d` in an amendment declared after the choice; this is it. The module is unchanged (sha256 prefix `6bf69591134ce6cf`), and so are the variant, the lists, the constants and the gates.

**Rows.** `zuni9.py screen --only qrank --chunks 0` runs on every set through `zfastx.py run` (5811c36c), on every chunk outside the development positions 0, 1, 2. It computes the walk alone (`base`) beside `qrank`, which needs the even walk and the rank split only. The rows are sharded by chunk position:
- on the host: 2Wiki six shards, MAG five, HotpotQA four, SQuAD two, and MetaQA, MuSiQue, WebQSP, Prime and Amazon one each;
- MultiHop-RAG on the laptop.

The chunk files go to `outputs/uni9/<set>/scr_qrank_c*.npz`, the gate files to `gate_qrank_*.json`.

**Gates.** G-U0, G-F0, G-F1, G-Q0 and G-Q1 on every held-out chunk (the screen stops at the first failure); G-W1 on every held-out question (the walk-alone column against UNI1's recorded whole-split `bfh3fu`).

**Read.**
- Per set: `read` gives ALL and the mean pool of `base` and `qrank` on the held-out questions and on the whole split.
- Per set on the held-out questions, three paired differences, on the same questions:
  - `qrank` minus `r4d`, with `r4d` from UNI6 Amendment 1's held-out chunk files;
  - `qrank` minus `fm50`, with `fm50` from UNI7 Amendment 2's held-out chunk files, once they are complete;
  - `qrank` minus `base`.
- Each difference gets an interval: a paired bootstrap over questions, by the formula of `zpl2g.paired`, with 2,000 resamples from a generator seeded 20261130 for each set. Each also gets the call of the 1.0-point line (`zdrp2.gain_call`): ABOVE when the lower end is above +1.0 point, BELOW when the upper end is below −1.0 point, else LEVEL.
- Over the ten sets: the macro held-out ALL of `base`, `r4d`, `fm50` and `qrank`, and the number of sets at 0.95 on the whole split.

Nothing is adopted here: the read is the held-out figure of the development choice.

**Priors (written before any held-out row of `qrank`).**
- **H1.** G-U0, G-F0, G-F1, G-Q0, G-Q1 and G-W1 hold on every held-out chunk of the ten sets.
- **H2.** The held-out macro ALL of `qrank` is above the held-out macro ALL of `r4d` (development: +0.32 points).
- **H3.** The held-out macro ALL of `qrank` is within 1.0 point of its development macro ALL (93.46).
- **H4.** Against `r4d` the call is BELOW on MetaQA and on no other set.
- **H5.** Against `r4d` the call is ABOVE on at least one of MuSiQue, Prime and Amazon.
- **H6.** On the whole split `qrank` reaches 0.95 on at least four of the ten sets (development: four).

## 9. Results of Amendment 1 (read 30 Nov 2026 21:49 IST)

Every held-out chunk of the ten sets was run with `qrank` and the walk beside it (module sha256 prefix `6bf69591134ce6cf`, through `zfastx.py run`; MultiHop-RAG on the laptop), then `read` per set. Held-out = every chunk at a position after 0, 1, 2. `r4d` on the same questions is UNI6 Amendment 1's held-out record and `fm50` UNI7 Amendment 2's. The interval is the paired bootstrap over held-out questions of section 8 (the resampling of `zpl2g.paired`, 2,000 resamples, a generator seeded 20261130 for each set and each comparison); the call is the 1.0-point line of `zdrp2.gain_call`.

### 9.1 Gates

- **G-U0**, **G-F0**, **G-F1**, **G-Q0** and **G-Q1** hold on every held-out chunk of the ten sets: every held-out position is in the gate files (2Wiki 96, HotpotQA 55, MetaQA 74, MultiHop-RAG 6, MuSiQue 16, SQuAD 90, WebQSP 9, Prime 19, MAG 18, Amazon 10 chunks), every gate file says PASS, and no chunk entry carries a failure. G-Q0 checked 2Wiki 384, HotpotQA 220, MetaQA 296, MultiHop-RAG 24, MuSiQue 64, SQuAD 360, WebQSP 36, Prime 76, MAG 72, Amazon 40 questions.
- **G-W1** holds on every question of the ten sets: the walk-alone column equals UNI1's recorded `bfh3fu`; on the held-out questions it also equals the walk column of UNI6's and UNI7's held-out records question by question. **G-R1** (the development `r4d` against UNI6's) still holds on every set.
- Held-out questions whose first PPR search stopped at the cap: 2Wiki 0, HotpotQA 0, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 3, Amazon 0.

### 9.2 Held-out and whole split per set

ALL in percent; differences in points on the held-out questions with their 95 percent intervals; mean pools are 2,500 for `r4d`, `fm50` and `qrank` except where a set has fewer nodes.

| set | held-out questions | `base` | `r4d` | `fm50` | `qrank` | `qrank` - `r4d` [interval] | call | `qrank` - `fm50` [interval] | call | `qrank` - `base` [interval] | call | `qrank` development | whole split `qrank` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 12,192 | 96.0 | 96.1 | 97.4 | 96.3 | +0.2 [+0.1, +0.3] | LEVEL | -1.2 [-1.4, -1.0] | LEVEL | +0.3 [+0.2, +0.4] | LEVEL | 97.4 | 96.3 |
| HotpotQA | 7,021 | 98.5 | 98.8 | 99.0 | 99.0 | +0.2 [+0.1, +0.4] | LEVEL | -0.0 [-0.2, +0.1] | LEVEL | +0.5 [+0.3, +0.7] | LEVEL | 99.2 | 99.0 |
| MetaQA | 9,401 | 81.6 | 92.2 | 92.2 | 88.7 | -3.5 [-3.9, -3.1] | BELOW | -3.5 [-3.9, -3.1] | BELOW | +7.1 [+6.6, +7.7] | ABOVE | 88.0 | 88.7 |
| MultiHop-RAG | 746 | 100.0 | 100.0 | 100.0 | 100.0 | +0.0 [+0.0, +0.0] | LEVEL | +0.0 [+0.0, +0.0] | LEVEL | +0.0 [+0.0, +0.0] | LEVEL | 100.0 | 100.0 |
| MuSiQue | 2,033 | 83.1 | 85.9 | 85.6 | 87.0 | +1.1 [+0.5, +1.7] | LEVEL | +1.4 [+0.7, +2.0] | LEVEL | +3.9 [+3.1, +4.8] | ABOVE | 84.1 | 86.6 |
| SQuAD | 11,489 | 99.5 | 99.6 | 99.5 | 99.6 | +0.0 [+0.0, +0.1] | LEVEL | +0.1 [+0.0, +0.2] | LEVEL | +0.2 [+0.1, +0.3] | LEVEL | 99.7 | 99.6 |
| WebQSP | 1,119 | 85.8 | 89.7 | 90.3 | 90.3 | +0.6 [-0.3, +1.6] | LEVEL | +0.1 [-0.9, +1.1] | LEVEL | +4.6 [+3.2, +5.9] | ABOVE | 91.7 | 90.7 |
| Prime | 2,432 | 83.7 | 86.8 | 88.0 | 88.6 | +1.9 [+1.2, +2.6] | ABOVE | +0.6 [-0.1, +1.3] | LEVEL | +4.9 [+4.1, +5.9] | ABOVE | 91.3 | 89.0 |
| MAG | 2,281 | 90.2 | 95.9 | 96.1 | 94.9 | -1.1 [-1.7, -0.4] | LEVEL | -1.3 [-2.0, -0.6] | LEVEL | +4.7 [+3.8, +5.6] | ABOVE | 94.5 | 94.8 |
| Amazon | 1,258 | 75.6 | 83.3 | 82.8 | 84.0 | +0.7 [+0.1, +1.4] | LEVEL | +1.3 [+0.3, +2.1] | LEVEL | +8.4 [+6.8, +9.9] | ABOVE | 88.5 | 85.1 |
| **macro** | | 89.38 | 92.83 | 93.11 | 92.85 | +0.02 | | -0.26 | | +3.47 | | 93.46 | 92.97 |

Sets at 0.95 with `qrank` on the whole split: 4 (2Wiki, HotpotQA, MultiHop-RAG, SQuAD).

### 9.3 Priors

| prior | called | the number |
| --- | --- | --- |
| H1 gates hold on every held-out chunk of the ten sets | held | section 9.1 |
| H2 held-out macro of `qrank` above `r4d`'s | held | 92.85 against 92.83 (+0.02 points; development +0.32) |
| H3 held-out macro of `qrank` within 1.0 point of its development macro (93.46) | held | 92.85 (-0.61 points) |
| H4 against `r4d` BELOW on MetaQA and on no other set | held | BELOW on MetaQA; MetaQA -3.5 [-3.9, -3.1] |
| H5 against `r4d` ABOVE on at least one of MuSiQue, Prime and Amazon | held | MuSiQue LEVEL +1.1; Prime ABOVE +1.9; Amazon LEVEL +0.7 |
| H6 on the whole split `qrank` reaches 0.95 on at least four sets | held | 4 sets |

Of the six priors, 6 held and 0 did not.

### 9.4 Reading

- **The development gain does not carry as a macro.** `qrank` reads 92.85 held-out against `r4d`'s 92.83 on the same questions (+0.02; development +0.32), and 0.26 below UNI7's `fm50` (93.11). It falls 0.61 points from its development macro, more than `r4d` (0.31) or `fm50` (0.37). H2 holds only by 0.02 points.
- **The crowded sets keep their gains.** Prime is ABOVE `r4d` (+1.9 [+1.2, +2.6]); MuSiQue (+1.1), Amazon (+0.7) and WebQSP (+0.6) are positive but LEVEL. Against `fm50`, `qrank` is ahead on MuSiQue (+1.4) and Amazon (+1.3). This fits LNK1's reading (not measured here): these are the sets where the even split starves the golds on long rows (CROWDED), and the rank split keeps the walk's mass on question-near neighbours.
- **Two sets pay for it.** MetaQA is BELOW, as predicted (-3.5 [-3.9, -3.1]): as on development, where every weighting lowered it and the even B list alone held 95.1. MAG reads -1.1 [-1.7, -0.4] against `r4d` (LEVEL by the line) and drops to 94.8 on the whole split, so `qrank` reaches 0.95 on four sets where `r4d` and `fm50` reach five.
- **`qrank` and `fm50` lift different sets.** `fm50` is ahead on 2Wiki (by 1.2; the interval's upper end sits at the line, so the call is LEVEL) and on MAG (by 1.3); `qrank` is ahead on MuSiQue and Amazon. Neither covers the other, which is the case UNI10 tests with one fusion of both kinds of list (`u7`, `qf50`).
- **All six priors held**, H2 by the narrowest margin.
- Nothing is adopted. The held-out reads so far, macro ALL over the ten sets on the same 49,972 questions: `fm50` 93.11, UNI8's full switch 93.05, `qrank` 92.85, `r4d` 92.83, the walk alone 89.38.
