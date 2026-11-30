# UNI10: one fusion of the even, the question-weighted and the fed-back PPR orders, one function for all ten datasets

Declared 30 Nov 2026 17:20 IST, before any question-level number of this page. No smoke run was made: every list here has been run before, on the same chunks, by UNI6, UNI7 or UNI9. Development on the three screen chunks of every set (the chunks of UNI1 to UNI9); nothing is adopted. Module: `outputs/mp_unified/zuni10.py` (new; sha256 prefix `59dec4492f8d68a6`; self-test PASS on the laptop, 12 checks; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py`, `zuni6.py`, `zuni7.py` and `zuni9.py` and edits none of them. Rows run through `zfastx.py` (5811c36c), as UNI7 to UNI9 did.

## 1. Why

The user's rulings stand:
- parameter-free work is exhausted before the learned walk, pool and ranking stage, which is not started (30 Nov);
- nothing is a rule for one dataset (29 Nov);
- link work goes on until the unreachable golds are few and the links are precise (29 Nov); PL8 stays undeclared until the user says so;
- the question guides the walk (25 Nov).

On 30 Nov the user said "Yes, declare UNI10", then "stop waiting for my permission if it improves or works then do it".

The findings this page acts on, all on the same development chunks:
- **UNI7 section 7.** `fm50`, the fusion of A, B, C, D with a fifth list E (the even PPR order seeded from the first 50 nodes of the fused order), reaches 93.48 against `r4d`'s 93.14. It lifts 2Wiki (+0.5), WebQSP (+1.6), MAG (+0.5) and Prime (+1.4) and lowers Amazon (−1.1).
- **UNI9 section 7.** `qrank`, the fusion of A, C and the two PPR orders with each row's mass split by 1 / rank of the target's cosine to the question, reaches 93.46. It lifts MuSiQue (+1.8), Prime (+1.9), Amazon (+2.1) and WebQSP (+0.5) and lowers MetaQA (−3.4) and MAG (−0.5).
- **UNI9 section 7, the walk alone.** MetaQA's even PPR order alone holds 95.1, above every fused pool; every weighting lowers it.
- **UNI8 section 8.** A switch between orders by a graph number splits off only MetaQA and WebQSP, and does not transfer when one graph is left out (93.11).

So `fm50` and `qrank` reach the same macro by lifting different sets, and the set that loses under `qrank` (MetaQA) keeps its best with the even orders. UNI10 keeps every list in one reciprocal rank fusion, with no switch and nothing fitted: a node the even split ranks well, a node the rank split ranks well and a node the fed-back walk ranks well can each enter the pool. The cost is that each list's share of the fused score falls as lists are added; the variants below read that cost directly.

## 2. What runs

**The lists** (each cut to its first 5,000 nodes):
- A, the walk's order: the dense top 200 in dense rank, then the nodes of UNI1's `bfh3fu` expansion in descending cosine to the question (G-F0).
- B, D: UNI3's `dA` PPR orders with the even split (five dense seeds, three steps, alpha 0.15 and 0.05; UNI6).
- C: the dense list.
- Br, Dr: the same walk with UNI9's rank split (alpha 0.15 and 0.05): at each step a node gives each entry of its row a share in proportion to 1 / r, r the entry's rank in the row by cosine to the question (e3v, float32), ties to the earlier entry. The nodes reached are the even walk's (G-Q1).
- E: the even PPR order (three steps, alpha 0.15) from the first 50 nodes of F = RRF(A, B, C, D) with k = 60 (UNI7's `F50` list).

**The variants** (RRF with k = 60, then the first 2,500 nodes; lists fused in the order shown):

| variant | the lists fused | from |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed here (G-W1) | UNI1 |
| `r4d` | A, B, C, D | UNI6's choice, recomputed here (G-R1) |
| `fm50` | A, B, C, D, E | UNI7's choice, recomputed here (G-R2) |
| `qrank` | A, Br, C, Dr | UNI9's choice, recomputed here (G-R3) |
| `u6` | A, B, Br, C, D, Dr | new |
| `u7` | A, B, Br, C, D, Dr, E | new |
| `qf50` | A, Br, C, Dr, E | new |

The three recomputed variants fuse their lists in their own pages' order, so their pools can be compared question by question. Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (384 questions; Prime 369).

## 3. Gates

- **G-U0.** The golds in a pool are between 0 and the question's golds, and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, with no node twice, on every question.
- **G-F1.** Every fused pool has at most 2,500 nodes and at least min(2,500, the walk's nodes), on every question.
- **G-Q0.** The rank-split kernel's even split equals the engine's walk on the first four questions of every chunk (UNI9's gate).
- **G-Q1.** At every step of the rank-split walk the nodes reached are the even walk's; the stream stops otherwise.
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1, G-R2, G-R3.** This page's `r4d`, `fm50` and `qrank` equal the recorded pools of UNI6, UNI7 and UNI9 (golds and nodes) on every development question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions are exactly UNI1's (same ids). `choose` stops when they differ, or when G-W1, G-R1, G-R2 or G-R3 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over `r4d`, `fm50`, `qrank`, `u6`, `u7`, `qf50`, in that order:
- eligible means a mean pool of at most 2,500 nodes on every set;
- among the eligible, the largest macro mean of ALL over the ten sets wins;
- ties go to the smaller macro mean pool, then to the earlier variant, so a tie goes to `r4d`.

The result is written to `outputs/uni10/choice.json`. If the choice is `r4d`, `fm50` or `qrank`, nothing more is run here: their held-out runs are UNI6 Amendment 1, UNI7 Amendment 2 and UNI9 Amendment 1. Otherwise the chosen variant alone, with the walk beside it, runs on every other chunk under an amendment declared after the choice, read paired against `r4d`, `fm50` and `qrank` on the held-out questions.

**Read (description; it chooses nothing).**
- Per set: ALL and mean pool of every variant on the development chunks, as differences from `r4d`; the macro row; the sets at 0.95.
- What adding a list does: `u6` against `r4d` and `qrank`; `u7` against `u6` and `fm50`; `qf50` against `qrank`.
- Seconds per chunk, with the node scores, the rank-split walk and E apart, beside UNI9's development seconds.

## 5. Priors (written before any row)

- **P1.** G-U0, G-F0, G-F1, G-Q0, G-Q1, G-W1, G-R1, G-R2, G-R3, G-D1 and G-V3 hold on all ten sets.
- **P2.** The choice is a new variant (`u6`, `u7` or `qf50`).
- **P3.** The choice's macro development ALL is at least 93.8 (0.32 points above `fm50`'s 93.48).
- **P4.** On MetaQA the choice is within 1 point of `r4d` (91.4).
- **P5.** The choice reaches 0.95 on at least five sets.
- **P6.** `u7`'s macro development ALL is above `u6`'s.
- **P7.** The choice is no more than 0.5 points below `r4d` on any set.
- **P8.** A development chunk takes at most 1.25 times UNI9's development seconds on every host set (UNI9 ran three weighted walks; UNI10 runs one, plus E).

## 6. Rows

`screen --chunks 3` runs on the three development chunks of the ten sets:
- MAG: three shards by chunk position;
- every other host set: one shard;
- MultiHop-RAG: on the laptop.

The streams queue beside UNI7 Amendment 2's, UNI8's and UNI9 Amendment 1's held-out streams. Then `read` runs per set, then `choose`. All variants share one walk, one even PPR search, one rank-split search and one E search per question. No link is changed here.

## 7. Results (read 30 Nov 2026 21:55 IST)

The three development chunks of all ten sets ran through `zfastx.py run` (module sha256 prefix `59dec4492f8d68a6`; MAG in three shards, MultiHop-RAG on the laptop); then `read` per set and `choose`.

### 7.1 Gates

- **G-U0**, **G-F0**, **G-F1**, **G-Q0** and **G-Q1** hold on all 30 development chunks; every gate file says PASS. **G-D1** holds on every set (the screen stops at a failure, and every stream finished).
- **G-W1** holds on every development question of the ten sets, and so do **G-R1**, **G-R2** and **G-R3**: this page's `r4d`, `fm50` and `qrank` equal the recorded pools of UNI6, UNI7 and UNI9 (golds and nodes) on every question. **G-V3** holds.
- Development questions whose E search stopped at the cap: 2Wiki 98, HotpotQA 3, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 376, Amazon 0; whose first PPR search did: 2Wiki 0, HotpotQA 0, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 2, Amazon 0.

### 7.2 The choice

| variant | lists fused | eligible | macro ALL | macro nodes | min ALL | sets at 0.95 |
| --- | --- | --- | --- | --- | --- | --- |
| `r4d` | A B C D | True | 93.14 | 2311 | 82.3 | 5 |
| `fm50` | A B C D E | True | 93.48 | 2311 | 82.3 | 5 |
| `qrank` | A Br C Dr | True | 93.46 | 2311 | 84.1 | 4 |
| `u6` | A B Br C D Dr | True | 93.69 | 2311 | 83.1 | 5 |
| **`u7`** | A B Br C D Dr E | True | **93.77** | 2311 | 83.1 | 5 |
| `qf50` | A Br C Dr E | True | 93.59 | 2311 | 84.1 | 5 |

The choice is **`u7`**: macro ALL 93.77 against `r4d`'s 93.14 (+0.63 points) and `fm50`'s 93.48 (+0.29), at the same pool.

### 7.3 Per set (development ALL in percent; in brackets the difference from `r4d` in points)

| set | `base` | `r4d` | `fm50` | `qrank` | `u6` | `u7` | `qf50` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 @2126 | 97.4 @2500 | 97.9 (+0.5) | 97.4 (+0.0) | 97.7 (+0.3) | 97.7 (+0.3) | 97.9 (+0.5) |
| HotpotQA | 97.9 @2122 | 98.7 @2500 | 99.2 (+0.5) | 99.2 (+0.5) | 99.2 (+0.5) | 99.0 (+0.3) | 99.2 (+0.5) |
| MetaQA | 81.5 @2124 | 91.4 @2500 | 91.4 (+0.0) | 88.0 (-3.4) | 91.7 (+0.3) | 92.2 (+0.8) | 88.8 (-2.6) |
| MultiHop-RAG | 100.0 @608 | 100.0 @609 | 100.0 (+0.0) | 100.0 (+0.0) | 100.0 (+0.0) | 100.0 (+0.0) | 100.0 (+0.0) |
| MuSiQue | 78.6 @2042 | 82.3 @2500 | 82.3 (+0.0) | 84.1 (+1.8) | 83.1 (+0.8) | 83.1 (+0.8) | 84.1 (+1.8) |
| SQuAD | 99.5 @2036 | 99.5 @2500 | 99.5 (+0.0) | 99.7 (+0.3) | 99.5 (+0.0) | 99.5 (+0.0) | 99.5 (+0.0) |
| WebQSP | 87.0 @2095 | 91.1 @2500 | 92.7 (+1.6) | 91.7 (+0.5) | 93.0 (+1.8) | 93.5 (+2.3) | 92.7 (+1.6) |
| Prime | 85.6 @2070 | 89.4 @2500 | 90.8 (+1.4) | 91.3 (+1.9) | 91.1 (+1.6) | 91.6 (+2.2) | 91.6 (+2.2) |
| MAG | 90.9 @2042 | 95.1 @2500 | 95.6 (+0.5) | 94.5 (-0.5) | 95.8 (+0.8) | 95.8 (+0.8) | 95.1 (+0.0) |
| Amazon | 79.4 @2065 | 86.5 @2496 | 85.4 (-1.0) | 88.5 (+2.1) | 85.9 (-0.5) | 85.4 (-1.0) | 87.0 (+0.5) |
| **macro** | 89.76 | **93.14** | **93.48** | **93.46** | **93.69** | **93.77** | **93.59** |

Sets at 0.95 with `u7`: 5 (2Wiki, HotpotQA, MultiHop-RAG, SQuAD, MAG).

### 7.4 What adding a list does (points, development)

| set | `u6` - `r4d` | `u6` - `qrank` | `u7` - `u6` | `u7` - `fm50` | `qf50` - `qrank` |
| --- | --- | --- | --- | --- | --- |
| 2Wiki | +0.3 | +0.3 | +0.0 | -0.3 | +0.5 |
| HotpotQA | +0.5 | +0.0 | -0.3 | -0.3 | +0.0 |
| MetaQA | +0.3 | +3.6 | +0.5 | +0.8 | +0.8 |
| MultiHop-RAG | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| MuSiQue | +0.8 | -1.0 | +0.0 | +0.8 | +0.0 |
| SQuAD | +0.0 | -0.3 | +0.0 | +0.0 | -0.3 |
| WebQSP | +1.8 | +1.3 | +0.5 | +0.8 | +1.0 |
| Prime | +1.6 | -0.3 | +0.5 | +0.8 | +0.3 |
| MAG | +0.8 | +1.3 | +0.0 | +0.3 | +0.5 |
| Amazon | -0.5 | -2.6 | -0.5 | +0.0 | -1.6 |
| **macro** | **+0.55** | **+0.23** | **+0.08** | **+0.29** | **+0.13** |

The columns, in order: `u6` - `r4d` = rank-split B, D beside the even ones; `u6` - `qrank` = even B, D beside the rank-split ones; `u7` - `u6` = E added to u6; `u7` - `fm50` = rank-split B, D added to fm50; `qf50` - `qrank` = E added to qrank.

### 7.5 Seconds per development chunk

| set | UNI9 s / chunk | UNI10 s / chunk | node scores | rank-split walk | E | ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 1412 | 1556 | 234 | 333 | 528 | 1.10 |
| HotpotQA | 904 | 1239 | 209 | 218 | 506 | 1.37 |
| MetaQA | 37 | 53 | 2 | 2 | 3 | 1.42 |
| MultiHop-RAG | 13 | 6 | 0 | 1 | 0 | 0.48 |
| MuSiQue | 223 | 283 | 5 | 59 | 31 | 1.27 |
| SQuAD | 93 | 126 | 1 | 13 | 6 | 1.35 |
| WebQSP | 998 | 1087 | 106 | 279 | 315 | 1.09 |
| Prime | 210 | 269 | 5 | 69 | 22 | 1.28 |
| MAG | 2888 | 2101 | 57 | 691 | 574 | 0.73 |
| Amazon | 377 | 483 | 39 | 100 | 167 | 1.28 |

### 7.6 Priors

| prior | called | the number |
| --- | --- | --- |
| P1 gates hold on all ten sets | held | section 7.1 |
| P2 the choice is a new variant | held | `u7` |
| P3 the choice's macro is at least 93.8 | not held | 93.77 |
| P4 on MetaQA the choice is within 1 point of `r4d` | held | +0.78 points |
| P5 the choice reaches 0.95 on at least five sets | held | 5 sets |
| P6 `u7` above `u6` | held | 93.77 against 93.69 |
| P7 the choice no more than 0.5 below `r4d` on any set | not held | lowest -1.04 (Amazon) |
| P8 a chunk at most 1.25 times UNI9's on every host set | not held | largest ratio 1.42 (MetaQA) |

Of the eight priors, 5 held and 3 did not.

### 7.7 Reading

- **One fusion of every order is the best development read of the UNI line.** `u7` reads 93.77, +0.63 points above `r4d` and +0.29 above `fm50` at the same pool, and reaches 0.95 on the same five sets. It falls short of P3's 93.8.
- **Most of the gain comes from putting the rank-split orders beside the even ones.** `u6` - `r4d` is +0.55. E adds only +0.08 on top of `u6`, against +0.34 when it is added to `r4d` (`fm50`). On most sets the feedback list and the rank split reach the same golds.
- **The union keeps MetaQA.** The rank split alone lost 3.4 points there (`qrank`). With the even orders beside it, `u6` is +0.3 and `u7` +0.8 (92.2), so P4 held. MetaQA's even orders keep their votes in the fusion, so its ranking is not lost.
- **WebQSP and Prime gain the most:** `u7` is +2.3 on WebQSP (93.5) and +2.2 on Prime (91.6), the largest gains among this page's variants (`qf50` ties on Prime).
- **The cost falls on Amazon.** There `qrank` gained +2.1, and `u7` reads -1.0 against `r4d` (P7 not held). MuSiQue keeps +0.8 of `qrank`'s +1.8. A likely reading, not measured here: with seven lists in one fusion, the even B, D and the E list outvote the rank-split lists. They put back the crowded neighbours the rank split had pushed out, and on the sets with the longest rows those neighbours displace golds.
- **Seconds:** a development chunk took 1.09 to 1.42 times UNI9's on the host sets (P8 not held; largest on MetaQA, HotpotQA and SQuAD). UNI10 also runs E, which UNI9 did not, and the two pages shared the host with different streams. The ratios are indicative, not controlled. MAG ran faster than under UNI9 (0.73).
- **The margins are small.** `u7` is +0.29 above `fm50` on 384 development questions per set. From development to held-out, `fm50` fell 0.37 points and `qrank` 0.61. Whether `u7` stays above `fm50` (93.11) on the held-out questions is the question of Amendment 1 (section 8), declared here before any held-out row.
- Nothing is adopted.

## 8. Amendment 1 (30 Nov 2026 21:55 IST, declared after the choice of section 7 and before any held-out chunk): the held-out run of `u7`

Section 4 puts the held-out run of a new choice in an amendment declared after the choice; this is it. The module is unchanged (sha256 prefix `59dec4492f8d68a6`), and so are the variant, the lists, the constants and the gates.

**Rows.** `zuni10.py screen --only u7 --chunks 0` runs on every set through `zfastx.py run` (5811c36c), on every chunk outside the development positions 0, 1, 2. It computes the walk alone (`base`) beside `u7`, which needs every list (A, B, Br, C, D, Dr, E). The rows are sharded by chunk position:
- on the host: 2Wiki six shards, MAG five, HotpotQA four, SQuAD two, and MetaQA, MuSiQue, WebQSP, Prime and Amazon one each;
- MultiHop-RAG on the laptop.

The memory asks follow the development rows' measured peaks: 2Wiki 17 GB, HotpotQA 15, MAG 9, WebQSP 8, Amazon 5 and 2 elsewhere. The chunk files go to `outputs/uni10/<set>/scr_u7_c*.npz`, the gate files to `gate_u7_*.json`.

**Gates.** G-U0, G-F0, G-F1, G-Q0 and G-Q1 on every held-out chunk (the screen stops at the first failure); G-W1 on every held-out question (the walk-alone column against UNI1's recorded whole-split `bfh3fu`).

**Read.**
- Per set: `read` gives ALL and the mean pool of `base` and `u7` on the held-out questions and on the whole split.
- Per set on the held-out questions, four paired differences, on the same questions:
  - `u7` minus `r4d`, with `r4d` from UNI6 Amendment 1's held-out chunk files;
  - `u7` minus `fm50`, with `fm50` from UNI7 Amendment 2's;
  - `u7` minus `qrank`, with `qrank` from UNI9 Amendment 1's;
  - `u7` minus `base`.
- Each difference gets an interval: a paired bootstrap over questions, by the formula of `zpl2g.paired`, with 2,000 resamples from a generator seeded 20261130 for each set and each comparison. Each also gets the call of the 1.0-point line (`zdrp2.gain_call`): ABOVE when the lower end is above +1.0 point, BELOW when the upper end is below −1.0 point, else LEVEL.
- Over the ten sets: the macro held-out ALL of `base`, `r4d`, `fm50`, `qrank` and `u7`, and the number of sets at 0.95 on the whole split.

Nothing is adopted here: the read is the held-out figure of the development choice.

**Priors (written before any held-out row of `u7`).**
- **H1.** G-U0, G-F0, G-F1, G-Q0, G-Q1 and G-W1 hold on every held-out chunk of the ten sets.
- **H2.** The held-out macro ALL of `u7` is above `fm50`'s (93.11, the highest held-out macro so far; development: +0.29 points).
- **H3.** The held-out macro ALL of `u7` is within 1.0 point of its development macro ALL (93.77).
- **H4.** Against `r4d` the call is BELOW on no set (development: Amazon −1.0).
- **H5.** Against `r4d` the call is ABOVE on at least one of WebQSP and Prime (development: +2.3 and +2.2).
- **H6.** On MetaQA `u7` is within 1.0 point of `r4d` on the held-out questions (`qrank` was −3.5).
- **H7.** On the whole split `u7` reaches 0.95 on at least five of the ten sets (development: five).

## 9. Results of Amendment 1 (read 1 Dec 2026 03:50 IST)

Every held-out chunk of the ten sets was run with `u7` and the walk beside it (module sha256 prefix `59dec4492f8d68a6`, through `zfastx.py run`; MultiHop-RAG on the laptop), then `read` per set. Held-out = every chunk at a position after 0, 1, 2. On the same questions, `r4d` is UNI6 Amendment 1's held-out record, `fm50` UNI7 Amendment 2's and `qrank` UNI9 Amendment 1's. The interval is the paired bootstrap over held-out questions of section 8 (the resampling of `zpl2g.paired`, 2,000 resamples, a generator seeded 20261130 for each set and each comparison); the call is the 1.0-point line of `zdrp2.gain_call`.

### 9.1 Gates

- **G-U0**, **G-F0**, **G-F1**, **G-Q0** and **G-Q1** hold on every held-out chunk of the ten sets: every held-out position is in the gate files (2Wiki 96, HotpotQA 55, MetaQA 74, MultiHop-RAG 6, MuSiQue 16, SQuAD 90, WebQSP 9, Prime 19, MAG 18, Amazon 10 chunks), every gate file says PASS, and no chunk entry carries a failure. G-Q0 checked 2Wiki 384, HotpotQA 220, MetaQA 296, MultiHop-RAG 24, MuSiQue 64, SQuAD 360, WebQSP 36, Prime 76, MAG 72, Amazon 40 questions.
- **G-W1** holds on every question of the ten sets: the walk-alone column equals UNI1's recorded `bfh3fu`; on the held-out questions it also equals the walk column of UNI6's, UNI7's and UNI9's held-out records question by question. **G-R1**, **G-R2** and **G-R3** still hold on every set.
- Held-out questions whose first PPR search stopped at the cap: 2Wiki 0, HotpotQA 0, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 3, Amazon 0.

### 9.2 Held-out and whole split per set

ALL in percent on the held-out questions; mean pools are 2,500 except where a set has fewer nodes (MultiHop-RAG 609).

| set | held-out questions | `base` | `r4d` | `fm50` | `qrank` | `u7` | `u7` development | whole split `u7` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 12,192 | 96.0 | 96.1 | 97.4 | 96.3 | 97.4 | 97.7 | 97.4 |
| HotpotQA | 7,021 | 98.5 | 98.8 | 99.0 | 99.0 | 99.0 | 99.0 | 99.0 |
| MetaQA | 9,401 | 81.6 | 92.2 | 92.2 | 88.7 | 92.7 | 92.2 | 92.6 |
| MultiHop-RAG | 746 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| MuSiQue | 2,033 | 83.1 | 85.9 | 85.6 | 87.0 | 86.3 | 83.1 | 85.8 |
| SQuAD | 11,489 | 99.5 | 99.6 | 99.5 | 99.6 | 99.5 | 99.5 | 99.5 |
| WebQSP | 1,119 | 85.8 | 89.7 | 90.3 | 90.3 | 91.7 | 93.5 | 92.1 |
| Prime | 2,432 | 83.7 | 86.8 | 88.0 | 88.6 | 89.2 | 91.6 | 89.5 |
| MAG | 2,281 | 90.2 | 95.9 | 96.1 | 94.9 | 96.3 | 95.8 | 96.2 |
| Amazon | 1,258 | 75.6 | 83.3 | 82.8 | 84.0 | 82.9 | 85.4 | 83.5 |
| **macro** | | 89.38 | 92.83 | 93.11 | 92.85 | **93.50** | 93.77 | 93.57 |

Sets at 0.95 with `u7` on the whole split: 5 (2Wiki, HotpotQA, MultiHop-RAG, SQuAD, MAG).

Paired differences of `u7` on the held-out questions, in points, with the 95 percent interval and the call:

| set | `u7` - `r4d` | call | `u7` - `fm50` | call | `u7` - `qrank` | call | `u7` - `base` | call |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | +1.3 [+1.0, +1.5] | ABOVE | -0.1 [-0.2, +0.0] | LEVEL | +1.1 [+0.9, +1.3] | LEVEL | +1.4 [+1.2, +1.6] | ABOVE |
| HotpotQA | +0.3 [+0.1, +0.4] | LEVEL | +0.0 [-0.1, +0.1] | LEVEL | +0.0 [-0.1, +0.1] | LEVEL | +0.5 [+0.3, +0.7] | LEVEL |
| MetaQA | +0.5 [+0.2, +0.7] | LEVEL | +0.4 [+0.2, +0.6] | LEVEL | +4.0 [+3.6, +4.4] | ABOVE | +11.1 [+10.5, +11.7] | ABOVE |
| MultiHop-RAG | +0.0 [+0.0, +0.0] | LEVEL | +0.0 [+0.0, +0.0] | LEVEL | +0.0 [+0.0, +0.0] | LEVEL | +0.0 [+0.0, +0.0] | LEVEL |
| MuSiQue | +0.4 [-0.1, +0.9] | LEVEL | +0.6 [+0.1, +1.1] | LEVEL | -0.7 [-1.3, -0.1] | LEVEL | +3.2 [+2.5, +4.1] | ABOVE |
| SQuAD | -0.1 [-0.1, -0.0] | LEVEL | +0.0 [-0.1, +0.1] | LEVEL | -0.1 [-0.2, -0.0] | LEVEL | +0.1 [+0.0, +0.2] | LEVEL |
| WebQSP | +2.0 [+1.1, +2.9] | ABOVE | +1.4 [+0.7, +2.2] | LEVEL | +1.3 [+0.5, +2.1] | LEVEL | +5.9 [+4.4, +7.3] | ABOVE |
| Prime | +2.5 [+1.8, +3.1] | ABOVE | +1.2 [+0.7, +1.7] | LEVEL | +0.6 [+0.0, +1.2] | LEVEL | +5.6 [+4.6, +6.5] | ABOVE |
| MAG | +0.4 [-0.0, +0.7] | LEVEL | +0.1 [-0.1, +0.4] | LEVEL | +1.4 [+0.8, +2.1] | LEVEL | +6.1 [+5.0, +7.1] | ABOVE |
| Amazon | -0.4 [-1.2, +0.4] | LEVEL | +0.2 [-0.6, +0.9] | LEVEL | -1.1 [-2.0, -0.2] | LEVEL | +7.3 [+5.7, +8.7] | ABOVE |
| **macro** | +0.67 | | +0.39 | | +0.65 | | +4.12 | |

### 9.3 Priors

| prior | called | the number |
| --- | --- | --- |
| H1 gates hold on every held-out chunk of the ten sets | held | section 9.1 |
| H2 held-out macro of `u7` above `fm50`'s | held | 93.50 against 93.11 (+0.39 points) |
| H3 held-out macro of `u7` within 1.0 point of its development macro (93.77) | held | 93.50 (-0.27 points) |
| H4 against `r4d` BELOW on no set | held | BELOW on none |
| H5 against `r4d` ABOVE on at least one of WebQSP and Prime | held | WebQSP ABOVE +2.0; Prime ABOVE +2.5 |
| H6 on MetaQA `u7` within 1.0 point of `r4d` | held | +0.5 points |
| H7 on the whole split `u7` reaches 0.95 on at least five sets | held | 5 sets |

Of the seven priors, 7 held and 0 did not.

### 9.4 Reading

- **The development choice holds on the held-out questions.** `u7` reads 93.50, 0.27 below its development macro. That is the highest held-out macro of the UNI line: +0.39 above `fm50`, +0.65 above `qrank` and +0.67 above `r4d`. All seven priors held.
- **Where it gains.** Against `r4d` the call is ABOVE on 2Wiki (+1.3), WebQSP (+2.0) and Prime (+2.5), and BELOW on no set. Against `qrank` it is ABOVE on MetaQA (+4.0), where the question rank alone loses: the even orders beside the rank-split ones keep MetaQA, as on development.
- **Where it does not.** Amazon is the lowest set (82.9). There `u7` is level with `r4d` (-0.4) and with `fm50`, and 1.1 points below `qrank` (still LEVEL by the 1.0-point line). On MuSiQue `u7` is 0.7 below `qrank`. On both, adding the even and fed-back orders to the question rank costs a little: the cost the union pays for holding MetaQA.
- **The whole split.** Five sets reach 0.95 (2Wiki, HotpotQA, MultiHop-RAG, SQuAD, MAG), as on development. MetaQA (92.6), WebQSP (92.1), Prime (89.5), MuSiQue (85.8) and Amazon (83.5) remain below.
- **What follows.** UNI13's relation-name split replaces `u7`'s split orders on the typed sets; its development choice `u7n` gains on MetaQA, WebQSP and Prime. Its held-out run is UNI13 Amendment 2. Nothing is adopted here.
