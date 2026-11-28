# UNI2: the row-length rule with the length taken from the graph, one function for all ten datasets

Declared 29 Nov 2026 03:19 IST, before any number of this page. Development on the three screen chunks of every set, then one read on the others; nothing is adopted. Module: `outputs/mp_unified/zuni2.py` (new; sha256 prefix `03e2cf0836805dc5`; self-test PASS before any row; edit only through an amendment on this page). It imports `zuni1.py`, `zbrg1.py` and `zbrg9.py` and edits none of them.

## 1. Why

UNI1 (`docs/UNI1_UNIVERSAL_CELL_AND_REACH.md`, section 7.1) found that the fixed length rule of BRG8 to BRG10 (a row of at most 50 entries kept whole, a longer one cut at 3) does not carry as one option: on the same three-hop cell it takes MetaQA from 81.5 to 95.8 and WebQSP from 87.0 to 52.3, Prime from 85.6 to 71.5 and Amazon from 79.4 to 71.4 (development chunks). A fixed number of entries is a hub on one graph and an ordinary row on another, so a rule that names the number is a rule that has to be switched per dataset, which the user's ruling of 29 Nov excludes.

The same rule can be written as a function of the graph: a row is long when it is longer than most of the graph's own rows. UNI2 takes L as the p-th percentile of the lengths of the non-empty rows of the walk's own stores (structural and ner, pooled), the same p on every set, and cuts a longer row at H. One function, identical code on all ten, nothing fitted: the graph supplies L.

## 2. What runs

**Part A (description, no coverage number).** `zuni2.py rowstats` per set: the number of non-empty rows, the maximum, the percentile lengths (50, 90, 95, 99, 99.9), the share of rows and of entries in rows longer than 25 and longer than 50, per store and pooled, and the three lengths L the variants below use. This says what the fixed 50 was on each graph.

**Part B (screen).** The cell is UNI1's choice, `dense_top200+FULL:h3_bf_v2000~cs-fu` (the three-hop budget-following walk, fused order), under seven rules:

| variant | rule |
| --- | --- |
| `base` | none (the cell as it is) |
| `p95h3`, `p95h10` | L = the 95th percentile of the graph's row lengths, a longer row cut at 3 or 10 |
| `p99h3`, `p99h10` | L = the 99th percentile, cut at 3 or 10 |
| `p99.9h3`, `p99.9h10` | L = the 99.9th percentile, cut at 3 or 10 |

The length rule is `zbrg9.Rule(L, H)` (imported, as in UNI1). Per chunk of 128 questions every variant is run in its own pass; the golds in the pool and the pool size per question are written. Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (the chunks of UNI1). After the choice (section 4) the chosen variant alone is run on every other chunk (`--only VARIANT --chunks 0`). First stage, stores, budget and gates as in UNI1.

## 3. Gates

- **G-U0.** As in UNI1: the golds in the pool are between 0 and the question's golds and every pool is non-empty, on every chunk and variant.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-U1.** `base` equals UNI1's `bfh3fu` on the development chunks of every set: the same ALL and the same mean pool to the printed digits (`outputs/uni1/read_<set>.json`, variant `bfh3fu`, development part).
- **G-U2.** The module names no dataset in any branch (its only dataset names are UNI1's two tuples, imported).

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over the seven variants: eligible = mean pool at most 2,500 nodes on every set; among the eligible the largest macro mean of ALL over the ten sets; ties to the smaller macro pool, then to the earlier variant in the table. Written to `outputs/uni2/choice.json` before any held-out chunk is run. If `base` is chosen, nothing is run further and the result is that no graph-relative row rule helps as one configuration.

**Read.** Per set: ALL on the development part, the held-out part and the whole split of the chosen variant, its mean pool, beside `base` and beside UNI1's choice (the same variant), as differences with the call of the 1.0-point line (2,000 bootstrap resamples, seed 20261128, paired on questions) on the held-out part; the number of sets at 0.95 within 2,500 nodes. Part A as its own table. Nothing is adopted; the UNI1 and UNI2 choices are baselines for the learned stage.

## 5. Priors (written before any row)

- **R1.** G-U0, G-D1 and G-U1 hold on all ten sets.
- **R2.** Part A: the 99th percentile of the pooled row lengths is above 50 on at least five of the ten graphs and below 25 on at least one; the share of entries in rows longer than 50 ranges over more than a factor 10 across the ten graphs.
- **R3.** At least one `pXhY` variant lifts MetaQA's development ALL over `base` (81.5) by at least 5 points.
- **R4.** The variants with p = 99.9 lose under 2 points of development ALL against `base` on every set; at least one of `p95h3` and `p99h3` loses more than 5 points on at least one of WebQSP, Prime and Amazon.
- **R5.** The choice is not `base` and its macro development ALL is at least 1.0 point above `base`'s (89.76).
- **R6.** On the held-out part the chosen variant reaches 95 within 2,500 nodes on at most five of the ten sets.

## 6. Rows

`rowstats` on the ten sets (cheap); `screen --chunks 3` on the three development chunks of the ten sets (MultiHop-RAG on the laptop), sharded by chunk position as in UNI1; then `read` per set and `choose`. The held-out run of the chosen variant (if not `base`) follows in an amendment declared after the choice.

## 7. Results

Read 29 Nov 2026 04:43 IST, after the development screens on all ten sets, `read` per set and `choose` (`outputs/uni2/choice.json`, written 04:30 IST by the module of Amendment 1, sha256 prefix `3498d5a073b56db5`). The choice is `base`, so no held-out chunk is run and there is no whole-split figure on this page.

### 7.1 Gates

- **G-U0** holds on all ten sets: the three development chunks (positions 0, 1, 2) are in the gate files, every pool non-empty and every count of golds in the pool between 0 and the question's golds, for all seven variants.
- **G-D1** holds on all ten sets: `zuni2.py screen` stops before its first chunk when an identity of `arm_fails` fails, and no gate file carries the verdict FAIL. On 2Wiki and MAG the gate file of the first shard still says RUNNING (it holds positions 0 and 1, the third position was run by a second shard whose file says PASS); the three chunks' entries are all in the files, none with a G-U0 failure, and the three score files (`scr_dev_c*.npz`) of each set are the ones `read` used.
- **G-U1** holds on all ten sets: `base` has UNI1's `bfh3fu` development ALL and mean pool to the stored digits on the same questions (macro mean of ALL 89.76, the figure of UNI1's choice).
- **G-U2** holds: outside its docstrings the module has no string and no name that is a dataset's (the generator parses the module and checks; `read`, `screen` and `rowstats` take the set as a parameter from UNI1's tuples).

### 7.2 Part A: what the fixed 50 was on each graph (pooled structural and ner rows, non-empty rows)

| set | non-empty rows | largest row | p50 | p90 | p95 (L) | p99 (L) | p99.9 (L) | rows over 50 | entries in rows over 50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 9,349,270 | 158,021 | 6 | 28 | 41 | 82 | 325 | 3.2% | 29.0% |
| HotpotQA | 7,777,920 | 189,402 | 4 | 21 | 28 | 53 | 182 | 1.1% | 18.8% |
| MetaQA | 48,916 | 4,176 | 3 | 11 | 14 | 27 | 215 | 0.3% | 15.8% |
| MultiHop-RAG | 612 | 273 | 78 | 133 | 163 | 196 | 273 | 77.6% | 90.8% |
| MuSiQue | 204,533 | 14,294 | 13 | 63 | 97 | 331 | 1576 | 13.5% | 64.6% |
| SQuAD | 29,726 | 2,499 | 30 | 137 | 203 | 407 | 1020 | 34.3% | 77.9% |
| WebQSP | 3,388,065 | 130,076 | 2 | 11 | 17 | 37 | 190 | 0.7% | 26.8% |
| Prime | 158,975 | 17,355 | 5 | 110 | 184 | 871 | 2396 | 14.8% | 87.6% |
| MAG | 2,569,416 | 700,408 | 8 | 34 | 50 | 139 | 1036 | 5.0% | 44.8% |
| Amazon | 1,849,721 | 100,867 | 5 | 26 | 36 | 74 | 353 | 2.2% | 27.5% |

The lengths L of the three percentiles are the columns marked (L): a row longer than L is cut at H (3 or 10) by the variant. The share of rows over 50 is the share of non-empty rows; the entries are the entries of the pooled stores.

### 7.3 Development: ALL and pool per variant (three development chunks of every set)

ALL in percent for `base`, the change in points against `base` for the six variants; the last row is the macro mean over the ten sets.

| set | base | p95h3 | p95h10 | p99h3 | p99h10 | p99.9h3 | p99.9h10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 | -0.3 | -0.3 | +0.3 | +0.3 | +0.3 | +0.3 |
| HotpotQA | 97.9 | -1.0 | -0.5 | -0.8 | -0.5 | -0.5 | -0.3 |
| MetaQA | 81.5 | -10.9 | -2.3 | +8.3 | +9.1 | +6.0 | +5.2 |
| MultiHop-RAG | 100.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| MuSiQue | 78.6 | -1.8 | -1.3 | +2.9 | +3.1 | +0.0 | +0.0 |
| SQuAD | 99.5 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| WebQSP | 87.0 | -44.0 | -30.2 | -38.3 | -26.6 | -16.1 | -12.0 |
| Prime | 85.6 | -2.7 | -1.4 | +0.0 | +0.3 | +0.0 | +0.0 |
| MAG | 90.9 | +0.8 | +0.8 | +2.1 | +1.8 | +2.3 | +1.8 |
| Amazon | 79.4 | -8.9 | -7.3 | -7.8 | -6.2 | -4.2 | -3.6 |
| **macro** | 89.76 | -6.89 | -4.25 | -3.33 | -1.87 | -1.22 | -0.86 |

Mean pool per question (nodes), same chunks:

| set | base | p95h3 | p95h10 | p99h3 | p99h10 | p99.9h3 | p99.9h10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 2,126 | 2,140 | 2,132 | 2,133 | 2,129 | 2,129 | 2,127 |
| HotpotQA | 2,122 | 1,964 | 2,082 | 2,107 | 2,114 | 2,120 | 2,120 |
| MetaQA | 2,124 | 646 | 1,284 | 1,305 | 1,662 | 1,998 | 2,013 |
| MultiHop-RAG | 608 | 608 | 608 | 608 | 608 | 608 | 608 |
| MuSiQue | 2,042 | 2,059 | 2,048 | 2,051 | 2,045 | 2,043 | 2,042 |
| SQuAD | 2,036 | 2,046 | 2,041 | 2,044 | 2,040 | 2,038 | 2,037 |
| WebQSP | 2,095 | 325 | 698 | 567 | 1,059 | 1,861 | 1,984 |
| Prime | 2,070 | 2,066 | 2,064 | 2,070 | 2,070 | 2,071 | 2,071 |
| MAG | 2,042 | 2,071 | 2,052 | 2,061 | 2,050 | 2,046 | 2,044 |
| Amazon | 2,065 | 2,011 | 2,046 | 2,065 | 2,062 | 2,068 | 2,066 |

The budget is the same in every column (2,000 visited nodes). Where a cut leaves the walk with nothing to visit before the budget is spent, the pool is smaller: at `p95h3` 325 nodes on WebQSP against 2,095 for `base`, 646 on MetaQA against 2,124. On the other eight sets the pool is within 2 percent of `base`'s at every variant except HotpotQA (up to 7.5 percent smaller or larger), Amazon (up to 2.6 percent smaller or larger).

### 7.4 The choice (section 4, once, on development chunks)

| variant | eligible (pool at most 2,500 on every set) | macro ALL | macro pool | lowest ALL on a set | sets at 95 | largest pool |
| --- | --- | --- | --- | --- | --- | --- |
| base | yes | 89.76 | 1,933 | 78.6 | 4 | 2,126 |
| p95h3 | yes | 82.88 | 1,594 | 43.0 | 4 | 2,140 |
| p95h10 | yes | 85.51 | 1,706 | 56.8 | 4 | 2,132 |
| p99h3 | yes | 86.43 | 1,701 | 48.7 | 4 | 2,133 |
| p99h10 | yes | 87.89 | 1,784 | 60.4 | 4 | 2,129 |
| p99.9h3 | yes | 88.54 | 1,898 | 70.8 | 4 | 2,129 |
| p99.9h10 | yes | 88.90 | 1,911 | 75.0 | 4 | 2,127 |

**Chosen: `base`.** Every variant's macro ALL is below `base`'s (89.76); the best of the six is `p99.9h10` at 88.90 (-0.86 points). By section 4, nothing further is run: no graph-relative row rule helps as one configuration.

### 7.5 Priors R1 to R6 against the figures

- **R1: HELD.** G-U0, G-D1 and G-U1 hold on all ten sets (7.1).
- **R2: NOT HELD.** The 99th percentile of the pooled row lengths is above 50 on 8 sets (2Wiki, HotpotQA, MultiHop-RAG, MuSiQue, SQuAD, Prime, MAG, Amazon) and below 25 on 0 (none); the share of entries in rows over 50 runs from 15.8% (MetaQA) to 90.8% (MultiHop-RAG), a factor of 5.7.
- **R3: HELD.** MetaQA's development ALL against `base` (81.5): p95h3 -10.9, p95h10 -2.3, p99h3 +8.3, p99h10 +9.1, p99.9h3 +6.0, p99.9h10 +5.2; best p99h10 at +9.1 points.
- **R4: NOT HELD.** The p = 99.9 variants lose up to 16.1 points on a set (largest on WebQSP), not under the prior's 2; the larger loss of `p95h3` and `p99h3` is WebQSP 44.0, Prime 2.7, Amazon 8.9 points: above 5 on at least one.
- **R5: NOT HELD.** The choice is `base`.
- **R6: not run.** The choice is `base`, so no held-out chunk is run (section 4).

### 7.6 What it says

The words below were chosen after the figures above were read; the generator asserts every comparison they state, and nothing here is a rule or a choice beyond section 4's.

1. **No graph-relative row rule helps as one configuration.** The best variant, `p99.9h10`, is 0.86 points of macro ALL below `base`; all six are below it, and every one has a set it hurts by more than 5 points.
2. **Where a cut helps and where it hurts.** Some variant gains at least 1 point over `base` on MetaQA, MuSiQue, MAG; the largest gains are MetaQA +9.1 (`p99h10`), MuSiQue +3.1 (`p99h10`), MAG +2.3 (`p99.9h3`). Some variant loses at least 5 points on MetaQA, WebQSP, Amazon; the largest losses are WebQSP -44.0, MetaQA -10.9, Amazon -8.9.
3. **MetaQA and WebQSP, one GST1 bucket, respond in opposite directions.** MetaQA gains from 4 of the six cuts, up to +9.1 points; WebQSP loses with every one of the six, from -12.0 to -44.0. Both have short node text (2.3 and 12.2 words per node) and a weak dense head (3.1 and 10.8 percent of golds in the dense top 200), and their 99th percentiles are close (27 and 37 entries). One statistic of GST1 that differs between them in the direction of the result is the gold nodes' row rank, 0.886 on WebQSP (golds are hubs, GST1 G4) against 0.791 on MetaQA, a small difference. The likely reading, not tested on this page, is that a cut at L removes the path to a gold where the gold is itself a long row and removes only distraction where it is not.
4. **Part A against R2.** R2's second and third clauses did not hold: the lowest 99th percentile is MetaQA's at 27 (none under 25), and the share of entries in rows over 50 spans a factor of 5.7, not 10. The percentile does move with the graph (27 entries on MetaQA to 871 on Prime); the effect of cutting there does not move with it in a way one function can use: at `p99h10` MetaQA +9.1, Prime +0.3, WebQSP -26.6 points, while the cut falls at 27, 871 and 37 entries.
5. **What carries forward.** UNI2's choice equals UNI1's `bfh3fu` (89.76 macro on the development chunks, four of ten sets at 95), which section 4 already names a baseline for the learned stage. The levers left for the parameter-free part are the ordering of the walk and what a hub row is worth to a given question, not a threshold on a row's length (this agrees with the GP findings, which put the lever in the ordering and not in a filter). The page adopts nothing.


## 8. Amendment 1: the choice command's tie-break

Declared 29 Nov 2026 04:30 IST, after the development screens and the `read` of all ten sets (their per-variant development figures were printed by `read` and seen) and before any `choose` ran to the end. `zuni2.py choose` stopped with an error before it wrote `choice.json`: it calls `zuni1.choose_rule`, whose last tie-break takes the variant's place from UNI1's own variant tuple (`zuni1.VN`, sixteen names, no `base`), so the first UNI2 variant not in it raised `ValueError: tuple.index(x): x not in tuple`. No choice was computed. The rule of section 4 is not changed. `zuni2.py` gets its own `choose_rule(table, names)` that applies section 4 exactly (eligible = mean pool at most 2,500 nodes on every set; the largest macro mean of ALL over the ten sets; ties to the smaller macro mean pool, then to the earlier variant of the table in section 2); `cmd_choose` calls it; the self-test gets three checks (a tie on ALL and pool goes to the earlier variant; a set over 2,500 makes a variant ineligible however high its ALL; none eligible gives no choice). Nothing else in the module changes: `rowstats`, `screen` and `read` are byte-for-byte the code that produced the files already read (the sha below differs from section 1's only through these lines). Module sha256 prefix `3498d5a073b56db5` (self-test PASS on the laptop and on the host, shas equal).

UNI1's `choose` is not affected (its names are UNI1's own tuple).
