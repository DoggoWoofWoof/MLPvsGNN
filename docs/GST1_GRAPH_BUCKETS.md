# GST1: graph statistics of the ten datasets and the buckets they fall into

Declared 29 Nov 2026 03:24 IST, before any bucket of this page. Descriptive: no walk, no pool and no coverage target is run here; the page reads graph statistics that need no model and the figures UNI1 already filed. Module: `outputs/mp_unified/zgst1.py` (new; sha256 prefix `16727bbd5e6163a8`; self-test PASS before any row; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zpl5g.py`, `zuni1.py` and edits none of them.

## 1. Why

The user, 29 Nov: "use the graph statistics to help yourself determine we can divide all 10 graphs into buckets depending on their properties for proper analysis and understanding will help us later". UNI1 and UNI2 ask what one configuration does on ten graphs that differ a great deal (the length rule that lifts MetaQA by 14 points lowers WebQSP by 35). A bucket of graphs that behave alike is the unit in which a universal rule can be understood, a failure explained and a learned walk's training set designed. The buckets are made from the graphs' own numbers by a rule fixed here, not from the datasets' names or from how any walk did on them.

## 2. What is measured (per set)

From the graph and the questions, no walk (`zgst1.py collect`, the dense-only arm's stores: structural and ner, as in UNI1; the row of a node in a store is its neighbour list):

| id | feature | definition |
| --- | --- | --- |
| F1 | nodes | log10 of the number of nodes |
| F2 | mean row | log10 of the mean length of the non-empty rows (both stores pooled) |
| F3 | p99 row | log10 of the 99th percentile of the non-empty row lengths (pooled) |
| F4 | hub mass | the share of all entries that lie in rows longer than 50 (pooled) |
| F5 | empty nodes | the share of nodes with no row in either store |
| F6 | golds per question | the mean number of distinct gold nodes per question (all questions of the set) |
| F7 | gold row rank | the mean, over the gold nodes of all questions, of the share of nodes whose pooled row length is at most the gold's (0.5 = a gold's row is as long as the median node's; near 1 = golds are hubs) |

From UNI1's reach files (the figures UNI1 section 7 reads; the golds' distance from the five dense seeds over the same stores, uncapped, on the development chunks, to the depth searched):

| id | feature | definition |
| --- | --- | --- |
| F8 | head share | the share of golds in the dense top 200 |
| F9 | near share | the share of golds in the dense top 200 or within two hops of the seeds |

Also stored, not used for the buckets: the number of questions, the stores' entry counts, the row-length percentiles 50, 90, 95, 99, 99.9 and the maximum, the share of rows longer than 25 and 50.

## 3. The buckets (the rule)

`zgst1.py buckets`: the nine features of the ten sets are standardised (mean 0, population standard deviation 1 over the ten sets; a feature with no spread is dropped) and clustered by Ward's agglomerative method on Euclidean distance (`scipy.cluster.hierarchy.linkage`). The primary buckets are the cut into k = 3; the cuts at k = 2 and k = 4 are shown. Ties between merges go to the pair with the smaller set indices in the order of UNI1's `SETS`. The output also gives, per set, its distance to its bucket's centre in standard deviations, and the merge heights.

Joined afterwards as description (not used to build the buckets): UNI1's development table per set (ALL and pool of the choice `bfh3fu`, the change when the fixed length rule is added, the best of the sixteen variants and its family) and, when filed, the held-out figures.

## 4. Gates

- **G-G0.** Every set has its statistics file and its reach figures (UNI1 `read_<set>.json`, development part, with the reach block); a set with a missing input stops the page for that set, it is not filled in.
- **G-G1.** The module names no dataset in any branch (the ten names only come from UNI1's tuples).
- **G-G2.** The recomputed pooled row-length percentiles equal UNI2's `rowstats` figures on every set (same graph, same definition).

## 5. Priors (written before any bucket)

Disclosure: two of the pooled row-length lines that UNI2's `rowstats` printed were seen before this page was declared, MetaQA's (the median row 3 entries, the 99th percentile 27, 15.8 percent of the entries in rows longer than 50) and SQuAD's (median 30, 99th percentile 407, 77.9 percent of the entries in rows longer than 50). No other statistic of this page and no bucket had been seen; G5 was written with those two figures in view.

- **G1.** At k = 3 Prime, MAG and Amazon are in one bucket, and no other set is in it.
- **G2.** At k = 3 2Wiki, HotpotQA, SQuAD and MultiHop-RAG are in one bucket (MuSiQue may be with them).
- **G3.** At k = 3 MetaQA is not in the same bucket as WebQSP, Prime or Amazon (the sets on which the fixed length rule's sign is opposite).
- **G4.** F7 is above 0.8 on at least two sets (golds are hubs there), and the sets with F7 above 0.8 include WebQSP.
- **G5.** F4 (hub mass) ranges over more than a factor of 5 between the smallest and the largest set.
- **G6.** Within a k = 3 bucket the development ALL of `bfh3fu` spans less than 12 points, and between the buckets' means more than 5 points.

## 6. Rows

`collect` on the ten sets (graph loads on the host, minutes each; MultiHop-RAG on the laptop), `buckets` on the laptop. No other row (Amendment 1, section 8, adds `ppr`).

## 7. Results

Read 29 Nov 2026 04:39 IST, after `collect` and `ppr` on all ten sets and `buckets` on the laptop (`outputs/gst1/buckets.json`, module sha256 prefix `dd6d2c22afd912db`).

### 7.1 Gates

- **G-G0** holds: all ten sets have a statistics file and UNI1's reach figures (development chunks; searched depth in 7.2).
- **G-G1** holds by construction (the ten names come only from UNI1's tuples).
- **G-G2** (read per store, Amendment 2, section 9.2) holds on all ten sets: the structural and the ner store's non-empty rows, entries and row-length percentiles equal UNI2's `rowstats`.
- **G-G3** holds: the self-test passed on the host's copy (sha equal to the laptop's) before the first `collect`.
- **G-G4** (the dense top-200 share of `collect` within 0.03 of UNI1's development head share): FAILS on Prime, Amazon. Largest difference 6.8 points (Prime).
  Cause, read after the whole-split reach of the failing sets finished: the two figures are taken over different questions. `collect` reads every question of the set; the gate's comparison figure reads the three development chunks. On the whole split UNI1's head share equals `collect`'s to within 0.05 points on Prime, Amazon (asserted by the generator): Prime (development chunks 50.7 over 369 questions, whole split 43.9 over 2801 questions, `collect` 43.9); Amazon (development chunks 75.4 over 384 questions, whole split 72.2 over 1642 questions, `collect` 72.2). The gap is the development slice's, not a defect of `collect`; the gate as declared compared a whole-split figure with a slice figure, and it fails where the slice is not representative. Nothing in the statistics is changed by this.
  Section 8.4 says a failing set stops being read until its cause is stated here; `buckets` evaluates the gate inside the same command that clusters, so the clustering and the correlations below were computed before this cause was written, and the reading of the two sets was not stopped. Post-hoc check, not declared (`outputs/gst1/sens_head.json`, from a script that imports `zgst1.cluster_view` unchanged): with the core view's `R_head` (a development-chunk figure) replaced on every set by `collect`'s whole-split dense top-200 share, the partitions at k = 2, 3 and 4 are the same as the stored ones.

### 7.2 The statistics

Per set; the questions of the set for the text, question, gold and dense columns, the 128 questions of one chunk for the PPR columns, the development chunks for the reach columns. Words are whitespace-separated words of the node text.

| set | nodes | words/node | share of nodes at most 3 words | mean pooled row | p99 row | entries in rows over 50 | nodes with no row | largest component | golds/question | gold row rank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 5,989,847 | 74.4 | 1% | 22.0 | 124 | 41% | 5.4% | 94.5% | 2.44 | 0.75 |
| HotpotQA | 5,233,329 | 43.7 | 0% | 14.7 | 74 | 25% | 7.6% | 92.0% | 2.00 | 0.79 |
| MetaQA | 43,234 | 2.3 | 91% | 6.0 | 29 | 16% | 0.0% | 99.8% | 7.43 | 0.79 |
| MultiHop-RAG | 609 | 1746.0 | 0% | 82.5 | 196 | 91% | 0.2% | 99.8% | 2.64 | 0.55 |
| MuSiQue | 117,534 | 73.3 | 0% | 60.1 | 601 | 77% | 2.3% | 97.6% | 2.65 | 0.60 |
| SQuAD | 20,233 | 117.2 | 0% | 95.5 | 511 | 90% | 6.8% | 93.0% | 1.00 | 0.49 |
| WebQSP | 2,592,894 | 12.2 | 24% | 6.9 | 50 | 28% | 0.0% | 100.0% | 7.04 | 0.89 |
| Prime | 129,375 | 36.5 | 2% | 65.5 | 1002 | 90% | 0.0% | 100.0% | 2.47 | 0.81 |
| MAG | 1,872,968 | 57.7 | 49% | 27.8 | 179 | 52% | 0.0% | 100.0% | 2.83 | 0.79 |
| Amazon | 1,035,542 | 147.1 | 6% | 22.2 | 119 | 35% | 0.7% | 99.0% | 5.43 | 0.60 |

| set | relation types in use | ner entries also in structural | gold pairs (questions) | pairs adjacent (any store) | pairs within two hops | golds with no row | lexical cover |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 1 | 10.3% | 400 (200) | 45% | 52% | 0.3% | 68% |
| HotpotQA | 1 | 10.0% | 200 (200) | 83% | 86% | 0.2% | 71% |
| MetaQA | 9 | 2.2% | 1240 (200) | 0% | 100% | 0.0% | 0% |
| MultiHop-RAG | - | 0.0% | 499 (200) | 86% | 99% | 0.1% | 69% |
| MuSiQue | 1 | 8.3% | 200 (200) | 78% | 92% | 0.5% | 51% |
| SQuAD | 1 | 13.3% | none (one gold per question) | - | - | 7.6% | 59% |
| WebQSP | 7058 | 17.4% | 1444 (200) | 5% | 96% | 0.0% | 8% |
| Prime | 18 | 4.7% | 1360 (200) | 23% | 100% | 0.0% | 25% |
| MAG | 4 | 13.2% | 1131 (200) | 32% | 100% | 0.0% | 40% |
| Amazon | 5 | 2.5% | 1929 (200) | 24% | 83% | 0.5% | 56% |

| set | dense top 5 | dense top 200 | top-1 precision | UNI1 head (development) | golds within 1 hop | within 2 | within 3 | not reached | depth searched | PPR top 200 | PPR top 2,000 | dense top 200 (PPR chunk) | dense 200 or PPR 2,000 | not scored by PPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 59.9 | 70.2 | 89.3 | 69.1 | 97.8 | 98.7 | 99.8 | 0.2% | 3 | 94.4 | 96.1 | 71.9 | 98.4 | 1.0% |
| HotpotQA | 65.3 | 84.2 | 80.6 | 83.3 | 97.7 | 98.8 | 99.7 | 0.3% | 3 | 91.8 | 93.8 | 83.2 | 97.7 | 0.4% |
| MetaQA | 0.2 | 3.1 | 0.0 | 2.8 | 17.6 | 42.4 | 100.0 | 0.0% | 5 | 19.6 | 78.0 | 2.3 | 78.3 | 0.0% |
| MultiHop-RAG | 61.2 | 100.0 | 61.7 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0% | 5 | 96.6 | 100.0 | 100.0 | 100.0 | 0.0% |
| MuSiQue | 45.0 | 74.3 | 67.6 | 76.0 | 82.1 | 94.8 | 99.5 | 0.2% | 5 | 76.0 | 84.4 | 82.6 | 93.5 | 1.6% |
| SQuAD | 83.7 | 97.9 | 63.9 | 97.9 | 98.2 | 99.5 | 100.0 | 0.0% | 5 | 89.1 | 94.5 | 94.5 | 98.4 | 0.0% |
| WebQSP | 1.9 | 10.8 | 5.5 | 8.9 | 40.6 | 93.7 | 99.3 | 0.0% | 5 | 52.8 | 94.9 | 12.1 | 94.9 | 0.0% |
| Prime | 14.6 | 43.9 | 13.1 | 50.7 | 72.7 | 94.7 | 98.5 | 0.0% | 5 | 61.6 | 86.2 | 58.0 | 89.1 | 5.1% |
| MAG | 23.6 | 60.6 | 27.7 | 61.6 | 80.1 | 99.9 | 100.0 | 0.0% | 3 | 68.8 | 93.7 | 58.9 | 95.5 | 0.0% |
| Amazon | 20.3 | 72.2 | 39.0 | 75.4 | 79.6 | 95.1 | 98.4 | 0.1% | 5 | 51.3 | 73.4 | 77.9 | 88.7 | 3.0% |

### 7.3 The buckets

**core nine (primary)**: 9 features used.

| k | buckets |
| --- | --- |
| 2 | **1**: 2Wiki, HotpotQA, MultiHop-RAG, MuSiQue, SQuAD, Prime, MAG, Amazon ; **2**: MetaQA, WebQSP |
| 3 | **1**: 2Wiki, HotpotQA, MAG, Amazon ; **2**: MetaQA, WebQSP ; **3**: MultiHop-RAG, MuSiQue, SQuAD, Prime |
| 4 | **1**: 2Wiki, HotpotQA, MAG, Amazon ; **2**: MetaQA, WebQSP ; **3**: MultiHop-RAG, SQuAD ; **4**: MuSiQue, Prime |

Merge heights (last three, from the top): 8.83, 6.62, 3.69.

**graph only**: 44 features used; 4 duplicate column(s) not counted (G_ner_max_log10 = G_ner_in_max_log10, G_pool_empty = G_comp_isolated, G_pool_max_log10 = G_pool_in_max_log10, G_struct_max_log10 = G_struct_in_max_log10); dropped (no spread or a missing value): G_ner_inout_corr, G_pool_inout_corr, G_struct_directed, G_struct_inout_corr, G_struct_rel_entropy, G_struct_rel_in_use_log10, G_struct_rel_top_share, G_struct_reverse_share, G_struct_selfloop_share.

| k | buckets |
| --- | --- |
| 2 | **1**: 2Wiki, HotpotQA, MetaQA, MuSiQue, SQuAD, WebQSP, Prime, MAG, Amazon ; **2**: MultiHop-RAG |
| 3 | **1**: 2Wiki, HotpotQA, MuSiQue, SQuAD, WebQSP, Prime, MAG, Amazon ; **2**: MetaQA ; **3**: MultiHop-RAG |
| 4 | **1**: 2Wiki, HotpotQA, WebQSP, MAG, Amazon ; **2**: MetaQA ; **3**: MultiHop-RAG ; **4**: MuSiQue, SQuAD, Prime |

Merge heights (last three, from the top): 19.26, 13.34, 12.21.

**all statistics**: 73 features used; 5 duplicate column(s) not counted (G_ner_max_log10 = G_ner_in_max_log10, G_pool_empty = G_comp_isolated, G_pool_max_log10 = G_pool_in_max_log10, G_struct_max_log10 = G_struct_in_max_log10, QG_gold_row_rank = QG_gold_in_rank); dropped (no spread or a missing value): G_ner_inout_corr, G_pool_inout_corr, G_struct_directed, G_struct_inout_corr, G_struct_rel_entropy, G_struct_rel_in_use_log10, G_struct_rel_top_share, G_struct_reverse_share, G_struct_selfloop_share, QG_pair_adj_any, QG_pair_adj_ner, QG_pair_adj_struct, QG_pair_within2.

| k | buckets |
| --- | --- |
| 2 | **1**: 2Wiki, HotpotQA, MultiHop-RAG, MuSiQue, SQuAD, Prime, MAG, Amazon ; **2**: MetaQA, WebQSP |
| 3 | **1**: 2Wiki, HotpotQA, MuSiQue, SQuAD, Prime, MAG, Amazon ; **2**: MetaQA, WebQSP ; **3**: MultiHop-RAG |
| 4 | **1**: 2Wiki, HotpotQA ; **2**: MetaQA, WebQSP ; **3**: MultiHop-RAG ; **4**: MuSiQue, SQuAD, Prime, MAG, Amazon |

Merge heights (last three, from the top): 21.90, 19.83, 12.37.

### 7.4 Rank correlations with UNI1's development result

Spearman over the ten sets (uncorrected p; a feature with fewer than three distinct values, or a missing value on two or more sets, is not listed). (a) the development ALL of `bfh3fu`; (b) the change the fixed length rule makes (`bfh3fu_rl` minus `bfh3fu`). UNI1's development figures used:

| set | bfh3fu ALL | pool | with the length rule, change | best of the sixteen | its ALL |
| --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 | 2,126 | -0.3 | bfh3fu | 97.1 |
| HotpotQA | 97.9 | 2,122 | -0.8 | bfh3vr | 98.2 |
| MetaQA | 81.5 | 2,124 | +14.3 | bfh3fu_rl | 95.8 |
| MultiHop-RAG | 100.0 | 608 | +0.0 | c25h2 | 100.0 |
| MuSiQue | 78.6 | 2,042 | -2.1 | bfh3vr | 82.3 |
| SQuAD | 99.5 | 2,036 | -0.3 | c100h2 | 99.5 |
| WebQSP | 87.0 | 2,095 | -34.6 | bfh2fu | 87.5 |
| Prime | 85.6 | 2,070 | -14.1 | c100h2 | 86.2 |
| MAG | 90.9 | 2,042 | +0.8 | c25h3 | 92.4 |
| Amazon | 79.4 | 2,065 | -8.1 | bfh3vr | 79.7 |

**(a) the development ALL of bfh3fu**: 87 features listed, 5 with |rho| of at least 0.7 (about 2.1 would reach that by chance at p of 0.024 if the features were independent noise). The ten largest:

| feature | rho | p (uncorrected) | sets |
| --- | --- | --- | --- |
| P_union | +0.90 | 0.000 | 10 |
| P_ppr2000 | +0.83 | 0.003 | 10 |
| P_ppr200 | +0.75 | 0.013 | 10 |
| R_within2 | +0.73 | 0.016 | 10 |
| R_within1 | +0.72 | 0.019 | 10 |
| D_rank5 | +0.70 | 0.025 | 10 |
| D_rank50 | +0.68 | 0.029 | 10 |
| G_overlap_struct_in_ner | +0.68 | 0.029 | 10 |
| D_rank20 | +0.67 | 0.033 | 10 |
| D_all_in_200 | +0.66 | 0.038 | 10 |

**(b) the length rule's effect**: 87 features listed, 1 with |rho| of at least 0.7 (about 2.1 would reach that by chance at p of 0.024 if the features were independent noise). The ten largest:

| feature | rho | p (uncorrected) | sets |
| --- | --- | --- | --- |
| R_within3 | +0.91 | 0.000 | 10 |
| P_not_scored | -0.58 | 0.081 | 10 |
| D_seed_row_ratio_log10 | -0.52 | 0.126 | 10 |
| G_pool_gini | -0.50 | 0.143 | 10 |
| G_struct_in_top1pct | -0.48 | 0.160 | 10 |
| G_ner_inout_corr | +0.46 | 0.183 | 10 |
| G_struct_hub50 | -0.45 | 0.192 | 10 |
| G_pool_in_top1pct | -0.44 | 0.199 | 10 |
| G_struct_gini | -0.44 | 0.199 | 10 |
| G_struct_rel_in_use_log10 | -0.42 | 0.261 | 9 |

### 7.5 Priors G1 to G14 against the figures

- **G1: NOT HELD.** At k = 3 (core) Prime's bucket holds MultiHop-RAG, MuSiQue, SQuAD, Prime.
- **G2: NOT HELD.** The four are not in one bucket: 2Wiki in bucket 1; HotpotQA in bucket 1; MultiHop-RAG in bucket 3; SQuAD in bucket 3.
- **G3: NOT HELD.** MetaQA is in bucket 2 with WebQSP.
- **G4: HELD.** Gold row rank above 0.8 on WebQSP, Prime (2 sets); WebQSP 0.886.
- **G5: HELD.** Hub mass runs from 15.9% (MetaQA) to 90.8% (MultiHop-RAG): a factor of 5.7.
- **G6: NOT HELD.** Within-bucket spans of the development ALL: bucket 1 (2Wiki, HotpotQA, MAG, Amazon) 18.5 points, bucket 2 (MetaQA, WebQSP) 5.5 points, bucket 3 (MultiHop-RAG, MuSiQue, SQuAD, Prime) 21.4 points; bucket means 91.3, 84.2, 90.9 (range 7.1).
- **G7: NOT HELD.** Largest over smallest mean 769x (held); MetaQA 2.3 and WebQSP 12.2 words (not held); SQuAD, MuSiQue, HotpotQA, 2Wiki, MultiHop-RAG 117.2, 73.3, 43.7, 74.4, 1746.0 (held).
- **G8: HELD.** Above 5 percent on SQuAD; exactly zero on MetaQA, WebQSP, Prime, MAG (4 sets).
- **G9: NOT HELD.** At least 90 percent on 10 sets; under 50 percent on no set; smallest largest component 92.0% (HotpotQA).
- **G10: NOT HELD.** Of 9 sets with gold pairs, 9 have at least 50 percent of the pairs within two hops (2Wiki, HotpotQA, MetaQA, MultiHop-RAG, MuSiQue, WebQSP, Prime, MAG, Amazon) and 0 have under 20 percent (none); lowest 52.2% (2Wiki).
- **G11: NOT HELD.** G-G4 fails on Prime, Amazon.
- **G12: NOT HELD.** PPR top 200 below the dense top 200 on 4 sets (MultiHop-RAG, MuSiQue, SQuAD, Amazon); the union gains at least 5 points over the dense top 200 on 8 sets (2Wiki, HotpotQA, MetaQA, MuSiQue, WebQSP, Prime, MAG, Amazon); gains 2Wiki +26.5, HotpotQA +14.5, MetaQA +76.1, MultiHop-RAG +0.0, MuSiQue +10.9, SQuAD +3.9, WebQSP +82.8, Prime +31.2, MAG +36.6, Amazon +10.8.
- **G13: NOT HELD.** At k = 3 (graph only) Prime's bucket holds 2Wiki, HotpotQA, MuSiQue, SQuAD, WebQSP, Prime, MAG, Amazon.
- **G14: NOT HELD.** 53 graph-only features listed; 0 with |rho| of at least 0.8; the largest: G_pool_gini -0.50 (p 0.143), G_struct_in_top1pct -0.48 (p 0.160), G_ner_inout_corr +0.46 (p 0.183).

Held: G4, G5, G8. Not held: G1, G2, G3, G6, G7, G9, G10, G11, G12, G13, G14.

### 7.6 What it says

The words below were chosen after the figures above were read; the generator asserts every comparison they state, and nothing here is a rule or a choice.

1. **Most of the structure priors were wrong.** Three of fourteen held (G4, G5, G8); eleven did not. The three that held describe single statistics (G4: the gold nodes' rows are longer than 80 percent of all rows on WebQSP and Prime, golds are hubs there; G5: hub mass, the share of entries in rows longer than 50, runs from 15.9 percent on MetaQA to 90.8 percent on MultiHop-RAG; G8: more than 5 percent of the gold nodes have no row on SQuAD and exactly none on four sets). The priors that said which sets would sit together (G1, G2, G3, G13) and that a graph property would explain the results (G6, G14) did not hold.
2. **One stable finding: MetaQA and WebQSP are a bucket of their own.** They are together, and alone, in every cut of the core view (k = 2, 3 and 4) and together in the all-statistics view at k = 2 and 3. They are the two sets with the smallest node text (2.3 and 12.2 words per node), the lowest dense head (3.1 and 10.8 percent of golds in the dense top 200) and the largest gains from adding the PPR top 2,000 to the dense top 200 (+76.1 and +82.8 points). They are not alike in what UNI1's fixed length rule does to them (+14.3 on MetaQA, -34.6 on WebQSP): a bucket shares the statistics and the weak head, not the response to a rule.
3. **The buckets do not sort the results.** The three weakest sets of the chosen configuration on the development chunks (MuSiQue, Amazon, MetaQA, 78.6, 79.4, 81.5) sit in three different buckets of the core view at k = 3, and the bucket means differ by 7.1 points. A rule written per bucket would also be a rule per dataset in effect, which the user's ruling of 29 Nov (no rule specific to a dataset) rules out; the buckets are used here to read where results differ, not to set anything.
4. **Reach saturates, so some correlations are artifacts.** Within three hops UNI1's reach covers at least 98.4 percent of the golds on every set; the rank correlation of R_within3 with the length rule's effect (+0.91) is a correlation of near-ties and is not read as a graph law. No graph-only statistic reaches |rho| 0.8 with the rule's effect (G14), and the largest is G_pool_gini at -0.50 (p 0.143) among the graph-only ones above.
5. **What predicts the development ALL is how much of the gold set a cheap candidate set already holds.** The strongest correlation is P_union (+0.90, the share of golds in the dense top 200 or the PPR top 2,000), then the PPR top 2,000 and 200 and the reach within one and two hops: five features at |rho| of at least 0.7, against about 2.1 expected by chance, and they come from two families of measure (the golds a cheap candidate set holds, the golds a short walk reaches). This is the pool, not a graph law, and with ten sets it is descriptive.
6. **PPR is a pool lead, not an order lead.** The PPR top 200 alone holds fewer golds than the dense top 200 on four sets (MultiHop-RAG, MuSiQue, SQuAD, Amazon), so G12's first half failed; the dense top 200 or the PPR top 2,000 gains at least 5 points on eight sets. BRG2 found the support and PPR orders worse than the question's cosine as a walk order; the two readings agree: PPR adds candidates the cosine does not put in the head (largest where the node text is a name or a short phrase) and orders them worse.
7. **Caveats.** Ten sets, uncorrected p-values, about two of the eighty-seven correlations reaching 0.7 by chance; the PPR figures are one chunk of 128 questions per set; the reach figures are development chunks (7.1 on the head share of Prime and Amazon). The buckets are a description of the ten graphs; nothing is adopted from this page, no variant, no rule and no decision about the learned stage.


## 8. Amendment 1: every statistic, three views of the buckets, the rank correlations, one scoring read

Declared 29 Nov 2026 03:33 IST, before any row of this page (no `collect`, `ppr` or `buckets` has been run; the first module, sha `16727bbd5e6163a8`, was never run on a set). The user, 29 Nov, after section 1: "see every single statistic, avg words per node, degrees, link density, hop types, scoring or some PPR whatever can help us". The module of the page is, from here on, `outputs/mp_unified/zgst1.py` with sha256 prefix `5aff923c78bbcb0b` (self-test PASS); it also imports `zworld.py` (node texts, questions, the package record) and `zstk2.py`, and edits none of them. Sections 1 to 6 stand; this section adds to them, and section 5's priors G1 to G6 are read on the primary view (8.2).

**8.1 What `collect` stores per set** (`outputs/gst1/stats_<set>.json`; no walk, no model but the first stage's lists; the graph is the dense-only arm's, structural and ner, knn empty; MultiHop-RAG on the laptop):

| group | statistics |
| --- | --- |
| text | words per node (mean, median, 90th and 99th percentile, maximum; whitespace-separated), characters per node, the share of nodes of at most 3 words (name-only nodes) |
| questions | words per question; distinct golds per question (mean, median, maximum, share of questions with two or more); words per gold node; the lexical cover: per question the share of its distinct tokens (lower-case letters and digits, length at least 4, no stop list) that occur in some gold's text, mean over the questions |
| graph, per store (structural, ner, pooled) | entries, mean degree, link density (entries over n(n-1)), share of nodes with an empty row, row length of the non-empty rows (mean, percentiles 50, 90, 95, 99, 99.9, maximum), the share of rows and of entries in rows longer than 25 and longer than 50, the Gini of the row lengths, the largest in-degree, the share of the entries that point at the 1 percent of nodes with the largest in-degree, the correlation of log row length with log in-degree |
| hop types | from the package record: directed or not, reverse rows, self-loops, relation vocabulary; from the structural file's relation column: relation types in use, the commonest one's share, the entropy in bits; the share of ner entries also in structural and of structural entries also in ner (not computed above 150 million entries a store) |
| connectivity | weakly connected components of the pooled graph: their number, the largest one's share of the nodes, the share of nodes alone (not computed above 250 million pooled entries) |
| golds in the graph | the gold nodes' pooled row length against all nodes (the share of nodes with a row at most as long as the gold's, and the length against the mean), the same for in-degree, the share of gold nodes with no row; for the first 200 questions with two or more distinct golds (at most six golds each) the share of gold pairs adjacent in structural, in ner, in either, and within two hops (adjacent or a common neighbour over both stores) |
| dense first stage | the share of golds at rank at most 5, 20, 50, 200 and the list's depth; the share of questions with every gold in the top 200; top-1 precision; the share of the five seeds that are golds; the seeds' row length against the mean row length |

**8.2 Three views of the buckets** (`buckets`; each is Ward on standardised features as in section 3, k = 3 primary, 2 and 4 shown; population standard deviation over the ten sets; a feature with no spread or a missing value on any set is dropped and listed). Count-like and length-like features enter as log10. Primary view, `core`: the nine of section 2 (F1 to F9), the one priors G1 to G6 are read on. `graph_only`: every statistic of 8.1 that a graph has before any question (the nodes, text and graph groups): the view a dataset not yet seen would be placed in. `all`: every statistic of 8.1 with the reach figures of UNI1 (within 1, 2, 3 hops and not reached, development chunks) and, when read, the PPR figures of 8.3; about 80 features for ten sets, so a description, not a test. The page also stores, per feature, the Spearman rank correlation over the ten sets with (a) the development ALL of `bfh3fu` and (b) the change the fixed length rule makes to it (`bfh3fu_rl` minus `bfh3fu`, UNI1 section 7.1), with the uncorrected p-value and the number of sets used. At ten sets a |rho| of 0.7 is p near 0.024 and of 0.8 near 0.005, and of about 80 features about two reach 0.7 by chance, so a correlation is a lead only when the graph also explains it, never a rule by itself.

**8.3 One scoring read, `ppr`** (`outputs/gst1/ppr_<set>.json`; the 128 questions of chunk position 0 of the set's seeded order, UNI1's first development chunk). A truncated personalised PageRank from the five dense seeds over the pooled stores: the mass starts uniform on the seeds, each step passes a node's mass equally to its row's entries (pooled row length), and the score is the sum over steps 0 to 3 of 0.15 times 0.85 to the step times the mass of the step; a step that would gather more than 40 million entries stops the search for that question and the steps done are kept (counted per set). Read per set: the share of golds in the first 200 and in the first 2,000 scored nodes (ties to the lower node id), the share in the dense top 200 on the same questions, the share in the dense top 200 or the PPR top 2,000, and the share not scored. This describes what a seed-PPR scoring would add to the dense head; BRG2 found the support and PPR orders worse than the question's cosine as a walk order on five sets, and nothing here changes that.

**8.4 Gates added.** G-G3: the self-test passes on the host's copy (sha equal to the laptop's) before the first `collect`. G-G4: `collect`'s share of golds in the dense top 200 and UNI1's development head share differ by at most 0.03 on every set (the development chunks are not a different population); a set that fails stops being read until the cause is stated here.

**8.5 Priors added (before any row).** G1 to G6 are on the primary view; G13 on `graph_only`.

- **G7.** Words per node: the largest mean over the ten sets is more than 20 times the smallest; MetaQA and WebQSP have a mean of at most 6 words; SQuAD, MuSiQue, HotpotQA, 2Wiki and MultiHop-RAG each have a mean of at least 40.
- **G8.** The share of gold nodes with no row in the pooled stores is above 5 percent on at least one set and zero on at least three.
- **G9.** The largest weakly connected component holds at least 90 percent of the nodes on at least six sets and under 50 percent on at least one.
- **G10.** Of the sets with gold pairs, at least four have at least 50 percent of the pairs within two hops and at least two have under 20 percent.
- **G11.** G-G4 holds on all ten sets.
- **G12.** The PPR top 200 holds fewer golds than the dense top 200 on at least seven sets, and the dense top 200 or PPR top 2,000 exceeds the dense top 200 by at least 5 points on at least five sets.
- **G13.** On `graph_only` at k = 3 Prime, MAG and Amazon are in one bucket.
- **G14.** At least one `graph_only` feature has |rho| of at least 0.8 with the length rule's effect (b) over the ten sets.

**8.6 Rows added.** `collect` and `ppr` on the ten sets (host; MultiHop-RAG on the laptop), then `buckets` on the laptop.

## 9. Amendment 2: in-degree is row length, the pooled definition, and the two gates written into `buckets`

Declared 29 Nov 2026 03:44 IST, after eight of the ten `collect` files were read and before any `buckets` row and before the other two `collect` files and six of the `ppr` files were read. What had been read: the statistics files of Amazon, MAG, MetaQA, MultiHop-RAG, MuSiQue, Prime, SQuAD and WebQSP, and the `ppr` lines of MetaQA, MuSiQue, SQuAD and MultiHop-RAG; no bucket and no rank correlation. Module sha256 prefix `dd6d2c22afd912db` (self-test PASS); `collect` and `ppr` are unchanged (the rows already run stand), only `buckets` and its self-test changed.

**9.1 In-degree equals row length.** On all eight statistics files read the share of nodes whose in-degree is at most the gold's equals the share for the row length, to every printed digit, and the in-degree's correlation with the row length is 1: the stores the walk reads hold every link in both directions, so a node's in-degree is its row length. The in-degree columns of section 8.1 (`G_*_in_max_log10`, `QG_gold_in_rank`, `G_*_inout_corr`) therefore repeat the row columns and would count the same information twice in a Ward distance. The rule, applied to every view by the same code: a column that equals an earlier column (by name order) on every set to 1e-9 is listed under `duplicates` with the column it repeats and is not counted; a column with no spread or a missing value on a set is dropped as before. The in-degree figures stay in the statistics files (they are not an error, they are a fact about the stores), and the page's wording "in-degree" in 8.1 reads "in-degree (equal to the row length in the symmetric stores)".

**9.2 What "pooled" means, and G-G2.** On this page a node's pooled row length is the sum of its row lengths in the structural and the ner store (one value per node; `rows` = nodes with a non-empty pooled row). UNI2's `rowstats` pools differently: it lists the non-empty rows of every store as separate rows of one population (a node with a row in both stores counts twice), so its pooled percentiles are not comparable with this page's and G-G2 of section 4 as worded (pooled percentiles equal) cannot hold by construction. G-G2 is read per store instead: the structural and the ner store's number of non-empty rows, entries and row-length percentiles (50, 90, 95, 99, 99.9) equal UNI2's `rowstats` figures for the same store on every set (same graph, same definition). The correction stands as written here; section 4 is not rewritten.

**9.3 Gates in the code.** `buckets` computes G-G2 (9.2) and G-G4 (8.4) per set, writes them under `gates` in `buckets.json` and prints a PASS or the failing sets; a failing set is named on this page before its figures are used.

**9.4 One prior already known not to hold, stated now.** G7's clause "MetaQA and WebQSP have a mean of at most 6 words per node" is not held for WebQSP: the statistics file shows a mean of 12.2 words and 24 percent of nodes of at most 3 words (MetaQA: 2.3 words and 91 percent). The clause is called NOT HELD in the results; no prior is rewritten.
