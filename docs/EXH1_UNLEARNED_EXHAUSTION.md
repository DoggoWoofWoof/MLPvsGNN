# EXH1: what kinds of graph the ten sets are, what each kind needs, and the ceiling of every parameter-free switch

Declared 1 Dec 2026 04:38 IST, before any number of this page.

- **Scope.** Development chunks only: the three chunks of every set that UNI1 to UNI13 screened. Nothing is adopted.
- **Module.** `outputs/mp_unified/zexh1.py`, new, sha256 prefix `ce7c0c85691294b7`. Its self-test passes on the laptop (10 checks). It is edited only through an amendment on this page.
- **What it runs.** It runs on the laptop and reads filed records only. It runs no walk and changes no record.
- **Input check.** `zexh1.py check` was run before this page was written. It prints the input gates and the shape of each view and no result:
  - 99 recorded configurations;
  - 4 ineligible (a pool above 2,500);
  - 30 equal on every question to an earlier one;
  - 65 kept.

## 1. Why

The user, 1 Dec, after the UNI14 rows started: check everything unlearned, so that exactly what is left to learn is known. That covers graph identification by graph features, clustering the graphs by type and common gates. Only once that is exhausted is the learned stage planned.

Later the same day: "if we can cluster the graphs and understand what are the types of graphs that exists of the 10 we have then we can generalize easily and understand what to keep for holdouts what generalization and it strengthes the paper as we have a emperical understand of the classification of graphs not just 4 random buckets as most of the papers".

The user's rulings stand:
- nothing is a rule for one dataset (29 Nov);
- the cap is 2,500 nodes per question (30 Nov);
- the learned stage is planned only after the parameter-free line is exhausted (30 Nov);
- PL8 stays undeclared.

What is already known:
- **GST1 clustered the ten sets** on graph statistics (Ward, k = 3, three views). It found one stable pair: MetaQA and WebQSP, the two name-only graphs. Its buckets did not sort the results, and its relation statistics were dropped because MultiHop-RAG and the STaRK sets had no value.
- **UNI8 switched among the old orders** on graph and question numbers. Left one graph out, it read 93.11 against the best fixed order's 93.14: no transfer.

Since then, UNI9 to UNI13 added the rank split, the fed-back list, the union and the relation split. UNI13's records give every set a relation-type count: 0 on MultiHop-RAG, 1 on the four other text sets, 4 to 7,058 on the typed sets.

The open questions are these. What kinds of graph are the ten, measured from the graph alone? What does each kind need, measured from what every recorded configuration does to it? Does the first tell the second? And how far could any switch among the recorded configurations go: per set (by type, by cluster, by the nearest graph, by a feature threshold) or per question?

## 2. Inputs (all filed)

- **Per-question files.** The development per-question files of UNI1 to UNI7 and UNI9 to UNI13 (`outputs/uniN/<set>/scr_dev_c*.npz`).
  - UNI13 covers the five sets with two or more relation types. On the other five, UNI13's G-L1 builds its variants from UNI10 (`base`, `r4d`, `qrank`, `u7`, with `nr4`, `nqrank` and `u7n` equal to `r4d`, `qrank` and `u7`) and UNI9 (`pB`, `pBrank`, with `pBn` and `pBnq` equal to them).
  - UNI8's orders are not among the configurations: its files hold depths, not pools.
  - UNI14's rows are still running, so UNI14 is not an input.
- **GST1's statistics** (`outputs/gst1/buckets.json`, "values").
- **UNI13's relation records** (`outputs/uni13/<set>/names.json`, "types").
- **UNI8's twelve question numbers** (`outputs/uni8/<set>/scr_c*.npz`, chunk positions 0 to 2): the dense head's top score and gap, the walk's and the dense list's top-100 mass, the walk's size, their overlap, the seeds' row length and relation share, the reach within 1, 2 and 3 steps, and the cut flag.
- **LNK1's census reads** (`outputs/lnk1/read_<set>.json`).

A configuration is **eligible** when every development question's pool has at most 2,500 nodes on every set. A configuration equal to an earlier one, in its complete bits and pool sizes on every question of every set, is counted once, under the earlier name; the page order is UNI1, UNI2, ..., UNI13.

## 3. Part T: the kinds of graph

Each set is a point in four views.

**G: the graph.** Deployable: no gold is used, so a new graph can be placed. It has 49 columns:
- GST1's 44 graph-only statistics (size, text, degree, concentration, sparsity, overlap);
- three relation statistics: the type count as log10(1 + types) from UNI13's records, GST1's relation entropy and the top type's share. MultiHop-RAG has no structural store, so its entropy is set to 0 and its top share to 1;
- two question numbers without golds: words per question and the dense seeds' row ratio.

Every column is standardised over the ten sets (population standard deviation). Each family is weighted 1/sqrt(its size), so that a family with many columns, such as concentration (15), counts as much as one with two, such as overlap. Families: size 5, text 6, degree 12, concentration 15, sparsity 4, overlap 2, relation 3, question 2.

**T: the task.** It uses the development golds, so it is a description only. It holds 27 of GST1's statistics, standardised and family-weighted:
- question-gold 5;
- gold-in-graph 4;
- dense head 8;
- reach 5;
- PPR 5.

The four gold-pair statistics have no value on every set and are dropped.

**N: the need.** For each set, the development ALL of every eligible configuration minus the set's walk alone (UNI1 `bfh3fu`), in points. There are 64 columns, with no standardisation: one unit for all. Each UNI page is a family, weighted 1/sqrt(its configurations). This is the set's response to every lever the parameter-free line tried. **N_shape** is the same with each set's mean gain subtracted: which levers help it most, apart from how much everything helps.

**M: the misses.** LNK1's class shares of the golds `r4d` misses: ORDER, CROWDED, NO_PATH, CUT.

**Kinds.**
- Per view, Ward clusters are cut at k = 2, 3, 4 and 5. k is chosen by the mean silhouette on the view's distance, with ties going to the smaller k. Average linkage at the same k is shown beside it.
- Stability: 1,000 bootstrap replicates at the chosen k (seed 20261201). In G and T the columns are resampled within each family; in N the questions are resampled within each set.
- A **stable kind** is a connected group of sets co-assigned in at least 80 percent of the replicates.

So the number of kinds is read from the data, not set in advance.

**Does the graph tell the need?**
- For each pair of views, the Mantel rank correlation of their 45 pairwise distances. The one-sided p is exact, over all 10! = 3,628,800 relabellings of the ten sets.
- The same against N and N_shape for each column of G and T and for each family, with Holm's correction within the view.
- The adjusted Rand index of the G and N partitions, with its exact p. At fixed cluster sizes the index rises with the number of pairs together in both partitions, so that count is the permuted statistic.

**Folds for the learned stage.**
- The holdout folds are fixed here, from the G view, because a new graph can only be placed by its own features.
- Each stable G kind of two or more sets is one fold, held out together.
- A set in no stable group is its own fold.
- A kind held out whole is the hardest generalisation the ten sets allow: no set of its kind is seen.

## 4. Part B: the ceilings

Over the eligible configurations:
- **F\***: the best fixed configuration, by macro development ALL over the ten sets (ties to the earlier).
- **O_set**: each set takes its own best configuration. This is the ceiling of every set-level switch among the recorded configurations, whatever its features: graph kinds, clusters, nearest graphs, thresholds.
- **O_q**: a question counts as complete if any configuration completes it. This is the ceiling of every question-level switch.
- **The best fixed pair under a per-question oracle**: the ceiling of any two-way question switch.

## 5. Part C: the switches, each set read by a rule built on the other nine

| family | the rule built on the nine training sets | the held-out set takes |
| --- | --- | --- |
| C1 | the configuration with the best training macro | it |
| C2 | one G column and one threshold (midpoints of the training values), a configuration on each side, or no split (ties to no split, then the earlier column and threshold) | its side's configuration |
| C3 (k = 2, 3) | Ward clusters of the training sets in G, standardised on the nine, each cluster's best configuration | its nearest centre's configuration |
| C4 (k = 1, 2, 3) | none | the configuration best on its k nearest training graphs in G, standardised on the nine |
| C5 | one of UNI8's twelve question numbers, one threshold at a decile (10 to 90) of the pooled training questions' values, a configuration on each side (a missing value goes to the upper side), or no split | per question, its side's configuration |
| C6 | a C2 split of the training sets, then within each branch its best C5 rule | its branch's rule, per question |

A family **carries** only if both hold:
- its left-one-out macro is at least 1.0 point above C1's;
- no set reads more than 1.0 point below its own C1 read.

A family that carries is not adopted here: it is read on the held-out chunks through an amendment first. Each family's in-sample fit (trained and read on all ten) is shown beside it, so that the gap between fit and transfer can be seen.

## 6. Gates

- **G-E0.** Every configuration's rows on a set have UNI1 `bfh3fu`'s development question ids and gold counts. The run stops otherwise.
- **G-E1.** The development ALL and mean pool recomputed here equal each page's filed `read_<set>.json`, to 1e-12 and 1e-9.
- **G-E2.** UNI13's `one_type` flag is true exactly where UNI13 has no development file.
- **G-E3.** UNI8's development question ids equal UNI1's on every set.
- **G-E4.** The G view has a value in every cell after the declared relation fill.

`check` passed G-E0 to G-E4 before this page was written.

## 7. Priors (before any number)

- **T1.** In G, MetaQA and WebQSP are in one stable kind.
- **T2.** In N, at the chosen k, MetaQA, WebQSP and Prime share a Ward cluster.
- **T3.** The Mantel test of G against N has p of at least 0.05: at ten sets, the graph alone does not tell the needs.
- **T4.** The Mantel test of T against N has p below 0.05.
- **T5.** Among G's families against N, relation has the largest rank correlation.
- **T6.** N has at most two stable kinds of two or more sets.
- **E1.** F\* is UNI13's `u7n`.
- **E2.** O_set is less than 1.0 point above F\*. Every set-level switch is then closed by its ceiling, whatever its features.
- **E3.** O_q is at least 3.0 points above F\*.
- **E4.** The best fixed pair under a per-question oracle is at least 2.0 points above F\*.
- **E5.** None of C2, C3 and C4 carries.
- **E6.** Neither C5 nor C6 carries.
- **E7.** C2, C3 and C4 each read below C1 left one out.

## 8. What follows from the result

- **If E2 holds,** no switch among the recorded configurations at the level of a set can carry, by graph kind or otherwise. The kinds still describe the ten graphs, and they set the folds. If E2 fails, C2 to C4 say whether graph features find the room.
- **The question-level room.** O_q minus F\* is the room left per question. C5 and C6 say how much of it simple question numbers reach. What they do not reach, and what lies beyond O_q (the golds that no recorded pool holds), is the learned stage's target.
- **Part D, the census of what `u7n` misses, is not run here.** For each missed gold it would record its rank in each list, its walk class and whether any list within 2,500 or 5,000 nodes holds it. It follows as Amendment 1, with its module, before any census row. It sorts the misses into:
  - ordering (in some list, not in the pool): learned ranking;
  - walk (reachable, in no list): learned walk;
  - links (no path): link work.

## 9. Rows

One command on the laptop:

```
python -E -P -B outputs/mp_unified/zexh1.py run
```

It writes `outputs/exh1/bounds.json`, `gates.json` and `taxonomy.json`. The results are section 10.

## 9.1 Amendment 1: a set with no missed gold in M

Declared 1 Dec 2026 04:39 IST, after the first `run`.

- **What happened.** The first `run` (module `ce7c0c85691294b7`) wrote `bounds.json` and `gates.json`, then stopped while building the M view. LNK1's census for MultiHop-RAG has no class block because `r4d` misses no gold there: 0 of 1,010 golds missed, ALL 1.0.
- **The fix.** A set whose census records no missed gold takes M shares of zero (nothing missed). A set with missed golds but no class block still stops the run. Nothing else changes.
- **The module** is now sha256 prefix `60880b07fd0f4e23`; its self-test passes (10 checks).
- **The rerun.** `run` runs once more on the same inputs. The first run's `bounds.json` and `gates.json` are kept in `outputs/exh1/run1/`. The rerun's files must equal them in every field except the time stamp and the module sha; section 10 says whether they do.

## 9.2 Amendment 2: kinds at every cut, and a fold rule that leaves something to train on

Declared 1 Dec 2026 04:44 IST, after `run`'s results were read, so this is a choice made after the result. It changes no number of `run`.

- **What happened.** In G the silhouette chooses k = 2: MultiHop-RAG alone against the other nine, stable in the bootstrap. Section 3's fold rule then gives one fold of nine sets, which would leave a single set to train on. As written, the rule is unusable.
- **The new command, `kinds`.** For G, T and N at every k from 2 to 5 it records:
  - the Ward groups;
  - 1,000 bootstrap replicates at that k (seed 20261201 + k; columns resampled within families for G and T, questions within sets for N);
  - each group's smallest within-group co-assignment.

  A group is **stable** when that smallest value is at least 0.8; a group of one set is stable.
- **The fold rule, replacing section 3's.** The folds are the G groups at the largest k at which every G group is stable. If no k qualifies, the folds are leave one graph out. The silhouette still picks the single description of section 10; the folds use the deepest cut the bootstrap supports.
- **The module** is now sha256 prefix `3790fb583d5c10f9`; its self-test passes (10 checks). `run`'s outputs do not change, since `kinds` is a separate command. It writes `outputs/exh1/kinds.json`.

## 10. Results (read 1 Dec 2026 04:47 IST)

`run` with the module of Amendment 1 (`60880b07fd0f4e23`), then `kinds` with the module of Amendment 2 (`3790fb583d5c10f9`); about three minutes on the laptop.

### 10.1 Gates

- **G-E0 to G-E4 hold.** Every one of the 99 recorded configurations has UNI1 `bfh3fu`'s development question ids and gold counts on every set. The development ALL and mean pool recomputed here equal every filed read.
- **The rerun of Amendment 1** reproduces the first run's `bounds.json` and `gates.json` in every field but the time and the module sha.
- **Configurations.** Of 99 recorded: 4 ineligible (`uni4:h700`, `uni4:h2000`, `uni6:r3n3500`, `uni6:r3n5000`); 30 equal to an earlier one on every question; 65 kept.

### 10.2 The ceilings (development ALL in percent)

| set | F\* (`uni13:u7n`) | the set's best configuration | O_set | O_q | O_q - F\* |
| --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.7 | `uni7:dm20` | 97.9 | 99.0 | +1.3 |
| HotpotQA | 99.0 | `uni7:dm20` | 99.5 | 99.5 | +0.5 |
| MetaQA | 95.6 | `uni13:pBn` | 97.1 | 99.0 | +3.4 |
| MultiHop-RAG | 100.0 | `uni1:c25h2` | 100.0 | 100.0 | +0.0 |
| MuSiQue | 83.1 | `uni11:pqrank` | 85.7 | 91.7 | +8.6 |
| SQuAD | 99.5 | `uni5:rr3` | 99.7 | 100.0 | +0.5 |
| WebQSP | 97.4 | `uni13:u7n` | 97.4 | 97.7 | +0.3 |
| Prime | 94.6 | `uni13:u7n` | 94.6 | 96.7 | +2.2 |
| MAG | 96.4 | `uni13:u7n` | 96.4 | 97.7 | +1.3 |
| Amazon | 85.7 | `uni9:qexp` | 88.8 | 91.1 | +5.5 |
| **macro** | **94.87** | | **95.71** | **97.23** | +2.35 |
| sets at 0.95 | 7 | | 7 | 8 | |

The best fixed pair under a per-question oracle is `uni9:qrank` with `uni13:pBn`: 95.79, +0.91 against F\*. The next best fixed configurations: `uni13:nr4` 94.51; `uni13:nqrank` 94.45; `uni10:u7` 93.77; `uni10:u6` 93.69.

### 10.3 The switches, left one graph out (development ALL in percent)

| family | macro | minus C1 | lowest set minus C1 | sets at 0.95 | carries | in-sample fit |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | 94.43 | +0.00 | +0.0 | 6 | no | 94.87 |
| C2 | 94.29 | -0.14 | -3.5 | 6 | no | 95.32 |
| C3k2 | 94.43 | +0.00 | +0.0 | 6 | no | |
| C3k3 | 94.90 | +0.47 | -0.8 | 7 | no | |
| C4k1 | 94.46 | +0.03 | -5.4 | 7 | no | |
| C4k2 | 95.05 | +0.62 | -0.8 | 7 | no | |
| C4k3 | 94.85 | +0.41 | -0.8 | 7 | no | |
| C5 | 94.51 | +0.07 | -2.9 | 6 | no | 95.18 |
| C6 | 94.68 | +0.25 | -3.5 | 7 | no | 95.63 |

Per set, left one graph out:

| set | C1 | C2 | C3k3 | C4k2 | C5 | C6 |
| --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.7 | 97.4 | 97.4 | 97.7 | 97.7 | 97.4 |
| HotpotQA | 99.0 | 98.7 | 99.2 | 98.7 | 99.0 | 99.0 |
| MetaQA | 91.1 | 95.6 | 95.6 | 95.6 | 95.6 | 95.1 |
| MultiHop-RAG | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| MuSiQue | 83.1 | 84.1 | 82.3 | 84.4 | 83.1 | 83.9 |
| SQuAD | 99.5 | 99.5 | 99.7 | 99.5 | 99.7 | 99.5 |
| WebQSP | 97.4 | 94.5 | 97.4 | 97.4 | 94.5 | 97.4 |
| Prime | 94.6 | 91.1 | 93.8 | 93.8 | 93.8 | 91.1 |
| MAG | 96.4 | 96.4 | 96.1 | 96.1 | 96.1 | 96.4 |
| Amazon | 85.7 | 85.7 | 87.5 | 87.5 | 85.7 | 87.2 |

What C1 picks when a set is held out: MetaQA `uni13:nqrank`; every other set `uni13:u7n`.

### 10.4 The kinds

| view | silhouette k = 2, 3, 4, 5 | chosen k | Ward groups at the chosen k | stable kinds (co-assigned in at least 80 percent) |
| --- | --- | --- | --- | --- |
| G | 0.42, 0.26, 0.24, 0.15 | 2 | {2Wiki, HotpotQA, MetaQA, MuSiQue, SQuAD, WebQSP, Prime, MAG, Amazon}; {MultiHop-RAG} | {2Wiki, HotpotQA, MetaQA, MuSiQue, SQuAD, WebQSP, Prime, MAG, Amazon}; {MultiHop-RAG} |
| T | 0.41, 0.18, 0.18, 0.17 | 2 | {2Wiki, HotpotQA, MultiHop-RAG, MuSiQue, SQuAD, Prime, MAG, Amazon}; {MetaQA, WebQSP} | {2Wiki, HotpotQA, MultiHop-RAG, MuSiQue, SQuAD, Prime, MAG, Amazon}; {MetaQA, WebQSP} |
| N | 0.46, 0.41, 0.33, 0.31 | 2 | {2Wiki, HotpotQA, MetaQA, MultiHop-RAG, MuSiQue, SQuAD, Prime, MAG, Amazon}; {WebQSP} | {2Wiki, HotpotQA, MultiHop-RAG, MuSiQue, SQuAD, Prime, MAG, Amazon}; {MetaQA}; {WebQSP} |
| N_shape | 0.51, 0.37, 0.33, 0.31 | 2 | {2Wiki, HotpotQA, MetaQA, MultiHop-RAG, MuSiQue, SQuAD, Prime, MAG, Amazon}; {WebQSP} | (no bootstrap) |
| M | 0.48, 0.44, 0.35, 0.28 | 2 | {2Wiki, MetaQA, MultiHop-RAG, MuSiQue, SQuAD, WebQSP, Prime, MAG, Amazon}; {HotpotQA} | (no bootstrap) |

Every cut, with each group's smallest within-group co-assignment over 1,000 replicates at that cut (`kinds`, Amendment 2):

| view | k | groups (smallest within-group co-assignment) |
| --- | --- | --- |
| G | 2 | {2Wiki, HotpotQA, MetaQA, MuSiQue, SQuAD, WebQSP, Prime, MAG, Amazon} 0.96; {MultiHop-RAG} |
| G | 3 | {2Wiki, HotpotQA, MuSiQue, SQuAD, Prime, MAG, Amazon} 0.56; {MetaQA, WebQSP} 0.92; {MultiHop-RAG} |
| G | 4 | {2Wiki, HotpotQA, MuSiQue, SQuAD, Prime, MAG, Amazon} 0.41; {MetaQA}; {MultiHop-RAG}; {WebQSP} |
| G | 5 | {2Wiki, HotpotQA, MuSiQue, SQuAD} 0.76; {MetaQA}; {MultiHop-RAG}; {WebQSP}; {Prime, MAG, Amazon} 0.72 |
| T | 2 | {2Wiki, HotpotQA, MultiHop-RAG, MuSiQue, SQuAD, Prime, MAG, Amazon} 0.85; {MetaQA, WebQSP} 1.00 |
| T | 3 | {2Wiki, HotpotQA, MultiHop-RAG, SQuAD} 0.41; {MetaQA, WebQSP} 0.97; {MuSiQue, Prime, MAG, Amazon} 0.66 |
| T | 4 | {2Wiki, HotpotQA, MultiHop-RAG} 0.50; {MetaQA, WebQSP} 0.83; {MuSiQue, Prime, MAG, Amazon} 0.43; {SQuAD} |
| T | 5 | {2Wiki, HotpotQA, MultiHop-RAG} 0.40; {MetaQA, WebQSP} 0.48; {MuSiQue, Amazon} 0.66; {SQuAD}; {Prime, MAG} 0.55 |
| N | 2 | {2Wiki, HotpotQA, MetaQA, MultiHop-RAG, MuSiQue, SQuAD, Prime, MAG, Amazon} 0.73; {WebQSP} |
| N | 3 | {2Wiki, HotpotQA, MultiHop-RAG, MuSiQue, SQuAD, Prime, MAG, Amazon} 0.83; {MetaQA}; {WebQSP} |
| N | 4 | {2Wiki, HotpotQA, MultiHop-RAG, SQuAD, Prime, MAG} 0.84; {MetaQA}; {MuSiQue, Amazon} 0.56; {WebQSP} |
| N | 5 | {2Wiki, HotpotQA, MultiHop-RAG, SQuAD} 1.00; {MetaQA}; {MuSiQue, Amazon} 0.48; {WebQSP}; {Prime, MAG} 0.76 |

Amendment 2's fold rule takes k = 2: {2Wiki, HotpotQA, MetaQA, MuSiQue, SQuAD, WebQSP, Prime, MAG, Amazon}; {MultiHop-RAG}.

### 10.5 Does the graph tell the need?

Mantel rank correlations of the 45 pairwise distances; one-sided p exact over all 3,628,800 relabellings.

| views | rho | p |
| --- | --- | --- |
| G~N | +0.28 | 0.1810 |
| T~N | +0.60 | 0.0148 |
| G~T | +0.52 | 0.0269 |
| G~N_shape | +0.25 | 0.1971 |
| T~N_shape | +0.53 | 0.0290 |
| G~M | +0.36 | 0.1080 |
| T~M | +0.09 | 0.3418 |
| N~M | -0.26 | 0.7919 |

| partitions (Ward, chosen k) | adjusted Rand | p |
| --- | --- | --- |
| G~N | -0.11 | 1.0000 |
| T~N | +0.52 | 0.2000 |
| G~T | -0.13 | 1.0000 |
| G~M | -0.11 | 1.0000 |

Per family against N (Holm within the view):

| view | family | columns | rho | p | Holm |
| --- | --- | --- | --- | --- | --- |
| G | relation | 3 | +0.72 | 0.0007 | 0.006 |
| G | text | 6 | +0.33 | 0.1265 | 0.885 |
| G | question | 2 | +0.18 | 0.2584 | 1.000 |
| G | overlap | 2 | +0.10 | 0.3045 | 1.000 |
| G | degree | 12 | +0.09 | 0.3335 | 1.000 |
| G | concentration | 15 | -0.00 | 0.4544 | 1.000 |
| G | sparsity | 4 | -0.10 | 0.5952 | 1.000 |
| G | size | 5 | -0.18 | 0.7523 | 1.000 |
| T | question-gold | 5 | +0.65 | 0.0128 | 0.051 |
| T | reach | 5 | +0.55 | 0.0226 | 0.068 |
| T | ppr | 5 | +0.54 | 0.0291 | 0.068 |
| T | dense-head | 8 | +0.51 | 0.0049 | 0.025 |
| T | gold-in-graph | 4 | +0.17 | 0.2395 | 0.240 |

Single columns with Holm-corrected p below 0.10 against N:

| view | column | family | rho | p | Holm |
| --- | --- | --- | --- | --- | --- |
| G | `G_struct_rel_entropy` | relation | +0.74 | 0.0006 | 0.029 |
| G | `G_struct_rel_top_share` | relation | +0.56 | 0.0006 | 0.029 |
| T | `R_within1` | reach | +0.75 | 0.0016 | 0.043 |
| T | `Q_golds_max` | question-gold | +0.76 | 0.0021 | 0.054 |
| T | `D_rank20` | dense-head | +0.45 | 0.0029 | 0.073 |
| T | `Q_lexical_cover` | question-gold | +0.60 | 0.0034 | 0.080 |
| T | `D_rank50` | dense-head | +0.52 | 0.0042 | 0.096 |
| T | `R_within2` | reach | +0.60 | 0.0042 | 0.096 |

What each kind of N needs (mean gain over the walk alone of its sets, best configuration and each page's best, in points):

| kind | sets | best | UNI1 | UNI2 | UNI3 | UNI4 | UNI5 | UNI6 | UNI7 | UNI9 | UNI10 | UNI11 | UNI12 | UNI13 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | 2Wiki, HotpotQA, MetaQA, MultiHop-RAG, MuSiQue, SQuAD, Prime, MAG, Amazon | `uni13:u7n` +4.5 | -0.6 | +0.9 | +0.6 | +0.8 | +2.7 | +3.3 | +3.5 | +3.6 | +3.7 | +3.2 | +3.4 | +4.5 |
| N2 | WebQSP | `uni13:u7n` +10.4 | +0.5 | -12.0 | +3.4 | +0.5 | +4.4 | +4.2 | +5.7 | +6.5 | +6.5 | +4.2 | +6.2 | +10.4 |

### 10.6 Priors

| prior | called | the number |
| --- | --- | --- |
| T1 in G, MetaQA and WebQSP in one stable kind | held | as worded: both sit in the stable nine-set kind at the chosen k = 2; a kind of their own only at k = 3 (0.92) |
| T2 in N at the chosen k, MetaQA, WebQSP and Prime in one Ward cluster | not held | WebQSP alone at k = 2 |
| T3 Mantel G against N with p at least 0.05 | held | rho +0.28, p 0.181 |
| T4 Mantel T against N with p below 0.05 | held | rho +0.60, p 0.0148 |
| T5 relation the G family with the largest rho against N | held | relation +0.72 |
| T6 N has at most two stable kinds of two or more sets | held | 1 |
| E1 F* is `uni13:u7n` | held | `uni13:u7n` |
| E2 O_set less than 1.0 point above F* | held | +0.83 |
| E3 O_q at least 3.0 points above F* | not held | +2.35 |
| E4 the best pair under a per-question oracle at least 2.0 above F* | not held | +0.91 |
| E5 none of C2, C3, C4 carries | held | none carries |
| E6 neither C5 nor C6 carries | held | neither carries |
| E7 C2, C3, C4 each below C1 | not held | C2 -0.14, C3k2 +0.00, C3k3 +0.47, C4k1 +0.03, C4k2 +0.62, C4k3 +0.41 |

Of the thirteen priors, 9 held and 4 did not.

### 10.7 Reading

The words below were chosen after the figures above were read. Nothing here is adopted.

1. **Every switch per set is closed by its ceiling.** This covers graph kinds, clusters, nearest graphs and feature thresholds among the 65 recorded configurations.
   - If each set took its own best configuration, the macro would be 95.71, only 0.83 above `u7n`. That is below the 1.0-point margin, so no feature can find the room.
   - Left one graph out, the best rule is the two nearest graphs (C4, k = 2), at +0.62.
   - `u7n` is already the set's own best on WebQSP, Prime and MAG.
   - The only set-level gains left are MetaQA's walk alone (`pBn`, +1.6), MuSiQue's pair order (+2.6) and Amazon's `qexp` (+3.1). Choosing them per set would be a rule per dataset in effect.
2. **The room per question is small, and simple numbers reach almost none of it.**
   - If each question could take any configuration, the macro would be 97.23 (+2.35). Most of that room is on MuSiQue (+8.6), Amazon (+5.5), MetaQA (+3.4) and Prime (+2.2).
   - Left one graph out, UNI8's twelve question numbers reach +0.07 (C5). A graph split followed by a question rule reaches +0.25 (C6).
   - Fitting on all ten sets gives +0.31 (C5) and +0.75 (C6). The gap between that fit and the left-one-out read is the part that does not transfer.
3. **MuSiQue and Amazon cannot reach 0.95 with any recorded pool, even question by question.**
   - Their per-question ceilings are 91.7 and 91.1.
   - LNK1's census under `r4d` says where their missed golds are. On MuSiQue 70 percent, and on Amazon 68 percent, are in none of the first 5,000 nodes of lists A, B, C and D.
   - Most are CROWDED: a walk reaches them within three steps, but the best path carries less than 1/2,500 of the walk's mass (65 and 77 percent of the missed golds).
   - The gap on these two sets is therefore which nodes enter a list at all, not which list or configuration is chosen.
4. **The kinds of graph the data support.**
   - **Graph statistics alone support two stable splits.**
     - MultiHop-RAG stands apart (the smallest corpus, the longest nodes, no structural store): 0.96 at k = 2.
     - The two name-only knowledge graphs, MetaQA and WebQSP, form a kind of their own at k = 3 (0.92).
     - The passage sets and the three STaRK sets separate at k = 5, but not stably (0.76 and 0.72).
     - The four or five buckets a reader might expect are visible in the tree but not stable at ten sets.
   - **What the sets need sets apart only MetaQA and WebQSP,** each on its own. The other eight need the same thing (0.83 at k = 3).
   - **The graph view as a whole does not tell the need** (Mantel rho +0.28, p 0.18), and its partition does not match the need partition (adjusted Rand -0.11).
   - **The relation family does tell it** (rho +0.72, exact p 0.0007, Holm 0.006). So does the relation entropy alone (+0.74, Holm 0.029).
   - **Concentration, degree, sparsity and size tell nothing** (rho from -0.18 to +0.09).
   - **The task view tracks the need** (+0.60, p 0.015): the share of golds one hop from the seeds, the dense head's top 20, golds per question and the lexical cover. But it uses golds.
   - **So the one graph property that tells what a graph needs is how its relation types are spread.** That is what UNI13's relation split already reads per row. With that mechanism inside one fixed configuration, a switch on graph kind has nothing left to do; the 0.83-point ceiling is the measure of that.
5. **Folds.** Both fold rules, section 3's and Amendment 2's, give a fold of nine sets, so neither is used. On ten sets the only training-usable split the bootstrap supports is leave one graph out. The one two-set kind that is stable in both the graph and the task views is {MetaQA, WebQSP}; it is the natural set to hold out together as a harder test. The learned stage's plan states its folds in its own declaration; this page only reports what the data support.
6. **Not tested here.** The ledger of the earlier pages names parameter-free mechanisms that would change which nodes enter a pool, as opposed to choosing among recorded pools:
   - a fusion that keeps one list's gain on one set without losing it elsewhere;
   - relation types for the R rule links of the STaRK layout, which the relation split leaves untyped (54,400 entries on Prime, 6,139,650 on MAG, 2,255,068 on Amazon);
   - a rank conditioned on the parent node (MetaQA's hop-3 budget);
   - path-level link rules (UL3 Part B, UL4 section 10.5).

   This page bounds only choices among recorded configurations. These mechanisms would need their own pages. Part D's census under `u7n`, which golds lie in some list beyond the pool and which lie in none, is their ceiling and the learned stage's first measurement.
