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

