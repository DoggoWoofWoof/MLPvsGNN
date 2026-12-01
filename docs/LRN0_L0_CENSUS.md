# LRN0 L0: the census of `u7n`'s missed golds and the candidate set's ceiling

Declared 1 Dec 2026 05:51 IST, before any question-level number of this page. Development on the three screen chunks of every set (the chunks of UNI1 to UNI14); nothing is adopted and nothing is trained. Module: `outputs/mp_unified/zlrn0.py` (new; sha256 prefix `16ac96df6ad41f11`; self-test PASS on the laptop, 10 checks of its own after `zuni13.py`'s and `zlnk1.py`'s self-tests, which it runs; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zlnk1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py`, `zuni6.py`, `zuni7.py`, `zuni9.py`, `zuni10.py` and `zuni13.py`, and edits none of them. Rows run through `zfastx.py` (5811c36c), as UNI7 to UNI14 did. Two trial runs of one chunk each (MultiHop-RAG on the laptop, MetaQA's first chunk on the host) checked that the module's gates run on real data; their files went to a folder outside the record and were deleted without a table being read. What was read from them is the gate log: every gate of the chunk passed, MetaQA's chunk took 17 seconds (128 questions, 175 missed golds, none cut) and MultiHop-RAG's chunk had no missed gold, so the walker's classes ran on MetaQA only. The seconds are not an input of P9, which compares against UNI13's recorded seconds at the read.

This is step L0 of `docs/LRN0_LEARNED_STAGE_PLAN.md` (section 5), parts (a) and (b). Part (c), the training data (e3v query vectors and dense lists for the fit and select carves, the seconds per question of the learned model's inputs), is declared as Amendment 1 of this page before any row of it.

## 1. Why

The user's rulings stand:
- nothing is a rule for one dataset (29 Nov), and no input names a set;
- the parameter-free line is exhausted (EXH1 8f854fac, UNI14 585d0d9b, `u7n`'s held-out read 88831f2f), and the learned stage is planned (7d14d60e), not started (1 Dec: "restart the host and start the learned arm based on everything we have learned");
- 1 Dec: relation and graph features are allowed inputs; the two families differ by message passing only.

What the plan needs from L0:
- **How much of the gap is generation and how much is ordering.** Under `u7n` a missed gold is in some list of the line (ordering) or in none (generation). EXH1 found most misses of MuSiQue, Amazon, Prime, MAG and WebQSP in no list under `r4d`; UNI14 found a better order of one more list does not move the pool. L0 states it under `u7n`, gold by gold.
- **The candidate set a learned model scores.** The learned model's one score picks the 2,500 nodes of a question from a candidate set and orders them. Its ceiling is the share of golds the candidate set holds. L0 measures the union of the 11 lists and two larger sets (the union plus the first 20,000 and 50,000 nodes of the even walk's order), with their sizes per question.
- **Which golds are crowded and which are misordered.** LNK1's classes (CROWDED: the best walk to the gold carries less than 1/2,500 of the mass; ORDER: it carries at least that) were measured under `r4d`'s pool; the class depends on the pool through the golds the pool holds, so L0 recomputes them under `u7n`'s pool. They stratify the learned stage's negatives.

L0 trains nothing, adds no link and reads no held-out chunk (the held-out chunks stay for L3, read once per declared model).

## 2. What runs

**The lists** (each cut to its first 5,000 nodes, as UNI10 and UNI13 built them):
- A (the walk's pool), B and D (the even walk's order with alpha 0.15 and 0.05), C (the dense order), Br and Dr (UNI9's question rank split of B and D), E (the fed-back list, seeded from the first 50 nodes of RRF(A, B, C, D));
- Bn and Dn (UNI13's relation split of the even walk), Bnq and Dnq (UNI13's relation split of the rank walk), on a set whose structural vocabulary has two or more relation names.

**One-type sets (G-L1).** On a set whose vocabulary has at most one name (2Wiki, HotpotQA, MuSiQue, SQuAD, MultiHop-RAG, as UNI13's names records say), Bn is B, Dn is D, Bnq is Br and Dnq is Dr by construction. These sets hold seven distinct lists, and `u7n` is `u7` there (UNI13 `SAME_AS`). The relation columns of their tables repeat the base columns and are marked, not counted twice.

**`u7n`'s pool.** The first 2,500 nodes of RRF (k = 60, ties to the lower node id) over A, Bn, Bnq, C, Dn, Dnq, E (A, B, Br, C, D, Dr, E on a one-type set). The module's pool equals UNI13's recorded pool on every question (G-R1).

**For every gold of every development question** (one row each, the gold table `gw`):
- its rank in each of the 11 lists (1-based, 10^9 = not in the list);
- its rank in the fusion of the set's distinct lists (RRF over 11 lists, 7 on a one-type set, k = 60, uncut: the **union's order**), and in `u7n`'s full RRF order;
- whether `u7n`'s pool holds it;
- whether the first search reaches it: three steps from the first five dense nodes (the nodes of `zuni3.scores`' first search), or a dense seed itself;
- whether the **20,000-node and 50,000-node candidate sets** hold it: the union of the lists plus the first 20,000 (50,000) nodes of the even walk's order (alpha 0.15, all scored nodes). The walk's expansion is capped as in every UNI page (a step gathering more than GST1's cap stops the search; the question is counted as cut);
- for a gold the pool misses, LNK1's class under `u7n`'s pool: `zlnk1.Walker.best` from the first five dense nodes and from the golds the pool holds, `zlnk1.classify` (ORDER, CROWDED, NO_PATH, CUT), imported and not edited.

**For every question** (the question table `qw`): golds, golds in the pool, pool size, the union's size, the completion position of the union's order (the smallest N such that its first N nodes hold every gold), golds reached, golds in the union and in each candidate set, the candidate sets' sizes, and whether a search was cut.

The development questions are the three screen chunks (positions 0, 1, 2 of the set's seeded order; 384 questions, Prime 369). No gold enters any column of a question's lists: the golds are read only to grade them.

## 3. Gates

- **G-L0 / G-L1.** On a typed set, UNI13's relation record names the structural store as loaded (checked at every load by `zuni13.load_rels`), and the names file is the recorded one. A set with at most one name runs the one-type construction above.
- **G-U0.** Golds in the pool lie between 0 and the question's golds; every pool is non-empty.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, with no node twice, on every question.
- **G-F1.** Every pool has at most 2,500 nodes and at least min(2,500, the walk's nodes).
- **G-Q0.** On the first four questions of every typed chunk: the relation kernel without the split equals the even walk and UNI9's rank walk, layer for layer.
- **G-N2.** LNK1's gate on the missed golds' tables: missed = golds - golds in the pool; one gold row per missed gold; every class in range; a distance within three steps exactly when its product is positive; every class follows from its products and every question's class from its golds.
- **G-C1.** On every question: golds in the pool <= golds in the union <= golds in the 20,000-node set <= golds in the 50,000-node set <= golds; the sets' sizes nest.
- **G-C2.** One gold row per gold; the gold rows in the pool equal the pools' golds.
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1.** The `u7n` column equals UNI13's recorded development pool (golds and nodes) on every question; on a one-type set UNI10's recorded `u7`.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V4.** The module names no dataset in any branch; the self-test checks the list, column and variant names.

A failed gate stops the stream of that set and nothing of it is read. `read` stops the table when G-W1, G-R1 or G-N2 fails.

## 4. The read (description; it chooses nothing)

Per set, and as a macro row over the ten:
- `u7n`'s development ALL and mean pool, the missed golds and the incomplete questions;
- **ordering or generation:** the share of missed golds in some list, in none; per list the share of all and of missed golds within its first 2,500 and 5,000 nodes; the missed golds' best rank over the lists (quantiles);
- **classes:** the missed golds' ORDER, CROWDED, NO_PATH and CUT shares (counted; weighted by each incomplete question's missed golds; by question), and the classes crossed with "in some list / in no list";
- **the union's order:** golds, missed golds and questions (ALL) within the first 2,500, 5,000, 10,000 and 20,000 nodes of the union's order; the union's size (mean, median, 90th percentile, maximum) and its ALL when uncut;
- **the candidate sets:** golds, missed golds and ALL held by the 20,000-node and 50,000-node sets, and their sizes (mean, maximum); the golds the first search reaches;
- seconds per chunk, with the node scores, the rank walk, the two relation split walks, E, the rank extraction and LNK1's walker apart, beside UNI13's development seconds for the same chunk.

The reading is written after the figures, as UNI13 section 9.4 and UNI14 section 7.7 were.

## 5. Priors (written before any row)

- **P1.** G-L0, G-L1, G-U0, G-F0, G-F1, G-Q0, G-N2, G-C1, G-C2, G-W1, G-R1 and G-D1 hold on every set.
- **P2.** On MuSiQue, Amazon, Prime, MAG and WebQSP, at least half of `u7n`'s missed golds are in none of the lists (LNK1 under `r4d`: 62% to 92%).
- **P3.** On MetaQA, at least half of `u7n`'s missed golds are in some list (LNK1 under `r4d`: 88% sit in F beyond the pool).
- **P4.** CROWDED is the largest class of the missed golds on MuSiQue, Amazon, Prime, MAG and WebQSP, and ORDER the largest on MetaQA (LNK1 under `r4d`).
- **P5.** NO_PATH and CUT together hold at most 5% of the missed golds on every set (LNK1 under `r4d`: at most 5% NO_PATH, 0 CUT).
- **P6.** The union's ALL (uncut) is at least 0.95 on at least eight sets. The pool is inside the union, so this holds on every set `u7n` already puts at 0.95.
- **P7.** The 20,000-node set's ALL is below 0.95 on at least three sets; the 50,000-node set's is at least 0.95 on at least seven sets.
- **P8.** MuSiQue's and Amazon's 50,000-node ALL stays below 0.95 (EXH1: no recorded pool reaches them).
- **P9.** A development chunk takes at most 2.5 times UNI13's development seconds for the same chunk on every typed set (11 lists, the ranks and LNK1's walker beside UNI13's seven).

## 6. Rows

- **`screen --chunks 3`** on the three development chunks of every set: through `zfastx.py run` on the host, `--host`; MultiHop-RAG on the laptop. MAG in three shards by chunk position (10 GB each). Memory asks from UNI12 to UNI14's measured peaks: 2Wiki 18 GB, HotpotQA 16, WebQSP 10, Amazon 6, Prime 3, MetaQA 3, MuSiQue 3, SQuAD 3; one job each. The module's new state (the walker's three node-sized arrays, the chunk golds' in-edges, the 11 lists and the union) is small beside the walks'.
- Then `read` per set and `table`, and a section of this page written from them.

## 7. Amendment 1: the training questions and their first-stage lists (part (c))

Declared 1 Dec 2026 06:25 IST, before any row of it and before any result of the L0 rows (sections 1 to 6) was read. Module: `outputs/mp_unified/zlrn0c.py` (new; sha256 prefix `f5a7e6fac3b3ded7`; self-test PASS, 12 checks; edit only through an amendment on this page). It imports `zpl2g.py`, `zpl6g.py`, `zstk1.py`, `zstk2.py`, `zstk3.py`, `zspv1.py`, `zspl1.py`, `zenc.py`, `zenc3v.py`, `zworld.py`, `zlrn0.py` and the modules of section 2, and edits none of them. Nothing here trains a weight, reads an eval or test question's list for anything but gate G-T1, or adds a link.

**Why.** Section 2 of the plan: the learned model trains on the M3b fit carves and STaRK's train split and stops on the select carves and STaRK's dev split, never on the eval carve (the development and held-out chunks are chunks of it) or on a STaRK test row. The package's e3v lists (`outputs/enc/e0/e3v`) and STaRK's `first.npz` exist for the eval carve only, so the training questions' first-stage lists are built here, by the builder that made the eval carve's. L1 declares what it computes from them.

**Trial runs before this declaration.** `pops` on all nine sets, `first` on MuSiQue and Prime, and `cost` on MuSiQue, Prime and MultiHop-RAG ran in folders outside the record (`outputs/lrn0_trial` on the host, `outputs/lrn0_trial_laptop` on the laptop; deleted once this page is filed). What was read from them, so that the priors below are written for what was not:
- the populations' counts: every carve keeps at least 97.0% of its questions (WebQSP drops 37 of 1,239 fit and 5 of 310 select for having no gold node; MetaQA drops one fit question for a text equal to an eval question; the other seven sets drop none);
- G-T1 on MuSiQue and Prime passed (the same questions in the filed batch of 2,417 equal E0 bit for bit; the first 128 re-built as a batch of 128 equal it as sets: top-5 sets 100%, depth sets 100%, scores within one fp16 step (0.00049); exact rows 88% (MuSiQue) and 86% (Prime), the rest swapped at near-equal scores: BLAS rounds a different batch differently), and the stored SPLADE vectors' lists agree with the filed lists of Prime's first 128 test questions at 99.5% (k = 5) to 99.7% (k = 1,000);
- the seconds per question of the 11 lists and the walker on training questions: 1.08 s (MuSiQue, 64 questions in four blocks), 1.54 s (Prime), 0.087 s (MultiHop-RAG).
The first version of G-T1 asked for bit equality of the first 128 lists and stopped on the batch-size effect above; the gate below is the measured one.

### 7.1 What is built

**Populations.** Never the eval carve, never a STaRK test row.
- The six package sets with a train split (MetaQA, SQuAD, MuSiQue, HotpotQA, 2Wiki, WebQSP): M3b's fit and select carves, `m3b_pools.carve_ids(sorted(train), select_cap=1500, select_fraction=5, fit_cap=6000)` (WebQSP over `sorted(train)[1::2]`: the held-out half of train is never read for a label). Fit trains, select stops.
- Prime, MAG, Amazon: the benchmark's train split (fit) and dev split (select), rows of its own index files.
- MultiHop-RAG: the 224 s1sel questions that `zpl2g.load_source(.., "dev", "e3v")` reads; nothing is built for it.
- A question is dropped when it has no gold node, or when its text (lower-cased, spaces collapsed) equals the text of a question outside the train side: any eval or test question, and WebQSP's held-out half of train. Identical strings occur across splits, so disjoint ids do not make disjoint questions. Counts are recorded per carve.

**Lists.**
- Dense: the e3v top 1,000 by the exact float32 inner product over the e3v node vectors, ties to the lower id (`zenc.search`, 8 BLAS threads, the builder of `outputs/enc/e0/e3v` and of STaRK's `first.npz`).
- SPLADE: the package sets read the package's `splade_top1000.npz` at the question's row, as `zpl2g.load_source` does for s1sel; Prime, MAG and Amazon score SPV1's stored vectors with SPLADE's inner product to the top 1,000 (the replay of `zspv1.cmd_replay`; the lists replayed from stored vectors are not bit-identical to the filed ones: information only).
- Files: `outputs/lrn0/c/<set>/pop_<label>.npz`, `first_<label>.npz`, `pops.json`, `first_<label>.json`, `cost_<label>.json`. Labels: fit and select (packages), train and dev (STaRK).

**The cost read.** `cost`: 64 questions of the fit (train) population in four blocks spread over it, through `zlrn0.census_range`, the code of section 2: the 11 lists, the union and the walker, on training questions, so the learned stage knows what the lists of one training question cost. A training source is the engine's own `Source` (`finish_source`) over the training population and the lists above. The gates of section 3 that need no recorded figure of an eval chunk run on every block (G-U0, G-F0, G-F1, G-Q0, G-N2, G-C1, G-C2, G-D1); G-W1 and G-R1 compare against UNI records of development questions and do not apply to training questions. MultiHop-RAG runs on the laptop, the nine others on the host.

### 7.2 Gates (a failed gate stops that set's stream and nothing of it is read)

- **G-T0.** Package sets: the carves' digests (sha256 of the comma-joined ids) equal `outputs/m3b/carves.json`'s source, fit and select digests; fit and select are disjoint; neither meets the set's eval carve. STaRK sets: the three splits' query rows and ids are disjoint.
- **G-T1.** The builder first re-builds the filed lists of the first 128 eval (test) questions and compares: top-5 as sets equal on at least 99.5% of the questions, the 1,000 as sets on at least 99.95%, scores at their stored fp16 within 1e-3 (`lists_close`); the exact-row share is recorded as information. Only this check reads an eval or test list, and only to compare.
- **G-T2.** Every list has 1,000 distinct node ids inside the graph, ordered by (-score, id), scores not increasing; the file's questions equal the population's, in order.
- **G-D1, G-U0 to G-N2 (cost blocks).** As in section 3.

### 7.3 The read (description; it chooses nothing)

Per set: carve size, kept, no gold node, text duplicates; G-T1's figures; the SPLADE agreement (STaRK); seconds of `first`; seconds per question of the 11 lists (node scores apart) and the CPU-hours the set's training population would need on one CPU; the total over the ten sets. The cost read sets how many training questions L1 can afford per hour; it adopts nothing.

### 7.4 Priors (written before any row; only for what the trial did not read)

- **T1.** G-T0 to G-T2 and every cost gate hold on every set not tried (2Wiki, HotpotQA, SQuAD, MetaQA, WebQSP, MAG, Amazon).
- **T2.** G-T1's top-5 set equality is at least 99.5% on those seven sets, and exact-row equality is below 100% on at least five of the ten sets.
- **T3.** The stored SPLADE vectors' lists agree with the filed lists of the first 128 test questions at k = 5 and 20 at 99% or more on MAG and Amazon.
- **T4.** On every set the seconds per training question are within a factor of 2 of that set's seconds per development question in section 6's rows (the code is the same).
- **T5.** The 11 lists of all training questions of the ten sets cost at most 80 CPU-hours on one CPU.

### 7.5 Rows

`pops` per set (1 CPU, 6 GB), then `first` per set (8 CPUs, `--threads 8`: 16 GB for the package sets, 24 GB for Prime, 24 GB for Amazon, 32 GB for MAG), then `cost` per set (1 CPU, through `zfastx.py run`), then a section of this page written from them.

```
python tools/rx/rx.py run -n lrn0c-pops-X --cpus 1 --mem 6 --no-push -- python outputs/host_ops/pylib_run.py outputs/mp_unified/zlrn0c.py pops --ds|--kb X --host
python tools/rx/rx.py run -n lrn0c-first-X --cpus 8 --mem 16 --no-push -- python outputs/host_ops/pylib_run.py outputs/mp_unified/zlrn0c.py first --ds|--kb X --host --threads 8
python tools/rx/rx.py run -n lrn0c-cost-X --cpus 1 --mem 10 --no-push -- python outputs/host_ops/pylib_run.py outputs/mp_unified/zfastx.py run outputs/mp_unified/zlrn0c.py cost --ds|--kb X --label fit|train --host
```

### 7.6 Amendment 1a: G-T1's depth line (declared 06:33 IST, after the first `first` rows and before any list of them was read or used)

The `first` rows ran under section 7.2's G-T1 (depth sets equal on at least 99.95% of the 128 questions). WebQSP's row stopped on it: top-5 sets 100%, scores within one fp16 step (0.00049), exact rows 56%, depth sets 99.946% (on average 0.54 of 1,000 nodes differ). MetaQA, SQuAD, MuSiQue and Prime had passed (MuSiQue and Prime: depth sets 100%); 2Wiki's, HotpotQA's and Amazon's rows had passed the gate and were building their lists and MAG's was queued: all four were cancelled, so that one module covers all nine. The nodes that differ sit at the cut of the 1,000 (a node outside the filed list while the filed list's last nodes are at the same score within a step; the cause was not investigated further): a smaller batch breaks near-equal scores differently.

The line is changed to the measured one: depth sets equal on average to at most one node of 1,000 (overlap at least 0.999), on no question more than ten nodes (overlap at least 0.99); the top-5 line (99.5% of the questions, as sets) and the score line (1e-3) stay; the minimum overlap is recorded. The change is made after one failure of the gate and says so: it does not touch a list, and every list is rebuilt under it, the nine sets from `pops` on (the populations are unchanged by it).

Module `outputs/mp_unified/zlrn0c.py` now has sha256 prefix `7153ca5ede8f1bf7` (self-test PASS, 14 checks); `f5a7e6fac3b3ded7` of section 7 is superseded. The `first` rows of the nine sets are re-launched under it; `pops` rows stay (the module's `pops` is unchanged). The `cost` rows follow each set's `first`.

### 7.7 Amendment 1b: G-T1's depth line states the cause (declared 06:47 IST, after the second failure of WebQSP's row and before any list of the rows was read or used)

Under 1a's line WebQSP's row stopped again: top-5 sets 100%, scores within one fp16 step, depth sets 99.946% on average and 98.0% on the worst question (20 of 1,000 nodes), over the ten-node line. Two failures of a threshold set from other sets are a sign that the threshold is the wrong form, so this amendment replaces the overlap lines by what the difference should be and checks it: **a node that is in one of the two 1,000-sets and not in the other must score, recomputed in float32 from its stored vector and the question's, within 1e-5 of the rebuilt list's 1,000th score.** A node that differs for any other reason fails.

What a one-off diagnostic (not part of the record, run on the host and deleted) read before this line was written, on the first 128 filed lists of three sets: MuSiQue and MetaQA differ at no node; WebQSP differs at 138 nodes of 11 questions, and every one of them lies within 1.8e-7 of the cut (median 6e-8), while the scores of neighbours near the cut are 1.2e-5 apart at the median and 0 at the minimum (nodes with equal vectors). So the differences are float32 rounding of exact ties and near-ties at the cut. 1e-5 is about the median gap between neighbours there and 56 times the worst distance seen.

Changed: the top-5 line (99.5% of the questions, as sets) and the stored-score line (1e-3) stay; the overlap lines of 1a are information (`questions_with_depth_difference`, `differing_nodes`, `depth_difference_worst_distance_to_cut`, exact-row share). Module `outputs/mp_unified/zlrn0c.py` now has sha256 prefix `b11b3e9669c01fd1` (self-test PASS, 14 checks); 1a's `7153ca5ede8f1bf7` and section 7's `f5a7e6fac3b3ded7` are superseded. The nine sets' `first` rows are re-launched under it, from the start, so that one module covers every file (the rows that finished under 1a built the same lists: the gate only decides to stop; their files are overwritten). `pops` rows stay.
