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

## 8. Results (the L0 rows of section 6; development chunks only)

Rows `lrn0d-<set>` on the host (MAG in three shards) and MultiHop-RAG on the laptop, launched 05:52 and done by 06:25 (each exit 0; every `gate_*.json` carries verdict PASS). `read` per set and `table` ran on the laptop from the fetched files (`outputs/lrn0/read_<set>.json`, `l0_table.json`). The development questions are the 384 of the three screen chunks (Prime 369). ALL is the share of questions whose every gold is held; a gold is `missed` when `u7n`'s pool does not hold it.

**Gates.** G-W1 and G-R1 hold on all 384 questions of every set (the walk alone equals UNI1's record, `u7n` equals UNI13's development pool and on a one-type set UNI10's `u7`); G-N2 passes on every set; every chunk's gates (G-U0, G-F0, G-F1, G-Q0, G-C1, G-C2, G-D1, G-L0, G-L1, G-V4) pass; searches cut by GST1's cap: MAG 2 of 384 questions, every other set 0 (a cut question is counted as not holding its golds, as in every UNI page).

### 8.1 What `u7n` misses and where it sits

| set | ALL `u7n` | incomplete questions | golds | missed golds | missed in some list | missed in no list | first search reaches (missed) |
|---|---|---|---|---|---|---|---|
| MetaQA | 95.6 | 17 | 2901 | 175 | 100% | 0% | 100% |
| SQuAD | 99.5 | 2 | 384 | 2 | 100% | 0% | 100% |
| MuSiQue | 83.1 | 65 | 1280 | 81 | 46% | 54% | 96% |
| HotpotQA | 99.0 | 4 | 768 | 5 | 60% | 40% | 60% |
| 2Wiki | 97.7 | 9 | 930 | 9 | 56% | 44% | 78% |
| WebQSP | 97.4 | 10 | 2784 | 799 | 24% | 76% | 98% |
| MultiHop-RAG | 100.0 | 0 | 1010 | 0 | | | |
| Prime | 94.6 | 20 | 809 | 42 | 67% | 33% | 76% |
| MAG | 96.4 | 14 | 1064 | 27 | 37% | 63% | 100% |
| Amazon | 85.7 | 55 | 1957 | 128 | 60% | 40% | 82% |
| **macro (ten sets)** | **94.87** | | | | | | |

Classes of the missed golds (LNK1's, under `u7n`'s pool; share of the set's missed golds, and the shares of those in no list):

| set | ORDER | CROWDED | NO_PATH | CUT | ORDER, no list | CROWDED, no list | by question: ORDER / CROWDED / NO_PATH |
|---|---|---|---|---|---|---|---|
| MetaQA (175) | 68% | 32% | 0% | 0% | 0% | 0% | 41 / 59 / 0 |
| SQuAD (2) | 0% | 100% | 0% | 0% | 0% | 0% | 0 / 100 / 0 |
| MuSiQue (81) | 25% | 73% | 2% | 0% | 9% | 46% | 23 / 74 / 3 |
| HotpotQA (5) | 40% | 40% | 20% | 0% | 20% | 20% | 50 / 25 / 25 |
| 2Wiki (9) | 33% | 56% | 11% | 0% | 11% | 33% | 33 / 56 / 11 |
| WebQSP (799) | 11% | 88% | 2% | 0% | 2% | 73% | 0 / 50 / 50 |
| Prime (42) | 33% | 67% | 0% | 0% | 10% | 24% | 15 / 85 / 0 |
| MAG (27) | 22% | 78% | 0% | 0% | 4% | 59% | 36 / 64 / 0 |
| Amazon (128) | 12% | 79% | 9% | 0% | 1% | 33% | 5 / 80 / 15 |

Share of all golds / of missed golds inside each list's first 5,000 nodes (a relation list on a one-type set repeats the base list and is left out):

| set | A | B | C | D | Br | Dr | Bn | Dn | Bnq | Dnq | E |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MetaQA | 66 / 2 | 98 / 75 | 12 / 0 | 98 / 76 | 96 / 63 | 97 / 65 | 100 / 100 | 100 / 100 | 99 / 83 | 99 / 85 | 89 / 23 |
| SQuAD | 99 / 0 | 93 / 0 | 99 / 50 | 93 / 0 | 98 / 50 | 98 / 50 | - | - | - | - | 96 / 0 |
| MuSiQue | 92 / 5 | 84 / 17 | 87 / 9 | 85 / 17 | 92 / 27 | 92 / 27 | - | - | - | - | 88 / 17 |
| HotpotQA | 99 / 0 | 97 / 0 | 92 / 40 | 97 / 0 | 99 / 0 | 99 / 0 | - | - | - | - | 99 / 20 |
| 2Wiki | 99 / 0 | 96 / 22 | 73 / 11 | 96 / 22 | 97 / 33 | 97 / 33 | - | - | - | - | 99 / 11 |
| WebQSP | 64 / 8 | 76 / 21 | 16 / 0 | 76 / 21 | 77 / 20 | 77 / 20 | 77 / 20 | 77 / 20 | 74 / 11 | 74 / 10 | 74 / 19 |
| MultiHop-RAG | 100 | 100 | 100 | 100 | 100 | 100 | - | - | - | - | 100 |
| Prime | 88 / 2 | 92 / 5 | 61 / 10 | 92 / 5 | 94 / 17 | 94 / 17 | 94 / 17 | 94 / 17 | 96 / 31 | 96 / 33 | 95 / 40 |
| MAG | 92 / 4 | 96 / 11 | 78 / 0 | 96 / 11 | 97 / 22 | 97 / 22 | 96 / 11 | 95 / 11 | 98 / 22 | 98 / 22 | 96 / 22 |
| Amazon | 89 / 7 | 80 / 10 | 91 / 21 | 80 / 10 | 93 / 39 | 93 / 38 | 80 / 11 | 79 / 7 | 92 / 32 | 92 / 32 | 84 / 9 |

The missed golds' best rank over the 11 lists (quantiles of the missed golds; none = in no list):

| set | 10% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|
| MetaQA | 1,179 | 1,478 | 1,856 | 2,424 | 2,866 |
| SQuAD | 1,244 | 1,829 | 2,803 | 3,777 | 4,361 |
| MuSiQue | 936 | 2,154 | none | none | none |
| HotpotQA | 388 | 392 | 648 | none | none |
| 2Wiki | 872 | 1,738 | 1,851 | none | none |
| WebQSP | 937 | none | none | none | none |
| Prime | 918 | 1,722 | 3,226 | none | none |
| MAG | 1,750 | 2,980 | none | none | none |
| Amazon | 541 | 968 | 2,998 | none | none |

### 8.2 The union and the candidate sets

| set | ALL `u7n` | union ALL | union size (mean / p90 / max) | 20,000-node set ALL (size) | 50,000-node set ALL (size) | first search ALL (scored nodes) | headroom: union - `u7n` |
|---|---|---|---|---|---|---|---|
| MetaQA | 95.6 | 100.0 | 9,464 / 10,020 / 10,682 | 100.0 (19,198) | 100.0 (24,164) | 100.0 (23,169) | +4.4 |
| SQuAD | 99.5 | 100.0 | 7,352 / 7,902 / 8,681 | 100.0 (17,896) | 100.0 (17,896) | 99.2 (17,782) | +0.5 |
| MuSiQue | 83.1 | 90.4 | 8,442 / 9,631 / 10,940 | 91.9 (21,026) | 95.6 (50,370) | 95.8 (105,969) | +7.3 |
| HotpotQA | 99.0 | 99.5 | 9,773 / 11,144 / 13,370 | 99.5 (22,692) | 99.5 (51,807) | 99.0 (897,867) | +0.5 |
| 2Wiki | 97.7 | 99.0 | 10,196 / 11,362 / 12,769 | 99.5 (23,035) | 99.7 (52,264) | 97.9 (1,511,300) | +1.3 |
| WebQSP | 97.4 | 97.7 | 12,550 / 14,770 / 17,151 | 97.9 (24,703) | 97.9 (53,369) | 98.7 (1,332,320) | +0.3 |
| MultiHop-RAG | 100.0 | 100.0 | 609 / 609 / 609 | 100.0 (609) | 100.0 (609) | 100.0 (608) | +0.0 |
| Prime | 94.6 | 98.4 | 10,265 / 11,667 / 14,428 | 98.6 (21,547) | 99.7 (47,352) | 99.2 (64,746) | +3.8 |
| MAG | 96.4 | 98.7 | 10,827 / 12,279 / 14,207 | 98.7 (22,425) | 99.5 (51,387) | 100.0 (1,798,057) | +2.3 |
| Amazon | 85.7 | 93.2 | 9,799 / 11,497 / 14,184 | 94.3 (21,846) | 95.3 (51,046) | 90.4 (466,349) | +7.6 |
| **macro** | **94.87** | **97.68** | | **98.04** | **98.72** | **98.02** | **+2.80** |

The union's own order (RRF over the 11 lists, k = 60, uncut), ALL within its first N nodes:

| set | 2,500 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|
| MetaQA | 95.6 | 98.4 | 100.0 | 100.0 |
| SQuAD | 99.5 | 99.7 | 100.0 | 100.0 |
| MuSiQue | 83.1 | 87.8 | 90.4 | 90.4 |
| HotpotQA | 99.0 | 99.5 | 99.5 | 99.5 |
| 2Wiki | 97.7 | 98.4 | 99.0 | 99.0 |
| WebQSP | 97.1 | 97.7 | 97.7 | 97.7 |
| MultiHop-RAG | 100.0 | 100.0 | 100.0 | 100.0 |
| Prime | 94.9 | 95.4 | 98.1 | 98.4 |
| MAG | 96.4 | 97.4 | 98.2 | 98.7 |
| Amazon | 83.1 | 90.9 | 93.2 | 93.2 |
| **macro** | **94.62** | **96.52** | **97.60** | **97.68** |

### 8.3 Seconds (host chunk seconds against UNI13's development seconds for the same chunk)

| set | questions | seconds | seconds per question | UNI13 seconds | ratio per chunk | lists: rank / rel / relq / E / walker / ranks | node scores |
|---|---|---|---|---|---|---|---|
| MetaQA | 384 | 75 | 0.19 | 104 | 0.62 / 0.75 / 0.86 | 5 / 4 / 4 / 4 / 0 / 5 | 3 |
| SQuAD | 384 | 147 | 0.38 | - | - | 22 / 0 / 0 / 7 / 0 / 4 | 2 |
| MuSiQue | 384 | 339 | 0.88 | - | - | 81 / 0 / 0 / 32 / 0 / 8 | 8 |
| HotpotQA | 384 | 1,439 | 3.75 | - | - | 241 / 0 / 0 / 489 / 0 / 85 | 320 |
| 2Wiki | 384 | 1,818 | 4.74 | - | - | 379 / 0 / 0 / 522 / 0 / 91 | 350 |
| WebQSP | 384 | 1,835 | 4.78 | 2,309 | 0.85 / 0.83 / 0.70 | 302 / 280 / 390 / 277 / 0 / 59 | 159 |
| MultiHop-RAG | 384 | 16 | 0.04 | - | - | 4 / 0 / 0 / 0 / 0 / 1 | 0 |
| Prime | 369 | 573 | 1.55 | 719 | 0.87 / 0.80 / 0.71 | 114 / 66 / 170 / 27 / 0 / 7 | 9 |
| MAG | 384 | 4,776 | 12.44 | 4,985 | 0.96 / 0.96 / 0.96 | 989 / 731 / 1,320 / 596 / 1 / 90 | 124 |
| Amazon | 384 | 784 | 2.04 | 942 | 0.94 / 0.79 / 0.76 | 124 / 87 / 137 / 151 / 1 / 24 | 66 |

Chunk-seconds ratio over the five typed sets' fifteen chunks: lowest 0.62, highest 0.96.

### 8.4 Priors

| prior | result | figures |
|---|---|---|
| P1 gates | HELD | every gate file PASS; G-W1 and G-R1 equal on 3,825 of 3,825 questions, G-N2 PASS on ten sets |
| P2 at least half of the missed golds in no list on MuSiQue, Amazon, Prime, MAG, WebQSP | DID NOT HOLD | in no list: MuSiQue 54%, MAG 63%, WebQSP 76% (held); Amazon 40%, Prime 33% (not) |
| P3 MetaQA at least half in some list | HELD | 100% |
| P4 CROWDED largest on MuSiQue, Amazon, Prime, MAG, WebQSP; ORDER largest on MetaQA | HELD | CROWDED 73%, 79%, 67%, 78%, 88%; MetaQA ORDER 68% |
| P5 NO_PATH and CUT at most 5% of the missed golds on every set | DID NOT HOLD | NO_PATH: HotpotQA 20% (1 of 5), 2Wiki 11% (1 of 9), Amazon 9% (12 of 128); the other seven sets 0% to 2.5% |
| P6 union ALL at least 0.95 on at least eight sets | HELD | eight: every set but MuSiQue (90.4) and Amazon (93.2) |
| P7 20,000-node set below 0.95 on at least three sets; 50,000-node at least 0.95 on at least seven | DID NOT HOLD (first half) | 20,000-node below 0.95 on two (MuSiQue 91.9, Amazon 94.3); 50,000-node at least 0.95 on all ten |
| P8 MuSiQue's and Amazon's 50,000-node ALL below 0.95 | DID NOT HOLD | 95.6 and 95.3 |
| P9 a chunk at most 2.5 times UNI13's development seconds on every typed set | HELD | ratios 0.62 to 0.96 |

Five priors held (P1, P3, P4, P6, P9) and four did not (P2, P5, P7, P8).

### 8.5 Reading

The words below were chosen after the figures above were read. Nothing here is adopted.

**The union holds most of what the pool misses, and its own order does not use it.** The 11 lists' union is about 10,000 nodes per question (7,400 on SQuAD, 12,500 on WebQSP, 609 on MultiHop-RAG, whose whole graph is that size). Its macro ALL is 97.68 against `u7n`'s 94.87: +2.80 sits inside a set a learned score would read. The union's own RRF order puts 94.62 in its first 2,500 nodes, below `u7n` (94.87), so four more lists fused by RRF add nothing at the budget; 96.52 sits in its first 5,000 and 97.60 in its first 10,000. At 2,500 the gain is in the order of about 10,000 nodes, not in which nodes are held. About nine tenths of the headroom sits on five sets: Amazon +7.6, MuSiQue +7.3, MetaQA +4.4, Prime +3.8, MAG +2.3. 2Wiki holds +1.3, SQuAD and HotpotQA +0.5, WebQSP +0.3, MultiHop-RAG 0. The carry line of the plan, +1.0 macro over `u7n`, is 36% of the macro headroom of the union, and 26% of the 50,000-node set's (+3.85).

**Two sets cannot reach 0.95 by ordering the union.** MuSiQue's union ALL is 90.4 and Amazon's 93.2; even the 20,000-node set stops at 91.9 and 94.3. Only the 50,000-node set reaches 95.6 and 95.3, twenty times the budget and not a pool. EXH1's statement that no recorded pool reaches them stands; what L0 adds is that a set twenty times the budget does. Whether a score can pick 2,500 of 50,000 well enough is L1's to measure; the figures here are ceilings, not forecasts.

**Ordering and generation are mixed, and "in no list" is not "unreachable".** The missed golds in some list: MetaQA 100%, Prime 67%, Amazon 60%, HotpotQA 60% (3 of 5), 2Wiki 56% (5 of 9), MuSiQue 46%, MAG 37%, WebQSP 24%. In no list: WebQSP 76%, MAG 63% and MuSiQue 54% (P2 held on those three), but Amazon 40% and Prime 33% (it did not). Yet the first search (three steps from the first five dense nodes) reaches 96% of MuSiQue's missed golds, 98% of WebQSP's, 100% of MAG's, 82% of Amazon's and 76% of Prime's: they are among the 106,000 (MuSiQue), 1.3 million (WebQSP) and 1.8 million (MAG) nodes the walk scores, and outside the first 5,000 of every list. For those sets the golds are lost at the lists' cut at 5,000 nodes, not at the walk. A score that reads the walk's scored nodes, and not only the union, is the information that can find them; the 50,000-node set measures that at one cut (macro 98.72).

**WebQSP is ten questions.** Its 799 missed golds sit on 10 incomplete questions (80 each); the union lifts ALL from 97.4 to 97.7 only. The rest of the set is complete under `u7n`: nothing for an order to gain at 2,500.

**Classes.** CROWDED is the largest class of the missed golds on MuSiQue (73%), Amazon (79%), Prime (67%), MAG (78%) and WebQSP (88%), ORDER on MetaQA (68%), as LNK1 found under `r4d`. By question the split moves toward CROWDED on Prime (85%) and Amazon (80%). NO_PATH holds 9% of Amazon's missed golds (12 of 128), 11% of 2Wiki's (1 of 9) and 20% of HotpotQA's (1 of 5): a gold with no three-step path from the first five dense nodes or from the golds the pool holds; with counts that small only Amazon's share is a measurement.

**Cost.** The 11 lists, the union and the walker cost 0.04 s per question on MultiHop-RAG, 0.19 on MetaQA, 0.38 on SQuAD, 0.88 on MuSiQue, 1.55 on Prime, 2.04 on Amazon, 3.75 on HotpotQA, 4.74 on 2Wiki, 4.78 on WebQSP and 12.44 on MAG. The five typed sets' chunks took 0.62 to 0.96 of UNI13's seconds for the same chunk (host load differs between runs, so this is not a speed-up of the code). Training on all of a set's questions at these costs is hours to a day on one CPU (MAG 8,000 questions: about 28 hours); Amendment 1's `cost` rows measure it on training questions.

**What the priors say about the plan.** Five held (P1, P3, P4, P6, P9), four did not (P2, P5, P7, P8). The four misses are one claim each about how much sits outside every list (P2), how many golds have no path (P5) and how large a set must be (P7, P8); three of them (P2, P7, P8) were more pessimistic than the figures and one (P5, the paths) more optimistic. None changes the order of L1's three reads: the walk's coverage at 5,000, the pool at 2,500 against `u7n`, the rank at 5 and 20. The candidate set L1 scores, the union or a larger one, and the training pools are L1's declaration.

## 9. Results of Amendment 1 (the training questions and their first-stage lists; nothing adopted)

Rows run 1 Dec 2026 from 06:48 to 08:39 IST under module `outputs/mp_unified/zlrn0c.py` sha256 prefix `b11b3e9669c01fd1` (Amendment 1b): `pops` and `first` per set on the host (Prime, MAG, Amazon on the benchmark's train and dev splits; the six package sets on M3b's fit and select carves), `cost` per set (64 training questions in four blocks), MultiHop-RAG's cost block on the laptop. Every `pops`, `first` and `cost` file carries verdict PASS. Files: `outputs/lrn0/c/<set>/{pops,first_<label>,cost_<label>}.json`. MAG's `cost` row sat 30 minutes in the host's queue behind memory asks (nothing of it had started) and was cancelled and run through `rx exec` at 08:07, beside about twenty table builds of LRN1 part (b); its figures are below as they came and the reading says what that means.

### 9.1 The populations and the first-stage lists

G-T0 holds on all nine sets that have it, G-T2 on every list, and G-T1 on every set under Amendment 1b's line. The exact-row share is information.

| set | carves (fit, select / train, dev) | kept | dropped | G-T1 top-5 sets equal | exact rows equal | depth nodes that differ | `first` seconds (fit, select / train, dev) |
|---|---|---|---|---|---|---|---|
| MetaQA | 5,960 / 1,497 | 5,959 / 1,497 | 1 (1 text duplicate) | 100.0% | 85.2% | 0 nodes in 0 questions | 4 / 1 |
| SQuAD | 5,856 / 1,498 | 5,856 / 1,498 | 0 | 100.0% | 92.2% | 0 nodes in 0 questions | 2 / 1 |
| MuSiQue | 4,601 / 1,534 | 4,601 / 1,534 | 0 | 100.0% | 88.3% | 0 nodes in 0 questions | 7 / 3 |
| HotpotQA | 5,930 / 1,508 | 5,930 / 1,508 | 0 | 100.0% | 91.4% | 0 nodes in 0 questions | 442 / 111 |
| 2Wiki | 5,928 / 1,496 | 5,928 / 1,496 | 0 | 100.0% | 82.8% | 0 nodes in 0 questions | 496 / 121 |
| WebQSP | 1,239 / 310 | 1,202 / 305 | 42 (42 no gold node) | 100.0% | 56.2% | 138 nodes in 11 questions | 46 / 21 |
| MultiHop-RAG | - (the 224 s1sel questions; nothing built here) | 224 | 0 | - | - | - | - |
| Prime | 6,162 / 2,241 | 6,162 / 2,241 | 0 | 100.0% | 85.9% | 0 nodes in 0 questions | 116 / 38 |
| MAG | 7,993 / 2,665 | 7,993 / 2,665 | 0 | 100.0% | 80.5% | 2 nodes in 1 questions | 1424 / 604 |
| Amazon | 5,910 / 1,548 | 5,910 / 1,548 | 0 | 100.0% | 89.1% | 2 nodes in 1 questions | 900 / 185 |

The training side of the ten sets is 49,765 questions (MetaQA 5,959, SQuAD 5,856, MuSiQue 4,601, HotpotQA 5,930, 2Wiki 5,928, WebQSP 1,202, MultiHop-RAG 224, Prime 6,162, MAG 7,993, Amazon 5,910) and the stopping side 14,292 (select and dev carves). 43 questions were dropped of the 63,876 in the nine sets' carves: one MetaQA fit question whose text equals that of a question outside the train side and 42 WebQSP questions with no gold node (37 fit, 5 select). MultiHop-RAG has no carve of its own: its 224 s1sel questions are read by `zpl2g.load_source` and built by LRN1 part (b)'s rows.

The stored SPLADE vectors' lists against the filed lists of the first 128 test questions (information, STaRK sets only; share of the filed top-k found in the replay):

| set | k = 5 | k = 20 | k = 100 | k = 1,000 |
|---|---|---|---|---|
| Prime | 99.53% | 99.57% | 99.74% | 99.74% |
| MAG | 99.69% | 99.80% | 99.87% | 99.85% |
| Amazon | 99.84% | 99.61% | 99.58% | 99.71% |

### 9.2 What the lists cost on training questions

64 training questions in four blocks of each set's population, the 11 lists, the union and the walker through `zlrn0.census_range` (MultiHop-RAG: its dev population, laptop). Section 8.3's seconds per question are those of the development chunks; the ratio is this section's over that one.

| set | population costed | seconds per question | of it node scores | section 8.3 seconds per question | ratio | training population | CPU-hours on one CPU | lists: rank / rel / relq / E / walker / ranks |
|---|---|---|---|---|---|---|---|---|
| MetaQA | fit | 0.32 | 0.02 | 0.19 | 1.67 | 5,959 | 0.52 | 0.05 / 0.03 / 0.01 / 0.02 / 0.01 / 0.02 |
| SQuAD | fit | 0.54 | 0.01 | 0.38 | 1.43 | 5,856 | 0.88 | 0.11 / 0.00 / 0.00 / 0.08 / 0.00 / 0.01 |
| MuSiQue | fit | 1.25 | 0.04 | 0.88 | 1.42 | 4,601 | 1.59 | 0.29 / 0.00 / 0.00 / 0.28 / 0.00 / 0.02 |
| HotpotQA | fit | 3.71 | 1.23 | 3.75 | 0.99 | 5,930 | 6.12 | 0.49 / 0.00 / 0.00 / 1.20 / 0.00 / 0.16 |
| 2Wiki | fit | 4.64 | 1.35 | 4.74 | 0.98 | 5,928 | 7.64 | 0.72 / 0.00 / 0.00 / 1.42 / 0.00 / 0.17 |
| WebQSP | fit | 6.20 | 0.75 | 4.78 | 1.30 | 1,202 | 2.07 | 0.95 / 0.87 / 1.22 / 0.99 / 0.01 / 0.18 |
| MultiHop-RAG | dev | 0.09 | 0.00 | 0.04 | 2.16 | 224 | 0.01 | 0.04 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| Prime | train | 2.09 | 0.04 | 1.55 | 1.35 | 6,162 | 3.58 | 0.39 / 0.23 / 0.54 / 0.23 / 0.01 / 0.02 |
| MAG | train | 27.98 | 0.78 | 12.44 | 2.25 | 7,993 | 62.13 | 4.99 / 3.54 / 6.41 / 4.68 / 0.00 / 0.47 |
| Amazon | train | 1.75 | 0.21 | 2.04 | 0.86 | 5,910 | 2.87 | 0.23 / 0.16 / 0.25 / 0.49 / 0.01 / 0.05 |

MAG: 62.13 CPU-hours of the 87.41 in all (25.28 for the other nine). Ratios above 2: MultiHop-RAG 2.16 and MAG 2.25; the other eight sets 0.86 to 1.67.

### 9.3 Priors

| prior | result | figures |
|---|---|---|
| T1 gates on the sets not tried | HELD (under Amendments 1a and 1b: WebQSP's row stopped twice on the first G-T1 line, section 7.6 and 7.7) | G-T0, G-T1 and G-T2 PASS on all nine sets with a carve; every cost gate PASS on all ten |
| T2 top-5 sets equal on at least 99.5% on those seven sets; exact rows below 100% on at least five of the ten | HELD | top-5 sets equal on 100% of the 128 questions of every set; exact rows 56.2% (WebQSP) to 92.2% (SQuAD), below 100% on all nine sets with a build |
| T3 SPLADE replay at k = 5 and 20 at 99% or more on MAG and Amazon | HELD | MAG 99.69% and 99.80%, Amazon 99.84% and 99.61% (Prime 99.53% and 99.57%) |
| T4 seconds per training question within a factor of 2 of the development chunk's, on every set | DID NOT HOLD | MultiHop-RAG 2.16 (0.09 against 0.04 s) and MAG 2.25 (27.98 against 12.44 s); the other eight 0.86 to 1.67 |
| T5 the 11 lists of all training questions at most 80 CPU-hours | DID NOT HOLD | 87.41 CPU-hours; MAG 62.13 of it |

Three priors held (T1, T2, T3) and two did not (T4, T5).

### 9.4 Reading

The words below were chosen after the figures above were read. Nothing here is adopted.

**The training data is built and it is the data the plan said.** Every carve passes G-T0, nothing of any eval or test carve is in a training question (the text check dropped one MetaQA question), the first-stage lists of the 1,000 nodes of every training and stopping question exist for the nine sets (MultiHop-RAG's are LRN1 part (b)'s to build) and they reproduce the filed lists of the same sets' first 128 test questions: top-5 sets on all 128, and the 1,000 sets up to ties at the cut (WebQSP 138 nodes in 11 questions, every one inside 1e-5 of the cut by Amendment 1b's line; MAG 2 and Amazon 2 nodes in one question each). The stored SPLADE vectors' replay agrees with the filed lists at 99.5% to 99.9%, so Prime, MAG and Amazon read the same SPLADE lists as the dev and test questions do, to within what a replay from vectors can do.

**Both misses are about cost, and one set owns them.** T5 failed by 7.41 CPU-hours of 80; without MAG the nine sets cost 25.28, a third of the line. T4 failed on MultiHop-RAG (0.09 s a question on the laptop against 0.04: both are fractions of a second, from 64 questions in four blocks) and on MAG (27.98 against 12.44). The five lists that are searches took 1.9 to 3.0 times their dev-chunk seconds on MAG (E 3.0, rank 1.93, rel and relq 1.86, ranks 2.0), and the row ran beside about twenty table builds with the exact search at 8 BLAS threads: the figures fit load, they do not show it. That training questions' lists cost more than development questions' is not excluded either: this page did not re-time MAG alone, so which of 12.44 and 27.98 is nearer the code's own cost is open.

**What it does to L1.** LRN1 part (b) builds MAG's 7,993 training questions in 54 rows of 150: at 28 s a question that is about 70 minutes a row and 62 CPU-hours in all, the longest tables of the program. The design does not change: the rows are sized, they run beside the other sets' rows, and the model rows wait for them. If MAG's rows prove shorter on the host's own timing, the 62 hours was load; if not, they are the cost of that set and the page of LRN1's results says so.
