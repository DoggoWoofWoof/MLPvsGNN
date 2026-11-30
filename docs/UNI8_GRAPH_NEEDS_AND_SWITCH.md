# UNI8: what each graph needs, the gold-free numbers that tell it, and one switch rule for all ten datasets

Declared 30 Nov 2026 10:01 IST, before any question-level number of this page. One smoke run of one MultiHop-RAG development chunk was made at 09:58 IST to time the module and check its gates; it printed the gate verdicts, the question count and the seconds only, no ALL, and its files were removed before this page was committed. Development on the three screen chunks of every set (the chunks of UNI1 to UNI7), then the held-out read of the rules chosen there; nothing is adopted. Module: `outputs/mp_unified/zuni8.py` (new; sha256 prefix `ec5d26b41ec3882a`; self-test PASS on the laptop, 29 checks; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zdrp2.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni6.py` and `zuni7.py` and edits none of them.

## 1. Why

The user, 30 Nov: a different pool size per question is allowed, but 2,500 nodes is a cap per question and already generous; MetaQA and WebQSP need different rules; and "we need to select numbers and features in such a way that we can distinguish the types of graphs and what they would want and be able to explain and generalize it". The 29 Nov ruling stands: no rule is written for a dataset, and a result counts only when one configuration, chosen on pooled development chunks, is read on held-out questions.

What the records say so far:

- GST1's numbers are right (its reach figures were recomputed from UNI1's per-question files on 30 Nov and agree), but its buckets were built from every statistic without asking which ones predict what a set needs. MetaQA and WebQSP share a bucket at k = 2, 3 and 4. They are within 0.75 of each other on 7 of the 9 core features. They are opposites on gold depth (42.4 against 93.7 percent of golds within two hops of the seeds) and graph size (43 thousand against 2.6 million nodes). They also differ on relation types (9 against 7,063) and on how the dense seeds' rows compare with the mean row (1.4 against 28 times).
- Four of GST1's nine core features read golds: golds per question, the gold row rank, the head share and the share within two hops. They describe a set, but no rule can read them when a question arrives.
- The filed development reads show that the sets want different lists. On MetaQA, UNI3's PPR order alone (`dA`, 2,100 nodes) reads 93.5, against 91.4 for UNI6's four-list fusion `r4d` at 2,500. On MuSiQue the walk reads 78.6 against 71.1 for `dA`. On Amazon, UNI6's three-list `r3x` reads 87.8 against 86.5 for `r4d`, which adds the second PPR order.
- Under a cap of 2,500 per question, a per-question budget cannot raise ALL above an order's ALL at 2,500; it can only cut nodes. A per-question choice of order can raise ALL.

This page asks three questions in one pass:

1. **What each graph needs.** Per question, which list holds every gold earliest, and whether any list holds them within the cap.
2. **Which numbers tell it, without a gold.** Some numbers describe the question: how the dense list falls, how concentrated the PPR walk is, how fast the walk fans out from the seeds, and whether the seeds are hubs. Others describe the graph: size, words per node, row lengths, hub mass, relation types, and seed rows against the mean row. The page asks how well each one separates the questions that want the PPR order from those that want the walk or the dense list. It asks this within a graph and across the ten.
3. **One rule that reads them.** A switch on one number picks the order and the stop for each question. The rule is chosen on the ten sets' development questions. Two tests show whether it transfers: leave one graph out (each graph is read with the rule chosen on the other nine) and the held-out chunks.

Graph numbers are properties a new graph has before any question is asked; they are not names. With ten graphs, however, a threshold on a graph number can single out one set. Leaving one graph out is the test that it does not: the threshold is set without the graph it is read on.

## 2. What runs

**The lists** (UNI6's and UNI7's, each cut to its first 5,000 nodes):

- A, the walk's order: the dense top 200 in dense rank, then the nodes of UNI1's `bfh3fu` expansion in descending cosine to the question. Its set is the walk's pool, checked per question (G-F0).
- B: UNI3's `dA` PPR order. Five dense seeds, uniform, three steps, alpha 0.15, structural and ner stores, a 40-million-entry cap per step, ties to the lower node id.
- C: the dense list.
- D: the same walk's mass with alpha 0.05.

**The fused orders** (reciprocal rank fusion, k = 60, over every node in any of the fused lists; ties to the lower node id): F = A, B, C, D (UNI6's `r4d` is its first 2,500 nodes); F3 = A, B, C; FABD = A, B, D; FAB = A, B; FBD = B, D.

**Per question and order:**

- the completion position: the smallest N whose first N nodes hold every gold; none when a gold is not in the order;
- the order's length;
- for the orders with a score, the stop positions: the number of nodes whose score is at least rho times the first node's, for rho in 0.5, 0.2, 0.1, 0.05, 0.02 and 0.01. B and D are scored by their PPR mass, the fused orders by their fused score.

**The question numbers** (twelve; none reads a gold):

| number | what it is |
| --- | --- |
| `q_top1` | inner product of the question vector with the dense top 1's vector |
| `q_gap` | `q_top1` minus the same at dense rank 200 |
| `b_top100` | share of B's mass on its first 100 nodes |
| `d_top100` | the same for D |
| `walk_n` | log10(1 + the walk's pool size) |
| `cb_overlap` | share of the dense top 200 in B's first 200 |
| `seed_row` | log10(1 + mean pooled row length of the distinct dense top-5 seeds) |
| `seed_rel` | `seed_row` minus log10(1 + the graph's mean pooled row length) |
| `reach1`, `reach2`, `reach3` | log10(1 + the nodes the PPR walk touches after 1, 2, 3 steps); 0 after a cut |
| `cut` | 1 when the PPR search stopped at the 40-million-entry cap |

**The graph numbers** (nine, from GST1's record `outputs/gst1/buckets.json`, the same on every question of a set):

- nodes (`N_nodes_log10`);
- words per node (`T_words_mean_log10`);
- words per question (`Q_words_per_question`);
- mean row (`G_pool_row_mean_log10`);
- p99 row (`G_pool_p99_log10`);
- hub mass (`G_pool_hub50`);
- row Gini (`G_pool_gini`);
- relation types: log10(1 + the relation types in use), from `G_struct_rel_in_use_log10`, and 0 for a set without a typed store;
- seed row over mean row (`D_seed_row_ratio_log10`).

GST1's statistics that read golds are left out: every `R_`, `QG_`, `P_`, `D_rank*`, `D_p1`, `D_all_in_200` and `D_seed_gold` statistic, the golds per question, the gold words and the lexical cover. The self-test checks the list.

## 3. Gates

- **G-D1**: the dense-only arm loads with no SPLADE and no K store (`zdrp1.arm_fails`), as in UNI1 to UNI7.
- **G-F0**: on every question, A's set equals the engine's walk pool: same size, same golds, no node twice.
- **G-U1**: on every question:
  - every completion position is 0 exactly when the question has no gold; otherwise it is "none" or lies within the order's length;
  - no stop falls as rho falls, no stop exceeds its order's length, and the first stop is at least 1 on a non-empty order.
- **G-S0**: every question number is finite.
- **G-W1**: the walk's golds and size equal UNI1's recorded `bfh3fu` on every question both hold.
- **G-R1**: on every question both hold, UNI6's recorded `r4d` holds every gold exactly when F's completion position is at most 2,500, and its size is min(2,500, F's length).
- **G-R3**: on every development question, the completion positions of A, B, C, D, F3 and F equal UNI7's.
- **G-V3**: the development questions are UNI1's, set by set.

`choose` stops when any of G-W1, G-R1, G-R3 or G-V3 fails on any set. `screen` stops a chunk that fails G-F0, G-U1 or G-S0.

## 4. What each graph needs and the numbers that tell it

Read on the development questions of the ten sets (`explain.json`). Each question with a gold gets one class:

- **head**: the dense top 200 holds every gold;
- **walk**, **ppr** or **dense**: A, B or C alone holds every gold earliest, within 2,500;
- **tie**: two of A, B and C share the earliest position, within 2,500;
- **fused**: none of A, B and C holds every gold within 2,500, but F does;
- **none**: not even F does.

Per set, the page gives the share of each class and the mean of every number.

Two targets, each read as an AUC: the chance that a question of the positive class has the larger number, with ties counting half.

- **ppr_first**: among questions whose class is walk, ppr or dense, the ppr ones.
- **complete_F**: among questions with a gold, the ones F completes within 2,500.

For each number the AUC is read pooled over the ten sets. For a question number it is also read within each set that has at least 15 questions of each class, and those readings are averaged. A graph number is constant within a set, so its pooled AUC is a contrast between graphs with ten points behind it. That is a description; leaving one graph out (section 5) is the test.

## 5. The rule family, the choice and the transfer

**A rule** gives each question one order and one stop.

- **Fixed rules:** each of the nine orders without a stop, and each scored order with each rho: 51 rules.
- **Switches:** order X when a number is at least tau, Y otherwise.
  - X and Y are distinct and come from F, F3, FABD, FAB, FBD, B and A: 42 ordered pairs.
  - A switch carries one rho for both orders, or none. A has no score, so the 12 pairs that include A carry no stop.
  - That gives 222 rules per number and tau.
  - For a question number, tau is each distinct decile (10th to 90th percentile) over the pooled development questions of the sets the rule is chosen on.
  - For a graph number, tau is each midpoint between two neighbouring distinct values of those sets.

The pool is the first min(2,500, the stop at rho when given, the order's length) nodes of the picked order. Every rule is evaluated from the stored rows; no rule needs another pass over the graphs.

**Grading** (the user, 30 Nov):

1. The cap of 2,500 per question, built into every rule.
2. The largest macro ALL over the sets.
3. The smallest macro mean pool.
4. The earlier rule in the family's order.

**The choices** (`choose`, development questions only, `choice.json`):

- **full**: the graded best over the whole family;
- **lean**: the graded best among rules whose mean pool is at most 1,000 on every set;
- **best fixed**: the graded best among the fixed rules.

The page also gives:

- the Pareto front of macro ALL against macro mean pool;
- the top 40 rules;
- for each number, its best rule (which numbers carry the choice).

**Leave one graph out** (`logo.json`). For each set, the taus and the full, lean and best-fixed choices are made on the other nine sets' development questions and read on that set's development questions. The macro of those ten reads is the transfer to a graph the choice never saw. If it sits near the all-ten macro, the rule is a rule about graphs, not about these ten sets.

**Held-out** (`heldout`, after `choose`):

- The screen runs on every remaining chunk of every set (`screen --chunks 0`). The rows do not depend on the choice.
- The full, lean and best-fixed rules of `choice.json`, and F at 2,500 (`r4d`), are read on the held-out questions (every chunk at a position after 0, 1, 2).
- The comparison with `r4d` is the paired bootstrap over held-out questions: the resampling of `zpl2g.paired`, 2,000 resamples, a generator seeded 20261130 for each set.
- The call is the 1.0-point line of `zdrp2.gain_call`.
- The held-out question counts must equal UNI1's whole split, set by set.

**Selection bias.** The full choice is the best of tens of thousands of rules on the development questions, so its development macro is optimistic. Leaving one graph out and the held-out chunks are the honest reads. A result counts toward 0.95 only as the held-out read of the full choice (the 29 Nov ruling); per-set development numbers are descriptions.

## 6. Priors (written before any row)

| prior | the expectation |
| --- | --- |
| L1 | every gate holds on every chunk of the ten sets |
| L2 | head is the largest class on 2Wiki, HotpotQA, SQuAD and MultiHop-RAG; on MetaQA ppr is the largest class other than head and tie; on MuSiQue walk is at least ppr |
| L3 | the number with the largest pooled distance of the ppr_first AUC from 0.5 is a graph number |
| L4 | at least one question number has a within-set mean ppr_first AUC of at least 0.65 or at most 0.35 |
| L5 | the full choice is a switch, not a fixed rule |
| L6 | the full choice's development macro ALL is at least 1.0 point above F at 2,500 (`r4d`, 93.14) |
| L7 | leaving one graph out, the full choice's macro ALL is within 1.0 point of the all-ten development macro and above the best fixed rule's macro |
| L8 | a lean choice exists and its development macro ALL is at least 90.0 |
| L9 | the full choice carries no stop, and its macro mean pool is above 2,000 nodes |
| L10 | on the held-out questions the full choice's macro ALL is within 1.0 point of its development macro and at least 0.5 points above `r4d`'s |

## 7. Rows

Development (three chunks per set; MultiHop-RAG on the laptop, the others on the host, MAG in three shards):

    python -E -P -B outputs/mp_unified/zuni8.py screen --ds multihoprag --chunks 3
    rx exec --env mpr-cpu -- python outputs/host_ops/pylib_run.py outputs/mp_unified/zuni8.py screen --ds SET --chunks 3 --host
    rx exec --env mpr-cpu -- python outputs/host_ops/pylib_run.py outputs/mp_unified/zuni8.py screen --kb KB --chunks 3 [--shard I/3] --host
    python -E -P -B outputs/mp_unified/zuni8.py read --ds SET | --kb KB
    python -E -P -B outputs/mp_unified/zuni8.py choose

Held-out, after `choose` (the same streams with `--chunks 0`, the chunk files already there skipped), then `read` per set and `heldout`.

**Amendment 1 (30 Nov 2026 11:16 IST, implementation only).** Streams started after this commit run `zuni8.py` through `outputs/mp_unified/zfastx.py run` (5811c36c). It swaps `zuni3.expand` and `zuni3.scores` for versions that give the same result bit for bit: the same additions in the same order, into an array indexed by node id instead of after a sort. UNI7's Amendment 1 lists the checks:
- the self-test;
- MuSiQue: 24 searches equal, 16.3 times faster;
- WebQSP: 12 searches equal, 3.8 times faster;
- in every stream, the first 24 calls are compared with `zuni3`'s own.

The development streams already running finish under `zuni3`'s own functions. The gates G-W1, G-R1 and G-R3 compare every chunk's rows with UNI1, UNI6 and UNI7 question by question, whichever version wrote them. Nothing in the rule, the gates or `zuni8.py` (ec5d26b41ec3882a) changes.

## 8. Results (development, read 12:56)

Development rows of the ten sets (module sha256 prefix `ec5d26b41ec3882a`; MultiHop-RAG on the laptop, the others on the host), then `read` per set and `choose`. 39,567 rules were graded on all ten; each leave-one-graph-out fold grades its own family on nine.

### 8.1 Gates

- **G-D1**, **G-F0**, **G-U1** and **G-S0** hold on every development chunk of the ten sets (three chunks each; 2Wiki 384, HotpotQA 384, MetaQA 384, MultiHop-RAG 384, MuSiQue 384, SQuAD 384, WebQSP 384, Prime 369, MAG 384, Amazon 384 questions).
- **G-W1**, **G-R1**, **G-R3** and **G-V3** hold on every set: the walk equals UNI1's `bfh3fu`; F's completion within 2,500 equals UNI6's recorded `r4d` question by question, so F at 2,500 is `r4d` (development macro 93.14, UNI6's); the completion positions of A, B, C, D, F3 and F equal UNI7's; the development questions are UNI1's.
- Development questions whose PPR search stopped at the cap: 2Wiki 0, HotpotQA 0, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 2, Amazon 0.

### 8.2 What each graph needs

Share of the questions with a gold in each class (percent; section 4), beside each list's development ALL at 2,500 (fixed orders).

| set | questions | head | walk | ppr | dense | tie | fused | none | A | B | C | D | F3 | F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 384 | 43.5 | 0.5 | 53.6 | 0.3 | 0.0 | 0.0 | 2.1 | 97.1 | 92.4 | 51.6 | 92.4 | 97.4 | 97.4 |
| HotpotQA | 384 | 68.2 | 1.6 | 28.4 | 0.8 | 0.0 | 0.0 | 1.0 | 97.9 | 95.3 | 84.1 | 95.3 | 98.7 | 98.7 |
| MetaQA | 384 | 2.9 | 1.0 | 91.1 | 0.0 | 0.0 | 0.0 | 4.9 | 81.5 | 95.1 | 10.9 | 95.3 | 89.6 | 91.4 |
| MultiHop-RAG | 384 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| MuSiQue | 384 | 46.1 | 22.1 | 12.8 | 2.3 | 0.3 | 0.5 | 15.9 | 78.6 | 53.6 | 67.2 | 53.6 | 82.6 | 82.3 |
| SQuAD | 384 | 97.9 | 0.5 | 1.0 | 0.3 | 0.0 | 0.0 | 0.3 | 99.5 | 90.6 | 99.0 | 90.6 | 99.7 | 99.5 |
| WebQSP | 384 | 18.8 | 7.3 | 67.2 | 0.0 | 0.0 | 0.3 | 6.5 | 87.0 | 91.7 | 26.8 | 91.4 | 89.8 | 91.1 |
| Prime | 369 | 50.9 | 6.8 | 32.5 | 0.8 | 0.0 | 0.0 | 8.9 | 85.6 | 87.8 | 60.4 | 87.8 | 88.9 | 89.4 |
| MAG | 384 | 61.7 | 3.9 | 29.7 | 1.0 | 0.3 | 0.0 | 3.4 | 90.9 | 91.1 | 75.5 | 90.9 | 95.1 | 95.1 |
| Amazon | 384 | 57.6 | 10.9 | 11.7 | 7.0 | 0.3 | 0.5 | 12.0 | 79.4 | 69.5 | 78.1 | 69.3 | 87.8 | 86.5 |
| **macro** | | 54.8 | 5.5 | 32.8 | 1.3 | 0.1 | 0.1 | 5.5 | 89.76 | 86.72 | 65.37 | 86.67 | 92.95 | 93.14 |

The best single order at 2,500 per set (development, a description): 2Wiki F3 (97.4), HotpotQA F3 (98.7), MetaQA D (95.3), MultiHop-RAG A (100.0), MuSiQue F3 (82.6), SQuAD F3 (99.7), WebQSP B (91.7), Prime F (89.4), MAG F3 (95.1), Amazon F3 (87.8).

### 8.3 The numbers per graph

Mean of each question number over the development questions, and the graph numbers.

| set | `q_top1` | `q_gap` | `b_top100` | `d_top100` | `walk_n` | `cb_overlap` | `seed_row` | `seed_rel` | `reach1` | `reach2` | `reach3` | `cut` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 0.83 | 0.12 | 0.67 | 0.63 | 3.33 | 0.06 | 1.43 | 0.09 | 2.04 | 4.62 | 6.12 | 0.00 |
| HotpotQA | 0.85 | 0.13 | 0.74 | 0.71 | 3.33 | 0.09 | 1.34 | 0.18 | 1.93 | 4.52 | 5.88 | 0.00 |
| MetaQA | 0.85 | 0.20 | 0.81 | 0.78 | 3.33 | 0.05 | 0.91 | 0.06 | 1.52 | 3.48 | 4.29 | 0.00 |
| MultiHop-RAG | 0.80 | 0.18 | 0.66 | 0.63 | 2.78 | 0.55 | 1.92 | -0.00 | 2.33 | 2.78 | 2.78 | 0.00 |
| MuSiQue | 0.79 | 0.10 | 0.61 | 0.58 | 3.31 | 0.16 | 1.83 | 0.05 | 2.37 | 4.34 | 5.02 | 0.00 |
| SQuAD | 0.81 | 0.13 | 0.62 | 0.58 | 3.31 | 0.15 | 1.76 | -0.20 | 2.35 | 3.77 | 4.25 | 0.00 |
| WebQSP | 0.86 | 0.13 | 0.79 | 0.77 | 3.32 | 0.18 | 1.71 | 0.81 | 2.34 | 4.94 | 6.06 | 0.00 |
| Prime | 0.82 | 0.08 | 0.66 | 0.63 | 3.32 | 0.12 | 1.63 | -0.20 | 2.20 | 3.98 | 4.78 | 0.00 |
| MAG | 0.85 | 0.08 | 0.62 | 0.58 | 3.31 | 0.14 | 1.76 | 0.30 | 2.37 | 5.74 | 6.22 | 0.01 |
| Amazon | 0.85 | 0.07 | 0.74 | 0.71 | 3.31 | 0.16 | 1.34 | -0.02 | 1.90 | 4.54 | 5.63 | 0.00 |

| set | `nodes` | `words_per_node` | `question_words` | `mean_row` | `p99_row` | `hub_mass` | `row_gini` | `rel_types` | `seed_row_ratio` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 6.78 | 1.87 | 11.97 | 1.34 | 2.09 | 0.41 | 0.62 | 0.30 | 0.15 |
| HotpotQA | 6.72 | 1.64 | 15.72 | 1.17 | 1.87 | 0.25 | 0.62 | 0.30 | 0.35 |
| MetaQA | 4.64 | 0.36 | 10.59 | 0.78 | 1.46 | 0.16 | 0.58 | 1.00 | 0.13 |
| MultiHop-RAG | 2.78 | 3.24 | 46.01 | 1.92 | 2.29 | 0.91 | 0.27 | 0.00 | 0.02 |
| MuSiQue | 5.07 | 1.87 | 18.11 | 1.78 | 2.78 | 0.77 | 0.66 | 0.30 | 0.20 |
| SQuAD | 4.31 | 2.07 | 10.02 | 1.98 | 2.71 | 0.90 | 0.55 | 0.30 | 0.04 |
| WebQSP | 6.41 | 1.08 | 6.57 | 0.84 | 1.70 | 0.28 | 0.69 | 3.85 | 1.45 |
| Prime | 5.11 | 1.56 | 22.73 | 1.82 | 3.00 | 0.90 | 0.86 | 1.28 | 0.20 |
| MAG | 6.27 | 1.76 | 24.39 | 1.44 | 2.25 | 0.52 | 0.66 | 0.70 | 0.86 |
| Amazon | 6.02 | 2.17 | 24.61 | 1.35 | 2.08 | 0.35 | 0.57 | 0.78 | 0.20 |

### 8.4 Which numbers tell what a question needs

AUC of each number for two targets (section 4): **ppr_first** (1,255 of 1,512 questions where one list alone wins) and **complete_F** (3,563 of 3,825 questions with a gold). Pooled = over the ten sets' development questions; within = the mean over the sets with at least 15 questions of each class (their count in brackets). Sorted by the pooled ppr_first distance from 0.5.

| number | kind | ppr_first pooled | ppr_first within | complete_F pooled | complete_F within |
| --- | --- | --- | --- | --- | --- |
| `q_gap` | question | 0.809 | 0.637 (5) | 0.718 | 0.757 (6) |
| `mean_row` | graph | 0.230 |  | 0.541 |  |
| `walk_n` | question | 0.751 | 0.554 (5) | 0.417 | 0.417 (6) |
| `question_words` | graph | 0.251 |  | 0.474 |  |
| `words_per_node` | graph | 0.254 |  | 0.561 |  |
| `hub_mass` | graph | 0.272 |  | 0.532 |  |
| `p99_row` | graph | 0.274 |  | 0.471 |  |
| `q_top1` | question | 0.723 | 0.584 (5) | 0.672 | 0.720 (6) |
| `seed_row` | question | 0.313 | 0.439 (5) | 0.507 | 0.452 (6) |
| `b_top100` | question | 0.682 | 0.568 (5) | 0.521 | 0.583 (6) |
| `d_top100` | question | 0.680 | 0.566 (5) | 0.521 | 0.584 (6) |
| `reach1` | question | 0.327 | 0.425 (5) | 0.487 | 0.430 (6) |
| `cb_overlap` | question | 0.330 | 0.523 (5) | 0.637 | 0.664 (6) |
| `rel_types` | graph | 0.617 |  | 0.380 |  |
| `nodes` | graph | 0.585 |  | 0.504 |  |
| `seed_row_ratio` | graph | 0.450 |  | 0.426 |  |
| `reach2` | question | 0.463 | 0.493 (5) | 0.420 | 0.414 (6) |
| `seed_rel` | question | 0.529 | 0.439 (5) | 0.481 | 0.452 (6) |
| `reach3` | question | 0.516 | 0.494 (5) | 0.463 | 0.414 (6) |
| `row_gini` | graph | 0.514 |  | 0.393 |  |
| `cut` | question | 0.500 | 0.501 (5) | 0.500 | 0.500 (6) |

### 8.5 The choice

- **full**: `words_per_node` >= 1.324: F3, else FBD. Development macro ALL 93.71 at a macro mean pool of 2,311 nodes (largest set 2,500); 6 sets at 0.95.
- **best fixed**: `F`. 93.14 at 2,311 nodes; 5 sets at 0.95.
- **F at 2,500** (`r4d`): 93.14 at 2,311 nodes; 5 sets at 0.95.
- **lean** (mean pool at most 1,000 on every set): `words_per_node` >= 1.324: FAB, else FBD, stop at rho 0.1. 85.88 at 560 nodes (largest set 594); 4 sets at 0.95.

| set | full | nodes | best fixed | nodes | F (`r4d`) | lean | nodes | B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.4 | 2,500 | 97.4 | 2,500 | 97.4 | 96.6 | 539 | 92.4 |
| HotpotQA | 98.7 | 2,500 | 98.7 | 2,500 | 98.7 | 96.6 | 553 | 95.3 |
| MetaQA | 95.3 | 2,500 | 91.4 | 2,500 | 91.4 | 83.9 | 550 | 95.1 |
| MultiHop-RAG | 100.0 | 609 | 100.0 | 609 | 100.0 | 100.0 | 594 | 100.0 |
| MuSiQue | 82.6 | 2,500 | 82.3 | 2,500 | 82.3 | 64.6 | 557 | 53.6 |
| SQuAD | 99.7 | 2,500 | 99.5 | 2,500 | 99.5 | 98.7 | 571 | 90.6 |
| WebQSP | 91.7 | 2,500 | 91.1 | 2,500 | 91.1 | 77.6 | 550 | 91.7 |
| Prime | 88.9 | 2,500 | 89.4 | 2,500 | 89.4 | 79.4 | 568 | 87.8 |
| MAG | 95.1 | 2,500 | 95.1 | 2,500 | 95.1 | 87.5 | 552 | 91.1 |
| Amazon | 87.8 | 2,496 | 86.5 | 2,496 | 86.5 | 74.0 | 569 | 69.5 |

Sets at 0.95 with the full choice: 6 (2Wiki, HotpotQA, MetaQA, MultiHop-RAG, SQuAD, MAG).

The best rule on each number (which numbers carry the choice), by development macro ALL:

| number | kind | its best rule | macro ALL | macro nodes |
| --- | --- | --- | --- | --- |
| `words_per_node` | graph | `words_per_node` >= 1.324: F3, else FBD | 93.71 | 2,311 |
| `mean_row` | graph | `mean_row` >= 1.002: F3, else FBD | 93.71 | 2,311 |
| `p99_row` | graph | `p99_row` >= 1.784: F3, else FBD | 93.71 | 2,311 |
| `rel_types` | graph | `rel_types` >= 0.889: FBD, else F3 | 93.60 | 2,311 |
| `hub_mass` | graph | `hub_mass` >= 0.204: F, else FBD | 93.53 | 2,311 |
| `q_gap` | question | `q_gap` >= 0.104: FABD, else F3 | 93.42 | 2,310 |
| `question_words` | graph | `question_words` >= 11.277: F3, else FABD | 93.42 | 2,311 |
| `row_gini` | graph | `row_gini` >= 0.571: F, else F3 | 93.29 | 2,311 |
| `seed_rel` | question | `seed_rel` >= -0.091: F, else F3 | 93.27 | 2,311 |
| `reach3` | question | `reach3` >= 4.473: F, else FABD | 93.24 | 2,310 |
| `nodes` | graph | `nodes` >= 4.853: F, else FABD | 93.24 | 2,310 |
| `seed_row_ratio` | graph | `seed_row_ratio` >= 0.142: F, else FABD | 93.24 | 2,310 |
| `walk_n` | question | `walk_n` >= 3.315: F, else F3 | 93.19 | 2,311 |
| `seed_row` | question | `seed_row` >= 0.944: F, else FBD | 93.19 | 2,310 |
| `q_top1` | question | `q_top1` >= 0.821: F, else F3 | 93.19 | 2,311 |
| `b_top100` | question | `b_top100` >= 0.566: F, else F3 | 93.16 | 2,311 |
| `d_top100` | question | `d_top100` >= 0.525: F, else F3 | 93.16 | 2,311 |
| `cb_overlap` | question | `cb_overlap` >= 0.045: F3, else F | 93.16 | 2,311 |
| `reach2` | question | `reach2` >= 2.785: F, else F3 | 93.14 | 2,311 |
| `cut` | question | `cut` >= 0.000: F, else F3 | 93.14 | 2,311 |
| `reach1` | question | `reach1` >= 1.898: F, else F3 | 93.11 | 2,311 |

The Pareto front of macro ALL against macro mean pool (each rule beats every cheaper one on ALL):

| rule | macro ALL | macro nodes | largest set | sets at 0.95 |
| --- | --- | --- | --- | --- |
| `B@0.5` | 25.78 | 5 | 6 | 0 |
| `reach3` >= 2.785: B, else FABD, stop at rho 0.5 | 25.80 | 5 | 6 | 0 |
| `D@0.5` | 25.88 | 5 | 6 | 0 |
| `cb_overlap` >= 0.035: B, else F, stop at rho 0.5 | 25.93 | 5 | 6 | 0 |
| `cb_overlap` >= 0.035: B, else FAB, stop at rho 0.5 | 26.01 | 5 | 6 | 0 |
| `cb_overlap` >= 0.045: B, else F, stop at rho 0.5 | 26.58 | 5 | 6 | 0 |
| `cb_overlap` >= 0.045: B, else FAB, stop at rho 0.5 | 26.79 | 5 | 7 | 0 |
| `walk_n` >= 3.333: FAB, else B, stop at rho 0.5 | 26.82 | 6 | 7 | 0 |
| `nodes` >= 6.748: F, else B, stop at rho 0.5 | 27.34 | 6 | 10 | 0 |
| `nodes` >= 6.748: FAB, else B, stop at rho 0.5 | 27.44 | 6 | 11 | 0 |
| `cb_overlap` >= 0.060: B, else F, stop at rho 0.5 | 27.53 | 6 | 7 | 0 |
| `cb_overlap` >= 0.060: B, else FAB, stop at rho 0.5 | 27.84 | 6 | 7 | 0 |
| `reach3` >= 6.271: FAB, else B, stop at rho 0.5 | 27.91 | 6 | 12 | 0 |
| `hub_mass` >= 0.265: B, else F, stop at rho 0.5 | 28.95 | 6 | 14 | 0 |
| `hub_mass` >= 0.265: B, else FAB, stop at rho 0.5 | 29.14 | 6 | 15 | 0 |
| `cb_overlap` >= 0.085: B, else F, stop at rho 0.5 | 29.43 | 7 | 7 | 0 |
| `nodes` >= 6.566: F, else B, stop at rho 0.5 | 30.23 | 7 | 14 | 0 |
| `nodes` >= 6.566: FAB, else B, stop at rho 0.5 | 30.41 | 7 | 15 | 0 |
| `cb_overlap` >= 0.110: B, else F, stop at rho 0.5 | 31.24 | 8 | 9 | 0 |
| `cb_overlap` >= 0.110: B, else FAB, stop at rho 0.5 | 31.68 | 8 | 9 | 0 |
| `cb_overlap` >= 0.140: B, else F, stop at rho 0.5 | 33.07 | 9 | 11 | 0 |
| `cb_overlap` >= 0.140: B, else FAB, stop at rho 0.5 | 33.54 | 9 | 11 | 0 |
| `nodes` >= 6.144: F, else B, stop at rho 0.5 | 33.56 | 10 | 22 | 0 |
| `nodes` >= 6.144: FAB, else B, stop at rho 0.5 | 33.93 | 10 | 23 | 0 |
| `seed_row` >= 1.542: B, else FAB, stop at rho 0.5 | 34.13 | 10 | 17 | 0 |
| `cb_overlap` >= 0.180: B, else F, stop at rho 0.5 | 34.97 | 10 | 13 | 0 |
| `cb_overlap` >= 0.180: B, else FAB, stop at rho 0.5 | 35.47 | 11 | 13 | 0 |
| `reach3` >= 5.050: FAB, else B, stop at rho 0.5 | 35.70 | 11 | 23 | 0 |
| `nodes` >= 5.564: FAB, else B, stop at rho 0.5 | 35.85 | 11 | 23 | 0 |
| `mean_row` >= 1.611: B, else FAB, stop at rho 0.5 | 36.24 | 12 | 23 | 0 |
| `walk_n` >= 3.308: F, else B, stop at rho 0.5 | 36.84 | 12 | 21 | 0 |
| `walk_n` >= 3.308: FAB, else B, stop at rho 0.5 | 37.38 | 12 | 21 | 0 |
| `nodes` >= 5.091: F, else B, stop at rho 0.5 | 37.55 | 13 | 22 | 0 |
| `nodes` >= 5.091: FAB, else B, stop at rho 0.5 | 37.97 | 13 | 23 | 0 |
| `B@0.1` | 38.59 | 13 | 20 | 0 |
| `reach3` >= 2.785: B, else FBD, stop at rho 0.1 | 38.62 | 13 | 20 | 0 |
| `b_top100` >= 0.667: FAB, else B, stop at rho 0.5 | 38.69 | 14 | 26 | 0 |
| `reach3` >= 4.473: F, else B, stop at rho 0.5 | 38.90 | 14 | 22 | 0 |
| `nodes` >= 4.853: F, else B, stop at rho 0.5 | 39.22 | 14 | 22 | 0 |
| `reach3` >= 4.473: FAB, else B, stop at rho 0.5 | 39.34 | 14 | 23 | 0 |
| `nodes` >= 4.471: F, else B, stop at rho 0.5 | 39.50 | 14 | 22 | 0 |
| `nodes` >= 4.853: FAB, else B, stop at rho 0.5 | 39.66 | 14 | 23 | 0 |
| `nodes` >= 4.471: FAB, else B, stop at rho 0.5 | 40.05 | 15 | 23 | 0 |
| `D@0.1` | 40.68 | 15 | 22 | 0 |
| `rel_types` >= 0.739: B, else F, stop at rho 0.5 | 40.83 | 15 | 49 | 0 |
| `rel_types` >= 0.739: B, else FAB, stop at rho 0.5 | 41.14 | 15 | 49 | 0 |
| `d_top100` >= 0.600: F, else B, stop at rho 0.5 | 41.17 | 16 | 38 | 0 |
| `p99_row` >= 2.500: B, else F, stop at rho 0.5 | 42.05 | 16 | 49 | 0 |
| `p99_row` >= 2.500: B, else FAB, stop at rho 0.5 | 42.57 | 16 | 49 | 0 |
| `question_words` >= 13.845: F, else B, stop at rho 0.5 | 42.92 | 16 | 49 | 0 |
| `question_words` >= 13.845: FAB, else B, stop at rho 0.5 | 43.18 | 16 | 49 | 0 |
| `question_words` >= 11.277: F, else B, stop at rho 0.5 | 44.48 | 17 | 49 | 0 |
| `question_words` >= 11.277: FAB, else B, stop at rho 0.5 | 44.84 | 17 | 49 | 0 |
| `question_words` >= 10.303: FAB, else B, stop at rho 0.5 | 45.23 | 17 | 49 | 0 |
| `question_words` >= 8.295: FAB, else B, stop at rho 0.5 | 45.57 | 19 | 49 | 0 |
| `mean_row` >= 1.948: B, else F, stop at rho 0.5 | 45.83 | 19 | 49 | 0 |
| `mean_row` >= 1.948: B, else FAB, stop at rho 0.5 | 46.38 | 19 | 49 | 0 |
| `seed_row_ratio` >= 0.199: F, else FAB, stop at rho 0.5 | 46.41 | 20 | 49 | 0 |
| `reach3` >= 5.914: FAB, else F, stop at rho 0.5 | 46.43 | 20 | 49 | 0 |
| `words_per_node` >= 1.701: FAB, else F, stop at rho 0.5 | 46.46 | 20 | 49 | 0 |
| `cb_overlap` >= 0.060: F, else FAB, stop at rho 0.5 | 46.48 | 20 | 49 | 0 |
| `reach3` >= 5.720: FAB, else F, stop at rho 0.5 | 46.51 | 20 | 49 | 0 |
| `q_gap` >= 0.118: FAB, else F, stop at rho 0.5 | 46.54 | 20 | 49 | 0 |
| `seed_rel` >= 0.142: F, else FAB, stop at rho 0.5 | 46.56 | 20 | 49 | 0 |
| `seed_row` >= 1.431: F, else FAB, stop at rho 0.5 | 46.59 | 20 | 49 | 0 |
| `cb_overlap` >= 0.110: F, else FAB, stop at rho 0.5 | 46.61 | 20 | 49 | 0 |
| `reach1` >= 2.140: F, else FAB, stop at rho 0.5 | 46.64 | 20 | 49 | 0 |
| `seed_row` >= 1.542: F, else FAB, stop at rho 0.5 | 46.67 | 20 | 49 | 0 |
| `q_top1` >= 0.808: FAB, else F, stop at rho 0.5 | 46.69 | 20 | 49 | 0 |
| `mean_row` >= 1.797: F, else FAB, stop at rho 0.5 | 46.72 | 20 | 49 | 0 |
| `reach3` >= 2.785: FAB, else FABD, stop at rho 0.5 | 46.74 | 21 | 49 | 0 |
| `walk_n` >= 2.785: FAB, else F3, stop at rho 0.5 | 46.87 | 21 | 51 | 1 |
| `nodes` >= 3.545: FAB, else F3, stop at rho 0.5 | 46.93 | 21 | 51 | 1 |
| `reach2` >= 2.785: FAB, else FABD, stop at rho 0.5 | 47.32 | 21 | 50 | 0 |
| `question_words` >= 8.295: F, else FABD, stop at rho 0.5 | 47.73 | 21 | 49 | 0 |
| `q_gap` >= 0.196: FABD, else F, stop at rho 0.5 | 48.70 | 21 | 50 | 0 |
| `q_gap` >= 0.196: FABD, else FAB, stop at rho 0.5 | 49.19 | 22 | 50 | 0 |
| `seed_row` >= 0.944: FAB, else FABD, stop at rho 0.5 | 49.30 | 22 | 49 | 0 |
| `words_per_node` >= 0.720: FAB, else FABD, stop at rho 0.5 | 49.66 | 22 | 49 | 0 |
| `q_gap` >= 0.169: FABD, else FAB, stop at rho 0.5 | 49.84 | 23 | 51 | 0 |
| `d_top100` >= 0.748: FABD, else F, stop at rho 0.5 | 50.03 | 23 | 49 | 0 |
| `d_top100` >= 0.748: FABD, else FAB, stop at rho 0.5 | 50.37 | 23 | 49 | 0 |
| `words_per_node` >= 1.324: F, else FABD, stop at rho 0.5 | 50.78 | 23 | 49 | 0 |
| `words_per_node` >= 1.324: FAB, else FABD, stop at rho 0.5 | 51.15 | 23 | 49 | 0 |
| `walk_n` >= 3.329: FABD, else FAB, stop at rho 0.5 | 51.20 | 24 | 49 | 0 |
| `d_top100` >= 0.717: FABD, else F, stop at rho 0.5 | 51.20 | 24 | 49 | 0 |
| `b_top100` >= 0.750: FABD, else F, stop at rho 0.5 | 51.23 | 24 | 49 | 0 |
| `d_top100` >= 0.717: FABD, else FAB, stop at rho 0.5 | 51.46 | 24 | 49 | 0 |
| `b_top100` >= 0.750: FABD, else FAB, stop at rho 0.5 | 51.49 | 24 | 49 | 0 |
| `mean_row` >= 1.254: F, else FABD, stop at rho 0.5 | 52.00 | 25 | 49 | 0 |
| `mean_row` >= 1.254: FAB, else FABD, stop at rho 0.5 | 52.29 | 25 | 49 | 0 |
| `walk_n` >= 3.324: FABD, else F, stop at rho 0.5 | 52.32 | 25 | 49 | 0 |
| `walk_n` >= 3.324: FABD, else FAB, stop at rho 0.5 | 52.55 | 25 | 49 | 0 |
| `question_words` >= 13.845: F, else FABD, stop at rho 0.5 | 52.63 | 26 | 49 | 0 |
| `question_words` >= 13.845: FAB, else FABD, stop at rho 0.5 | 52.89 | 26 | 49 | 0 |
| `mean_row` >= 1.344: F, else FABD, stop at rho 0.5 | 53.98 | 26 | 49 | 0 |
| `mean_row` >= 1.344: FAB, else FABD, stop at rho 0.5 | 54.17 | 26 | 49 | 0 |
| `walk_n` >= 3.315: FABD, else F, stop at rho 0.5 | 54.20 | 28 | 49 | 0 |
| `walk_n` >= 3.315: FABD, else FAB, stop at rho 0.5 | 54.22 | 28 | 49 | 0 |
| `walk_n` >= 3.311: FABD, else F, stop at rho 0.5 | 54.35 | 29 | 49 | 0 |
| `words_per_node` >= 1.324: FAB, else FBD, stop at rho 0.5 | 54.48 | 30 | 62 | 0 |
| `words_per_node` >= 1.970: FAB, else FABD, stop at rho 0.5 | 54.48 | 30 | 49 | 0 |
| `mean_row` >= 1.344: F3, else FABD, stop at rho 0.5 | 55.13 | 32 | 51 | 1 |
| `mean_row` >= 1.611: F3, else FABD, stop at rho 0.5 | 55.31 | 32 | 51 | 1 |
| `mean_row` >= 1.254: F, else FBD, stop at rho 0.5 | 55.68 | 34 | 62 | 0 |
| `mean_row` >= 1.254: FAB, else FBD, stop at rho 0.5 | 55.96 | 34 | 62 | 0 |
| `walk_n` >= 3.324: FBD, else F, stop at rho 0.5 | 56.33 | 36 | 49 | 0 |
| `walk_n` >= 3.324: FBD, else FAB, stop at rho 0.5 | 56.56 | 36 | 49 | 0 |
| `question_words` >= 13.845: F, else FBD, stop at rho 0.5 | 57.29 | 39 | 62 | 0 |
| `question_words` >= 13.845: FAB, else FBD, stop at rho 0.5 | 57.55 | 39 | 62 | 0 |
| `mean_row` >= 1.344: F, else FBD, stop at rho 0.5 | 59.09 | 39 | 62 | 0 |
| `mean_row` >= 1.344: FAB, else FBD, stop at rho 0.5 | 59.27 | 40 | 62 | 0 |
| `mean_row` >= 1.344: F3, else FBD, stop at rho 0.5 | 60.23 | 45 | 62 | 1 |
| `mean_row` >= 1.611: F3, else FBD, stop at rho 0.5 | 60.46 | 51 | 62 | 1 |
| `words_per_node` >= 1.970: F3, else FBD, stop at rho 0.5 | 60.76 | 55 | 62 | 1 |
| `B@0.02` | 60.89 | 79 | 157 | 0 |
| `D@0.02` | 62.20 | 92 | 193 | 1 |
| `B@0.01` | 65.84 | 135 | 279 | 1 |
| `p99_row` >= 2.500: B, else FABD, stop at rho 0.2 | 66.86 | 151 | 266 | 1 |
| `D@0.01` | 67.14 | 155 | 342 | 1 |
| `nodes` >= 4.471: FABD, else B, stop at rho 0.2 | 68.37 | 165 | 212 | 0 |
| `question_words` >= 10.303: F, else B, stop at rho 0.2 | 69.48 | 168 | 270 | 1 |
| `question_words` >= 10.303: FABD, else B, stop at rho 0.2 | 70.27 | 171 | 266 | 1 |
| `q_top1` >= 0.775: F, else B, stop at rho 0.2 | 71.37 | 186 | 217 | 0 |
| `seed_rel` >= 0.670: B, else F, stop at rho 0.2 | 71.61 | 187 | 270 | 2 |
| `seed_row` >= 2.128: B, else F, stop at rho 0.2 | 71.64 | 187 | 259 | 2 |
| `b_top100` >= 0.566: F, else B, stop at rho 0.2 | 71.93 | 187 | 269 | 1 |
| `mean_row` >= 1.948: B, else F, stop at rho 0.2 | 73.99 | 187 | 270 | 1 |
| `mean_row` >= 1.948: B, else FABD, stop at rho 0.2 | 75.25 | 192 | 266 | 1 |
| `mean_row` >= 1.344: F3, else F, stop at rho 0.2 | 75.39 | 207 | 265 | 2 |
| `words_per_node` >= 1.970: F3, else F, stop at rho 0.2 | 75.50 | 207 | 265 | 2 |
| `mean_row` >= 1.611: F3, else F, stop at rho 0.2 | 75.63 | 207 | 265 | 2 |
| `q_gap` >= 0.196: FABD, else F, stop at rho 0.2 | 75.68 | 207 | 268 | 2 |
| `nodes` >= 6.748: FABD, else F, stop at rho 0.2 | 75.79 | 208 | 270 | 2 |
| `words_per_node` >= 0.720: F, else FABD, stop at rho 0.2 | 75.94 | 208 | 270 | 2 |
| `cb_overlap` >= 0.045: F, else FABD, stop at rho 0.2 | 76.05 | 208 | 270 | 2 |
| `q_gap` >= 0.148: FABD, else F, stop at rho 0.2 | 76.15 | 208 | 267 | 2 |
| `seed_row_ratio` >= 0.174: F, else FABD, stop at rho 0.2 | 76.18 | 208 | 266 | 2 |
| `cb_overlap` >= 0.060: F, else FABD, stop at rho 0.2 | 76.21 | 208 | 270 | 2 |
| `words_per_node` >= 1.324: F, else FABD, stop at rho 0.2 | 76.41 | 208 | 270 | 2 |
| `mean_row` >= 1.344: F3, else FABD, stop at rho 0.2 | 76.88 | 209 | 265 | 2 |
| `mean_row` >= 1.611: F3, else FABD, stop at rho 0.2 | 76.93 | 210 | 265 | 2 |
| `words_per_node` >= 1.970: F3, else FABD, stop at rho 0.2 | 77.07 | 211 | 265 | 2 |
| `words_per_node` >= 1.324: F, else FBD, stop at rho 0.2 | 77.30 | 216 | 270 | 2 |
| `words_per_node` >= 1.324: FABD, else FBD, stop at rho 0.2 | 77.33 | 220 | 266 | 2 |
| `words_per_node` >= 1.324: FAB, else FBD, stop at rho 0.2 | 77.61 | 222 | 270 | 2 |
| `nodes` >= 4.471: FABD, else B, stop at rho 0.1 | 77.92 | 435 | 558 | 2 |
| `mean_row` >= 1.948: B, else F3, stop at rho 0.1 | 80.85 | 436 | 592 | 3 |
| `mean_row` >= 1.948: B, else F, stop at rho 0.1 | 82.54 | 466 | 594 | 3 |
| `seed_row` >= 2.128: F, else F3, stop at rho 0.1 | 82.55 | 490 | 592 | 4 |
| `seed_rel` >= 0.670: F, else F3, stop at rho 0.1 | 82.91 | 490 | 592 | 4 |
| `p99_row` >= 2.890: F, else F3, stop at rho 0.1 | 82.95 | 490 | 592 | 4 |
| `question_words` >= 8.295: F3, else F, stop at rho 0.1 | 83.11 | 492 | 592 | 4 |
| `reach1` >= 2.350: F, else F3, stop at rho 0.1 | 83.18 | 493 | 593 | 4 |
| `seed_rel` >= 0.670: FABD, else F3, stop at rho 0.1 | 83.19 | 494 | 592 | 4 |
| `seed_rel` >= 0.366: F, else F3, stop at rho 0.1 | 83.23 | 494 | 592 | 4 |
| `p99_row` >= 2.890: FABD, else F3, stop at rho 0.1 | 83.28 | 494 | 592 | 4 |
| `words_per_node` >= 0.720: F3, else FBD, stop at rho 0.1 | 83.53 | 495 | 592 | 4 |
| `row_gini` >= 0.678: F, else F3, stop at rho 0.1 | 83.68 | 495 | 592 | 4 |
| `row_gini` >= 0.661: F, else F3, stop at rho 0.1 | 83.71 | 497 | 592 | 4 |
| `words_per_node` >= 1.602: F3, else F, stop at rho 0.1 | 84.10 | 500 | 592 | 4 |
| `row_gini` >= 0.678: FABD, else F3, stop at rho 0.1 | 84.32 | 503 | 592 | 4 |
| `words_per_node` >= 1.324: F3, else FBD, stop at rho 0.1 | 84.76 | 506 | 592 | 4 |
| `words_per_node` >= 1.602: F3, else FABD, stop at rho 0.1 | 85.08 | 511 | 592 | 4 |
| `words_per_node` >= 1.813: F3, else FABD, stop at rho 0.1 | 85.15 | 525 | 592 | 4 |
| `words_per_node` >= 1.324: F, else FBD, stop at rho 0.1 | 85.30 | 527 | 594 | 4 |
| `question_words` >= 16.914: FAB, else FABD, stop at rho 0.1 | 85.31 | 555 | 594 | 4 |
| `words_per_node` >= 1.701: FAB, else FABD, stop at rho 0.1 | 85.31 | 556 | 594 | 4 |
| `question_words` >= 13.845: FAB, else FABD, stop at rho 0.1 | 85.34 | 556 | 594 | 4 |
| `words_per_node` >= 1.602: FAB, else FABD, stop at rho 0.1 | 85.34 | 557 | 594 | 4 |
| `words_per_node` >= 0.720: FAB, else FBD, stop at rho 0.1 | 85.54 | 559 | 594 | 4 |
| `mean_row` >= 1.254: FAB, else FBD, stop at rho 0.1 | 85.65 | 560 | 594 | 3 |
| `words_per_node` >= 1.324: FAB, else FBD, stop at rho 0.1 | 85.88 | 560 | 594 | 4 |
| `mean_row` >= 1.948: B, else F3, stop at rho 0.05 | 86.73 | 863 | 1,074 | 3 |
| `mean_row` >= 1.948: B, else F, stop at rho 0.05 | 87.31 | 907 | 1,100 | 3 |
| `reach3` >= 2.785: F3, else B, stop at rho 0.05 | 88.29 | 972 | 1,118 | 4 |
| `cb_overlap` >= 0.435: F, else F3, stop at rho 0.05 | 88.34 | 973 | 1,118 | 4 |
| `reach2` >= 5.474: F, else F3, stop at rho 0.05 | 88.47 | 976 | 1,118 | 4 |
| `question_words` >= 8.295: F3, else F, stop at rho 0.05 | 88.61 | 978 | 1,118 | 4 |
| `seed_row_ratio` >= 0.605: F, else F3, stop at rho 0.05 | 88.76 | 981 | 1,118 | 4 |
| `words_per_node` >= 1.324: F3, else F, stop at rho 0.05 | 88.92 | 986 | 1,118 | 4 |
| `words_per_node` >= 0.720: F3, else FBD, stop at rho 0.05 | 89.07 | 987 | 1,161 | 4 |
| `words_per_node` >= 1.813: F3, else F, stop at rho 0.05 | 89.16 | 1,000 | 1,118 | 4 |
| `words_per_node` >= 1.324: F3, else FBD, stop at rho 0.05 | 89.62 | 1,012 | 1,161 | 4 |
| `words_per_node` >= 1.602: F3, else FABD, stop at rho 0.05 | 89.82 | 1,046 | 1,297 | 4 |
| `words_per_node` >= 1.813: F3, else FABD, stop at rho 0.05 | 89.97 | 1,088 | 1,297 | 4 |
| `words_per_node` >= 1.868: F3, else FAB, stop at rho 0.05 | 90.21 | 1,125 | 1,329 | 4 |
| `words_per_node` >= 0.720: FAB, else FBD, stop at rho 0.05 | 90.31 | 1,182 | 1,293 | 4 |
| `nodes` >= 6.566: B, else F, stop at rho 0.02 | 90.43 | 1,781 | 2,500 | 2 |
| `nodes` >= 6.566: B, else FABD, stop at rho 0.01 | 90.87 | 1,833 | 2,500 | 2 |
| `nodes` >= 6.566: B, else F, stop at rho 0.01 | 91.50 | 1,833 | 2,500 | 3 |
| `words_per_node` >= 1.324: A, else FBD | 91.61 | 2,011 | 2,500 | 5 |
| `nodes` >= 6.748: B, else F, stop at rho 0.02 | 91.65 | 2,024 | 2,500 | 3 |
| `mean_row` >= 1.948: B, else F, stop at rho 0.02 | 91.73 | 2,031 | 2,500 | 3 |
| `words_per_node` >= 1.602: A, else FBD | 91.83 | 2,054 | 2,500 | 5 |
| `walk_n` >= 3.333: B, else F, stop at rho 0.01 | 92.04 | 2,064 | 2,500 | 3 |
| `nodes` >= 6.748: B, else F, stop at rho 0.01 | 92.33 | 2,073 | 2,500 | 4 |
| `rel_types` >= 0.500: F, else A | 92.67 | 2,143 | 2,500 | 5 |
| `reach3` >= 2.785: F3, else B, stop at rho 0.02 | 92.77 | 2,208 | 2,497 | 4 |
| `walk_n` >= 3.333: F, else F3, stop at rho 0.02 | 92.82 | 2,210 | 2,497 | 4 |
| `walk_n` >= 3.329: F, else F3, stop at rho 0.02 | 92.85 | 2,210 | 2,497 | 4 |
| `words_per_node` >= 0.720: F3, else FAB, stop at rho 0.02 | 92.90 | 2,210 | 2,499 | 4 |
| `words_per_node` >= 0.720: F3, else F, stop at rho 0.02 | 92.98 | 2,210 | 2,500 | 4 |
| `words_per_node` >= 0.720: F3, else FBD, stop at rho 0.02 | 93.37 | 2,210 | 2,500 | 5 |
| `words_per_node` >= 1.324: F3, else FBD, stop at rho 0.02 | 93.58 | 2,219 | 2,500 | 5 |
| `words_per_node` >= 1.602: F3, else FBD | 93.60 | 2,311 | 2,500 | 6 |
| `words_per_node` >= 1.324: F3, else FBD | 93.71 | 2,311 | 2,500 | 6 |

### 8.6 Leave one graph out

Per set: the rule chosen on the other nine sets' development questions (taus set on them), read on this set's development questions; beside it the all-ten full choice on the same questions.

| left out | its full rule (chosen on nine) | ALL | nodes | all-ten full | best fixed on nine | ALL | lean on nine | ALL | nodes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | `words_per_node` >= 1.324: F3, else FBD | 97.4 | 2,500 | 97.4 | `F` | 97.4 | `words_per_node` >= 1.324: FAB, else FBD, stop at rho 0.1 | 96.6 | 539 |
| HotpotQA | `words_per_node` >= 1.324: F3, else FBD | 98.7 | 2,500 | 98.7 | `F` | 98.7 | `words_per_node` >= 1.324: FAB, else FBD, stop at rho 0.1 | 96.6 | 553 |
| MetaQA | `words_per_node` >= 1.602: F3, else FABD | 92.4 | 2,500 | 95.3 | `F` | 91.4 | `words_per_node` >= 1.324: FAB, else FBD, stop at rho 0.1 | 83.9 | 550 |
| MultiHop-RAG | `words_per_node` >= 1.324: F3, else FBD | 100.0 | 609 | 100.0 | `F` | 100.0 | `words_per_node` >= 1.324: FAB, else FBD, stop at rho 0.1 | 100.0 | 594 |
| MuSiQue | `words_per_node` >= 1.324: F3, else FBD | 82.6 | 2,500 | 82.6 | `F` | 82.3 | `words_per_node` >= 1.324: FAB, else FBD, stop at rho 0.1 | 64.6 | 557 |
| SQuAD | `words_per_node` >= 1.324: F3, else FBD | 99.7 | 2,500 | 99.7 | `F` | 99.5 | `words_per_node` >= 1.324: FAB, else FBD, stop at rho 0.1 | 98.7 | 571 |
| WebQSP | `words_per_node` >= 0.959: F3, else FBD | 89.8 | 2,500 | 91.7 | `F` | 91.1 | `words_per_node` >= 0.959: FAB, else FBD, stop at rho 0.1 | 74.2 | 542 |
| Prime | `words_per_node` >= 1.363: F3, else FBD | 88.9 | 2,500 | 88.9 | `F` | 89.4 | `words_per_node` >= 1.363: FAB, else FBD, stop at rho 0.1 | 79.4 | 568 |
| MAG | `words_per_node` >= 1.324: F3, else FBD | 95.1 | 2,500 | 95.1 | `F` | 95.1 | `words_per_node` >= 1.324: FAB, else FBD, stop at rho 0.1 | 87.5 | 552 |
| Amazon | `words_per_node` >= 1.324: F, else FBD | 86.5 | 2,496 | 87.8 | `F` | 86.5 | `words_per_node` >= 1.324: FAB, else FBD, stop at rho 0.1 | 74.0 | 569 |
| **macro** | | 93.11 | 2,311 | 93.71 | | 93.14 | | 85.54 | 559 |

The fold's full rule equals the all-ten choice in 6 of 10 folds.

### 8.7 Priors

| prior | called | the number |
| --- | --- | --- |
| L1 every gate holds on every chunk of the ten sets | held (development) | section 8.1 |
| L2 head largest on 2Wiki, HotpotQA, SQuAD, MultiHop-RAG; ppr the largest non-head, non-tie class on MetaQA; walk at least ppr on MuSiQue | not held | head largest on the four: no; MetaQA: yes (ppr 91.1, walk 1.0, dense 0.0, fused 0.0, none 4.9); MuSiQue walk 22.1 against ppr 12.8 |
| L3 the number farthest from 0.5 on pooled ppr_first is a graph number | not held | `q_gap` (0.809) |
| L4 a question number has a within-set mean ppr_first AUC of at least 0.65 or at most 0.35 | not held | none; the farthest: q_gap |
| L5 the full choice is a switch | held | `words_per_node` >= 1.324: F3, else FBD |
| L6 the full choice at least 1.0 point above F at 2,500 (93.14) | not held | 93.71 (+0.57 points) |
| L7 leaving one graph out, within 1.0 point of the all-ten macro and above the best fixed rule's | not held | 93.11 against 93.71 (-0.60); best fixed 93.14 |
| L8 a lean choice at 90.0 or more | not held | 85.88 at 560 nodes |
| L9 the full choice carries no stop and its macro mean pool is above 2,000 | held | 2,311 nodes |
| L10 held-out | read in a later section | |

Of the nine priors read on development, 3 held and 6 did not; L10 waits for the held-out chunks.

### 8.8 Reading

- **The switch splits off two graphs.** The full choice is `words_per_node` >= 1.324 (log10, about 21 words per node): F3, else FBD. It puts MetaQA (about 2 words per node) and WebQSP (about 12) on FBD and the eight text graphs on F3. Development macro ALL is 93.71, against 93.14 for F at 2,500 (+0.57). MetaQA reaches 0.95 under it (95.3 against 91.4), so six sets do.
- **It does not transfer between graphs.** Leaving one graph out gives a macro of 93.11, level with the best fixed order (93.14). With MetaQA left out the threshold moves and MetaQA gets FABD (92.4). With WebQSP left out the threshold falls below WebQSP's 1.08, so WebQSP gets F3 (89.8 against F's 91.1). Two graphs set the threshold, and each is the other's only support. Three graph numbers tie at the top (`words_per_node`, `mean_row`, `p99_row`, 93.71 each), so these ten graphs cannot say which property carries it.
- **Question numbers separate graphs, not questions.** `q_gap` has the largest pooled AUC for ppr_first (0.809) but 0.637 within a set. No question number reaches 0.65 within a set (L4), so a switch per question has little to read.
- **Stopping early costs.** The lean rule (mean pool at most 1,000 on every set) reaches 85.88 at 560 nodes: 7.3 points below F at 2,500, at a quarter of the nodes. The ALL is in pools near the cap.
- **Held-out.** The held-out read declared in section 5 follows: the same streams with `--chunks 0`, then `heldout`; L10 is read there.

## 9. Results of the held-out read (read 30 Nov 2026 19:41 IST)

The held-out streams of section 7 ran through `zfastx.py` (Amendment 1) on the host, and MultiHop-RAG ran on the laptop. Then `read` ran per set and `heldout` once (`outputs/uni8/heldout.json`). The module is unchanged (`ec5d26b41ec3882a`), and so are the rules of `choice.json`.

**Gates.** All hold:
- G-W1 and G-R1 on every question of the whole split of all ten sets (53,797 questions): the walk equals UNI1's `bfh3fu`, and F at 2,500 equals UNI6's `r4d`, question by question;
- G-R3 on every development question;
- the held-out question counts equal UNI1's whole split on every set.

Held-out ALL (percent of questions with every gold in the pool) and mean pool. The full rule against `r4d` is paired over the held-out questions: the difference in points, its 95 percent interval (2,000 resamples, seed 20261130) and the call of the 1.0-point line:

| set | walk | `r4d` (F at 2,500) | full rule | full − `r4d` [95% interval] | call | lean rule | full: development → held-out |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 96.0 @2127 | 96.1 @2500 | 96.2 @2500 | +0.09 [+0.03, +0.16] | LEVEL | 95.1 @538 | 97.4 → 96.2 |
| HotpotQA | 98.5 @2125 | 98.8 @2500 | 98.9 @2500 | +0.10 [+0.03, +0.19] | LEVEL | 97.7 @554 | 98.7 → 98.9 |
| MetaQA | 81.6 @2126 | 92.2 @2500 | 94.8 @2500 | +2.57 [+2.23, +2.94] | ABOVE | 84.1 @550 | 95.3 → 94.8 |
| MultiHop-RAG | 100.0 @608 | 100.0 @609 | 100.0 @609 | +0.00 [+0.00, +0.00] | LEVEL | 100.0 @594 | 100.0 → 100.0 |
| MuSiQue | 83.1 @2046 | 85.9 @2500 | 85.9 @2500 | +0.05 [-0.34, +0.44] | LEVEL | 76.3 @558 | 82.6 → 85.9 |
| SQuAD | 99.5 @2028 | 99.6 @2497 | 99.7 @2497 | +0.06 [+0.02, +0.11] | LEVEL | 98.6 @568 | 99.7 → 99.7 |
| WebQSP | 85.8 @2099 | 89.7 @2500 | 89.5 @2500 | -0.18 [-1.16, +0.80] | LEVEL | 76.4 @550 | 91.7 → 89.5 |
| Prime | 83.7 @2070 | 86.8 @2499 | 86.1 @2499 | -0.62 [-1.07, -0.16] | LEVEL | 74.1 @566 | 88.9 → 86.1 |
| MAG | 90.2 @2040 | 95.9 @2500 | 95.2 @2500 | -0.75 [-1.18, -0.31] | LEVEL | 87.7 @553 | 95.1 → 95.2 |
| Amazon | 75.6 @2070 | 83.3 @2500 | 84.2 @2500 | +0.87 [+0.16, +1.59] | LEVEL | 69.2 @571 | 87.8 → 84.2 |
| **macro** | | **92.83** | **93.05** | +0.22 | | 85.93 @560 | 93.71 → 93.05 |

The best fixed rule of `choice.json` is F, so its held-out read is `r4d`'s.

**Reading.**
- **The switch's gain carries on MetaQA alone.** MetaQA, on FBD (the even PPR orders B and D fused, without the walk's order and the dense list), is +2.57 points above `r4d` on the held-out questions [+2.23, +2.94], ABOVE. It holds 94.8 on the held-out questions and on the whole split, 0.2 points short of 0.95.
- **WebQSP, the switch's other graph, does not gain.** It is LEVEL at −0.18 [−1.16, +0.80]. On development FBD was 0.6 points above F on WebQSP; on the held-out questions it is not.
- **F3 on the eight text graphs is level with F.** Leaving out D costs Prime 0.62 and MAG 0.75 points (both intervals lie below 0, but neither upper end is below −1.0, so the calls are LEVEL) and gives Amazon 0.87. The net over the ten sets is +0.22 points, against +0.57 on development.
- **The same five sets reach 0.95 on the whole split** under the full rule and under `r4d`: 2Wiki, HotpotQA, MultiHop-RAG, SQuAD and MAG. The macro over the whole split is 93.17 against 92.90.
- **The lean rule carries:** 85.93 at 560 nodes on the held-out questions against 85.88 on development, 6.9 points below `r4d`.
- **What it says.** MetaQA's pool is better with the even PPR orders alone, on held-out questions too, as UNI9 found on development (MetaQA's even B alone holds 95.1). One graph carries the switch, and leaving it out moves the threshold (section 8.6), so this is a fact about MetaQA, not a rule that transfers between graphs. UNI10 (declared 17:20) fuses every list with no switch; it does not give MetaQA the even lists alone.

**L10.**

| prior | called | the number |
| --- | --- | --- |
| L10 on the held-out questions the full choice is within 1.0 point of its development macro and at least 0.5 points above `r4d` | not held | 93.05 against 93.71 (−0.66, within 1.0); +0.22 above `r4d` (92.83), not 0.5 |

Of the ten priors, 3 held and 7 did not. Nothing is adopted.
