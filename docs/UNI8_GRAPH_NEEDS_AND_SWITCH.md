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

## 8. Results

None yet.
