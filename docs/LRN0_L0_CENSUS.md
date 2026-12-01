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
