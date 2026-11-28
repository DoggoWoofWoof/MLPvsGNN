# UNI1: one walk configuration for all ten datasets, and how far the golds are from the seeds

Declared 29 Nov 2026 02:20 IST, before any number of this page. Development on the three screen chunks of every set, then one read on the others; nothing is adopted. Module: `outputs/mp_unified/zuni1.py` (new; sha256 prefix `42830fb92e2d8414`; self-test 20 of 20 PASS before any row; edit only through an amendment on this page).

## 1. Why

The user's ruling of 29 Nov: "i do not want rules to be dataset specific and there to be information leakage in any way that for this dataset activate this rule etc". And on the order of the work: "once we know we have exhausted our parametric free work then learned walks and pools and then ranking makes sense, link improvement we still have to keep doing because we have unreachable nodes once we are able to minimize that with proper precision then we know where we stand".

What the earlier tables do, stated plainly. DRP1 section 17 reports, per dataset, the best cell within 2,500 nodes, chosen after the fact on the same questions it is reported on (each arm's own best); BRG1's `CELL` table is keyed by the dataset's name; the cells differ by dataset in the hops (1 to 3), in the per-node cap or the budget-following walk, in the store (STRUCT or FULL), in the first stage's width and in the visited budget (2,000 to 40,000); and the row-length rule of BRG8 to BRG10 applies to the cells that cut rows, which were assigned by dataset. So "five of ten sets reach 95" is a count of per-dataset development cells, not of one rule. It stays on record as that, and it does not count toward the target.

This page asks two questions that need no model and no per-dataset choice:

- **A. Reach.** For every gold of every question of the ten sets: is it in the dense head (top 200), and if not, how many hops from the five seeds over the structural and ner stores (the knn store is empty, as in DRP1's dense-only arm), searched without any cap or budget? The share not reached within five hops is the part of the target no walk can touch; the share reached only at hop 4 or 5 says what depth costs.
- **B. One configuration.** Sixteen variants (eight cells, each with and without the length rule), the same strings on every set, one of them chosen once over the ten sets on the development chunks by a declared rule, and read on all other chunks of every set.

## 2. What runs

**Sets.** All ten: 2Wiki, HotpotQA, MetaQA, MultiHop-RAG (laptop), MuSiQue, SQuAD, WebQSP, Prime, MAG, Amazon. First stage: the dense-only list of e3v (top 5 are the seeds, top 200 the head); no SPLADE, no knn, no name seeds. Stores: structural and ner (regime FULL; where a set has no structure the family is empty and the same code runs).

**The eight cells (every one a string of the pool engine, none names a set).**

| short name | cell |
| --- | --- |
| c25h2 | `dense_top200+FULL:h2_c25~cs-vr` |
| c25h3 | `dense_top200+FULL:h3_c25_v2000~cs-vr` |
| c100h2 | `dense_top200+FULL:h2_c100_v2000~cs-vr` |
| bfh2vr | `dense_top200+FULL:h2_bf_v2000~cs-vr` |
| bfh2rr | `dense_top200+FULL:h2_bf_v2000~cs-vr-rr` |
| bfh2fu | `dense_top200+FULL:h2_bf_v2000~cs-fu` |
| bfh3vr | `dense_top200+FULL:h3_bf_v2000~cs-vr` |
| bfh3fu | `dense_top200+FULL:h3_bf_v2000~cs-fu` |

The first three cap the neighbours taken per node (25 or 100) at two or three hops; the other five follow a visited budget of 2,000 nodes (the budget-following walk of PL5 and BRG1) at two or three hops with three orders of the candidates. Visited budgets above 2,000 are left out on purpose: the target is the smallest pool near 2,500 nodes, and a budget of 5,000 cannot be eligible.

**The length rule as an option.** Each cell is run twice: as it is, and with the rule of BRG10's common pair under the cell's own walk (a row of at most 50 entries kept whole, a longer row cut at 3; `zbrg9.Rule`, imported, not edited). The sixteen variants are the eight names and the eight with the suffix `_rl`.

**Part A (reach).** `zuni1.py reach` per set: one breadth-first search per question from the top-5 dense nodes over the structural and ner stores, five hops, no window and no budget (`zbrg1.bfs_dist`; a hop that would gather more than 60 million entries stops the search and the question is flagged `cut`). Per question: the golds, the golds in the dense head, and for the other golds the count at each distance 0 to 5 and the count not reached. Read: per set, the share of golds in the head or within H hops (H = 0 to 5), the share of questions all of whose golds are, the share not reached within five hops, the flagged questions.

**Part B (screen).** `zuni1.py screen`: per chunk of 128 questions, all sixteen variants in two passes (the plain cells in one plan, the same cells under the rule in a second plan), the golds in the pool and the pool size per question. Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (the same chunks as BRG1 to BRG12; MultiHop-RAG's chunks are 128 questions as well). After the choice (section 4) the chosen variant alone is run on every other chunk (`--only VARIANT --chunks 0`). Streams are sharded by chunk position (`--shard I/K`) so that the host's cores are used; every chunk file is written atomically and a started stream skips the chunks that exist.

## 3. Gates (no number is read unless all hold)

- **G-U0.** On every chunk and variant: the golds in the pool are between 0 and the question's golds, and every pool is non-empty; a smoke run of 16 questions repeats identically.
- **G-D1.** The dense-only arm's identities of DRP1 (`D2.arm_fails`) hold on every set.
- **G-U1.** The module names no dataset in any branch: its only dataset names are the list of the ten sets used to load them and to read the ten files for the choice (checked by a grep of the file, reported in section 7).
- **G-U2.** At read time: every set has all sixteen variants on its three development chunks (and `reach` on them), and the held-out files cover every chunk outside the development ones.

## 4. The rule of the choice and what the read may say

**Choice (once, over the ten sets, on development chunks only).** A variant is eligible when its mean pool is at most 2,500 nodes on every one of the ten sets. Among the eligible, the choice is the largest macro mean (over the ten sets) of ALL (every gold of the question in the pool); ties go to the smaller macro mean pool, then to the earlier variant in the table above. If no variant is eligible, the choice is empty and nothing is read further. The choice is written to `outputs/uni1/choice.json` before any held-out chunk is run.

**Read.** For the chosen variant, per set: ALL on the development chunks, on the held-out chunks and on the whole split, mean pool, and the golds in the pool as a share; the number of sets with held-out ALL at 0.95 or more and within 2,500 nodes. Beside it, as development numbers only, the per-dataset best of the same sixteen variants on the development chunks, and DRP1 section 17's per-dataset cells (unpaired; each is the best of its own grid on its own questions): the difference is the cost of one configuration, and the sign of it says how much of the earlier table was the per-dataset choice. Part A is read as its own table. Nothing is adopted; the chosen variant is the universal baseline for the learned stage, not a model of record.

## 5. Priors (written before any row)

- **V1.** G-U0, G-D1 and G-U2 hold on all ten sets.
- **V2.** At least 12 of the 16 variants are eligible (mean pool at most 2,500 on every set).
- **V3.** The chosen variant is a budget-following cell (bfh2* or bfh3*), not a per-row-cap one: a per-row cap of 25 or 100 fits MetaQA and the Wikipedia-style sets but floods on the STaRK sets, and no cap fits both.
- **V4.** The chosen variant carries the length rule (the suffix `_rl`).
- **V5.** Held-out ALL of the chosen variant is at least 0.95 on at most six of the ten sets (the per-dataset table had five).
- **V6.** On at least five sets the chosen variant's held-out ALL is more than one point under DRP1 section 17's per-dataset figure (the cost of one configuration).
- **V7.** Reach: the golds not reached within five hops are under 1 percent of the golds on MetaQA, HotpotQA, SQuAD and MultiHop-RAG (BRG4: none of MetaQA's missed golds lacks a path of three hops or fewer).
- **V8.** Reach: on MuSiQue and on Amazon the share of golds not reached within five hops is above 2 percent, and the share of questions complete within three hops is at least 5 points under the share complete within five (depth, not the budget, is what separates them).

## 6. Rows

Development (all sixteen variants, three chunks): one stream per set and chunk position (30 chunk-streams, started in the order of the sets' sizes, at most as many as the host's feeder admits); `reach` on the same three chunks per set. Then `read` per set and `choose`. The held-out run of the chosen variant and `reach` on the whole split follow in an amendment declared after the choice.

## 7. Results

None yet.
