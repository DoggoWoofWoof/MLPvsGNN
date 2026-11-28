# UNI1: one walk configuration for all ten datasets, and how far the golds are from the seeds

Declared 29 Nov 2026 02:20 IST, before any number of this page. Development on the three screen chunks of every set, then one read on the others; nothing is adopted. Module: `outputs/mp_unified/zuni1.py` (new; sha256 prefix `42830fb92e2d8414` when declared; Amendment 1 of section 8 changes it to `07c58439545aba85`; self-test PASS before any row; edit only through an amendment on this page).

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

### 7.1 Development read of the sixteen variants (29 Nov, 02:45 IST, before any held-out chunk)

The development part ran on the host (MultiHop-RAG on the laptop): 30 chunks (three per set), every gate file says PASS (G-U0), and G-D1 stops a stream before its first chunk if it fails. The rule of section 4 was run once over the ten sets and written to `outputs/uni1/choice.json`: every one of the sixteen variants is eligible (mean pool at most 2,500 nodes on every set; the largest mean pool over the sets is 2,150), and the choice is **bfh3fu** (macro mean ALL 89.76, macro mean pool 1,933). Development chunks only (three chunks of 128 questions per set; 384 questions), ALL = every gold in the pool:

| set | chosen: ALL | chosen: mean pool | best of the 16 on this set (post hoc, development only) | its ALL | its pool |
| --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 | 2126 | bfh3fu | 97.1 | 2126 |
| HotpotQA | 97.9 | 2122 | bfh3vr | 98.2 | 2124 |
| MetaQA | 81.5 | 2124 | bfh3fu_rl | 95.8 | 1602 |
| MultiHop-RAG | 100.0 | 608 | c25h2 | 100.0 | 216 |
| MuSiQue | 78.6 | 2042 | bfh3vr | 82.3 | 2042 |
| SQuAD | 99.5 | 2036 | c100h2 | 99.5 | 2024 |
| WebQSP | 87.0 | 2095 | bfh2fu | 87.5 | 2071 |
| Prime | 85.6 | 2070 | c100h2 | 86.2 | 1827 |
| MAG | 90.9 | 2042 | c25h3 | 92.4 | 2051 |
| Amazon | 79.4 | 2065 | bfh3vr | 79.7 | 2067 |

The right-hand columns are the per-dataset choice the user ruled out; they are shown only to size what one configuration costs (they are development numbers, not a result). All sixteen variants, macro over the ten sets:

| variant | eligible | macro ALL | macro pool | largest pool | lowest ALL | sets at 95 |
| --- | --- | --- | --- | --- | --- | --- |
| c25h2 | yes | 82.81 | 1055 | 1746 | 54.4 | 4 |
| c25h3 | yes | 87.43 | 1853 | 2141 | 69.3 | 4 |
| c100h2 | yes | 86.61 | 1660 | 2117 | 70.3 | 4 |
| bfh2vr | yes | 87.29 | 1886 | 2150 | 63.8 | 4 |
| bfh2rr | yes | 87.08 | 1886 | 2150 | 63.8 | 4 |
| bfh2fu | yes | 88.31 | 1886 | 2150 | 69.8 | 4 |
| bfh3vr | yes | 87.70 | 1934 | 2129 | 65.4 | 4 |
| bfh3fu | yes | 89.76 | 1933 | 2126 | 78.6 | 4 |
| c25h2_rl | yes | 79.84 | 897 | 1570 | 48.4 | 4 |
| c25h3_rl | yes | 84.94 | 1710 | 2145 | 52.3 | 5 |
| c100h2_rl | yes | 79.84 | 897 | 1570 | 48.4 | 4 |
| bfh2vr_rl | yes | 79.84 | 897 | 1570 | 48.4 | 4 |
| bfh2rr_rl | yes | 79.84 | 897 | 1570 | 48.4 | 4 |
| bfh2fu_rl | yes | 79.84 | 897 | 1570 | 48.4 | 4 |
| bfh3vr_rl | yes | 85.41 | 1708 | 2138 | 52.3 | 5 |
| bfh3fu_rl | yes | 85.25 | 1708 | 2138 | 52.3 | 5 |

Reading of the development part (nothing here is a held-out number):

- The chosen variant reaches 95 on four development slices (2Wiki, HotpotQA, MultiHop-RAG, SQuAD) and is far from it on MetaQA (81.5), MuSiQue (78.6), Amazon (79.4), WebQSP (87.0), Prime (85.6), MAG (90.9).
- The length rule does not carry as one option: it takes MetaQA from 81.5 to 95.8 (at 1,602 nodes) and takes WebQSP from 87.0 to 52.3, Prime from 85.6 to 71.5 and Amazon from 79.4 to 71.4 on the same three-hop cell. This is the dataset-specific behaviour of BRG8 to BRG10 seen from the other side: the rule helps where long rows are the cause of the misses (MetaQA) and removes the hubs the other sets need. One universal rule cannot have it as a switch; if it is to help, it has to be a function of the row (for example of the row's own score) and not of the set.
- The five two-hop variants with the length rule (`c25h2_rl`, `c100h2_rl`, `bfh2vr_rl`, `bfh2rr_rl`, `bfh2fu_rl`) give identical ALL and pool on all ten sets (macro 79.84, pool 897). That is consistent with the rule making the per-node cap, the visited budget and the candidate order inert at two hops (the pool is the whole two-hop reach, mean 897 nodes), and it was not checked separately.
- Priors so far: V2 held (16 of 16 eligible); V3 held (the choice is a budget-following cell); V4 **not held** (the choice has no length rule); V1, V5, V6, V7, V8 wait for the held-out and reach reads; G-U1 holds by a grep (the file names the ten sets only in the two tuples `SETS` and `KBS` that load them and read the ten files).

## 8. Amendment 1 (29 Nov 2026 02:49 IST, declared before any held-out chunk and before any chunk of the variants it adds)

**8.1 Held-out run of the chosen variant.** As section 2 says: `zuni1.py screen --only bfh3fu --chunks 0` on every chunk outside positions 0 to 2 of every set, sharded by chunk position (resumable per chunk). `reach --chunks 0` on every chunk of every set (the development chunks already have it where it ran). Then `read` per set, which writes the whole-split and held-out figures of the chosen variant and the whole-split reach table, and the section 4 reading.

**8.2 Sixteen more variants (added after the development read; stated as that).** Section 2 fixed the first stage at the dense top 200. The first stage's width is the one universal knob that the per-dataset cells of DRP1 and BRG varied by dataset (the per-dataset cells of MuSiQue and Amazon already used a head of 800, the others 200) and that no table here has varied under one configuration. The module therefore adds, for each of the sixteen variants, the same cell with the first stage `rrf1000_b800` (in the dense-only arm: the dense top 800 as the head; the seeds are still the dense top 5), named with the suffix `_w800` (module sha `07c58439545aba85`: the variants and the option `--pool 32` of `choose`; nothing else changed, the sixteen first variants are the same strings). Run: `screen --only w800 --chunks 3` on the same development chunks of every set. The rule of section 4 is then run twice and both results are recorded: the **first choice** (over the sixteen, as above: `bfh3fu`, already written) and the **second choice** (over the thirty-two, `choice32.json`). The development read of the sixteen was seen before the second choice was added: the second choice is therefore a development-stage extension and not a pre-declared one, and only the first choice is the declared result of this page. If the second choice differs from the first, its held-out run is made (`--only VARIANT --chunks 0`) and both are reported side by side; nothing is adopted from either.

**8.3 Priors (written before any held-out chunk and before any `_w800` chunk).**

- **W1.** The held-out ALL of bfh3fu is within 1.5 points of its development ALL on every set (the three development chunks are representative of the split).
- **W2.** On the whole split, bfh3fu reaches 95 within 2,500 nodes on exactly the four sets it reaches on the development part (2Wiki, HotpotQA, MultiHop-RAG, SQuAD) and on none of the others.
- **W3.** At most 8 of the 16 `_w800` variants are eligible (a head of 800 nodes plus a visited budget of 2,000 lifts the mean pool above 2,500 on at least one set).
- **W4.** The second choice has a macro mean ALL under one point above the first choice's (89.76): a wider first stage does not close the gap to 95 as one configuration.
- **W5.** Where a `_w800` variant gains more than 3 points on a set over the same cell, the gain is on a set where bfh3fu is under 90 on the development part (the head helps where the walk misses, not where it already holds).

## 9. Amendment 2 (29 Nov 2026 03:03 IST, before any reach row of it): the depth of the reach search

Why. Part A of section 2 searched five hops without a cap or a budget. On 2Wiki, HotpotQA and MAG no chunk of 128 questions was finished in 25 to 40 minutes (seven streams; no `rch_c*.npz` existed on those three sets, while MultiHop-RAG, MetaQA, MuSiQue, SQuAD, WebQSP, Prime and Amazon finished theirs in seconds to minutes): a hop of the uncapped search gathers up to 60 million entries before the search stops. The cost is the depth, not the number of questions: the five-hop search over the whole split of those sets is not feasible, and three hops (the depth of every variant of section 2) is. The seven streams were stopped on the host.

Change (module sha `a43bb4212a15ad5b`; the only changes are the `--hops` option of `reach`, default 3, the depth stored per file, the read of it, and three more self-test checks; the screen and the choice are untouched). A reach file stores the depth it searched. The read reports, per set and part, the share of golds in the head or within H hops for every H up to the least depth searched over the selected chunks, and the share not reached within that depth. The files already written at five hops (the development chunks of the seven fast sets) stay; the development read of those sets is therefore at five hops and the whole-split read of every set at three.

Priors V7 and V8 are restated at three hops, before any reach number of them was read (the only reach figure seen so far is MultiHop-RAG's: every gold of its 384 development questions is in the head):

- **V7'.** On the whole split of MetaQA, HotpotQA, SQuAD and MultiHop-RAG the golds not within three hops of the seeds (and not in the head) are under 1 percent of the golds.
- **V8'.** On MuSiQue and on Amazon the golds not within three hops are above 2 percent, and the share of questions all of whose golds are within two hops is at least 5 points under the share within three.

Rows: `reach --chunks 0` on every chunk of the ten sets at the default depth, sharded as before; the second choice (`_w800`) and the held-out run of Amendment 1 are unchanged.
