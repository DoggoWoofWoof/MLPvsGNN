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

## 10. Results of Amendments 1 and 2 (30 Nov 2026 09:11 IST): the held-out run of `bfh3fu`, the whole-split reach at three hops, the second choice

Read after the held-out run of `bfh3fu` and the whole-split `reach` finished on all ten sets (module sha256 prefix `a43bb4212a15ad5b`, the module of Amendment 2). Records: `outputs/uni1/read_<set>.json`, `choice.json`, `choice32.json`. The development figures are the ones of section 7.1; every figure below is a number on the same ten sets under the one configuration `bfh3fu`.

### 10.1 Gates and coverage

- **G-U0** holds: every gate file of the development, held-out and `_w800` runs says PASS and carries no failing chunk (read from the gate files).
- **G-U2** holds on all ten sets: all 32 variants are on the three development chunks (`read_*.json`); the held-out chunks (positions 3 and up) and the development chunks together hold exactly the questions of the split; `reach` covers every question of the split (the questions per set are in the table).
- **G-D1** is the stop of a stream before its first chunk; no gate file carries the verdict FAIL.

| set | questions | chunks | development | held-out | reach depth (hops) | reach questions cut at the 60-million-entry cap |
| --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 12,576 | 99 | 384 | 12,192 | 3 | 0 |
| HotpotQA | 7,405 | 58 | 384 | 7,021 | 3 | 0 |
| MetaQA | 9,785 | 77 | 384 | 9,401 | 3 | 0 |
| MultiHop-RAG | 1,130 | 9 | 384 | 746 | 5 | 0 |
| MuSiQue | 2,417 | 19 | 384 | 2,033 | 3 | 0 |
| SQuAD | 11,873 | 93 | 384 | 11,489 | 3 | 0 |
| WebQSP | 1,503 | 12 | 384 | 1,119 | 3 | 0 |
| Prime | 2,801 | 22 | 369 | 2,432 | 3 | 0 |
| MAG | 2,665 | 21 | 384 | 2,281 | 3 | 0 |
| Amazon | 1,642 | 13 | 384 | 1,258 | 3 | 0 |

### 10.2 `bfh3fu` on the development chunks, the held-out chunks and the whole split

ALL in percent (every gold of the question in the pool); the pool is the mean number of distinct nodes per question; the share is the golds in the pool over all golds (gold level).

| set | development | held-out | held-out minus development (points) | whole split | whole-split mean pool | whole-split share of golds in the pool |
| --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 | 96.0 | -1.2 | 96.0 | 2,127 | 98.3 |
| HotpotQA | 97.9 | 98.5 | +0.6 | 98.5 | 2,125 | 99.1 |
| MetaQA | 81.5 | 81.6 | 0.0 | 81.6 | 2,126 | 67.7 |
| MultiHop-RAG | 100.0 | 100.0 | 0.0 | 100.0 | 608 | 100.0 |
| MuSiQue | 78.6 | 83.1 | +4.4 | 82.4 | 2,046 | 91.6 |
| SQuAD | 99.5 | 99.5 | 0.0 | 99.5 | 2,028 | 99.5 |
| WebQSP | 87.0 | 85.8 | -1.2 | 86.1 | 2,098 | 68.2 |
| Prime | 85.6 | 83.7 | -2.0 | 83.9 | 2,070 | 88.6 |
| MAG | 90.9 | 90.2 | -0.7 | 90.3 | 2,041 | 91.4 |
| Amazon | 79.4 | 75.6 | -3.8 | 76.5 | 2,069 | 87.7 |
| **macro** | 89.76 | 89.38 | -0.38 | 89.47 | 1,934 | 89.21 |

Held-out ALL is at least 0.95 on 4 sets (2Wiki, HotpotQA, MultiHop-RAG, SQuAD); on the whole split, with a mean pool of at most 2,500, on 4 sets (2Wiki, HotpotQA, MultiHop-RAG, SQuAD).

### 10.3 Against DRP1 section 17 (unpaired; seven sets have a figure)

DRP1 section 17's figure is the dense-only, no-K arm's best cell within 2,500 nodes on the whole split, chosen on those questions (`outputs/drp1e/read_<set>.json`, arm `both`, `best_arm`, bound 2500). Prime, MAG and Amazon were not read there. DRP1's figure is the best of its own grid on its own questions (post hoc); `bfh3fu`'s is one configuration chosen on three development chunks; the difference is the cost of one configuration, unpaired.

| set | DRP1 section 17 best within 2,500 nodes | its mean pool | `bfh3fu` whole split | its mean pool | difference (points) | `bfh3fu` held-out | held-out minus DRP1 (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 96.7 | 2,228 | 96.0 | 2,127 | -0.7 | 96.0 | -0.8 |
| HotpotQA | 98.5 | 1,885 | 98.5 | 2,125 | -0.1 | 98.5 | 0.0 |
| MetaQA | 93.3 | 2,485 | 81.6 | 2,126 | -11.8 | 81.6 | -11.8 |
| MultiHop-RAG | 98.8 | 100 | 100.0 | 608 | +1.2 | 100.0 | +1.2 |
| MuSiQue | 86.2 | 2,487 | 82.4 | 2,046 | -3.8 | 83.1 | -3.1 |
| SQuAD | 99.6 | 1,574 | 99.5 | 2,028 | -0.1 | 99.5 | -0.1 |
| WebQSP | 86.6 | 2,099 | 86.1 | 2,098 | -0.5 | 85.8 | -0.8 |
| Prime | no figure | | 83.9 | 2,070 | | 83.7 | |
| MAG | no figure | | 90.3 | 2,041 | | 90.2 | |
| Amazon | no figure | | 76.5 | 2,069 | | 75.6 | |

On the seven sets with a figure, the held-out ALL of `bfh3fu` is more than one point under it on 2 (MetaQA, MuSiQue); the whole-split ALL on 2 (MetaQA, MuSiQue).

### 10.4 Reach at three hops (whole split)

Shares of golds within H hops of the five seeds over the structural and ner stores (the head, the dense top 200, counts as hop 0), searched without a cap or budget; `complete` is the share of questions whose every gold is within H hops. MultiHop-RAG was searched at five hops; the columns up to three are its own. Not reached = one minus the share within three hops.

| set | golds | head | within 1 | within 2 | within 3 | not reached | complete within 2 | complete within 3 | held-out ALL of `bfh3fu` | ceiling minus held-out ALL (points) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 30,654 | 70.2 | 97.3 | 98.4 | 99.7 | 0.32 | 96.2 | 99.2 | 96.0 | +3.2 |
| HotpotQA | 14,810 | 84.2 | 98.0 | 99.0 | 99.7 | 0.30 | 98.3 | 99.5 | 98.5 | +1.0 |
| MetaQA | 72,697 | 3.1 | 13.2 | 46.5 | 100.0 | 0.00 | 68.9 | 100.0 | 81.6 | +18.4 |
| MultiHop-RAG | 2,985 | 100.0 | 100.0 | 100.0 | 100.0 | 0.00 | 100.0 | 100.0 | 100.0 | 0.0 |
| MuSiQue | 6,404 | 74.3 | 84.8 | 95.5 | 99.8 | 0.23 | 89.7 | 99.4 | 83.1 | +16.3 |
| SQuAD | 11,873 | 97.9 | 98.2 | 99.3 | 99.9 | 0.08 | 99.3 | 99.9 | 99.5 | +0.5 |
| WebQSP | 10,583 | 10.8 | 49.6 | 92.3 | 99.1 | 0.88 | 94.5 | 98.6 | 85.8 | +12.8 |
| Prime | 6,910 | 43.9 | 67.6 | 95.2 | 99.3 | 0.71 | 94.4 | 99.1 | 83.7 | +15.4 |
| MAG | 7,539 | 60.6 | 80.3 | 99.6 | 100.0 | 0.00 | 99.8 | 100.0 | 90.2 | +9.8 |
| Amazon | 8,910 | 72.2 | 76.5 | 94.2 | 98.3 | 1.68 | 86.2 | 94.1 | 75.6 | +18.5 |

The ceiling is the share of questions complete within three hops: no pool built from the head and a three-hop expansion can hold more complete questions than that, whatever its budget. The last column is therefore the distance between that ceiling and the walk's held-out ALL, where the walk searches the same three hops under a budget of 2,000 visited nodes.

### 10.5 The second choice (`_w800`, a head of 800) and the thirty-two variants

`choose --pool 32` writes `choice32.json`: the choice over the thirty-two is `bfh3fu`, the same as the first, so no second held-out run is made. The `_w800` variants beside their own cells (development, macro over the ten sets):

| variant | eligible | macro ALL | macro pool | largest set pool | sets at 0.95 | same cell with the dense top 200: macro ALL |
| --- | --- | --- | --- | --- | --- | --- |
| `c25h2_w800` | yes | 85.83 | 1,555 | 2,304 | 4 | 82.81 |
| `c25h3_w800` | no | 89.28 | 2,223 | 2,620 | 4 | 87.43 |
| `c100h2_w800` | no | 88.91 | 2,082 | 2,669 | 4 | 86.61 |
| `bfh2vr_w800` | no | 89.35 | 2,296 | 2,702 | 4 | 87.29 |
| `bfh2rr_w800` | no | 89.14 | 2,296 | 2,702 | 4 | 87.08 |
| `bfh2fu_w800` | no | 90.34 | 2,296 | 2,702 | 4 | 88.31 |
| `bfh3vr_w800` | no | 88.79 | 2,212 | 2,562 | 4 | 87.70 |
| `bfh3fu_w800` | no | 90.81 | 2,213 | 2,555 | 4 | 89.76 |
| `c25h2_rl_w800` | yes | 83.74 | 1,437 | 2,147 | 4 | 79.84 |
| `c25h3_rl_w800` | no | 87.58 | 2,150 | 2,650 | 5 | 84.94 |
| `c100h2_rl_w800` | yes | 83.74 | 1,437 | 2,147 | 4 | 79.84 |
| `bfh2vr_rl_w800` | yes | 83.74 | 1,437 | 2,147 | 4 | 79.84 |
| `bfh2rr_rl_w800` | yes | 83.74 | 1,437 | 2,147 | 4 | 79.84 |
| `bfh2fu_rl_w800` | yes | 83.74 | 1,437 | 2,147 | 4 | 79.84 |
| `bfh3vr_rl_w800` | no | 87.97 | 2,138 | 2,616 | 5 | 85.41 |
| `bfh3fu_rl_w800` | no | 87.81 | 2,139 | 2,614 | 5 | 85.25 |

`bfh3fu_w800` has the largest macro ALL of the thirty-two (90.81 at a macro pool of 2,213) and is not eligible: its largest set mean pool is 2,555 nodes, over the 2,500 of the rule.

Gains of more than 3 points of a `_w800` variant over its own cell on a set (development): 48 of the 160 pairs of a variant and a set; per set MuSiQue 14, WebQSP 8, Prime 5, MAG 5, Amazon 16; for `bfh3fu` itself Amazon +7.0 points.

### 10.6 Priors

| prior | called | the number |
| --- | --- | --- |
| V1 G-U0, G-D1, G-U2 hold on all ten sets | held | section 10.1 |
| V2 at least 12 of the 16 variants are eligible | held | 16 of 16 (section 7.1) |
| V3 the chosen variant is a budget-following cell | held | `bfh3fu` |
| V4 the chosen variant carries the length rule | not held | `bfh3fu` has no `_rl` |
| V5 held-out ALL is at least 0.95 on at most six of the ten sets | held | 4 sets (2Wiki, HotpotQA, MultiHop-RAG, SQuAD) |
| V6 on at least five sets the held-out ALL is more than one point under DRP1 section 17's figure | not held | 2 of the seven sets with a figure (MetaQA, MuSiQue); three sets have none |
| V7' (three hops) the golds not within three hops are under 1 percent on MetaQA, HotpotQA, SQuAD and MultiHop-RAG | held | MetaQA 0.00, HotpotQA 0.30, SQuAD 0.08, MultiHop-RAG 0.00 percent |
| V8' the golds not within three hops are above 2 percent on MuSiQue and on Amazon, and the share of questions complete within two hops is at least 5 points under the share within three | not held | not reached: MuSiQue 0.23, Amazon 1.68; complete within two against three: MuSiQue 89.7 against 99.4, Amazon 86.2 against 94.1 |
| W1 held-out ALL is within 1.5 points of the development ALL on every set | not held | outside: MuSiQue +4.4, Prime -2.0, Amazon -3.8 |
| W2 on the whole split `bfh3fu` reaches 95 within 2,500 nodes on exactly 2Wiki, HotpotQA, MultiHop-RAG and SQuAD | held | 2Wiki, HotpotQA, MultiHop-RAG, SQuAD |
| W3 at most 8 of the 16 `_w800` variants are eligible | held | 6 of 16 |
| W4 the second choice's macro ALL is under one point above the first choice's | held | the second choice is `bfh3fu`, the first choice; 0.00 points |
| W5 every gain of more than 3 points of a `_w800` variant over its cell is on a set where `bfh3fu` is under 90 on the development part | not held | outside: `c25h2_rl` on MAG +3.1; `c100h2_rl` on MAG +3.1; `bfh2vr_rl` on MAG +3.1; `bfh2rr_rl` on MAG +3.1; `bfh2fu_rl` on MAG +3.1 |

Of the thirteen priors (V1 to V8' and W1 to W5), 8 held and 5 did not.

### 10.7 Reading

- Held-out and whole-split figures of `bfh3fu` agree with the development part within 1.5 points on 7 sets and differ by more on MuSiQue, Prime, Amazon (MuSiQue +4.4, Prime -2.0, Amazon -3.8 points): on those sets a three-chunk development read is not the whole-split number.
- One configuration reaches 0.95 on the whole split within 2,500 nodes on 4 sets (2Wiki, HotpotQA, MultiHop-RAG, SQuAD) and on 6 it does not; macro whole-split ALL 89.47.
- Reach does not limit the walk: the golds not within three hops are at most 1.68 percent on every set (Amazon), and the share of questions complete within three hops is at least 94.1 percent on every set (Amazon). The distance from the held-out ALL to that ceiling is largest on Amazon (+18.5 points), MetaQA (+18.4 points), MuSiQue (+16.3 points), Prime (+15.4 points): the walk searches those three hops under a budget, so that distance is the cost of the budget and of the order of the expansion.
- The wider head (`bfh3fu_w800`) moves the development macro by +1.04 points and takes the mean pool above 2,500 nodes on 2Wiki, HotpotQA, MetaQA, WebQSP, so it is not eligible under the rule; the choice stays `bfh3fu`.

Nothing is adopted. `bfh3fu` is the universal baseline of the parameter-free stage, not a model of record.
