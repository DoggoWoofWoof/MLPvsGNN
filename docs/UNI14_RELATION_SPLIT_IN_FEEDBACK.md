# UNI14: the relation split in the fed-back list E, one function for all ten datasets

Declared 1 Dec 2026 04:08 IST, before any question-level number of this page. Development on the three screen chunks of every set (the chunks of UNI1 to UNI13); nothing is adopted. Module: `outputs/mp_unified/zuni14.py` (new; sha256 prefix `144d67b6a44d8ef9`; self-test PASS on the laptop, 13 checks of its own after `zuni13.py`'s self-test, which it runs; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py`, `zuni6.py`, `zuni7.py`, `zuni9.py`, `zuni10.py` and `zuni13.py`, and edits none of them. Rows run through `zfastx.py` (5811c36c), as UNI7 to UNI13 did.

## 1. Why

The user's rulings stand:
- nothing is a rule for one dataset (29 Nov);
- the parameter-free line is exhausted before the learned walk, pool and ranking stage, which is not started (30 Nov); PL8 stays undeclared until the user says so;
- 30 Nov: "stop waiting for my permission if it improves or works then do it".

The findings this page acts on:
- **UNI13.** The relation-name split is the development choice of the UNI line: `u7n` reads 94.87 against `u7`'s 93.77 and puts seven sets at 0.95. Prime (94.6) is 0.4 short. `u7n` replaced each split order of `u7` by its relation split, but kept E as UNI10 built it: the even walk seeded from the first 50 nodes of F = RRF(A, B, C, D), the fusion of the base orders. E's seeds and E's walk do not see the relation split.
- **UNI10 section 7.4.** E added to `u6` gives +0.5 on MetaQA, WebQSP and Prime, -0.5 on Amazon and 0.0 to -0.3 elsewhere (+0.08 macro). Its seeds come from the fusion, so better fused orders could give it better seeds.
- **UNI13 section 9.4.** The walk alone gains from the relation split on MetaQA (+2.1), WebQSP (+5.2) and Prime (+3.3) and loses on Amazon (-1.3).

UNI14 carries the relation split into E in two steps: first E's seeds (from the fusion of the relation split orders), then E's walk as well. Nothing else changes: the links, the stores, the steps, the cut, the other six lists and the fusion stay as `u7n` has them. One function, no switch, nothing fitted. On a set whose links carry one type the new lists are E by construction.

## 2. What runs

**The lists** (each cut to its first 5,000 nodes):
- A, B, C, D, E as UNI10 (`zuni10.py`); Bn, Dn, Bnq, Dnq as UNI13 (`zuni13.py`, its step as amended in section 7);
- Fn = RRF(A, Bn, C, Dn), k = 60, uncut: F with each even order replaced by its relation split;
- **Ef**: the even walk (alpha 0.15) from the first 50 nodes of Fn. This is `zuni7.e_list`'s construction of E with Fn in place of F: the same steps, the same cut, the same order;
- **En**: the relation split of Ef's walk (UNI13's step on the even base, the question's cosine to each relation name), over the same node sets; nodes of score 0 are left out, as in UNI13's relation split lists.

The relation names, their vectors and the relation arrays are UNI13's records (`outputs/uni13/<set>/names.json`, `relvec.npy`, `rels.json`, `rels.npz`), checked at every load; nothing is rebuilt here.

**The variants** (RRF with k = 60, then the first 2,500 nodes; a single list is its first 2,500 nodes; the fusion does not depend on the order of the lists, and ties go to the lower node id):

| variant | the lists | from |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed (G-W1) | UNI1 |
| `u7n` | A, Bn, Bnq, C, Dn, Dnq, E | UNI13, recomputed (G-R1) |
| `u7nf` | A, Bn, Bnq, C, Dn, Dnq, Ef | new: `u7n` with E seeded from the relation split fusion |
| `u7nE` | A, Bn, Bnq, C, Dn, Dnq, En | new: `u7nf` with E's walk relation-split too |
| `pE`, `pEf`, `pEn` | E; Ef; En | walk-alone reads |

**Sets with one relation type (G-L1).** On a set whose structural vocabulary has at most one name (2Wiki, HotpotQA, MuSiQue, SQuAD, MultiHop-RAG, as UNI13's names records say), Bn is B and Dn is D, so Fn is F, and Ef and En are E for every question. `u7nf` and `u7nE` are `u7n` there, which is UNI10's `u7` (UNI13 section 2). No row runs on these sets; a screen job stops. The choice reads UNI13's development row for them (UNI10's record) for all three variants.

Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (384 questions; Prime 369).

## 3. Gates

- **G-L0.** At every load, UNI13's relation record names the structural store as loaded (entries, indptr and col sha256), the file is the recorded one, and the arrays fit the store (`zuni13.load_rels`). The names file is the recorded one (`zuni13.load_names`). Any failure stops the stream.
- **G-L1.** A set's vocabulary has at most one name, or its rows run. UNI13's `names` record says which.
- **G-U0.** The golds in a pool are between 0 and the question's golds, and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, with no node twice, on every question.
- **G-F1.** Every pool has at most 2,500 nodes. Every fused pool has at least min(2,500, the walk's nodes), on every question.
- **G-Q0.** On the first four questions of every chunk: the relation kernel without the split equals the even walk on the first search and on Ef's search, layer for layer; and Ef equals `zuni7.e_list` run on Fn.
- **G-Q1.** At every step of every relation split walk, the nodes reached are the even walk's; the stream stops otherwise.
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1.** `u7n` equals UNI13's recorded pools (golds and nodes) on every development question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions are exactly UNI1's (same ids). `choose` stops when they differ, or when G-W1 or G-R1 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over `u7n`, `u7nf` and `u7nE`, in that order:
- eligible means a mean pool of at most 2,500 nodes on every set;
- among the eligible, the largest macro mean of ALL over the ten sets wins;
- ties go to the smaller macro mean pool, then to the earlier variant, so a tie goes to `u7n`, and a tie between the new two goes to `u7nf`.

The sets of G-L1 enter with UNI13's values. The result is written to `outputs/uni14/choice.json`.

If the choice is `u7n`, nothing more runs here; `u7n`'s held-out run is UNI13 Amendment 2. Otherwise the chosen variant's held-out run is declared later as an amendment on this page, before any held-out chunk, and is not run under this declaration. Only the five typed sets would run there.

**Read (description; it chooses nothing).**
- Per typed set: ALL and mean pool of every variant on the development chunks. The differences `u7nf - u7n`, `u7nE - u7n`, `u7nE - u7nf`, `pEf - pE` and `pEn - pEf`. The questions whose Ef differs from E and whose En differs from Ef.
- The macro row over the ten sets and the sets at 0.95.
- Seconds per chunk, with the node scores, the two relation split walks, E, Ef and En apart, beside UNI13's development seconds for the same chunk.

## 5. Priors (written before any row)

- **P1.** G-L0, G-L1, G-U0, G-F0, G-F1, G-Q0, G-Q1, G-W1, G-R1, G-D1 and G-V3 hold on every set.
- **P2.** Ef differs from E on at least 90% of the development questions of every typed set (UNI13's Bn moved on every question).
- **P3.** `u7nE` is within 1.0 point of `u7n` on every typed set (E is one list of seven; UNI10 measured E's whole contribution at -0.5 to +0.5 on the typed sets).
- **P4.** The choice is `u7nE`.
- **P5.** Prime reaches 0.95 under the choice.
- **P6.** `pEn` is at least `pEf` on MetaQA, WebQSP and Prime, the three sets where `pBn` gained 2 points or more over `pB`.
- **P7.** On Amazon the choice is at most 0.5 points above `u7n`: this page does not reach Amazon.
- **P8.** A development chunk takes at most 1.3 times UNI13's development seconds for the same chunk on every typed set. UNI14 drops UNI10's rank walk (Br, Dr) and adds one search (Ef) and one relation split walk (En); host load differs between runs, so the ratio is indicative.

## 6. Rows

- **`screen --chunks 3`** on the three development chunks of the five typed sets:
  - MAG: three shards by chunk position (`u14d-mag-0` to `u14d-mag-2`, 10 GB each);
  - WebQSP 10 GB, Amazon 6, Prime 3 and MetaQA 3: `u14d-<set>`, one job each. These are UNI13's measured peaks; the new lists add two 5,000-node orders per question.
- No row on the five one-type sets (G-L1).

The host jobs queue behind UNI13 Amendment 2's held-out stream. Then `read` runs per typed set, then `choose`. All variants share one walk, one even PPR search, the question node scores, two relation split walks, the fed-back search E and the new search from Fn with its relation split walk, per question. No link is added, removed or changed here.

## 7. Development results (read 01 Dec 2026, 05:22 IST)

The three development chunks of the five typed sets ran through `zfastx.py run` (module sha256 prefix `144d67b6a44d8ef9`; MAG in three shards); then `read` per typed set and `choose`. The five one-type sets enter with UNI13's development row, UNI10's `u7` (G-L1).

### 7.1 Gates

- **G-L0** holds at every load on the five typed sets: every gate file records PASS for each load of UNI13's relation arrays and names. **G-L1**: 2Wiki 1, HotpotQA 1, MultiHop-RAG 0, MuSiQue 1, SQuAD 1 relation name(s); no row runs there.
- **G-U0**, **G-F0**, **G-F1**, **G-Q0** and **G-Q1** hold on all 15 development chunks of the typed sets; every gate file says PASS. **G-D1** holds on every typed set (the screen stops at a failure).
- **G-W1** and **G-R1** hold on every development question of the typed sets: the walk-alone column equals UNI1's `bfh3fu`, and `u7n` equals UNI13's recorded pools. **G-V3** holds on all ten sets.

### 7.2 The choice

| variant | eligible | macro ALL | macro nodes | largest set mean pool | min ALL | sets at 0.95 |
| --- | --- | --- | --- | --- | --- | --- |
| **`u7n`** | True | **94.87** | 2311 | 2,500 | 83.1 | 7 |
| `u7nf` | True | 94.87 | 2311 | 2,500 | 83.1 | 7 |
| `u7nE` | True | 94.82 | 2311 | 2,500 | 83.1 | 7 |

The choice is **`u7n`**. At 0.95: `u7n` on 2Wiki, HotpotQA, MetaQA, MultiHop-RAG, SQuAD, WebQSP, MAG; `u7nf` on 2Wiki, HotpotQA, MetaQA, MultiHop-RAG, SQuAD, WebQSP, MAG; `u7nE` on 2Wiki, HotpotQA, MetaQA, MultiHop-RAG, SQuAD, WebQSP, MAG.

### 7.3 Per typed set (development ALL in percent)

| set | `base` | `u7n` | `u7nf` | `u7nf` - `u7n` | `u7nE` | `u7nE` - `u7n` | `u7nE` - `u7nf` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MetaQA | 81.5 | 95.6 | 95.6 | +0.0 | 95.8 | +0.3 | +0.3 |
| WebQSP | 87.0 | 97.4 | 97.4 | +0.0 | 97.4 | +0.0 | +0.0 |
| Prime | 85.6 | 94.6 | 94.6 | +0.0 | 94.3 | -0.3 | -0.3 |
| MAG | 90.9 | 96.4 | 96.4 | +0.0 | 96.1 | -0.3 | -0.3 |
| Amazon | 79.4 | 85.7 | 85.7 | +0.0 | 85.4 | -0.3 | -0.3 |
| one-type sets (2Wiki, HotpotQA, MultiHop-RAG, MuSiQue, SQuAD) | | | equal to `u7n` | +0.0 | equal to `u7n` | +0.0 | +0.0 |
| **macro over ten** | | 94.87 | 94.87 | +0.00 | 94.82 | -0.05 | -0.05 |

Mean pools: every fused variant holds 2,500 nodes per question on every typed set.

### 7.4 The fed-back list alone (its first 2,500 nodes, development ALL in percent)

| set | `pE` (E) | `pEf` (Ef) | `pEf` - `pE` | `pEn` (En) | `pEn` - `pEf` |
| --- | --- | --- | --- | --- | --- |
| MetaQA | 89.8 | 91.1 | +1.3 | 91.9 | +0.8 |
| WebQSP | 89.1 | 92.2 | +3.1 | 96.4 | +4.2 |
| Prime | 91.1 | 91.9 | +0.8 | 94.3 | +2.4 |
| MAG | 93.2 | 94.5 | +1.3 | 94.8 | +0.3 |
| Amazon | 72.7 | 71.9 | -0.8 | 70.8 | -1.0 |

Questions whose new order differs: MetaQA Ef from E 382, En from Ef 384 of 384; WebQSP Ef from E 382, En from Ef 384 of 384; Prime Ef from E 369, En from Ef 369 of 369; MAG Ef from E 383, En from Ef 384 of 384; Amazon Ef from E 369, En from Ef 384 of 384.
Questions whose fed-back search was cut (E, Ef): MetaQA 0, 0; WebQSP 0, 0; Prime 0, 0; MAG 376, 371; Amazon 0, 0.

### 7.5 Seconds per development chunk

| set | UNI13 s / chunk | UNI14 s / chunk | node scores | relation split walk | relation split of the rank walk | E | Ef | En | largest same-chunk ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MetaQA | 35 | 45 | 1 | 3 | 2 | 2 | 2 | 4 | 1.45 |
| WebQSP | 770 | 940 | 48 | 125 | 172 | 116 | 110 | 204 | 1.37 |
| Prime | 240 | 329 | 3 | 36 | 89 | 13 | 13 | 73 | 1.47 |
| MAG | 1662 | 2177 | 36 | 340 | 609 | 241 | 223 | 296 | 1.32 |
| Amazon | 314 | 549 | 25 | 48 | 73 | 85 | 84 | 123 | 1.96 |

### 7.6 Priors

| prior | called | the number |
| --- | --- | --- |
| P1 the gates hold on every set | held | every gate holds (section 7.1) |
| P2 Ef differs from E on at least 90% of the development questions of every typed set | held | lowest 96.1% (Amazon) |
| P3 `u7nE` within 1.0 point of `u7n` on every typed set | held | from -0.3 (Prime) to +0.3 (MetaQA) |
| P4 the choice is `u7nE` | not held | the choice is `u7n` |
| P5 Prime reaches 0.95 under the choice | not held | 94.6 |
| P6 `pEn` at least `pEf` on MetaQA, WebQSP and Prime | held | MetaQA +0.8, WebQSP +4.2, Prime +2.4 |
| P7 on Amazon the choice at most 0.5 above `u7n` | held | +0.0 points |
| P8 a chunk at most 1.3 times UNI13's same chunk on every typed set | not held | largest ratio 1.96 (Amazon) |

Of the eight priors, 5 held and 3 did not.

### 7.7 Reading

The words below were chosen after the figures above were read. Nothing here is adopted.

1. **The choice is `u7n`.** `u7nf` equals it on every set, to the question. `u7nE` differs on four typed sets by exactly one question each (MetaQA +1 of 384, Prime -1 of 369, MAG -1 of 384, Amazon -1 of 384), so its macro is 0.05 points below. The tie goes to the earlier variant under UNI1's rule. Nothing runs under UNI14's held-out step: `u7n`'s held-out read is UNI13 Amendment 2.
2. **The fed-back list changes on almost every question and the fused pool's coverage does not.** Ef differs from E on 96.1% to 100% of the typed sets' development questions (Amazon 369 of 384, Prime 369 of 369), and En differs from Ef on all of them. Alone, En reads above E on four sets: MetaQA +2.08 points, WebQSP +7.29, Prime +3.25 and MAG +1.56; on Amazon it reads 1.82 points below. In the fused list of seven orders the same questions have all their golds inside the first 2,500 nodes with Ef as with E. That fits the other six lists already holding what a better E adds; the records here do not show it directly.
3. **This is consistent with EXH1.** The census of the misses under `r4d` (LNK1) puts most of the missed golds of MuSiQue, Amazon, Prime, MAG and WebQSP in no list at all, and EXH1's ceilings show that no choice among recorded pools reaches them. A better order of one more list leaves the pool where it was, and UNI14 reads exactly that: 0.00 macro.
4. **Three priors did not hold.** P4 (the choice is `u7nE`) and P5 (Prime reaches 0.95; it reads 94.58) follow from point 1. P8 did not hold: a chunk took up to 1.96 times UNI13's seconds on Amazon and 1.32 to 1.47 on the other four. Host load differed between the two runs, so the ratio is indicative; the extra lists cost time and moved the pool by one question at most.
5. **Consequence.** The fed-back list E stays as UNI10 built it. UNI14 adds no link and no list to the line, and the configuration of record stays `u7n` (94.87 on development, seven sets at 0.95). Ef and En remain recorded lists that a learned stage may read as inputs; no rule uses them.
