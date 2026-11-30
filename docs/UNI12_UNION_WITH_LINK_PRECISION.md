# UNI12: UNI10's union of orders with UNI11's link-precision orders fused beside it, one function for all ten datasets

Declared 30 Nov 2026 22:26 IST, before any question-level number of this page. Development on the three screen chunks of every set (the chunks of UNI1 to UNI11); nothing is adopted. Module: `outputs/mp_unified/zuni12.py` (new; sha256 prefix `9a6be3aa9a3c21e8`; self-test PASS on the laptop, 13 checks of its own, after the self-tests of `zuni10.py` and `zuni11.py`, which it runs; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py`, `zuni6.py`, `zuni7.py`, `zuni9.py`, `zuni10.py` and `zuni11.py` and edits none of them. Rows run through `zfastx.py` (5811c36c), as UNI7 to UNI11 did. An implementation smoke ran on six MultiHop-RAG questions (timings, gate counts and pool sizes only; no gold was counted); it wrote no file.

## 1. Why

The standing instruction of 30 Nov is "stop waiting for my permission if it improves or works then do it". The user's rulings stand:
- nothing is a rule for one dataset (29 Nov);
- the parameter-free line is exhausted before the learned walk, pool and ranking stage, which is not started (30 Nov); PL8 stays undeclared until the user says so.

The findings this page acts on:
- **UNI11 section 7.** The pair-and-question split (`pqrank` = A, Bpq, C, Dpq) is not a universal weight: its macro is 0.40 below `qrank`'s, and WebQSP, Prime, MAG and MetaQA fall. On MuSiQue it is the best fusion of the UNI line (85.7, against `u7`'s 83.1 and `qrank`'s 84.1). Its reading ends: folding the pair orders into the full fusion would test whether the gain carries without the losses elsewhere; that was not declared there.
- **UNI10 section 7.** A rank-split order fused beside the even ones keeps what the even orders hold: `qrank` alone lost 3.4 points on MetaQA, while `u7`, which fuses both, gained 0.8 there against `r4d`. `u7` is the development choice of the UNI line (93.77); its held-out run (UNI10 Amendment 1) is in progress.

UNI12 adds the two pair-and-question orders to `u7`'s seven lists. One fusion, no switch, nothing fitted: the question is whether MuSiQue's gain carries into the union while the even and question orders hold the other sets.

## 2. What runs

**The lists** (each cut to its first 5,000 nodes):
- A, B, C, D, Br, Dr and E exactly as UNI10 (`zuni10.py`): the walk's order, the even PPR orders (alpha 0.15 and 0.05), the dense list, UNI9's question rank split (run by UNI9's kernel), and the even PPR order seeded from the first 50 nodes of F = RRF(A, B, C, D).
- Bpq, Dpq exactly as UNI11 (`zuni11.py`): at each step a node gives each entry of its row a share in proportion to 1 / r, r the entry's rank in its row by p(u, t) + s(t), with p the pair cosine of the link's two stored e3v rows and s the tail's cosine to the question.

**The pair cosines** are read from UNI11's files (`outputs/uni11/<set>/pair_<store>.npy` and `pairs.json`, never committed), with UNI11's load check (G-P0). This page computes no pair cosine and writes nothing under `outputs/uni11`; a job that finds no pair record stops.

**The variants** (RRF with k = 60, then the first 2,500 nodes; the fusion does not depend on the order of the lists, and ties go to the lower node id):

| variant | the lists | from |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed (G-W1) | UNI1 |
| `u7` | A, B, Br, C, D, Dr, E | UNI10's choice, recomputed (G-R1) |
| `pqrank` | A, Bpq, C, Dpq | UNI11, recomputed (G-R2); a reference, not a candidate |
| `u9` | A, B, Br, Bpq, C, D, Dr, Dpq, E | new |

Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (384 questions; Prime 369).

## 3. Gates

- **G-P0.** UNI11's pair record names the stores as loaded (entries, indptr and col sha256), every file is the recorded one (sha256), and 1,024 random entries per store (every entry of a smaller store) recompute, as plain float64 inner products of the two rows, to the stored value within 1e-6, at every job's load. Any failure stops the stream.
- **G-U0.** The golds in a pool are between 0 and the question's golds, and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, with no node twice, on every question.
- **G-F1.** Every fused pool has at most 2,500 nodes and at least min(2,500, the walk's nodes), on every question.
- **G-Q0.** Both split kernels' even splits (UNI9's and UNI11's) equal the engine's walk on the first four questions of every chunk.
- **G-Q1.** At every step of every split walk the nodes reached are the even walk's; the stream stops otherwise (UNI9's and UNI11's own checks).
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1.** `u7` equals UNI10's recorded pools on every development question.
- **G-R2.** `pqrank` equals UNI11's recorded pools on every development question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions are exactly UNI1's (same ids). `choose` stops when they differ, or when G-W1, G-R1 or G-R2 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over `u7` and `u9`, in that order:
- eligible means a mean pool of at most 2,500 nodes on every set;
- among the eligible, the largest macro mean of ALL over the ten sets wins;
- ties go to the smaller macro mean pool, then to the earlier variant, so a tie goes to `u7`.

The result is written to `outputs/uni12/choice.json`. If the choice is `u7`, nothing more runs here (its held-out run is UNI10 Amendment 1). If it is `u9`, its held-out run is declared later as an amendment on this page, before any held-out chunk, and is not run under this declaration.

**Read (description; it chooses nothing).**
- Per set: ALL and mean pool of `u7`, `pqrank` and `u9` on the development chunks; `u9` against `u7` and against `pqrank`; the macro row; the sets at 0.95.
- Seconds per chunk with the node scores, the rank walk, the pair-and-question walk and E apart, beside UNI10's development seconds.

## 5. Priors (written before any row)

- **P1.** G-P0, G-U0, G-F0, G-F1, G-Q0, G-Q1, G-W1, G-R1, G-R2, G-D1 and G-V3 hold on all ten sets.
- **P2.** On MuSiQue `u9` is at least 1.0 point above `u7`.
- **P3.** On MuSiQue `u9` is below `pqrank` (the union dilutes the pair orders' gain).
- **P4.** `u9`'s macro development ALL is above `u7`'s.
- **P5.** `u9` is at most 0.5 points below `u7` on every set.
- **P6.** On MetaQA `u9` is below `u7` (the pair orders point the wrong way there).
- **P7.** The choice is `u9`.
- **P8.** A development chunk takes at most 1.4 times UNI10's development seconds for the same chunk on every host set (UNI12 runs UNI10's lists plus one split walk, which cost about as much as the rank walk in UNI11's run; host load differs between runs, so the ratio is indicative).

## 6. Rows

`screen --chunks 3` runs on the three development chunks of the ten sets:
- MAG: three shards by chunk position (`u12d-mag-0` to `u12d-mag-2`, 9 GB each);
- every other host set: one job, `u12d-<set>` (2Wiki 18 GB, HotpotQA 16, WebQSP 9, Amazon 5, Prime, MuSiQue, SQuAD and MetaQA 2: the measured peaks of UNI10's and UNI11's development rows plus the pair arrays);
- MultiHop-RAG: on the laptop.

The host jobs queue behind UNI10's held-out stream. Then `read` runs per set, then `choose`. All variants share one walk, one even PPR search, the question node scores, two split searches and one fed-back search per question. No link is added, removed or changed here.

## 7. Results (read 1 Dec 2026 03:36 IST)

The three development chunks of all ten sets ran through `zfastx.py run` (module sha256 prefix `9a6be3aa9a3c21e8`; MAG in three shards, MultiHop-RAG on the laptop); then `read` per set and `choose`. The first WebQSP job was submitted with `--kb webqsp` in place of `--ds webqsp`; the argument parser stopped it before the module loaded anything. It ran again as `u12d-webqsp2` with the declared arguments. No number of that attempt exists.

### 7.1 Gates

- **G-P0**, **G-U0**, **G-F0**, **G-F1**, **G-Q0** and **G-Q1** hold on all 30 development chunks; every gate file says PASS. **G-D1** holds on every set (the screen stops at a failure).
- **G-W1**, **G-R1** and **G-R2** hold on every development question of the ten sets: the walk-alone column equals UNI1's `bfh3fu`, this page's `u7` equals UNI10's recorded pools and its `pqrank` equals UNI11's. **G-V3** holds.

### 7.2 The choice

| variant | eligible | macro ALL | macro nodes | largest set mean pool | min ALL | sets at 0.95 |
| --- | --- | --- | --- | --- | --- | --- |
| **`u7`** | True | **93.77** | 2311 | 2,500 | 83.1 | 5 |
| `u9` | True | 93.48 | 2311 | 2,500 | 82.3 | 5 |
| `pqrank` (reference, not a candidate) | | 93.06 | | | 85.7 | 4 |

The choice is **`u7`**, UNI10's union: `u9` reads 93.48 (-0.29 against `u7`). As section 4 declares, nothing more runs here: `u7`'s held-out run is UNI10 Amendment 1.

### 7.3 Per set (development ALL in percent; mean pool in nodes)

| set | `base` | `u7` | `pqrank` | `u9` | `u9` - `u7` | `u9` - `pqrank` | `pqrank` - `u7` | mean pool `u7` / `pqrank` / `u9` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 | 97.7 | 97.7 | 97.9 | +0.3 | +0.3 | +0.0 | 2,500 / 2,500 / 2,500 |
| HotpotQA | 97.9 | 99.0 | 98.7 | 99.0 | +0.0 | +0.3 | -0.3 | 2,500 / 2,500 / 2,500 |
| MetaQA | 81.5 | 92.2 | 87.0 | 92.2 | +0.0 | +5.2 | -5.2 | 2,500 / 2,500 / 2,500 |
| MultiHop-RAG | 100.0 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 | +0.0 | 609 / 609 / 609 |
| MuSiQue | 78.6 | 83.1 | 85.7 | 82.3 | -0.8 | -3.4 | +2.6 | 2,500 / 2,500 / 2,500 |
| SQuAD | 99.5 | 99.5 | 99.5 | 99.5 | +0.0 | +0.0 | +0.0 | 2,500 / 2,500 / 2,500 |
| WebQSP | 87.0 | 93.5 | 91.1 | 93.2 | -0.3 | +2.1 | -2.3 | 2,500 / 2,500 / 2,500 |
| Prime | 85.6 | 91.6 | 89.2 | 91.6 | +0.0 | +2.4 | -2.4 | 2,500 / 2,500 / 2,500 |
| MAG | 90.9 | 95.8 | 94.3 | 95.3 | -0.5 | +1.0 | -1.6 | 2,500 / 2,500 / 2,500 |
| Amazon | 79.4 | 85.4 | 87.5 | 83.9 | -1.6 | -3.6 | +2.1 | 2,500 / 2,496 / 2,500 |
| **macro** | 89.76 | **93.77** | 93.06 | 93.48 | -0.29 | +0.43 | -0.71 | |

- At 0.95, `u7`: 2Wiki, HotpotQA, MultiHop-RAG, SQuAD, MAG.
- At 0.95, `pqrank`: 2Wiki, HotpotQA, MultiHop-RAG, SQuAD.
- At 0.95, `u9`: 2Wiki, HotpotQA, MultiHop-RAG, SQuAD, MAG.

### 7.4 Seconds per development chunk

| set | UNI10 s / chunk | UNI12 s / chunk | node scores | rank walk | pair-and-question walk | E | largest same-chunk ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 1556 | 1055 | 126 | 196 | 197 | 284 | 0.78 |
| HotpotQA | 1239 | 756 | 112 | 120 | 120 | 252 | 0.68 |
| MetaQA | 53 | 34 | 1 | 2 | 2 | 2 | 0.72 |
| MultiHop-RAG | 6 | 8 | 0 | 1 | 1 | 0 | 1.30 |
| MuSiQue | 283 | 220 | 3 | 41 | 42 | 18 | 0.83 |
| SQuAD | 126 | 82 | 0 | 10 | 10 | 4 | 0.66 |
| WebQSP | 1087 | 594 | 48 | 132 | 133 | 122 | 0.62 |
| Prime | 269 | 236 | 3 | 56 | 57 | 16 | 0.92 |
| MAG | 2101 | 1694 | 38 | 456 | 455 | 308 | 0.83 |
| Amazon | 483 | 338 | 25 | 63 | 64 | 84 | 0.77 |

MultiHop-RAG runs on the laptop; its ratio is outside P8, which counts the host sets.

### 7.5 Priors

| prior | called | the number |
| --- | --- | --- |
| P1 gates hold on all ten sets | held | section 7.1 |
| P2 on MuSiQue `u9` at least 1.0 above `u7` | not held | -0.8 points |
| P3 on MuSiQue `u9` below `pqrank` | held | 82.3 against 85.7 |
| P4 `u9`'s macro above `u7`'s | not held | 93.48 against 93.77 |
| P5 `u9` at most 0.5 below `u7` on every set | not held | Amazon -1.56; MuSiQue -0.78; MAG -0.52; WebQSP -0.26 |
| P6 on MetaQA `u9` below `u7` | not held | +0.0 points |
| P7 the choice is `u9` | not held | `u7` |
| P8 a chunk at most 1.4 times UNI10's same chunk on every host set | held | largest ratio 0.92 (Prime) |

Of the eight priors, 3 held and 5 did not.

### 7.6 Reading

- **The pair orders' gain does not carry into the union.** On its own, `pqrank` is above `u7` on MuSiQue (+2.6) and Amazon (+2.1). Fused beside `u7`'s seven lists, the same two orders leave `u9` below `u7` on both: MuSiQue -0.8, Amazon -1.6. Adding orders that help on their own made the union worse on exactly the sets where they helped.
- **The losses are absorbed where `pqrank` lost.** MetaQA (`pqrank` -5.2 against `u7`) and Prime (-2.4) read equal under `u9`. WebQSP (-2.3) falls 0.3 and MAG (-1.6) falls 0.5. The even and question orders hold those sets, as UNI10 found for MetaQA.
- **Why, as far as the records go.** In an equal-weight RRF over nine lists, Bpq and Dpq agree with Br and Dr on most of the top ranks: all four split each row by the tail's cosine to the question. They add weight to the nodes the question already favours, not to the nodes that only the pair cosine lifts. Section 7 measures pools, not node overlaps, so this reading is not tested here.
- **Where the UNI line stands.** The development choice stays `u7` (93.77, 0.95 on five sets); its held-out run (UNI10 Amendment 1) is in progress. MuSiQue (83.1) and Amazon (85.4) remain the lowest sets under `u7`. `pqrank` alone reaches 85.7 and 87.5 there, but no single fusion tried so far keeps those gains while holding the other eight sets.
- **Nothing is adopted and nothing more runs here.** UNI13 (the relation-name split) is the next development page in progress.
- **Seconds.** Every UNI12 chunk on the host took 0.62 to 0.92 times its UNI10 counterpart. The pair-and-question walk costs as much as the rank walk. Host load differs between the runs, so the ratio is indicative.
