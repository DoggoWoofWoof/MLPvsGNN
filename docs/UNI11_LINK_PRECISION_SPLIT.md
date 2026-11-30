# UNI11: the PPR walk's mass split by the precision of each link, one function for all ten datasets

Declared 30 Nov 2026 20:04 IST, before any question-level number of this page. Development on the three screen chunks of every set (the chunks of UNI1 to UNI10); nothing is adopted. Module: `outputs/mp_unified/zuni11.py` (new; sha256 prefix `eed0ae487eaa38b5`; self-test PASS on the laptop, 23 checks; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py`, `zuni6.py` and `zuni9.py` and edits none of them. Rows run through `zfastx.py` (5811c36c), as UNI7 to UNI10 did. An implementation smoke ran on six MultiHop-RAG questions (timings, gate counts and pool sizes only; no gold was counted); its files were deleted.

## 1. Why

On 30 Nov the user asked: "how do we fix the crowded paths without links? cant we have better precise links?". The standing instruction of the same day is "stop waiting for my permission if it improves or works then do it".

The user's rulings stand:
- nothing is a rule for one dataset (29 Nov);
- the parameter-free line is exhausted before the learned walk, pool and ranking stage, which is not started (30 Nov); PL8 stays undeclared until the user says so.

The findings this page acts on:
- **LNK1 section 7.** The golds the pool misses are reachable (no path for at most 1.3 percent of questions) but CROWDED: on MuSiQue, WebQSP, Prime and Amazon the best single path to a missed gold carries 5 to 200 times less than 1/2,500 of the walk's mass, because the walk splits a node's mass evenly over its row.
- **LNK2 section 8 and GP2.** Adding links spreads the mass further (no gold-free family lifts the pool; `sck` lowers WebQSP by 1.56). No universal link filter keeps 95 percent of reach without keeping 86 to 100 percent of the links. A filter is the wrong form; GP2 named an order inside the walk instead.
- **GP1 sections 15.6 and 15.8.** The links on gold paths point at tails that rank high among their source's links by the pair dot of the two stored rows (54 to 90 percent in the top 30 in eight of nine cells, against 0.1 to 11 percent of control links), and sit at high pair dot in every cell except MetaQA, where the pair dot separates them worst. That order does not see the question.
- **UNI9 section 7.** Splitting each row by 1 / rank of the target's cosine to the question lifts the walk alone from 86.72 to 91.24, but the fused pool only from 93.14 to 93.46, because A and C already order by the question.

So the precise links are already in the graph; the walk does not prefer them. UNI11 keeps every link and changes only the split: each row's mass goes mostly to its most precise links, by a score of the link itself (the pair cosine), and, in a second form, by that score plus the question's cosine to the tail. The link score is a signal that A, C and UNI9's split do not hold.

## 2. What runs

**The pair cosine.** For every entry u → t of the walk's stores (structural and ner; the knn slot is empty in the dense-only arm), p(u, t) = the inner product of the e3v rows of u and t (the stored half-precision unit vectors the engine reads), each product and sum in float64 (four interleaved partial sums), stored as float32. It does not see the question or any label.
- It is computed once per set and per store, aligned to the store's `col`, and written to `outputs/uni11/<set>/pair_<store>.npy` with a record `pairs.json`: entries, the file's sha256, the sha256 of the store's indptr and col, seconds per store, value quantiles and G-P0. These files are never committed.
- Method: a full computation, in windows of 131,072 entries (the rows of a window's sources and targets gathered at once; a long row spans windows). It was chosen over a per-row cache after measuring: the walk's stores hold 124.6 million entries on 2Wiki, 70.9 on HotpotQA, 52.0 on MAG, 22.9 on Amazon, 17.8 on WebQSP, 8.5 on Prime, 6.9 on MuSiQue, 1.8 on SQuAD, 0.3 on MetaQA and 0.05 on MultiHop-RAG (GST1's counts; MultiHop-RAG measured). The walk may gather up to 40 million entries per step and UNI9's three split walks took about 800 seconds per 2Wiki chunk, so a per-row cache was judged to gather much of each store anyway, and MAG's three shards would each repeat it. A host probe gathered 256,000 random 2Wiki rows in about 2 seconds, which puts 2Wiki's computation near half an hour. The arrays take about 1.2 GB of host disk in all.
- The first job of a set computes them, holding an exclusive lock file; a job that finds the lock waits for the record (at most four hours) and then loads it. MAG's three shards therefore compute once.

**The lists** (UNI6's, each cut to its first 5,000 nodes):
- A, the walk's order: the dense top 200 in dense rank, then the nodes of UNI1's `bfh3fu` expansion in descending cosine to the question (G-F0).
- B, D: UNI3's `dA` PPR orders with the even split (five dense seeds, three steps, alpha 0.15 and 0.05).
- C: the dense list.
- Br, Dr: UNI9's question rank split (each entry's share in proportion to 1 / r, r the target's rank in the row by cosine to the question), run by UNI9's own kernel.
- Bp, Dp (`prank`): the same walk; at each step a node gives each entry of its row a share in proportion to 1 / r, r the entry's rank in its row by p(u, t), highest first, ties to the earlier entry (the row is every store in store order, then row order; an entry repeated counts again, as in the even walk).
- Bpq, Dpq (`pqrank`): the same, with r the rank by p(u, t) + s(t), s(t) the tail's cosine to the question (UNI9's float32 node scores), the sum in float64.

The nodes that hold mass after each step are the even walk's in every split (G-Q1); only the masses change, and a split's order is its walk's PPR scores with nodes of score 0 left out.

**The variants** (RRF with k = 60, then the first 2,500 nodes; lists fused in the order shown):

| variant | the lists | from |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed (G-W1) | UNI1 |
| `r4d` | A, B, C, D | UNI6's choice, recomputed (G-R1) |
| `qrank` | A, Br, C, Dr | UNI9's choice, recomputed (G-R3) |
| `prank` | A, Bp, C, Dp | new |
| `pqrank` | A, Bpq, C, Dpq | new |
| `pB`, `pBrank`, `pBp`, `pBpq` | the first 2,500 nodes of B, Br, Bp, Bpq (reads of the walk alone) | `pB`, `pBrank` recomputed (G-R3) |

Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (384 questions; Prime 369).

## 3. Gates

- **G-P0.** The pair record names the stores as loaded (entries, indptr and col sha256) and the file is the recorded one (sha256); 4,096 random entries per store at the computation and 1,024 more at every job's load (every entry of a smaller store) recompute, as plain float64 inner products of the two rows, to the stored value within 1e-6. Any failure stops the stream.
- **G-U0.** The golds in a pool are between 0 and the question's golds, and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, with no node twice, on every question.
- **G-F1.** Every fused pool has at most 2,500 nodes and at least min(2,500, the walk's nodes); every walk-alone pool has at most 2,500, on every question.
- **G-Q0.** The new kernel's even split equals the engine's walk on the first four questions of every chunk.
- **G-Q1.** At every step of every split walk the nodes reached are the even walk's; the stream stops otherwise.
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1.** `r4d` equals UNI6's recorded pools on every development question.
- **G-R3.** `qrank`, `pB` and `pBrank` equal UNI9's recorded pools on every development question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions are exactly UNI1's (same ids). `choose` stops when they differ, or when G-W1, G-R1 or G-R3 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over `r4d`, `qrank`, `prank`, `pqrank`, in that order:
- eligible means a mean pool of at most 2,500 nodes on every set;
- among the eligible, the largest macro mean of ALL over the ten sets wins;
- ties go to the smaller macro mean pool, then to the earlier variant, so a tie goes to `r4d`.

The result is written to `outputs/uni11/choice.json`. If the choice is `r4d` or `qrank`, nothing more runs here (their held-out runs are UNI6 Amendment 1 and UNI9 Amendment 1). If it is `prank` or `pqrank`, its held-out run is declared later as an amendment on this page, before any held-out chunk, and is not run under this declaration.

**Read (description; it chooses nothing).**
- Per set: ALL and mean pool of every variant on the development chunks, as differences from `r4d` and `qrank`; the macro row; the sets at 0.95.
- The walk alone: `pBp` and `pBpq` against `pB` and `pBrank`, per set.
- Whether the link score and the question score add: `pqrank` against `prank` and `qrank`.
- The pair computation's seconds and value quantiles per set; seconds per chunk with the node scores and each split walk apart, beside UNI9's development seconds.

## 5. Priors (written before any row)

- **P1.** G-P0, G-U0, G-F0, G-F1, G-Q0, G-Q1, G-W1, G-R1, G-R3, G-D1 and G-V3 hold on all ten sets.
- **P2.** The pair split lifts the walk alone: `pBp` is above `pB` on at least seven of the ten sets.
- **P3.** `prank`'s macro development ALL is above `qrank`'s.
- **P4.** On MetaQA `prank` is below `r4d` (MetaQA is the cell where the pair dot separates gold links worst).
- **P5.** The choice's macro development ALL is at least 93.6.
- **P6.** The choice is at least 0.5 points above `r4d` on at least three of MuSiQue, WebQSP, Prime and Amazon.
- **P7.** The pair cosines take at most one hour per set on the host (`pairs.json`).
- **P8.** A development chunk takes at most 1.5 times UNI9's development seconds for the same chunk on every host set (both run three weighted walks per question; the pair computation is counted apart).

## 6. Rows

`screen --chunks 3` runs on the three development chunks of the ten sets:
- MAG: three shards by chunk position (`u11d-mag-0` to `u11d-mag-2`, 7 GB each); the first to start computes the pair cosines, the others wait for the record;
- every other host set: one job, `u11d-<set>` (2Wiki and HotpotQA 9 GB, WebQSP 8, Prime and Amazon 7, MuSiQue, SQuAD and MetaQA 6: UNI9's asks plus the pair arrays and the computation's windows);
- MultiHop-RAG: on the laptop.

The host jobs queue behind UNI10's development stream. Then `read` runs per set, then `choose`. All variants share one walk, one even PPR search, the question node scores and three split searches per question. No link is added, removed or changed here.

## 7. Results (read 30 Nov 2026 22:15 IST)

The three development chunks of all ten sets ran through `zfastx.py run` (module sha256 prefix `eed0ae487eaa38b5`; MAG in three shards, MultiHop-RAG on the laptop); then `read` per set and `choose`. The 2Wiki row failed once before its first chunk: renaming its finished `pair_ner.npy.part` to `pair_ner.npy` raised a Windows sharing violation (another process held the new file). It ran again unchanged, with a 15 GB memory ask instead of 9, and finished. No number of that attempt exists.

### 7.1 Gates

- **G-U0**, **G-F0**, **G-F1**, **G-Q0**, **G-Q1** and **G-P0** hold on all 30 development chunks; every gate file says PASS. **G-P0** also holds where the pair cosines were computed: every recomputed entry is within the tolerance on every store of every set. **G-D1** holds on every set (the screen stops at a failure).
- **G-W1**, **G-R1** and **G-R3** hold on every development question of the ten sets: this page's `r4d` and `qrank` equal the recorded pools of UNI6 and UNI9, and its even and rank-split walk-alone reads equal UNI9's `pB` and `pBrank`. **G-V3** holds.

### 7.2 The choice

| variant | eligible | macro ALL | macro nodes | min ALL | sets at 0.95 |
| --- | --- | --- | --- | --- | --- |
| `r4d` | True | 93.14 | 2311 | 82.3 | 5 |
| **`qrank`** | True | **93.46** | 2311 | 84.1 | 4 |
| `prank` | True | 92.43 | 2311 | 84.9 | 4 |
| `pqrank` | True | 93.06 | 2311 | 85.7 | 4 |
| `pB` (walk alone, not a candidate) | True | 86.72 | 2310 | 53.6 | 3 |
| `pBrank` (walk alone, not a candidate) | True | 91.24 | 2310 | 74.2 | 4 |
| `pBp` (walk alone, not a candidate) | True | 85.34 | 2310 | 57.6 | 2 |
| `pBpq` (walk alone, not a candidate) | True | 88.55 | 2310 | 64.3 | 2 |

The choice is **`qrank`**, UNI9's variant: `prank` reads 92.43 (-0.71 against `r4d`) and `pqrank` 93.06 (-0.40 against `qrank`). Section 4 runs nothing more: `qrank`'s held-out read is UNI9 section 9.

### 7.3 Per set (development ALL in percent)

| set | `base` | `r4d` | `qrank` | `prank` | `prank` - `r4d` | `pqrank` | `pqrank` - `r4d` | `pqrank` - `qrank` | `pqrank` - `prank` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 | 97.4 | 97.4 | 97.4 | +0.0 | 97.7 | +0.3 | +0.3 | +0.3 |
| HotpotQA | 97.9 | 98.7 | 99.2 | 98.7 | +0.0 | 98.7 | +0.0 | -0.5 | +0.0 |
| MetaQA | 81.5 | 91.4 | 88.0 | 86.5 | -4.9 | 87.0 | -4.4 | -1.0 | +0.5 |
| MultiHop-RAG | 100.0 | 100.0 | 100.0 | 100.0 | +0.0 | 100.0 | +0.0 | +0.0 | +0.0 |
| MuSiQue | 78.6 | 82.3 | 84.1 | 84.9 | +2.6 | 85.7 | +3.4 | +1.6 | +0.8 |
| SQuAD | 99.5 | 99.5 | 99.7 | 99.5 | +0.0 | 99.5 | +0.0 | -0.3 | +0.0 |
| WebQSP | 87.0 | 91.1 | 91.7 | 89.8 | -1.3 | 91.1 | +0.0 | -0.5 | +1.3 |
| Prime | 85.6 | 89.4 | 91.3 | 87.8 | -1.6 | 89.2 | -0.3 | -2.2 | +1.4 |
| MAG | 90.9 | 95.1 | 94.5 | 93.5 | -1.6 | 94.3 | -0.8 | -0.3 | +0.8 |
| Amazon | 79.4 | 86.5 | 88.5 | 86.2 | -0.3 | 87.5 | +1.0 | -1.0 | +1.3 |
| **macro** | 89.76 | **93.14** | **93.46** | **92.43** | -0.71 | **93.06** | -0.08 | -0.40 | +0.63 |

### 7.4 The walk alone (the PPR order B at 2,500, development ALL in percent)

| set | `pB` (even) | `pBrank` (question rank) | `pBp` (pair rank) | `pBp` - `pB` | `pBpq` (pair + question) | `pBpq` - `pB` | `pBpq` - `pBrank` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 92.4 | 93.8 | 92.2 | -0.3 | 93.2 | +0.8 | -0.5 |
| HotpotQA | 95.3 | 97.9 | 95.6 | +0.3 | 96.9 | +1.6 | -1.0 |
| MetaQA | 95.1 | 91.1 | 88.5 | -6.5 | 89.6 | -5.5 | -1.6 |
| MultiHop-RAG | 100.0 | 100.0 | 100.0 | +0.0 | 100.0 | +0.0 | +0.0 |
| MuSiQue | 53.6 | 74.2 | 57.6 | +3.9 | 64.3 | +10.7 | -9.9 |
| SQuAD | 90.6 | 95.3 | 91.1 | +0.5 | 94.8 | +4.2 | -0.5 |
| WebQSP | 91.7 | 93.0 | 87.8 | -3.9 | 89.3 | -2.3 | -3.6 |
| Prime | 87.8 | 91.1 | 86.2 | -1.6 | 88.1 | +0.3 | -3.0 |
| MAG | 91.1 | 95.3 | 88.0 | -3.1 | 92.7 | +1.6 | -2.6 |
| Amazon | 69.5 | 80.7 | 66.4 | -3.1 | 76.6 | +7.0 | -4.2 |
| **macro** | 86.72 | 91.24 | 85.34 | -1.39 | 88.55 | +1.82 | -2.69 |

### 7.5 The pair cosines and the seconds

| set | entries | pair seconds | median pair cosine per store | peak GB | UNI9 s / chunk | UNI11 s / chunk | node scores | rank / prank / pqrank walks | ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 124,552,196 | 655 | ner 0.70, structural 0.70 | 14.1 | 1412 | 631 | 85 | 130 / 126 / 131 | 0.45 |
| HotpotQA | 70,928,722 | 740 | ner 0.71, structural 0.72 | 12.2 | 904 | 508 | 94 | 97 / 94 / 98 | 0.56 |
| MetaQA | 261,247 | 2 | ner 0.83, structural 0.66 | 0.5 | 37 | 44 | 1 | 2 / 2 / 2 | 1.19 |
| MultiHop-RAG | 50,164 | 1 | ner 0.64, structural 0.80 | 0.3 | 13 | 8 | 0 | 1 / 1 / 1 | 0.62 |
| MuSiQue | 6,903,116 | 44 | ner 0.66, structural 0.62 | 0.6 | 223 | 291 | 3 | 49 / 45 / 49 | 1.31 |
| SQuAD | 1,801,728 | 8 | ner 0.68, structural 0.64 | 0.5 | 93 | 120 | 1 | 12 / 12 / 12 | 1.28 |
| WebQSP | 17,806,180 | 178 | ner 0.82, structural 0.70 | 6.1 | 998 | 674 | 54 | 147 / 139 / 146 | 0.67 |
| Prime | 8,472,398 | 27 | ner 0.76, structural 0.65 | 0.7 | 210 | 291 | 3 | 58 / 57 / 59 | 1.38 |
| MAG | 52,049,848 | 342 | ner 0.77, structural 0.67 | 5.2 | 2888 | 1489 | 32 | 354 / 315 / 352 | 0.52 |
| Amazon | 22,855,780 | 182 | ner 0.80, structural 0.76 | 3.0 | 377 | 303 | 22 | 62 / 59 / 62 | 0.80 |

### 7.6 Priors

| prior | called | the number |
| --- | --- | --- |
| P1 gates hold on all ten sets, G-P0 included | held | section 7.1 |
| P2 `pBp` above `pB` on at least seven sets | not held | 3 sets |
| P3 `prank`'s macro above `qrank`'s | not held | 92.43 against 93.46 |
| P4 on MetaQA `prank` below `r4d` | held | -4.9 points |
| P5 the choice's macro at least 93.6 | not held | `qrank` 93.46 |
| P6 the choice at least 0.5 above `r4d` on three of MuSiQue, WebQSP, Prime, Amazon | held | MuSiQue +1.8; WebQSP +0.5; Prime +1.9; Amazon +2.1 |
| P7 the pair cosines take at most one hour per set | held | largest 740 s (HotpotQA) |
| P8 a chunk at most 1.5 times UNI9's on every host set | held | largest ratio 1.38 (Prime) |

Of the eight priors, 5 held and 3 did not.

### 7.7 Reading

- **Link precision measured as the pair cosine is not a universal walk weight.** On its own, the pair split lowers the walk: `pBp` is 1.39 points below the even walk, above it on three sets only (MuSiQue +3.9, SQuAD +0.5, HotpotQA +0.3), and below it on WebQSP (-3.9), MAG and Amazon (-3.1 each) and MetaQA (-6.5). Combined with the question (`pBpq`), it is 1.82 above the even walk but 2.69 below the question's rank alone (`pBrank`), on every set but MultiHop-RAG. Adding the pair score dilutes the question signal rather than sharpening it.
- **In the fusion the same holds.** `prank` is 0.71 below `r4d` and `pqrank` 0.40 below `qrank`, so the choice stays `qrank`, and nothing more runs on this page. P2, P3 and P5 did not hold.
- **MuSiQue is the one set where link precision helps,** and it helps a lot: `prank` +2.6 and `pqrank` +3.4 against `r4d` (85.7, above every fusion of UNI9 and UNI10: `qrank` and `qf50` 84.1, `u7` 83.1; UNI7's ceiling under F is 88.0). MuSiQue's links join passages (structural and NER stores); a likely reading is that there a semantically close neighbour is often the next hop.
- **On the knowledge graphs and MetaQA the pair cosine points the wrong way.** WebQSP (-1.3), Prime (-1.6), MAG (-1.6) and MetaQA (-4.9) fall with `prank`. A likely reading, not measured here: a typed relation joins nodes of different kinds (a film and its director, a paper and its venue), so the gold hop's two ends are often less alike than the near-duplicate neighbours the pair rank favours. GP1's finding that needed links sit in the top 30 of their source's links by pair dot does not make the dot a good weight: within those 30 the 1/rank weights still favour the most similar neighbours.
- **The answer to "better precise links" from this page:** the precision of a link cannot be read off its two ends' embeddings in a way that helps every set. The question's own ranking (`qrank`) remains the weighting that carries, and UNI10's `u7` keeps the even orders beside it for MetaQA. MuSiQue's gain is one set's development signal on 384 questions. Folding the pair orders into the full fusion would test whether it carries without the losses elsewhere; that is not declared here.
- **Cost:** the pair cosines took at most 740 s per set (HotpotQA; 71 million entries), and a development chunk took 0.45 to 1.38 times UNI9's. P7 and P8 held. Host load differed between the two pages' runs, so the ratios are indicative.
