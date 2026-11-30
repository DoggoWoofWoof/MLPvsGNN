# UNI7: the completion curve of the four orders, the lists that hold each gold, and PPR seeds fed back from the fused order, one function for all ten datasets

Declared 30 Nov 2026 09:17 IST, after UNI6's development choice (`r4d`, UNI6 section 7) and before any question-level number of this page. One smoke run of one MultiHop-RAG development chunk was made at 09:15 IST to time the module and check its gates; it printed the gate verdicts and the seconds only, no ALL, and its files were removed before this page was committed. Development on the three screen chunks of every set (the chunks of UNI1 to UNI6); nothing is adopted. Module: `outputs/mp_unified/zuni7.py` (new; sha256 prefix `817bc1ccd4863ee4`; self-test PASS on the laptop, 23 checks; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py` and `zuni6.py` and edits none of them.

## 1. Why

The user's rulings stand: parameter-free work is exhausted before the learned walk, pool and ranking stage (29 Nov); nothing is a rule for one dataset (29 Nov); the target is ALL of 0.95 at as few nodes as possible near 2,500, with the bound and the cost of getting there stated (26 Nov); and the user asked (29 Nov, 30 Nov) for the statistics that say what each dataset needs, read with the graph statistics of GST1.

UNI6 chose `r4d` (the fusion of the walk's order, two PPR orders and the dense list): development macro ALL 93.14 at 2,311 nodes, five sets at 0.95; its three-list cost curve reads 95.44 at 4,559 nodes. Two questions are left for the parameter-free stage, and this page reads both from one pass:

1. **The bound and the need per set.** How many nodes each set needs before 0.95 of its questions have every gold in the pool, under each list alone and under the fused orders, and which of the four lists holds each gold. A gold in none of them is out of reach of every pool built from these lists, whatever the size: that share is where link work has to act (the unreachable nodes the user named on 29 Nov). A gold held by one list alone says which part of the function carries it.
2. **One more parameter-free change.** A second PPR order seeded from the head of the fused order (its first 10, 20 or 50 nodes) rather than from the five dense seeds. The fused head holds the walk's and the PPR's best nodes, so the second walk starts from the second hop of the question's chain. The control seeds the same walk from the dense top 20: more seeds without the feedback.

## 2. What runs

**The lists** (UNI6's, each cut to its first 5,000 nodes). A, the walk's order: the dense top 200 in dense rank, then the nodes of UNI1's `bfh3fu` expansion in descending cosine to the question (its set is the walk's pool, checked per question, G-F0). B: UNI3's `dA` PPR order (five dense seeds, uniform, three steps, alpha 0.15, structural and ner stores, 40-million-entry cap per step, ties to the lower node id). C: the dense list. D: the same walk's mass with alpha 0.05 (UNI3's `dD`).

**The fused orders** (reciprocal rank fusion, k = 60, over every node in any of the fused lists; ties to the lower node id): F3 = A, B, C (UNI6's `r3x` and `r3n*` pools are its heads); F = A, B, C, D (UNI6's `r4d` is its first 2,500 nodes).

**E, the fed-back order.** The PPR walk of B (three steps, alpha 0.15, the same stores and cap, uniform on the distinct seeds) from other seeds, cut to its first 5,000 nodes, then fused with A, B, C, D (k = 60): F10, F20, F50 seed E with the first 10, 20 or 50 nodes of F; Fd20 seeds it with the dense top 20.

| variant | the pool | N |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed here (G-W1) | its own |
| `r4d` | the first N of F (UNI6's choice, recomputed here, G-R1) | 2,500 |
| `dm20` | the first N of Fd20 | 2,500 |
| `fm10` | the first N of F10 | 2,500 |
| `fm20` | the first N of F20 | 2,500 |
| `fm50` | the first N of F50 | 2,500 |
| `fm20n2100` | the first N of F20 | 2,100 |

**The completion position.** For each question and each of the ten orders A, B, C, D, F3, F, Fd20, F10, F20, F50: the smallest N such that the first N nodes of the order hold every gold of the question (none when a gold is in no position of it). The share of questions whose completion position is at most N is the question-level ALL of the pool of size N, for every N at once; read at N = 500, 1,000, 1,500, 2,000, 2,500, 3,500, 5,000, 7,500, 10,000 and 15,000. The ceiling of an order is the share of questions whose every gold is somewhere in it.

**The membership of every gold.** For each gold of each question: in A or not, in B or not, in C or not, in D or not (sixteen patterns, counted per set).

Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (384 questions; Prime 369).

## 3. Gates

- **G-U0.** The golds in a pool are between 0 and the question's golds and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, no node twice, on every question.
- **G-F1.** A pool has at most N nodes and at least min(N, the walk's nodes), on every question.
- **G-C1.** A pool holds every gold exactly when its order's completion position is at most N, on every question and variant (the completion positions and the pools are computed apart and must agree).
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1.** This page's `r4d` equals UNI6's recorded `r4d` (golds and nodes) on every development question.
- **G-R2.** UNI6's recorded three-list pools (`r3n1000`, `r3n1500`, `r3x`, `r3n3500`, `r3n5000`) hold every gold exactly when this page's completion position of F3 is at most their size, on every development question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions are exactly UNI1's (same ids); `choose` stops when they differ or when G-W1, G-R1 or G-R2 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant and order names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over the seven variants (`base` first): eligible = mean pool at most 2,500 nodes on every set; among the eligible the largest macro mean of ALL over the ten sets; ties to the smaller macro mean pool, then to the earlier variant in the table. Written to `outputs/uni7/choice.json`. If the choice is `base` or `r4d`, nothing more is run here (UNI6 Amendment 1 runs `r4d` held-out). Otherwise the chosen variant alone, with the walk beside it, is run on every other chunk in an amendment declared after the choice.

**Read (description; it chooses nothing).**
- Per set: ALL and mean pool of every variant on the development chunks, beside `base` and `r4d`, as differences; the macro row.
- The completion curve: per set and order, ALL at every N of the grid, the ceiling, the median and the 90th percentile of the completion position among the questions that complete; the macro curve of F and of F3.
- The need per set: the smallest N of the grid at which F (and each other order) reaches 0.95 ("over 15,000" when none does).
- The membership table: per set, the shares of golds in none of the four lists, in A only, B only, C only, D only, and in two or more.
- Beside these, GST1's per-set features and its bucket at k = 3 (`outputs/gst1/buckets.json`), as description.

The development chunks are three of each set's chunks; UNI1 section 10 found that on MuSiQue, Prime and Amazon they are more than 1.5 points from the held-out figure, so per-set needs on those sets carry that caveat.

## 5. Priors (written before any row)

- **J1.** G-U0, G-F0, G-F1, G-C1, G-W1, G-R1, G-R2, G-D1 and G-V3 hold on all ten sets.
- **J2.** The choice is one of the fed-back variants (`fm10`, `fm20`, `fm50`, `fm20n2100`).
- **J3.** `fm20` has a higher macro development ALL than `dm20` (the feedback beats the same number of dense seeds).
- **J4.** The choice's macro development ALL is at least 0.5 points above `r4d`'s.
- **J5.** The choice reaches 0.95 on at least six of the ten sets (`r4d`: five).
- **J6.** Under F at least eight of the ten sets reach 0.95 within 10,000 nodes, and F's ceiling is at least 0.97 on every set.
- **J7.** The golds in none of A, B, C, D are under 2 percent of the golds on every set.
- **J8.** The golds in C alone (the dense list beyond what the walk and both PPR orders hold) are at least 2 percent of the golds on Amazon and under 1 percent on 2Wiki, HotpotQA and SQuAD.

## 6. Rows

`screen --chunks 3` on the three development chunks of the ten sets (MAG three shards by chunk position, every other host set one; MultiHop-RAG on the laptop), beside UNI6 Amendment 1's held-out streams; then `read` per set and `choose`. All variants share one walk, one first PPR search and four E searches per question. PL8 stays undeclared; no link is changed here.

**Amendment 1 (30 Nov 2026 11:16 IST, implementation only; written before any row runs it).** Chunks not yet written are computed with `outputs/mp_unified/zfastx.py` (5811c36c), which swaps `zuni3.expand` and `zuni3.scores` for versions that give the same result bit for bit. The PPR search took 84 percent of a question (90.3 of 107.8 s on four MuSiQue questions on the host), most of it in a sort of the frontier (`np.unique`). The fast version adds the same entries in the same order into an array indexed by node id, so every mass is the same float and the node list is the same sorted array. Checks:
- the self-test (60 random graphs, cut and uncut);
- MuSiQue, 6 questions with 5, 10, 20 and 50 seeds: 24 searches and 48 re-weightings equal, 16.3 times faster;
- WebQSP on the host (2.6 million nodes), 3 questions: 12 searches and 24 re-weightings equal, 3.8 times faster;
- in every stream, the first 24 calls also run `zuni3`'s own functions, and the stream stops on any difference;
- the declared gates still check the end result: G-C1 and G-F0 on every chunk, and at the read G-R1 and G-R2, which compare the rows with UNI6's records question by question.

Nothing in the rule, the gates or the module (`zuni7.py` 817bc1ccd4863ee4) changes. Chunks already written stay as they are. The streams still running at 11:10 are stopped and started again under the fast version, which loses the work on their unfinished chunk.

## 7. Results

Read 12:52, after the development screens on all ten sets (MultiHop-RAG on the laptop), `read` per set and `choose` (`outputs/uni7/choice.json`, module sha256 prefix `817bc1ccd4863ee4`). Development = three chunks of 128 questions per set (384; Prime 369).

### 7.1 Gates

- **G-U0**, **G-F0**, **G-F1** and **G-C1** hold on all ten sets, on every development question and variant: the three development chunks (positions 0, 1, 2) are in the gate files; every pool is non-empty and holds between 0 and the question's golds; A has exactly the walk's pool in size and in golds, with no node twice; a pool has at most N nodes and at least min(N, the walk's nodes); and a pool holds every gold exactly when its order's completion position is at most N.
- **G-W1** holds on all ten sets: the walk-alone column recomputed here equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question; `base` is UNI1's macro 89.76.
- **G-R1** holds on all ten sets: this page's `r4d` equals UNI6's recorded `r4d` (golds and nodes) on all 3,825 development questions; its macro is UNI6's 93.14.
- **G-R2** holds on all ten sets: UNI6's recorded three-list pools (`r3n1000`, `r3n1500`, `r3x`, `r3n3500`, `r3n5000`) hold every gold exactly when this page's completion position of F3 is at most their size, on all 3,825 development questions. So the completion positions reproduce five recorded pool sizes of another module, and the curve below can be read at any N.
- **G-D1** holds on all ten sets (`screen` stops before its first chunk when an identity of `arm_fails` fails; no gate file says FAIL). **G-V3** holds: the development question ids equal UNI1's. **G-V4** holds: outside its docstrings the module has no string and no name that is a dataset's (checked by parsing the module).
- The generator also checks, per set, that F's curve at 2,500 equals the `r4d` column, F20's equals the `fm20` column, and A's ceiling equals the walk's ALL.
- Questions whose first PPR search stopped at the 40-million-entry cap: 2Wiki 0, HotpotQA 0, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 2, Amazon 0; questions where an E search stopped at the cap: 2Wiki 98, HotpotQA 3, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 376, Amazon 0.

### 7.2 Development: ALL and pool per variant

ALL in percent for `base` (the walk alone, recomputed); the change in points against `base` for the six other variants; the last row is the macro mean over the ten sets.

| set | base | r4d | dm20 | fm10 | fm20 | fm50 | fm20n2100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 | +0.3 | +0.8 | +0.5 | +0.8 | +0.8 | +0.8 |
| HotpotQA | 97.9 | +0.8 | +1.6 | +1.0 | +1.6 | +1.3 | +1.3 |
| MetaQA | 81.5 | +9.9 | +9.4 | +10.4 | +10.4 | +9.9 | +9.4 |
| MultiHop-RAG | 100.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| MuSiQue | 78.6 | +3.6 | +3.6 | +3.6 | +3.6 | +3.6 | +2.1 |
| SQuAD | 99.5 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| WebQSP | 87.0 | +4.2 | +5.2 | +5.2 | +4.9 | +5.7 | +4.7 |
| Prime | 85.6 | +3.8 | +5.1 | +4.6 | +4.6 | +5.1 | +4.3 |
| MAG | 90.9 | +4.2 | +4.4 | +4.2 | +4.9 | +4.7 | +4.4 |
| Amazon | 79.4 | +7.0 | +5.7 | +6.0 | +5.7 | +6.0 | +4.2 |
| **macro** | 89.76 | +3.37 | +3.59 | +3.56 | +3.66 | +3.72 | +3.12 |

Mean pool per question (nodes), same chunks:

| set | base | r4d | dm20 | fm10 | fm20 | fm50 | fm20n2100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 2,126 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 2,100 |
| HotpotQA | 2,122 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 2,100 |
| MetaQA | 2,124 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 2,100 |
| MultiHop-RAG | 608 | 609 | 609 | 609 | 609 | 609 | 609 |
| MuSiQue | 2,042 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 2,100 |
| SQuAD | 2,036 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 2,100 |
| WebQSP | 2,095 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 2,100 |
| Prime | 2,070 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 2,100 |
| MAG | 2,042 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 2,100 |
| Amazon | 2,065 | 2,496 | 2,500 | 2,500 | 2,500 | 2,500 | 2,100 |

Against `r4d` (UNI6's choice), in points:

| set | `r4d` | `dm20` | `fm10` | `fm20` | `fm50` | `fm20n2100` |
| --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.4 | +0.5 | +0.3 | +0.5 | +0.5 | +0.5 |
| HotpotQA | 98.7 | +0.8 | +0.3 | +0.8 | +0.5 | +0.5 |
| MetaQA | 91.4 | -0.5 | +0.5 | +0.5 | +0.0 | -0.5 |
| MultiHop-RAG | 100.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| MuSiQue | 82.3 | +0.0 | +0.0 | +0.0 | +0.0 | -1.6 |
| SQuAD | 99.5 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| WebQSP | 91.1 | +1.0 | +1.0 | +0.8 | +1.6 | +0.5 |
| Prime | 89.4 | +1.4 | +0.8 | +0.8 | +1.4 | +0.5 |
| MAG | 95.1 | +0.3 | +0.0 | +0.8 | +0.5 | +0.3 |
| Amazon | 86.5 | -1.3 | -1.0 | -1.3 | -1.0 | -2.9 |
| **macro** | 93.14 | +0.21 | +0.19 | +0.29 | +0.34 | -0.26 |

### 7.3 The choice

| variant | eligible | macro ALL | macro nodes | largest set mean pool | lowest set ALL | sets at 0.95 |
| --- | --- | --- | --- | --- | --- | --- |
| `base` | yes | 89.76 | 1,933 | 2,126 | 78.6 | 4 |
| `r4d` | yes | 93.14 | 2,311 | 2,500 | 82.3 | 5 |
| `dm20` | yes | 93.35 | 2,311 | 2,500 | 82.3 | 5 |
| `fm10` | yes | 93.32 | 2,311 | 2,500 | 82.3 | 5 |
| `fm20` | yes | 93.43 | 2,311 | 2,500 | 82.3 | 5 |
| `fm50` | yes | 93.48 | 2,311 | 2,500 | 82.3 | 5 |
| `fm20n2100` | yes | 92.88 | 1,951 | 2,100 | 80.7 | 5 |

Eligible: `base`, `r4d`, `dm20`, `fm10`, `fm20`, `fm50`, `fm20n2100`; not eligible: none. The declared choice is `fm50`: macro development ALL 93.48 at 2,311 nodes on average (`r4d`: 93.14 at 2,311; `base`: 89.76 at 1,933); sets at 0.95: 5.

### 7.4 The completion curve

Macro mean over the ten sets of the share of questions whose every gold is in the first N nodes of the order (ALL of the pool of size N), in percent; the ceiling is the share whose every gold is somewhere in the order. A is the walk's own order (its pool is about 1,900 nodes, so it stops there); B, C, D are cut at 5,000; the fused orders run over every node of the lists they fuse.

| order | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,500 | 5,000 | 7,500 | 10,000 | 15,000 | ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 63.46 | 71.39 | 78.41 | 87.70 | 89.76 | 89.76 | 89.76 | 89.76 | 89.76 | 89.76 | 89.76 |
| B | 77.85 | 81.85 | 83.79 | 85.31 | 86.72 | 88.08 | 89.26 | 89.26 | 89.26 | 89.26 | 89.26 |
| C | 60.30 | 65.37 | 65.37 | 65.37 | 65.37 | 65.37 | 65.37 | 65.37 | 65.37 | 65.37 | 65.37 |
| D | 77.88 | 81.85 | 83.79 | 85.34 | 86.67 | 88.03 | 89.31 | 89.31 | 89.31 | 89.31 | 89.31 |
| F3 | 82.93 | 88.32 | 90.99 | 92.32 | 92.95 | 94.18 | 95.44 | 95.78 | 95.78 | 95.78 | 95.78 |
| F | 83.73 | 88.56 | 91.07 | 92.30 | 93.14 | 94.39 | 95.46 | 95.78 | 95.78 | 95.78 | 95.78 |
| Fd20 | 84.55 | 89.03 | 91.28 | 92.72 | 93.35 | 94.42 | 95.78 | 96.49 | 96.57 | 96.59 | 96.59 |
| F10 | 84.13 | 88.90 | 91.15 | 92.38 | 93.32 | 94.58 | 95.52 | 96.23 | 96.31 | 96.31 | 96.31 |
| F20 | 84.44 | 88.87 | 91.18 | 92.67 | 93.43 | 94.76 | 95.55 | 96.38 | 96.57 | 96.57 | 96.57 |
| F50 | 84.23 | 89.00 | 91.36 | 92.67 | 93.48 | 94.53 | 95.68 | 96.49 | 96.57 | 96.57 | 96.57 |

Sets at 0.95 at each N:

| order | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,500 | 5,000 | 7,500 | 10,000 | 15,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2 | 2 | 3 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| B | 1 | 1 | 2 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| C | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| D | 1 | 1 | 2 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| F3 | 4 | 4 | 4 | 4 | 5 | 5 | 7 | 7 | 7 | 7 |
| F | 4 | 4 | 4 | 4 | 5 | 5 | 7 | 7 | 7 | 7 |
| Fd20 | 4 | 4 | 4 | 4 | 5 | 5 | 7 | 7 | 7 | 7 |
| F10 | 4 | 4 | 4 | 4 | 5 | 5 | 7 | 7 | 7 | 7 |
| F20 | 4 | 4 | 4 | 5 | 5 | 5 | 7 | 7 | 7 | 7 |
| F50 | 4 | 4 | 4 | 4 | 5 | 5 | 7 | 8 | 8 | 8 |

**F per set** (the four-list fusion; `r4d` is its first 2,500 nodes): ALL in percent at each N, the ceiling, and the median and 90th percentile of the completion position among the questions that complete.

| set | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,500 | 5,000 | 7,500 | 10,000 | 15,000 | ceiling | median | p90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 96.6 | 97.4 | 97.4 | 97.4 | 97.4 | 97.7 | 98.2 | 98.2 | 98.2 | 98.2 | 98.2 | 18 | 180 |
| HotpotQA | 96.4 | 97.7 | 98.2 | 98.4 | 98.7 | 99.0 | 99.0 | 99.0 | 99.0 | 99.0 | 99.0 | 7 | 102 |
| MetaQA | 76.0 | 84.4 | 87.8 | 90.6 | 91.4 | 94.3 | 96.9 | 97.7 | 97.7 | 97.7 | 97.7 | 74 | 1,503 |
| MultiHop-RAG | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 10 | 33 |
| MuSiQue | 63.8 | 71.4 | 76.3 | 80.2 | 82.3 | 85.2 | 87.5 | 88.0 | 88.0 | 88.0 | 88.0 | 122 | 1,846 |
| SQuAD | 98.7 | 99.5 | 99.5 | 99.5 | 99.5 | 99.7 | 99.7 | 99.7 | 99.7 | 99.7 | 99.7 | 2 | 26 |
| WebQSP | 72.1 | 83.1 | 88.5 | 90.1 | 91.1 | 92.2 | 95.3 | 95.6 | 95.6 | 95.6 | 95.6 | 120 | 1,262 |
| Prime | 74.8 | 83.5 | 86.4 | 87.8 | 89.4 | 91.3 | 92.1 | 92.4 | 92.4 | 92.4 | 92.4 | 47 | 940 |
| MAG | 85.9 | 91.1 | 93.5 | 94.5 | 95.1 | 96.6 | 96.9 | 97.1 | 97.1 | 97.1 | 97.1 | 14 | 611 |
| Amazon | 72.9 | 77.6 | 83.1 | 84.4 | 86.5 | 88.0 | 89.1 | 90.1 | 90.1 | 90.1 | 90.1 | 35 | 1,278 |

**The need per set**: the smallest N of the grid at which each order reaches 0.95 ("over 15,000" when none does).

| set | A | B | C | D | F3 | F | Fd20 | F10 | F20 | F50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 2,000 | over 15,000 | over 15,000 | over 15,000 | 500 | 500 | 500 | 500 | 500 | 500 |
| HotpotQA | 1,500 | 1,500 | over 15,000 | 1,500 | 500 | 500 | 500 | 500 | 500 | 500 |
| MetaQA | over 15,000 | 2,500 | over 15,000 | 2,500 | 5,000 | 5,000 | 5,000 | 5,000 | 5,000 | 5,000 |
| MultiHop-RAG | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| MuSiQue | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 |
| SQuAD | 500 | over 15,000 | 500 | over 15,000 | 500 | 500 | 500 | 500 | 500 | 500 |
| WebQSP | over 15,000 | over 15,000 | over 15,000 | over 15,000 | 5,000 | 5,000 | 5,000 | 5,000 | 5,000 | 5,000 |
| Prime | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | 7,500 |
| MAG | over 15,000 | over 15,000 | over 15,000 | over 15,000 | 2,500 | 2,500 | 2,500 | 2,500 | 2,000 | 2,500 |
| Amazon | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 | over 15,000 |

### 7.5 The lists that hold each gold

Per set, the share of the development golds (distinct golds per question, summed) in none of the four lists A, B, C, D; in one list only; and in two or more. The last two columns: the golds outside the walk's pool (not in A), and those of them that some other list holds (what fusion can add).

| set | golds | in none | A only | B only | C only | D only | two or more | not in A | not in A, in B, C or D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 930 | 0.75 | 0.00 | 0.00 | 0.22 | 0.00 | 99.03 | 1.18 | 0.43 |
| HotpotQA | 768 | 0.52 | 0.13 | 0.00 | 0.39 | 0.00 | 98.96 | 1.17 | 0.65 |
| MetaQA | 2,901 | 2.03 | 0.03 | 0.00 | 0.00 | 0.07 | 97.86 | 34.06 | 32.02 |
| MultiHop-RAG | 1,010 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 |
| MuSiQue | 1,280 | 4.45 | 0.31 | 0.00 | 1.17 | 0.00 | 94.06 | 8.12 | 3.67 |
| SQuAD | 384 | 0.26 | 0.00 | 0.00 | 0.26 | 0.00 | 99.48 | 0.52 | 0.26 |
| WebQSP | 2,784 | 23.17 | 0.14 | 0.00 | 0.14 | 0.00 | 76.54 | 36.17 | 13.00 |
| Prime | 809 | 5.93 | 0.25 | 0.00 | 0.62 | 0.00 | 93.20 | 11.62 | 5.69 |
| MAG | 1,064 | 2.16 | 0.09 | 0.00 | 0.28 | 0.00 | 97.46 | 7.89 | 5.73 |
| Amazon | 1,957 | 4.34 | 0.66 | 0.00 | 4.24 | 0.00 | 90.75 | 10.68 | 6.34 |

**The questions a pool misses: reach or order** (a cross of the two declared reads above, per question). A question `r4d` misses either has a gold in none of the four lists (reach: no pool built from these lists holds it at any size; link work acts here) or has every gold in the fused order beyond position 2,500 (order: the budget or the ranking). For the order misses, where the last gold sits in F.

| set | questions | `r4d` misses | reach | order | order, last gold at 2,501 to 5,000 | 5,001 to 10,000 | beyond 10,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 384 | 10 (2.6) | 7 | 3 | 3 | 0 | 0 |
| HotpotQA | 384 | 5 (1.3) | 4 | 1 | 1 | 0 | 0 |
| MetaQA | 384 | 33 (8.6) | 9 | 24 | 21 | 3 | 0 |
| MultiHop-RAG | 384 | 0 (0.0) | 0 | 0 | 0 | 0 | 0 |
| MuSiQue | 384 | 68 (17.7) | 46 | 22 | 20 | 2 | 0 |
| SQuAD | 384 | 2 (0.5) | 1 | 1 | 1 | 0 | 0 |
| WebQSP | 384 | 34 (8.9) | 17 | 17 | 16 | 1 | 0 |
| Prime | 369 | 39 (10.6) | 28 | 11 | 10 | 1 | 0 |
| MAG | 384 | 19 (4.9) | 11 | 8 | 7 | 1 | 0 |
| Amazon | 384 | 52 (13.5) | 38 | 14 | 10 | 4 | 0 |
| **all ten** | 3,825 | 262 (6.8) | 161 | 101 | 89 | 12 | 0 |

The same for the choice `fm50` (order F50, N = 2,500; its reach counts a gold in none of its five lists):

| set | misses | reach | order |
| --- | --- | --- | --- |
| 2Wiki | 8 | 5 | 3 |
| HotpotQA | 3 | 2 | 1 |
| MetaQA | 33 | 8 | 25 |
| MultiHop-RAG | 0 | 0 | 0 |
| MuSiQue | 68 | 42 | 26 |
| SQuAD | 2 | 1 | 1 |
| WebQSP | 28 | 12 | 16 |
| Prime | 34 | 17 | 17 |
| MAG | 17 | 7 | 10 |
| Amazon | 56 | 37 | 19 |

**A per-question budget under a cap of 2,500 nodes per question** (an oracle, description only). With the order fixed and no question allowed more than 2,500 nodes, no per-question budget can complete more questions than the order's ALL at 2,500: a per-question budget can only spend fewer nodes. The oracle gives each question exactly the nodes its last gold needs (nothing to the questions that cannot complete within the cap); its mean pool is the least any per-question budget can spend for that ALL. Beside it, the share of questions complete within 100, 500 and 1,000 nodes of F.

| set | F at 2,500 (`r4d`) | its oracle mean pool | F within 100 | within 500 | within 1,000 | B at 2,500 | its oracle mean pool | F20 at 2,500 | its oracle mean pool |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.4 | 60 | 78.4 | 96.6 | 97.4 | 92.4 | 48 | 97.9 | 59 |
| HotpotQA | 98.7 | 52 | 88.8 | 96.4 | 97.7 | 95.3 | 42 | 99.5 | 64 |
| MetaQA | 91.4 | 235 | 55.5 | 76.0 | 84.4 | 95.1 | 217 | 91.9 | 228 |
| MultiHop-RAG | 100.0 | 17 | 98.2 | 100.0 | 100.0 | 100.0 | 42 | 100.0 | 19 |
| MuSiQue | 82.3 | 295 | 41.9 | 63.8 | 71.4 | 53.6 | 269 | 82.3 | 301 |
| SQuAD | 99.5 | 19 | 95.1 | 98.7 | 99.5 | 90.6 | 31 | 99.5 | 23 |
| WebQSP | 91.1 | 289 | 44.5 | 72.1 | 83.1 | 91.7 | 256 | 91.9 | 255 |
| Prime | 89.4 | 220 | 55.3 | 74.8 | 83.5 | 87.8 | 250 | 90.2 | 213 |
| MAG | 95.1 | 140 | 70.8 | 85.9 | 91.1 | 91.1 | 164 | 95.8 | 148 |
| Amazon | 86.5 | 232 | 53.4 | 72.9 | 77.6 | 69.5 | 213 | 85.2 | 222 |

ALL of `r4d` by the question's number of distinct golds (questions in brackets):

| set | 1 gold | 2 golds | 3 golds | 4 or more |
| --- | --- | --- | --- | --- |
| 2Wiki | - | 99.3 (303) | - | 90.1 (81) |
| HotpotQA | - | 98.7 (384) | - | - |
| MetaQA | 100.0 (105) | 98.6 (73) | 100.0 (58) | 78.4 (148) |
| MultiHop-RAG | - | 100.0 (193) | 100.0 (140) | 100.0 (51) |
| MuSiQue | - | - | 93.8 (256) | 59.4 (128) |
| SQuAD | 99.5 (384) | - | - | - |
| WebQSP | 97.8 (185) | 92.3 (65) | 94.6 (37) | 76.3 (97) |
| Prime | 90.5 (241) | 90.9 (44) | 90.3 (31) | 83.0 (53) |
| MAG | 97.4 (195) | 93.1 (72) | 92.6 (27) | 92.2 (90) |
| Amazon | 98.2 (110) | 98.4 (62) | 87.2 (47) | 73.9 (165) |

### 7.6 The need beside GST1's statistics (description)

GST1's per-set features (`outputs/gst1/buckets.json`; section 2 of GST1 defines them; the head and near shares are UNI1's development reach) and its bucket at k = 3, beside this page's need. Ten sets; no rule is fitted to this table.

| set | bucket | nodes | words per node | relation types | mean row | largest row | seed row / mean row | hub mass | golds per question | head share | within 2 hops | within 3 hops | B at 2,500 | F at 2,500 | F reaches 0.95 at | F ceiling | golds in no list |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 1 | 5,989,847 | 74 | 1 | 22.0 | 158,022 | 1.4 | 41.5 | 2.44 | 69.1 | 98.7 | 99.8 | 92.4 | 97.4 | 500 | 98.2 | 0.75 |
| HotpotQA | 1 | 5,233,329 | 44 | 1 | 14.7 | 189,403 | 2.2 | 24.9 | 2.00 | 83.3 | 98.8 | 99.7 | 95.3 | 98.7 | 500 | 99.0 | 0.52 |
| MAG | 1 | 1,872,968 | 58 | 4 | 27.8 | 700,409 | 7.2 | 51.9 | 2.83 | 61.6 | 99.9 | 100.0 | 91.1 | 95.1 | 2,500 | 97.1 | 2.16 |
| Amazon | 1 | 1,035,542 | 147 | 5 | 22.2 | 100,868 | 1.6 | 35.0 | 5.43 | 75.4 | 95.1 | 98.4 | 69.5 | 86.5 | over 15,000 | 90.1 | 4.34 |
| MetaQA | 2 | 43,234 | 2 | 9 | 6.0 | 4,177 | 1.4 | 15.9 | 7.43 | 2.8 | 42.4 | 100.0 | 95.1 | 91.4 | 5,000 | 97.7 | 2.03 |
| WebQSP | 2 | 2,592,894 | 12 | 7,058 | 6.9 | 130,077 | 28.2 | 28.2 | 7.04 | 8.9 | 93.7 | 99.3 | 91.7 | 91.1 | 5,000 | 95.6 | 23.17 |
| MultiHop-RAG | 3 | 609 | 1,746 | - | 82.5 | 274 | 1.1 | 90.8 | 2.64 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 500 | 100.0 | 0.00 |
| MuSiQue | 3 | 117,534 | 73 | 1 | 60.1 | 14,305 | 1.6 | 77.3 | 2.65 | 76.0 | 94.8 | 99.5 | 53.6 | 82.3 | over 15,000 | 88.0 | 4.45 |
| SQuAD | 3 | 20,233 | 117 | 1 | 95.5 | 2,500 | 1.1 | 89.8 | 1.00 | 97.9 | 99.5 | 100.0 | 90.6 | 99.5 | 500 | 99.7 | 0.26 |
| Prime | 3 | 129,375 | 37 | 18 | 65.5 | 17,356 | 1.6 | 90.1 | 2.47 | 50.7 | 94.7 | 98.5 | 87.8 | 89.4 | over 15,000 | 92.4 | 5.93 |

GST1's bucket at k = 3 is a Ward cut over nine features (nodes, mean row, p99 row, hub mass, empty nodes, golds per question, gold row rank, head share, near share). It puts MetaQA and WebQSP together at every k from 2 to 4 because they are close on seven of the nine; they are far apart on the features this table adds (the depth of the golds, the size of the graph and its largest rows, the dense seeds' rows against the mean row, the relation vocabulary). The bucket describes; it does not say that two sets need the same pool.

### 7.7 Priors

| prior | called | the number |
| --- | --- | --- |
| J1 gates hold on all ten sets | held | section 7.1 |
| J2 the choice is a fed-back variant | held | `fm50` |
| J3 `fm20` has a higher macro ALL than `dm20` | held | 93.43 against 93.35 (+0.08 points) |
| J4 the choice is at least 0.5 points above `r4d` | not held | 93.48 against 93.14 (+0.34 points) |
| J5 the choice reaches 0.95 on at least six sets | not held | 5 sets |
| J6 under F at least eight sets reach 0.95 within 10,000 nodes, and F's ceiling is at least 0.97 on every set | not held | 7 sets within 10,000; ceiling below 0.97 on MuSiQue 88.0, WebQSP 95.6, Prime 92.4, Amazon 90.1 |
| J7 the golds in none of the four lists are under 2 percent on every set | not held | at or above 2: MetaQA 2.03, MuSiQue 4.45, WebQSP 23.17, Prime 5.93, MAG 2.16, Amazon 4.34 |
| J8 golds in C alone: at least 2 percent on Amazon, under 1 percent on 2Wiki, HotpotQA and SQuAD | held | Amazon 4.24; 2Wiki 0.22, HotpotQA 0.39, SQuAD 0.26 |

Of the eight priors, 4 held and 4 did not.

### 7.8 Reading

- **Feedback moves little.** Feeding the fused order's head back as seeds (`fm10`, `fm20`, `fm50`) or deepening the walk (`dm20`) adds 0.18 to 0.34 points of macro ALL over `r4d` at the same 2,500 nodes; the declared choice `fm50` is the largest (+0.34). Per set, it is up on WebQSP (+1.6) and Prime (+1.4), and down on Amazon (-1.0). It reaches 0.95 on the same five sets as `r4d`.
- **Order cannot finish MuSiQue, Amazon or Prime.** Their ceilings under F (every gold somewhere in the fused order) are 88.0, 90.1 and 92.4, so no budget and no ranking of these lists reaches 0.95 on them. Their F50 need is beyond 15,000 nodes on MuSiQue and Amazon, and 7,500 on Prime.
- **Most of their misses are reach.** A reach miss has a gold in none of the lists, each cut at 5,000 nodes: 46 of MuSiQue's 68 misses, 38 of Amazon's 52 and 28 of Prime's 39. LNK1 (`docs/LNK1_MISSED_GOLD_CENSUS.md`, the same development questions) finds a path of at most three steps to nearly every gold `r4d` misses (no path: 0, 6.2 and 2.6 percent of the weighted missed golds on MuSiQue, Amazon and Prime). Most are behind crowded paths, whose best single path keeps less than one 2,500th of a walk's mass: 62, 77 and 80 percent. So what is left after ordering is a question of links and of how a walk spreads its mass, which LNK2 screens.
- **MetaQA is mostly order, WebQSP half.** Order misses are 24 of MetaQA's 33 and 17 of WebQSP's 34. Their last golds sit in the fused order between 2,501 and 5,000 (21 of 24 and 16 of 17), and F reaches 0.95 on both at 5,000 nodes.
- **The cap is generous.** Over the questions that complete, the oracle per-question budget needs a mean of 17 to 295 nodes (2Wiki 60, MuSiQue 295). So a per-question budget under the 2,500 cap can spend far fewer nodes at the same ALL; it cannot add a question.
- **Held-out.** As section 4 declares, `fm50` alone, with the walk beside it, runs on every other chunk only in an amendment declared after this choice.

## 8. Amendment 2 (30 Nov 2026 12:52 IST, declared after the choice of section 7 and before any held-out chunk): the held-out run of `fm50`

Section 4 puts the held-out run of a chosen variant other than `base` or `r4d` in an amendment declared after the choice; this is it. The module is unchanged (sha256 prefix `817bc1ccd4863ee4`), and so are the variant, the lists, the constants and the gates.

**Rows.** `zuni7.py screen --only fm50 --chunks 0` on every set, through `zfastx.py run` (5811c36c, Amendment 1): every chunk outside the development positions 0, 1, 2, the walk alone (`base`) beside `fm50`, sharded by chunk position (on the host: 2Wiki four shards, HotpotQA three, MAG three, SQuAD two, MetaQA, MuSiQue, WebQSP, Prime and Amazon one each; MultiHop-RAG on the laptop). The chunk files go to `outputs/uni7/<set>/scr_fm50_c*.npz`, the gate files to `gate_fm50_*.json`. No completion curve is written for these chunks.

**Gates.** G-U0, G-F0 and G-F1 on every held-out chunk (the screen stops at the first failure); G-W1 on every held-out question (the walk-alone column against UNI1's recorded whole-split `bfh3fu`).

**Read.** `read` per set: ALL and mean pool of `base` and `fm50` on the held-out questions and on the whole split (development + held-out). Then, per set on the held-out questions, the paired difference `fm50` minus `r4d` (`r4d` from UNI6 Amendment 1's held-out chunk files, the same questions) and `fm50` minus `base`, each with its interval (paired bootstrap over questions, the formula of `zpl2g.paired`, 2,000 resamples, a generator seeded 20261128 for each set) and the call of the 1.0-point line (`zdrp2.gain_call`: ABOVE when the lower end is above +1.0 point, BELOW when the upper end is below -1.0 point, else LEVEL). Over the ten sets: the macro held-out ALL of `base`, `r4d` and `fm50`, and the number of sets at 0.95 on the whole split. Nothing is adopted here: the read is the held-out figure of the development choice.

**Priors (written before any held-out row of `fm50`).**

- **H1.** G-U0, G-F0, G-F1 and G-W1 hold on every held-out chunk of the ten sets.
- **H2.** The held-out macro ALL of `fm50` is above the held-out macro ALL of `r4d` (development: +0.34 points).
- **H3.** The held-out macro ALL of `fm50` is within 1.0 point of its development macro ALL (93.48).
- **H4.** On the whole split `fm50` reaches 0.95 on at least five of the ten sets (development: five).
- **H5.** Against `r4d` the call is LEVEL on every set (development differences are at most 1.6 points).
- **H6.** Against `base` the call is ABOVE on at least four sets and BELOW on none.

## 9. Results of Amendment 2 (read 30 Nov 2026 21:33 IST)

Every held-out chunk of the ten sets was run with `fm50` and the walk beside it (module sha256 prefix `817bc1ccd4863ee4`, through `zfastx.py run`; MultiHop-RAG on the laptop), then `read` per set. Held-out = every chunk at a position after 0, 1, 2. `r4d` on the same questions is UNI6 Amendment 1's held-out record. The interval is the paired bootstrap over held-out questions of section 8 (the resampling of `zpl2g.paired`, 2,000 resamples, a generator seeded 20261128 for each set); the call is the 1.0-point line of `zdrp2.gain_call`.

### 9.1 Gates

- **G-U0**, **G-F0** and **G-F1** hold on every held-out chunk of the ten sets: every held-out position is in the gate files (2Wiki 96, HotpotQA 55, MetaQA 74, MultiHop-RAG 6, MuSiQue 16, SQuAD 90, WebQSP 9, Prime 19, MAG 18, Amazon 10 chunks), every gate file says PASS, and no chunk entry carries a failure.
- **G-W1** holds on every question of the ten sets: the walk-alone column equals UNI1's recorded `bfh3fu`, and on the held-out questions it equals the walk column of UNI6's held-out record question by question.
- Held-out questions whose first PPR search stopped at the cap: 2Wiki 0, HotpotQA 0, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 3, Amazon 0; where an E search stopped at the cap: 2Wiki 3059, HotpotQA 50, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 2234, Amazon 0.

### 9.2 Held-out and whole split per set

ALL in percent; differences in points on the held-out questions with their 95 percent intervals; mean pools are 2,500 for `r4d` and `fm50` except where a set has fewer nodes.

| set | held-out questions | `base` | `r4d` | `fm50` | `fm50` - `r4d` | interval | call | `fm50` - `base` | interval | call | `fm50` development | whole split `fm50` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 12,192 | 96.0 | 96.1 | 97.4 | +1.3 | [+1.1, +1.6] | ABOVE | +1.5 | [+1.3, +1.7] | ABOVE | 97.9 | 97.5 |
| HotpotQA | 7,021 | 98.5 | 98.8 | 99.0 | +0.3 | [+0.1, +0.4] | LEVEL | +0.5 | [+0.3, +0.7] | LEVEL | 99.2 | 99.0 |
| MetaQA | 9,401 | 81.6 | 92.2 | 92.2 | +0.0 | [-0.1, +0.2] | LEVEL | +10.7 | [+10.1, +11.3] | ABOVE | 91.4 | 92.2 |
| MultiHop-RAG | 746 | 100.0 | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] | LEVEL | +0.0 | [+0.0, +0.0] | LEVEL | 100.0 | 100.0 |
| MuSiQue | 2,033 | 83.1 | 85.9 | 85.6 | -0.2 | [-0.7, +0.2] | LEVEL | +2.6 | [+1.8, +3.4] | ABOVE | 82.3 | 85.1 |
| SQuAD | 11,489 | 99.5 | 99.6 | 99.5 | -0.1 | [-0.1, -0.0] | LEVEL | +0.1 | [+0.0, +0.2] | LEVEL | 99.5 | 99.5 |
| WebQSP | 1,119 | 85.8 | 89.7 | 90.3 | +0.5 | [-0.2, +1.3] | LEVEL | +4.5 | [+3.0, +6.0] | ABOVE | 92.7 | 90.9 |
| Prime | 2,432 | 83.7 | 86.8 | 88.0 | +1.3 | [+0.7, +1.9] | LEVEL | +4.4 | [+3.5, +5.3] | ABOVE | 90.8 | 88.4 |
| MAG | 2,281 | 90.2 | 95.9 | 96.1 | +0.2 | [-0.2, +0.7] | LEVEL | +6.0 | [+4.9, +7.0] | ABOVE | 95.6 | 96.1 |
| Amazon | 1,258 | 75.6 | 83.3 | 82.8 | -0.6 | [-1.2, +0.1] | LEVEL | +7.2 | [+5.7, +8.7] | ABOVE | 85.4 | 83.4 |
| **macro** | | 89.38 | 92.83 | 93.11 | +0.28 | | | +3.73 | | | 93.48 | 93.20 |

Sets at 0.95 with `fm50` on the whole split: 5 (2Wiki, HotpotQA, MultiHop-RAG, SQuAD, MAG).

### 9.3 Priors

| prior | called | the number |
| --- | --- | --- |
| H1 gates hold on every held-out chunk of the ten sets | held | section 9.1 |
| H2 held-out macro of `fm50` above `r4d`'s | held | 93.11 against 92.83 (+0.28 points; development +0.34) |
| H3 held-out macro of `fm50` within 1.0 point of its development macro (93.48) | held | 93.11 (-0.37 points) |
| H4 on the whole split `fm50` reaches 0.95 on at least five sets | held | 5 sets |
| H5 against `r4d` the call is LEVEL on every set | not held | ABOVE 1, LEVEL 9, BELOW 0 |
| H6 against `base` ABOVE on at least four sets and BELOW on none | held | ABOVE 7 (2Wiki, MetaQA, MuSiQue, WebQSP, Prime, MAG, Amazon), BELOW 0 |

Of the six priors, 5 held and 1 did not.

### 9.4 Reading

- **The held-out run keeps most of the development gain.** `fm50`'s held-out macro is 93.11 against `r4d`'s 92.83 on the same questions (+0.28 points; development +0.34). It is 0.37 points below its own development macro, close to `r4d`'s held-out drop (0.31). On the held-out questions it is the highest macro read so far: UNI8's full switch reads 93.05, and UNI9's `qrank` has not finished.
- **2Wiki is the one set above the 1.0-point line.** It gains +1.3 [+1.1, +1.6] and reaches 97.5 on the whole split. Prime gains the same +1.3, and its interval [+0.7, +1.9] lies wholly above zero, but it crosses the line, so the call is LEVEL. A likely reading, not measured here: on these sets the fused head finds the right region and the even PPR from five dense seeds does not, so a second walk seeded from the fused top 50 reaches golds the first walk spread too thin to rank.
- **No set loses beyond the line.** Amazon reads -0.6 [-1.2, +0.1], MuSiQue -0.2 and SQuAD -0.1; MetaQA is level (+0.0). Amazon's small loss fits section 7's crowded-path reading (a fifth list adds nodes from crowded neighbourhoods and pushes some golds past 2,500), but this read does not measure that.
- **The same five sets reach 0.95** on the whole split as with `r4d` (2Wiki, HotpotQA, MultiHop-RAG, SQuAD, MAG). The five below stay below: MetaQA 92.2, MuSiQue 85.1, WebQSP 90.9, Prime 88.4 and Amazon 83.4. Feedback seeds move the order; they do not lift the ceilings section 7 measured (MuSiQue 88.0, Amazon 90.1, Prime 92.4 under F).
- **The E searches stopped at the cap** on 3,059 held-out 2Wiki questions and 2,234 MAG questions (as declared, the cap bounds the search). Both sets still gain (2Wiki) or hold (MAG) against `r4d`.
- **Five of the six priors held.** H5 expected LEVEL against `r4d` on every set, and 2Wiki is ABOVE.
- Nothing is adopted. UNI10 runs `fm50`'s feedback list in one fusion with UNI9's rank-split orders (`u7`, `qf50`), and UNI11 splits the walk by link precision. The choice among them is made on the development chunks and read on held-out, as here.
