# UNI5: one pool of fixed size from two orders (the walk's and the PPR's), one function for all ten datasets

Declared 29 Nov 2026 05:35 IST, before any question-level number of a fused pool. Development on the three screen chunks of every set (the chunks of UNI1 to UNI4), then, only if a fused variant is chosen, one read on the others in an amendment; nothing is adopted. Module: `outputs/mp_unified/zuni5.py` (new; sha256 prefix `7eec00bbf8284f29`; self-test PASS on the laptop before any row; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py` and `zuni4.py` and edits none of them.

## 1. Why

The user's ruling of 29 Nov is that parameter-free work is exhausted before the learned walk, pool and ranking stage, and that nothing is a rule for one dataset. UNI3 put pools from a personalised PageRank beside UNI1's walk (`bfh3fu`); UNI4 joined the walk's whole pool with the first M nodes of the PPR order. This page is declared after nine of ten development reads of UNI3 and of UNI4 were seen (MAG pending in both; no choice written in either). What they showed: the PPR pool of 2,100 nodes beats the walk's pool on MetaQA (+12 points of ALL), Prime and WebQSP and loses on MuSiQue (-7.5), Amazon and HotpotQA; extras on top of the whole walk pool buy little per node (at 350 extras MetaQA +4.2, Prime +1.7, WebQSP +0.2, the other six sets at most +0.3, against about +12 on MetaQA for the PPR pool at the same size) and 2,000 extras reach 93.8 on MetaQA, 92.7 on WebQSP and 90.2 on Prime at about 3,100 to 3,300 nodes. So the walk's pool wastes nodes on the graphs where PPR wins and the PPR pool wastes nodes where the walk wins. The reason for this page is that a fixed budget can be spent on both orders at once. The priors in section 5 are written before any question-level ALL of a fused pool exists.

## 2. What runs

**The two orders.** A, the walk's order: the dense top 200 in dense rank, then the nodes of the three-hop budget-following expansion of UNI1's `bfh3fu` in descending cosine to the question (the order the engine builds for its top-M cells). The set of A is exactly the walk's pool; this is checked per question against the engine's own count (G-F0). B, the PPR order: the first 5,000 nodes of UNI3's `dA` order (a truncated personalised PageRank from the five dense seeds, uniform, three steps, alpha 0.15, over the structural and ner stores; 40-million-entry cap per step; ties to the lower node id). C, the dense list (its first 5,000 nodes), used only by `rr3`.

**The fusion.** `alt` takes the nodes of A and B in turn, A first, a node at its first place only. `rr60`, `rr600` and `rr3` are reciprocal rank fusion, score(v) = sum over the fused lists of 1 / (k + rank) with rank from 1 and absent = 0, the best N, ties to the lower node id (k = 60, 600, 60; `rr3` fuses A, B and C). N is 2,100 (UNI3's size) or, for the x variants, 2,500 (the ceiling). When the lists hold fewer than N distinct nodes the pool is all of them.

| variant | fusion | N |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed here (gate G-W1) | its own |
| `alt` | A and B in turn | 2,100 |
| `rr60` | RRF of A and B, k = 60 | 2,100 |
| `rr600` | RRF of A and B, k = 600 | 2,100 |
| `rr3` | RRF of A, B and C, k = 60 | 2,100 |
| `altx` | A and B in turn | 2,500 |
| `rr60x` | RRF of A and B, k = 60 | 2,500 |

Per chunk of 128 questions the golds in each pool and the pool size per question are written. Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order. After the choice (section 4) the chosen variant alone, with the walk beside it, is run on every other chunk (`--only VARIANT --chunks 0`) in an amendment declared after the choice.

## 3. Gates

- **G-U0.** The golds in a pool are between 0 and the question's golds and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, and no node is in it twice, on every question.
- **G-F1.** A fused pool has at most N nodes and at least min(N, the walk's nodes), on every question.
- **G-W1.** The walk-alone column recomputed here equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question of every set.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions of this page are exactly UNI1's (same question ids) on every set; `choose` stops when they differ or when G-W1 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over the seven variants (`base` first): eligible = mean pool at most 2,500 nodes on every set; among the eligible the largest macro mean of ALL over the ten sets; ties to the smaller macro mean pool, then to the earlier variant in the table. Written to `outputs/uni5/choice.json` before any held-out chunk is run. If `base` is chosen, nothing is run further. Because the x variants have 400 more nodes than the others, the read also gives the best of the four 2,100-node variants.

**Read.** Per set: ALL and mean pool of every variant on the development part, beside `base`, as differences; at the size of 2,100 beside UNI3's `dA` and UNI4's `fill` (read from `outputs/uni3` and `outputs/uni4`; a reference, not a gate); the cost curve (macro ALL and macro nodes per variant, with UNI4's `h` variants); the number of sets at 0.95 within 2,500 nodes; the gold-level share beside ALL. If a fused variant is chosen: its held-out and whole-split figures per set, with the call of the 1.0-point line (`zdrp2.gain_call`, 2,000 bootstrap resamples, seed 20261128, paired on questions) against `base`, in an amendment. Nothing is adopted; the UNI1, UNI3, UNI4 and UNI5 choices are baselines for the learned stage.

## 5. Priors (written before any row)

- **F1.** G-U0, G-F0, G-F1, G-W1, G-D1 and G-V3 hold on all ten sets.
- **F2.** The choice's macro development ALL is at least 2.0 points above `base`'s (89.76).
- **F3.** At the choice MetaQA gains at least 8 points and WebQSP at least 2 points over `base`.
- **F4.** At the choice no set is more than 3.0 points below `base`.
- **F5.** The best of the four 2,100-node variants has a macro ALL at least 1.0 point above UNI3's chosen variant's (read from `outputs/uni3/choice.json`).
- **F6.** The better of `altx` and `rr60x` has a macro ALL of at least 92.0 and reaches 0.95 on at least five of the ten sets.
- **F7.** `rr3` does not have the largest macro ALL of the four 2,100-node variants.
- **F8.** `rr600` has a macro ALL at least that of `rr60`.

## 6. Rows

`screen --chunks 3` on the three development chunks of the ten sets, sharded by chunk position (MultiHop-RAG on the laptop; MAG last on the host: its PPR search costs about 20 s per question); then `read` per set and `choose`. The held-out run of the chosen variant, if not `base`, follows in an amendment declared after the choice. PL8 stays undeclared; no link is changed here.

## 7. Results

Read 06:26, after the development screens on all ten sets (MultiHop-RAG on the laptop), `read` per set and `choose` (`outputs/uni5/choice.json`, module sha256 prefix `7eec00bbf8284f29`). Development = three chunks of 128 questions per set (384; Prime 369). The held-out run was not made (7.6).

### 7.1 Gates

- **G-U0**, **G-F0** and **G-F1** hold on all ten sets: the three development chunks (positions 0, 1, 2) are in the gate files; every pool is non-empty; every count of golds in a pool is between 0 and the question's golds; A (the walk's order) has exactly the walk's pool in size and in golds, with no node twice, on every question; a fused pool has at most N nodes and at least min(N, the walk's nodes). On every question.
- **G-W1** holds on all ten sets: the walk-alone column recomputed here equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question; `base` is UNI1's macro 89.76 (and UNI3's and UNI4's `base` column, to the stored digits, on every set).
- **G-D1** holds on all ten sets: `zuni5.py screen` stops before its first chunk when an identity of `arm_fails` fails, and no gate file carries the verdict FAIL.
- **G-V3** holds on all ten sets: the development question ids of UNI5 and of UNI1 are equal (`choice.json`).
- **G-V4** holds: outside its docstrings the module has no string and no name that is a dataset's (the generator parses the module and checks).
- Questions whose PPR search stopped at the 40-million-entry cap (cut): 2Wiki 0, HotpotQA 0, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 2, Amazon 0.

### 7.2 Development: ALL and pool per variant (three development chunks of every set)

ALL in percent for `base` (the walk alone, recomputed), the change in points against `base` for the six fused variants; the last row is the macro mean over the ten sets.

| set | base | alt | rr60 | rr600 | rr3 | altx | rr60x |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 | +0.0 | +0.0 | +0.0 | +0.3 | +0.0 | +0.0 |
| HotpotQA | 97.9 | +0.0 | +0.0 | +0.0 | +0.8 | +0.0 | +0.0 |
| MetaQA | 81.5 | +8.3 | +8.6 | +7.8 | +6.8 | +10.2 | +9.1 |
| MultiHop-RAG | 100.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| MuSiQue | 78.6 | +1.3 | +1.6 | +1.3 | +3.1 | +1.6 | +1.6 |
| SQuAD | 99.5 | +0.0 | +0.0 | +0.0 | +0.3 | +0.0 | +0.0 |
| WebQSP | 87.0 | +2.9 | +2.6 | +2.6 | +2.6 | +4.2 | +4.4 |
| Prime | 85.6 | +2.2 | +2.4 | +2.4 | +2.2 | +3.0 | +3.3 |
| MAG | 90.9 | +3.4 | +3.4 | +3.4 | +3.6 | +3.6 | +3.6 |
| Amazon | 79.4 | +0.8 | +0.0 | +0.0 | +7.0 | +1.0 | +1.0 |
| **macro** | 89.76 | +1.88 | +1.86 | +1.75 | +2.66 | +2.36 | +2.30 |

Mean pool per question (nodes), same chunks:

| set | base | alt | rr60 | rr600 | rr3 | altx | rr60x |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 2,126 | 2,100 | 2,100 | 2,100 | 2,100 | 2,500 | 2,500 |
| HotpotQA | 2,122 | 2,100 | 2,100 | 2,100 | 2,100 | 2,500 | 2,500 |
| MetaQA | 2,124 | 2,100 | 2,100 | 2,100 | 2,100 | 2,500 | 2,500 |
| MultiHop-RAG | 608 | 608 | 608 | 608 | 609 | 608 | 608 |
| MuSiQue | 2,042 | 2,100 | 2,100 | 2,100 | 2,100 | 2,500 | 2,500 |
| SQuAD | 2,036 | 2,100 | 2,100 | 2,100 | 2,100 | 2,500 | 2,500 |
| WebQSP | 2,095 | 2,100 | 2,100 | 2,100 | 2,100 | 2,500 | 2,500 |
| Prime | 2,070 | 2,100 | 2,100 | 2,100 | 2,100 | 2,500 | 2,500 |
| MAG | 2,042 | 2,100 | 2,100 | 2,100 | 2,100 | 2,500 | 2,500 |
| Amazon | 2,065 | 2,095 | 2,095 | 2,095 | 2,097 | 2,494 | 2,494 |

The same ten sets at the size of 2,100 nodes, the fused pool of this page beside the other two pools of the series (changes in points of ALL against `base`; UNI3's `dA` is the PPR pool alone, UNI4's `fill` the walk's pool brought to 2,100 nodes by PPR extras):

| set | `alt` | `rr60` | `rr600` | `rr3` | UNI3 `dA` | UNI4 `fill` |
| --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | +0.0 | +0.0 | +0.0 | +0.3 | -0.3 | +0.0 |
| HotpotQA | +0.0 | +0.0 | +0.0 | +0.8 | -1.0 | +0.0 |
| MetaQA | +8.3 | +8.6 | +7.8 | +6.8 | +12.0 | +0.5 |
| MultiHop-RAG | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| MuSiQue | +1.3 | +1.6 | +1.3 | +3.1 | -7.6 | +0.3 |
| SQuAD | +0.0 | +0.0 | +0.0 | +0.3 | -0.3 | +0.0 |
| WebQSP | +2.9 | +2.6 | +2.6 | +2.6 | +2.9 | +0.5 |
| Prime | +2.2 | +2.4 | +2.4 | +2.2 | +2.7 | +1.1 |
| MAG | +3.4 | +3.4 | +3.4 | +3.6 | +2.1 | +0.5 |
| Amazon | +0.8 | +0.0 | +0.0 | +7.0 | -2.6 | +0.0 |
| **macro** | +1.88 | +1.86 | +1.75 | +2.66 | +0.79 | +0.29 |

Macro share of golds in the pool (gold level, beside question-level ALL) and macro mean pool:

| variant | macro ALL | macro share of golds in the pool | macro mean pool |
| --- | --- | --- | --- |
| `base` | 89.76 | 88.86 | 1,933 |
| `alt` | 91.65 | 91.84 | 1,950 |
| `rr60` | 91.62 | 91.62 | 1,950 |
| `rr600` | 91.52 | 91.39 | 1,950 |
| `rr3` | 92.43 | 91.59 | 1,951 |
| `altx` | 92.12 | 92.51 | 2,310 |
| `rr60x` | 92.07 | 92.39 | 2,310 |

### 7.3 The choice

| variant | eligible | macro ALL | macro nodes | largest set mean pool | lowest set ALL | sets at 0.95 |
| --- | --- | --- | --- | --- | --- | --- |
| `base` | yes | 89.76 | 1,933 | 2,126 | 78.6 | 4 |
| `alt` | yes | 91.65 | 1,950 | 2,100 | 79.9 | 4 |
| `rr60` | yes | 91.62 | 1,950 | 2,100 | 79.4 | 4 |
| `rr600` | yes | 91.52 | 1,950 | 2,100 | 79.4 | 4 |
| `rr3` | yes | 92.43 | 1,951 | 2,100 | 81.8 | 4 |
| `altx` | yes | 92.12 | 2,310 | 2,500 | 80.2 | 4 |
| `rr60x` | yes | 92.07 | 2,310 | 2,500 | 80.2 | 4 |

Eligible (mean pool at most 2,500 nodes on every set): `base`, `alt`, `rr60`, `rr600`, `rr3`, `altx`, `rr60x`; not eligible: none. The declared choice is `rr3`: macro development ALL 92.43 against 89.76 for `base` (+2.66 points), at 1,951 nodes on average against 1,933; sets at 0.95: 4 (`base`: 4).

Because the x variants hold 400 more nodes, the best of the four 2,100-node variants is read apart: `rr3`, macro ALL 92.43 (+2.66 points against `base`; UNI3's `dA`: 90.55).

### 7.4 Priors

| prior | called | the number |
| --- | --- | --- |
| F1 gates hold on all ten sets | held | section 7.1 |
| F2 the choice's macro development ALL is at least 2.0 points above `base`'s | held | `rr3`, +2.66 points |
| F3 at the choice MetaQA gains at least 8 points and WebQSP at least 2 | not held | MetaQA +6.8, WebQSP +2.6 points |
| F4 at the choice no set is more than 3.0 points below `base` | held | the lowest is MultiHop-RAG, +0.0 points |
| F5 the best of the four 2,100-node variants is at least 1.0 point above UNI3's chosen variant in macro ALL | held | `rr3` 92.43 against 90.55 (+1.87 points) |
| F6 the better of `altx` and `rr60x` has a macro ALL of at least 92.0 and reaches 0.95 on at least five sets | not held | `altx` 92.12, 4 sets; `rr60x` 92.07, 4 sets |
| F7 `rr3` does not have the largest macro ALL of the four 2,100-node variants | not held | the largest is `rr3` (92.43) |
| F8 `rr600` has a macro ALL at least that of `rr60` | not held | 91.52 against 91.62 |

Of the eight priors, 4 held and 4 did not.

### 7.5 Reading

At the choice (`rr3`) 9 sets gain over the walk's pool (Amazon +7.0, MetaQA +6.8, MAG +3.6, MuSiQue +3.1, WebQSP +2.6, Prime +2.2, HotpotQA +0.8, 2Wiki +0.3, SQuAD +0.3), 0 are below it and 1 is level (MultiHop-RAG).

At 2,100 nodes the fused pool of the best variant reads 92.43 macro ALL; UNI3's PPR pool alone reads 90.55 and UNI4's `fill` 90.05 on the same chunks; the walk alone reads 89.76 at 1,933 nodes. The dense list as a third voter (`rr3`) reads +0.81 points against the two-list fusion `rr60` at the same size. UNI6 reads the cost curve of the three-list fusion and four variations of it.

### 7.6 Held-out

The held-out run of the chosen variant is not made on this page. UNI6 (declared 05:49, before any row of it) fuses the same lists at several sizes and constants, and its own page (section 4) puts a held-out run after its own choice; this page's choice is a development number until a held-out run reads it.

Nothing is adopted. No held-out number of a fused pool is claimed on this page.
