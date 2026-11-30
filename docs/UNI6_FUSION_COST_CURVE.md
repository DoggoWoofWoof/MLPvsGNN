# UNI6: the fusion of three orders, its cost curve over the pool size and four variations, one function for all ten datasets

Declared 29 Nov 2026 05:49 IST, before any question-level number of these pools. Development on the three screen chunks of every set (the chunks of UNI1 to UNI5), then, only if a variant is chosen, one read on the others in an amendment; nothing is adopted. Module: `outputs/mp_unified/zuni6.py` (new; sha256 prefix `7f5d82501aca7ab5`; self-test PASS on the laptop before any row; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py` and `zuni4.py` and edits none of them.

## 1. Why

The user's ruling of 29 Nov is that parameter-free work is exhausted before the learned walk, pool and ranking stage, and that nothing is a rule for one dataset. UNI5 (declared 05:35) spent one budget on the walk's order and the PPR order, with the dense list as a third voter in `rr3`. This page is declared after nine of ten development reads of UNI5 were seen (MAG pending; no choice written; UNI3's and UNI4's choices not written either). On those nine sets the macro development ALL is 89.64 for the walk alone and 91.35 (`alt`), 91.33 (`rr60`), 91.21 (`rr600`), 92.19 (`rr3`), 91.85 (`altx`, 2,500 nodes) and 91.79 (`rr60x`, 2,500 nodes) for the fused pools; no fused pool is below the walk on any of the nine sets; `rr3` gains over `rr60` on Amazon (+7.0 against 0.0), MuSiQue (+3.1 against +1.6) and HotpotQA (+0.8 against 0.0) and gains less than `rr60` on MetaQA (+6.8 against +8.6). So the dense list as a third voter is worth more than 400 extra nodes of the two-list fusion, and the pool size, the fusion constant and the third voter's weight are the free choices left in the function. This page reads them: the three-list fusion at the ceiling of 2,500 nodes and at five other sizes (the bound and the cost the user asked for on 26 Nov: the question-level ALL a node budget buys), the constant k at 20 and 600, the dense list counted twice, and a fourth list (the same PPR walk with alpha 0.05). The priors in section 5 are written before any question-level ALL of these pools exists.

## 2. What runs

**The lists** (the same as UNI5's, each cut to its first 5,000 nodes). A, the walk's order: the dense top 200 in dense rank, then the nodes of the three-hop budget-following expansion of UNI1's `bfh3fu` in descending cosine to the question; its set is exactly the walk's pool, checked per question against the engine's own count (G-F0). B, the PPR order: UNI3's `dA` (a truncated personalised PageRank from the five dense seeds, uniform, three steps, alpha 0.15, over the structural and ner stores; 40-million-entry cap per step; ties to the lower node id). C, the dense list. D, the same walk's mass weighted with alpha 0.05 (UNI3's `dD` order).

**The fusion.** Reciprocal rank fusion: score(v) = sum over the fused lists of 1 / (k + rank), rank from 1, absent = 0, a list named twice counts twice; the best N nodes, ties to the lower node id; when the lists hold fewer than N distinct nodes the pool is all of them. `rr3` of UNI5 is `r3` at N = 2,100 and k = 60.

| variant | lists | k | N |
| --- | --- | --- | --- |
| `base` | the walk alone (A), recomputed here (gate G-W1) | | its own |
| `r3x` | A, B, C | 60 | 2,500 |
| `r3k20` | A, B, C | 20 | 2,500 |
| `r3k600` | A, B, C | 600 | 2,500 |
| `r4c` | A, B, C, C | 60 | 2,500 |
| `r4d` | A, B, C, D | 60 | 2,500 |
| `r3n1000` | A, B, C | 60 | 1,000 |
| `r3n1500` | A, B, C | 60 | 1,500 |
| `r3n3500` | A, B, C | 60 | 3,500 |
| `r3n5000` | A, B, C | 60 | 5,000 |

The 3,500 and 5,000 pools are the cost curve's upper end and are never eligible (section 4). Per chunk of 128 questions the golds in each pool and the pool size per question are written. Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order. After the choice the chosen variant alone, with the walk beside it, is run on every other chunk (`--only VARIANT --chunks 0`) in an amendment declared after the choice.

## 3. Gates

- **G-U0.** The golds in a pool are between 0 and the question's golds and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, and no node is in it twice, on every question.
- **G-F1.** A fused pool has at most N nodes and at least min(N, the walk's nodes), on every question.
- **G-W1.** The walk-alone column recomputed here equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question of every set.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions of this page are exactly UNI1's (same question ids) on every set; `choose` stops when they differ or when G-W1 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over the ten variants (`base` first): eligible = mean pool at most 2,500 nodes on every set; among the eligible the largest macro mean of ALL over the ten sets; ties to the smaller macro mean pool, then to the earlier variant in the table. Written to `outputs/uni6/choice.json` before any held-out chunk is run. If `base` is chosen, nothing is run further.

**Read.** Per set: ALL and mean pool of every variant on the development part, beside `base`, as differences, and beside UNI5's variants (read from `outputs/uni5`; a reference, not a gate); the cost curve (macro ALL and macro nodes at N = 1,000, 1,500, 2,100 (UNI5's `rr3`), 2,500, 3,500, 5,000, and the macro gain per extra node between neighbours); the number of sets at 0.95 within 2,500 nodes at the choice; the gold-level share beside ALL. If a variant is chosen: its held-out and whole-split figures per set, with the call of the 1.0-point line (`zdrp2.gain_call`, 2,000 bootstrap resamples, seed 20261128, paired on questions) against `base`, in an amendment. Nothing is adopted; the UNI1, UNI3, UNI4, UNI5 and UNI6 choices are baselines for the learned stage.

## 5. Priors (written before any row)

- **K1.** G-U0, G-F0, G-F1, G-W1, G-D1 and G-V3 hold on all ten sets.
- **K2.** The choice's macro development ALL is at least 1.0 point above UNI5's `rr3` (read from `outputs/uni5/read_*.json`, the same ten sets).
- **K3.** The choice reaches 0.95 on at least five of the ten sets (`base`: four).
- **K4.** The macro ALL rises with N through `r3n1000` < `r3n1500` < UNI5's `rr3` < `r3x` < `r3n3500` < `r3n5000`, and `r3n5000` is at least 2.0 points above `r3x`.
- **K5.** `r3x` has a higher macro ALL than `r3k20` and than `r3k600` (k = 60 is the best of the three).
- **K6.** `r4c` (the dense list twice) has a higher macro ALL than `r3x`.
- **K7.** `r4d` (a fourth, correlated list) is within 0.3 points of `r3x` in macro ALL.
- **K8.** At the choice MetaQA gains at least 10 points and WebQSP at least 4 points over `base`.

## 6. Rows

`screen --chunks 3` on the three development chunks of the ten sets, sharded by chunk position (MultiHop-RAG on the laptop; MAG last on the host); then `read` per set and `choose`. The ten variants share one walk and one PPR search per question, so the cost of ten is about the cost of one. The held-out run of the chosen variant, if not `base`, follows in an amendment declared after the choice. PL8 stays undeclared; no link is changed here.

## 7. Results

Read 30 Nov 2026 09:06 IST, after the development screens on all ten sets (MultiHop-RAG on the laptop), `read` per set and `choose` (`outputs/uni6/choice.json`, module sha256 prefix `7f5d82501aca7ab5`). Development = three chunks of 128 questions per set (384; Prime 369). The held-out run was not made (7.6).

### 7.1 Gates

- **G-U0**, **G-F0** and **G-F1** hold on all ten sets: the three development chunks (positions 0, 1, 2) are in the gate files; every pool is non-empty; every count of golds in a pool is between 0 and the question's golds; A (the walk's order) has exactly the walk's pool in size and in golds, with no node twice, on every question; a fused pool has at most N nodes and at least min(N, the walk's nodes). On every question.
- **G-W1** holds on all ten sets: the walk-alone column recomputed here equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question; `base` is UNI1's macro 89.76 (and UNI5's `base` column, to the stored digits, on every set).
- **G-D1** holds on all ten sets: `zuni6.py screen` stops before its first chunk when an identity of `arm_fails` fails, and no gate file carries the verdict FAIL.
- **G-V3** holds on all ten sets: the development question ids of UNI6 and of UNI1 are equal (`choice.json`).
- **G-V4** holds: outside its docstrings the module has no string and no name that is a dataset's (the generator parses the module and checks).
- Questions whose PPR search stopped at the 40-million-entry cap (cut): 2Wiki 0, HotpotQA 0, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 2, Amazon 0.

### 7.2 Development: ALL and pool per variant (three development chunks of every set)

ALL in percent for `base` (the walk alone, recomputed), the change in points against `base` for the nine fused variants; the last row is the macro mean over the ten sets.

| set | base | r3x | r3k20 | r3k600 | r4c | r4d | r3n1000 | r3n1500 | r3n3500 | r3n5000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 | +0.3 | +0.3 | +0.3 | +0.5 | +0.3 | +0.3 | +0.3 | +0.5 | +1.0 |
| HotpotQA | 97.9 | +0.8 | +0.8 | +0.8 | +0.8 | +0.8 | +0.3 | +0.5 | +1.0 | +1.0 |
| MetaQA | 81.5 | +8.1 | +8.1 | +7.8 | +8.1 | +9.9 | +0.0 | +4.7 | +11.7 | +15.4 |
| MultiHop-RAG | 100.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| MuSiQue | 78.6 | +3.9 | +3.9 | +3.9 | +3.9 | +3.6 | -5.2 | +0.3 | +6.2 | +8.9 |
| SQuAD | 99.5 | +0.3 | +0.3 | +0.3 | +0.3 | +0.0 | +0.0 | +0.0 | +0.3 | +0.3 |
| WebQSP | 87.0 | +2.9 | +2.9 | +2.9 | +2.9 | +4.2 | -6.0 | -0.3 | +5.2 | +8.1 |
| Prime | 85.6 | +3.3 | +3.0 | +3.3 | +2.7 | +3.8 | -3.0 | +0.3 | +5.1 | +6.5 |
| MAG | 90.9 | +4.2 | +4.2 | +4.2 | +4.2 | +4.2 | -1.0 | +1.8 | +5.2 | +6.0 |
| Amazon | 79.4 | +8.3 | +8.3 | +8.1 | +8.3 | +7.0 | +0.3 | +4.7 | +8.9 | +9.6 |
| **macro** | 89.76 | +3.19 | +3.16 | +3.14 | +3.16 | +3.37 | -1.44 | +1.23 | +4.42 | +5.68 |

Mean pool per question (nodes), same chunks:

| set | base | r3x | r3k20 | r3k600 | r4c | r4d | r3n1000 | r3n1500 | r3n3500 | r3n5000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 2,126 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 1,000 | 1,500 | 3,500 | 5,000 |
| HotpotQA | 2,122 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 1,000 | 1,500 | 3,500 | 5,000 |
| MetaQA | 2,124 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 1,000 | 1,500 | 3,500 | 4,997 |
| MultiHop-RAG | 608 | 609 | 609 | 609 | 609 | 609 | 609 | 609 | 609 | 609 |
| MuSiQue | 2,042 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 1,000 | 1,500 | 3,500 | 5,000 |
| SQuAD | 2,036 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 1,000 | 1,500 | 3,500 | 5,000 |
| WebQSP | 2,095 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 1,000 | 1,500 | 3,500 | 5,000 |
| Prime | 2,070 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 1,000 | 1,500 | 3,499 | 4,994 |
| MAG | 2,042 | 2,500 | 2,500 | 2,500 | 2,500 | 2,500 | 1,000 | 1,500 | 3,500 | 5,000 |
| Amazon | 2,065 | 2,496 | 2,496 | 2,496 | 2,496 | 2,496 | 1,000 | 1,499 | 3,494 | 4,990 |

Macro share of golds in the pool (gold level, beside question-level ALL) and macro mean pool:

| variant | macro ALL | macro share of golds in the pool | macro mean pool |
| --- | --- | --- | --- |
| `base` | 89.76 | 88.86 | 1,933 |
| `r3x` | 92.95 | 92.47 | 2,311 |
| `r3k20` | 92.92 | 92.46 | 2,311 |
| `r3k600` | 92.90 | 92.29 | 2,311 |
| `r4c` | 92.92 | 92.40 | 2,311 |
| `r4d` | 93.14 | 93.12 | 2,311 |
| `r3n1000` | 88.32 | 86.95 | 961 |
| `r3n1500` | 90.99 | 89.86 | 1,411 |
| `r3n3500` | 94.18 | 93.98 | 3,210 |
| `r3n5000` | 95.44 | 95.27 | 4,559 |

### 7.3 The cost curve

The three-list fusion (A, B, C; k = 60) at six sizes, with UNI5's `rr3` (2,100 nodes) read from `outputs/uni5` on the same chunks; the last column is the macro gain per 100 extra nodes of macro mean pool against the previous size.

| N | variant | eligible | macro ALL | macro mean pool | points per 100 extra nodes (previous size) |
| --- | --- | --- | --- | --- | --- |
| 1,000 | `r3n1000` | yes | 88.32 | 961 |  |
| 1,500 | `r3n1500` | yes | 90.99 | 1,411 | +0.59 |
| 2,100 | UNI5 `rr3` | yes | 92.43 | 1,951 | +0.27 |
| 2,500 | `r3x` | yes | 92.95 | 2,311 | +0.15 |
| 3,500 | `r3n3500` | no | 94.18 | 3,210 | +0.14 |
| 5,000 | `r3n5000` | no | 95.44 | 4,559 | +0.09 |

### 7.4 The choice

| variant | eligible | macro ALL | macro nodes | largest set mean pool | lowest set ALL | sets at 0.95 |
| --- | --- | --- | --- | --- | --- | --- |
| `base` | yes | 89.76 | 1,933 | 2,126 | 78.6 | 4 |
| `r3x` | yes | 92.95 | 2,311 | 2,500 | 82.6 | 5 |
| `r3k20` | yes | 92.92 | 2,311 | 2,500 | 82.6 | 5 |
| `r3k600` | yes | 92.90 | 2,311 | 2,500 | 82.6 | 5 |
| `r4c` | yes | 92.92 | 2,311 | 2,500 | 82.6 | 5 |
| `r4d` | yes | 93.14 | 2,311 | 2,500 | 82.3 | 5 |
| `r3n1000` | yes | 88.32 | 961 | 1,000 | 73.4 | 4 |
| `r3n1500` | yes | 90.99 | 1,411 | 1,500 | 78.9 | 4 |
| `r3n3500` | no | 94.18 | 3,210 | 3,500 | 84.9 | 5 |
| `r3n5000` | no | 95.44 | 4,559 | 5,000 | 87.5 | 7 |

Eligible (mean pool at most 2,500 nodes on every set): `base`, `r3x`, `r3k20`, `r3k600`, `r4c`, `r4d`, `r3n1000`, `r3n1500`; not eligible: `r3n3500`, `r3n5000`. The declared choice is `r4d`: macro development ALL 93.14 against 89.76 for `base` (+3.37 points), at 2,311 nodes on average against 1,933; sets at 0.95: 5 (`base`: 4). UNI5's `rr3` reads 92.43 at 1,951 nodes on the same chunks.

### 7.5 Priors

| prior | called | the number |
| --- | --- | --- |
| K1 gates hold on all ten sets | held | section 7.1 |
| K2 the choice's macro development ALL is at least 1.0 point above UNI5's `rr3` | not held | `r4d` 93.14 against 92.43 (+0.71 points) |
| K3 the choice reaches 0.95 on at least five of the ten sets (`base`: four) | held | 5 sets (`base`: 4) |
| K4 the macro ALL rises with N through `r3n1000` < `r3n1500` < UNI5's `rr3` < `r3x` < `r3n3500` < `r3n5000`, and `r3n5000` is at least 2.0 points above `r3x` | held | 88.32 < 90.99 < 92.43 < 92.95 < 94.18 < 95.44 (monotone: True); `r3n5000` against `r3x` +2.49 points |
| K5 `r3x` has a higher macro ALL than `r3k20` and than `r3k600` | held | `r3x` 92.95, `r3k20` 92.92, `r3k600` 92.90 |
| K6 `r4c` has a higher macro ALL than `r3x` | not held | 92.92 against 92.95 (-0.03 points) |
| K7 `r4d` is within 0.3 points of `r3x` in macro ALL | held | 93.14 against 92.95 (+0.18 points) |
| K8 at the choice MetaQA gains at least 10 points and WebQSP at least 4 | not held | MetaQA +9.9, WebQSP +4.2 points |

Of the eight priors, 5 held and 3 did not.

### 7.6 Reading

At the choice (`r4d`) 8 sets gain over the walk's pool (MetaQA +9.9, Amazon +7.0, WebQSP +4.2, MAG +4.2, Prime +3.8, MuSiQue +3.6, HotpotQA +0.8, 2Wiki +0.3), 0 are below it and 2 are level (MultiHop-RAG, SQuAD).

Sets below 0.95 at the choice: MetaQA 91.4 at 2,500 nodes, MuSiQue 82.3 at 2,500 nodes, WebQSP 91.1 at 2,500 nodes, Prime 89.4 at 2,500 nodes, Amazon 86.5 at 2,496 nodes.

Section 4 puts the held-out run of the chosen variant (`r4d`, with the walk beside it, on every chunk outside the development ones) in an amendment declared after this choice; until it is read the numbers above are development numbers.

Nothing is adopted. No held-out number of a fused pool is claimed on this page.

## 8. Amendment 1 (30 Nov 2026 09:07 IST, declared after the choice of section 7 and before any held-out chunk): the held-out run of `r4d`

Section 4 puts the held-out run of the chosen variant in an amendment declared after the choice; this is it. The module is unchanged (sha256 prefix `7f5d82501aca7ab5`), and so are the variant, the lists, the constants and the gates.

**Rows.** `zuni6.py screen --only r4d --chunks 0` on every set: every chunk outside the development positions 0, 1, 2, the walk alone (`base`) beside `r4d`, sharded by chunk position (on the host: 2Wiki six shards, HotpotQA three, MAG three, SQuAD two, MetaQA, MuSiQue, WebQSP, Prime and Amazon one each; MultiHop-RAG on the laptop). The chunk files go to `outputs/uni6/<set>/scr_r4d_c*.npz`, the gate files to `gate_r4d_*.json`.

**Gates.** G-U0, G-F0 and G-F1 on every held-out chunk (the screen stops at the first failure); G-W1 on every held-out question (the walk-alone column against UNI1's recorded whole-split `bfh3fu`).

**Read.** Per set: ALL and mean pool of `base` and `r4d` on the held-out questions and on the whole split (development + held-out), and the paired difference `r4d` minus `base` on the held-out questions with its interval (paired bootstrap over questions, the formula of `zpl2g.paired`, 2,000 resamples, seed 20261128) and the call of the 1.0-point line (`zdrp2.gain_call`: ABOVE when the lower end is above +1.0 point, BELOW when the upper end is below -1.0 point, else LEVEL). Over the ten sets: the macro held-out ALL of both, the number of sets at 0.95 on the whole split. Nothing is adopted.

**Priors (written before any held-out row of `r4d`).**

- **B1.** G-U0, G-F0, G-F1 and G-W1 hold on every held-out chunk of the ten sets.
- **B2.** The held-out macro ALL of `r4d` is at least 2.5 points above `base`'s held-out macro ALL (development: +3.37).
- **B3.** The held-out macro ALL of `r4d` is within 1.0 point of its development macro ALL (93.14).
- **B4.** On the whole split `r4d` reaches 0.95 on at least five of the ten sets (development: five).
- **B5.** The call is ABOVE on at least four sets and BELOW on none.

## 9. Amendment 2 (30 Nov 2026 11:27 IST, implementation only, before the held-out streams restarted after the relay breaks)

Relay breaks at 10:51 and 11:19 ended the `rx exec` streams. Some host processes ran on and others stopped, and the wrapper's retries started second copies beside the survivors. At 11:25 the second copies were stopped (each pid checked against its command line), along with every UNI7 process.

The held-out streams that stopped are started again as detached jobs (`rx run`) through `outputs/mp_unified/zfastx.py run` (5811c36c). It swaps `zuni3.expand` and `zuni3.scores` for versions that give the same result bit for bit; UNI7's Amendment 1 lists the checks. The first 24 calls of every stream are compared with `zuni3`'s own and stop on a difference. Chunks already written are skipped, and the module, the variant, the gates and the read are unchanged. The streams still running under `zuni3`'s own functions finish as they are.

Before the read, every set's gate files are checked against its chunk files: one gate entry for every chunk file, and every position done. Two processes wrote some of these files at once, so a chunk whose entry is missing is computed again.

## 10. Results of Amendment 1 (read 30 Nov 2026 15:54 IST)

Every held-out chunk of the ten sets was run (module sha256 prefix `7f5d82501aca7ab5`; MultiHop-RAG on the laptop), then `read` per set. Held-out = every chunk at a position after 0, 1, 2. The interval is the paired bootstrap over held-out questions of section 8 (the resampling of `zpl2g.paired`, 2,000 resamples, a generator seeded 20261128 for each set); the call is the 1.0-point line of `zdrp2.gain_call`.

### 10.1 Gates

- **G-U0**, **G-F0** and **G-F1** hold on every held-out chunk of the ten sets: every held-out position is in the gate files (2Wiki 96, HotpotQA 55, MetaQA 74, MultiHop-RAG 6, MuSiQue 16, SQuAD 90, WebQSP 9, Prime 19, MAG 18, Amazon 10 chunks), and no chunk entry carries a failure.
- **G-W1** holds on every question of the ten sets (development and held-out): the walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes), and the held-out ALL of `base` equals UNI1's held-out figure (section 10 of UNI1) on every set.
- Held-out questions whose PPR search stopped at the 40-million-entry cap: 2Wiki 0, HotpotQA 0, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 3, Amazon 0.

### 10.2 Held-out and whole split per set

ALL in percent; difference = `r4d` minus `base` on the held-out questions, in points, with its 95 percent interval; mean pool in nodes.

| set | held-out questions | `base` | `r4d` | difference | interval | call | `base` nodes | `r4d` nodes | `r4d` development | whole split `base` | whole split `r4d` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 12,192 | 96.0 | 96.1 | +0.1 | [+0.0, +0.3] | LEVEL | 2,127 | 2,500 | 97.4 | 96.0 | 96.2 |
| HotpotQA | 7,021 | 98.5 | 98.8 | +0.3 | [+0.1, +0.4] | LEVEL | 2,125 | 2,500 | 98.7 | 98.5 | 98.8 |
| MetaQA | 9,401 | 81.6 | 92.2 | +10.6 | [+10.1, +11.3] | ABOVE | 2,126 | 2,500 | 91.4 | 81.6 | 92.2 |
| MultiHop-RAG | 746 | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] | LEVEL | 608 | 609 | 100.0 | 100.0 | 100.0 |
| MuSiQue | 2,033 | 83.1 | 85.9 | +2.8 | [+2.1, +3.6] | ABOVE | 2,046 | 2,500 | 82.3 | 82.4 | 85.3 |
| SQuAD | 11,489 | 99.5 | 99.6 | +0.2 | [+0.1, +0.2] | LEVEL | 2,028 | 2,497 | 99.5 | 99.5 | 99.6 |
| WebQSP | 1,119 | 85.8 | 89.7 | +3.9 | [+2.6, +5.3] | ABOVE | 2,099 | 2,500 | 91.1 | 86.1 | 90.1 |
| Prime | 2,432 | 83.7 | 86.8 | +3.1 | [+2.3, +3.9] | ABOVE | 2,070 | 2,499 | 89.4 | 83.9 | 87.1 |
| MAG | 2,281 | 90.2 | 95.9 | +5.7 | [+4.8, +6.8] | ABOVE | 2,040 | 2,500 | 95.1 | 90.3 | 95.8 |
| Amazon | 1,258 | 75.6 | 83.3 | +7.7 | [+6.2, +9.3] | ABOVE | 2,070 | 2,500 | 86.5 | 76.5 | 84.0 |
| **macro** | | 89.38 | 92.83 | +3.45 | | | 1,934 | 2,310 | 93.14 | 89.47 | 92.90 |

Sets at 0.95 with `r4d`: on the whole split 5 (2Wiki, HotpotQA, MultiHop-RAG, SQuAD, MAG); on the held-out questions 5 (2Wiki, HotpotQA, MultiHop-RAG, SQuAD, MAG). With `base` on the whole split: 4 (2Wiki, HotpotQA, MultiHop-RAG, SQuAD).

Development against held-out for `r4d`, in points (held-out minus development): 2Wiki -1.3, HotpotQA +0.1, MetaQA +0.8, MultiHop-RAG +0.0, MuSiQue +3.6, SQuAD +0.1, WebQSP -1.4, Prime -2.7, MAG +0.9, Amazon -3.2; more than 1.5 points apart on 3 sets (MuSiQue, Prime, Amazon).

### 10.3 Priors

| prior | called | the number |
| --- | --- | --- |
| B1 gates hold on every held-out chunk of the ten sets | held | section 10.1 |
| B2 held-out macro of `r4d` at least 2.5 points above `base`'s | held | 92.83 against 89.38 (+3.45 points) |
| B3 held-out macro of `r4d` within 1.0 point of its development macro (93.14) | held | 92.83 (-0.31 points) |
| B4 on the whole split `r4d` reaches 0.95 on at least five sets | held | 5 sets |
| B5 the call is ABOVE on at least four sets and BELOW on none | held | ABOVE on 6 (MetaQA, MuSiQue, WebQSP, Prime, MAG, Amazon), LEVEL on 4, BELOW on 0 |

Of the five priors, 5 held and 0 did not.

### 10.4 Reading

- **The development choice carries to the held-out questions.** `r4d`'s held-out macro ALL is 92.83, 0.31 points below its development macro (93.14) and 3.45 points above the walk alone (89.38). The call is ABOVE on six sets and BELOW on none. The pools are the same size as on development (2,310 nodes on average).
- **Five sets reach 0.95 on the whole split:** 2Wiki, HotpotQA, MultiHop-RAG, SQuAD and MAG. Five stay below: MetaQA 92.2, WebQSP 90.1, Prime 87.1, MuSiQue 85.3 and Amazon 84.0. These five are the sets where LNK1 found the misses CROWDED (MuSiQue, WebQSP, Prime, Amazon) or ORDER (MetaQA).
- **Three chunks of development are a noisy read on the small sets.** Development and held-out differ by more than 1.5 points on MuSiQue (+3.6), Prime (−2.7) and Amazon (−3.2), as UNI1 section 10 found for `bfh3fu`. A per-set development difference of 2 points or so on these sets is within that noise. The macro over ten sets moved by 0.31 points.
- These held-out files are the `r4d` side of the paired reads of UNI7 Amendment 2 (`fm50`) and UNI9 Amendment 1 (`qrank`).
