# UNI4: the walk's pool joined with PPR extras, one function for all ten datasets

Declared 29 Nov 2026 05:19 IST, before any question-level number of a joined pool. Development on the three screen chunks of every set (the chunks of UNI1, UNI2 and UNI3), then, only if a joined variant is chosen, one read on the others in an amendment; nothing is adopted. Module: `outputs/mp_unified/zuni4.py` (new; sha256 prefix `5da5931f8b0be9b0`; self-test PASS on the laptop before any row; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py` and `zuni3.py` and edits none of them.

## 1. Why

The user's ruling of 29 Nov is that parameter-free work is exhausted before the learned walk, pool and ranking stage, and that nothing is a rule for one dataset. UNI1 gave the universal walk (`bfh3fu`, development macro ALL 89.76 at 1,933 nodes), UNI2 found no row rule that improves it, and UNI3 (declared 04:49, development reads in progress) puts pools from a personalised PageRank beside it. This page is declared after nine of UNI3's ten development reads were seen (MAG pending, no choice written): on those nine sets the PPR pools and the walk's pool win on different graphs (the PPR variants gain on MetaQA, Prime and WebQSP and lose on MuSiQue, Amazon and HotpotQA). That complementarity is this page's reason, and the priors in section 5 are written before any question-level ALL of a joined pool exists.

A union cannot lose a gold that the walk's pool holds, so the question is a price: how many gold-complete questions a node budget buys when the extras come from the PPR order, as one function on all ten sets. The sizes (100, 200, 350, 700, 2,000 extras and a fill to 2,100) trace the cost curve the user asked for on 26 Nov (the bound and the cost of each extra node), and 2,000 extras is the upper reference (the walk's pool and the PPR top 2,000 together), not a candidate within 2,500 nodes.

## 2. What runs

**The walk's pool** is UNI1's `bfh3fu` (`dense_top200+FULL:h3_bf_v2000~cs-fu`): the dense top 200 and the three-hop budget-following expansion over the structural and ner stores, no knn, no SPLADE. It is not built as a set here: the engine's own grading (`zpl3g.grade3`) says how many of any list of nodes are in the pool and how large the pool is, and the union follows by counting (golds of the union = golds in the walk's pool + golds in the extras - golds in both; nodes = pool + extras - the extras already in the pool).

**The extras** are the first nodes of UNI3's `dA` order: a truncated personalised PageRank from the five dense seeds (uniform), three steps, alpha 0.15, over the same stores (the 40-million-entry cap per step of UNI3 and GST1; ties to the lower node id).

| variant | extras |
| --- | --- |
| `base` | none: the walk alone, recomputed here (gate G-W1) |
| `h100` | the first 100 nodes of the PPR order |
| `h200` | the first 200 |
| `h350` | the first 350 |
| `h700` | the first 700 |
| `h2000` | the first 2,000 |
| `fill` | the fewest first nodes that bring the pool to 2,100 distinct nodes (none when the walk holds 2,100 already; every scored node when fewer exist) |

Per chunk of 128 questions the golds in each pool and the pool size per question are written. Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order. After the choice (section 4) the chosen variant alone, with the walk beside it, is run on every other chunk (`--only VARIANT --chunks 0`) in an amendment declared after the choice.

## 3. Gates

- **G-U0.** The golds in a pool are between 0 and the question's golds and every pool is non-empty, on every chunk and variant.
- **G-H1.** A joined pool holds at least the walk's golds and nodes and at most the walk's nodes plus its M; the fixed-M variants do not decrease with M in golds or nodes; `fill` has at most max(walk, 2,100) nodes. On every question.
- **G-W1.** The walk-alone column recomputed here equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question of every set.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions of this page are exactly UNI1's (same question ids) on every set; `choose` stops when they differ or when G-W1 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over the seven variants (`base` first): eligible = mean pool at most 2,500 nodes on every set; among the eligible the largest macro mean of ALL over the ten sets; ties to the smaller macro mean pool, then to the earlier variant in the table. Written to `outputs/uni4/choice.json` before any held-out chunk is run. If `base` is chosen, nothing is run further.

**Read.** Per set: ALL and mean pool of every variant on the development part, beside `base`, as differences; the cost curve (macro ALL and macro nodes per variant); the number of sets at 0.95 within 2,500 nodes; the gold-level share beside ALL; UNI3's choice (read from `outputs/uni3/choice.json`) beside this page's, as a reference and not as a gate. If a joined variant is chosen: its held-out and whole-split figures per set, with the call of the 1.0-point line (`zdrp2.gain_call`, 2,000 bootstrap resamples, seed 20261128, paired on questions) against `base`, in an amendment. Nothing is adopted; the UNI1, UNI3 and UNI4 choices are baselines for the learned stage.

## 5. Priors (written before any row)

- **H1.** G-U0, G-H1, G-W1, G-D1 and G-V3 hold on all ten sets.
- **H2.** The choice is `h350` or `fill` (the larger eligible pools hold more).
- **H3.** The choice's macro development ALL is at least 2.0 points above `base`'s (89.76).
- **H4.** MetaQA's development ALL gains at least 5 points at the choice.
- **H5.** WebQSP's gains at least 2 points at the choice.
- **H6.** `h2000` has a macro ALL at least 5 points above `base`'s and a mean pool above 2,500 on at least eight sets (the upper reference is not a candidate).
- **H7.** Diminishing returns: the macro gain per extra node from `h100` to `h200` is at least that from `h200` to `h350`.
- **H8.** At the choice at least five of the ten sets reach 0.95 on development (`base`: four).

## 6. Rows

`screen --chunks 3` on the three development chunks of the ten sets, sharded by chunk position (MultiHop-RAG on the laptop; on the host the long-row graphs cost the most: about 20 s per question on MAG for the PPR search of UNI3); then `read` per set and `choose`. The held-out run of the chosen variant, if not `base`, follows in an amendment declared after the choice. PL8 stays undeclared; no link is changed here.

## 7. Results

Read 06:21, after the development screens on all ten sets (MultiHop-RAG on the laptop), `read` per set and `choose` (`outputs/uni4/choice.json`, module sha256 prefix `5da5931f8b0be9b0`). Development = three chunks of 128 questions per set (384; Prime 369). The held-out run was not made (7.5).

### 7.1 Gates

- **G-U0** and **G-H1** hold on all ten sets: the three development chunks (positions 0, 1, 2) are in the gate files; every pool is non-empty; every count of golds in a pool is between 0 and the question's golds; a joined pool holds at least the walk's golds and nodes and at most the walk's nodes plus its M; the fixed-M variants do not decrease with M; `fill` has at most max(walk, 2,100) nodes. On every question.
- **G-W1** holds on all ten sets: the walk-alone column recomputed here equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question (`read_*.json` records the number of questions compared; `choice.json` the verdict per set); `base` is UNI1's macro 89.76.
- **G-D1** holds on all ten sets: `zuni4.py screen` stops before its first chunk when an identity of `arm_fails` fails, and no gate file carries the verdict FAIL.
- **G-V3** holds on all ten sets: the development question ids of UNI4 and of UNI1 are equal (`choice.json`).
- **G-V4** holds: outside its docstrings the module has no string and no name that is a dataset's (the generator parses the module and checks).
- Questions whose PPR search stopped at the 40-million-entry cap (cut): 2Wiki 0, HotpotQA 0, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 2, Amazon 0.

### 7.2 Development: ALL and pool per variant (three development chunks of every set)

ALL in percent for `base` (the walk alone, recomputed), the change in points against `base` for the six joined variants; the last row is the macro mean over the ten sets.

| set | base | h100 | h200 | h350 | h700 | h2000 | fill |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 | +0.0 | +0.0 | +0.0 | +0.0 | +0.3 | +0.0 |
| HotpotQA | 97.9 | +0.0 | +0.0 | +0.0 | +0.0 | +0.3 | +0.0 |
| MetaQA | 81.5 | +0.3 | +2.1 | +4.2 | +6.8 | +12.2 | +0.5 |
| MultiHop-RAG | 100.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| MuSiQue | 78.6 | +0.0 | +0.0 | +0.3 | +1.3 | +2.6 | +0.3 |
| SQuAD | 99.5 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| WebQSP | 87.0 | +0.0 | +0.3 | +0.3 | +1.6 | +5.7 | +0.5 |
| Prime | 85.6 | +0.3 | +1.1 | +1.6 | +2.4 | +4.6 | +1.1 |
| MAG | 90.9 | +0.5 | +0.5 | +1.0 | +2.6 | +4.4 | +0.5 |
| Amazon | 79.4 | +0.0 | +0.0 | +0.0 | +0.0 | +1.8 | +0.0 |
| **macro** | 89.76 | +0.11 | +0.39 | +0.74 | +1.47 | +3.20 | +0.29 |

Mean pool per question (nodes), same chunks:

| set | base | h100 | h200 | h350 | h700 | h2000 | fill |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 2,126 | 2,129 | 2,153 | 2,217 | 2,410 | 3,352 | 2,134 |
| HotpotQA | 2,122 | 2,125 | 2,140 | 2,185 | 2,339 | 3,228 | 2,132 |
| MetaQA | 2,124 | 2,127 | 2,141 | 2,182 | 2,341 | 3,187 | 2,128 |
| MultiHop-RAG | 608 | 608 | 608 | 608 | 608 | 608 | 608 |
| MuSiQue | 2,042 | 2,043 | 2,049 | 2,079 | 2,221 | 3,134 | 2,100 |
| SQuAD | 2,036 | 2,037 | 2,043 | 2,071 | 2,199 | 3,025 | 2,100 |
| WebQSP | 2,095 | 2,105 | 2,124 | 2,162 | 2,323 | 3,291 | 2,117 |
| Prime | 2,070 | 2,076 | 2,087 | 2,118 | 2,253 | 3,106 | 2,105 |
| MAG | 2,042 | 2,045 | 2,060 | 2,106 | 2,275 | 3,197 | 2,104 |
| Amazon | 2,065 | 2,068 | 2,082 | 2,122 | 2,260 | 3,080 | 2,106 |

### 7.3 The choice and the cost curve

| variant | eligible | macro ALL | macro nodes | largest set mean pool | lowest set ALL | sets at 0.95 |
| --- | --- | --- | --- | --- | --- | --- |
| `base` | yes | 89.76 | 1,933 | 2,126 | 78.6 | 4 |
| `h100` | yes | 89.87 | 1,936 | 2,129 | 78.6 | 4 |
| `h200` | yes | 90.16 | 1,949 | 2,153 | 78.6 | 4 |
| `h350` | yes | 90.50 | 1,985 | 2,217 | 78.9 | 4 |
| `h700` | yes | 91.23 | 2,123 | 2,410 | 79.4 | 4 |
| `h2000` | no | 92.96 | 2,921 | 3,352 | 81.2 | 5 |
| `fill` | yes | 90.05 | 1,963 | 2,134 | 78.9 | 4 |

Eligible (mean pool at most 2,500 nodes on every set): `base`, `h100`, `h200`, `h350`, `h700`, `fill`; not eligible: `h2000`. The declared choice is `h700`: macro development ALL 91.23 against 89.76 for `base` (+1.47 points), at 2,123 nodes on average against 1,933; sets at 0.95: 4 (`base`: 4).

The macro gain per extra node, against `base` and between neighbouring variants (points of macro ALL per 100 extra nodes of macro mean pool):

| variant | macro mean pool | extra nodes against `base` | macro gain against `base` (points) | points per 100 extra nodes | points per 100 extra nodes since the previous fixed-M variant |
| --- | --- | --- | --- | --- | --- |
| `h100` | 1,936 | 3 | +0.11 | +3.46 |  |
| `h200` | 1,949 | 16 | +0.39 | +2.52 | +2.30 |
| `h350` | 1,985 | 52 | +0.74 | +1.42 | +0.94 |
| `h700` | 2,123 | 190 | +1.47 | +0.77 | +0.53 |
| `h2000` | 2,921 | 988 | +3.20 | +0.32 | +0.22 |
| `fill` | 1,963 | 30 | +0.29 | +0.96 |  |

### 7.4 Priors

| prior | called | the number |
| --- | --- | --- |
| H1 gates hold on all ten sets | held | section 7.1 |
| H2 the choice is `h350` or `fill` | not held | the choice is `h700` |
| H3 the choice's macro development ALL is at least 2.0 points above `base`'s | not held | +1.47 points |
| H4 MetaQA gains at least 5 points at the choice | held | +6.8 points |
| H5 WebQSP gains at least 2 points at the choice | not held | +1.6 points |
| H6 `h2000` is at least 5 points above `base` in macro ALL and its mean pool is above 2,500 nodes on at least eight sets | not held | +3.20 points; above 2,500 nodes on 9 sets |
| H7 the macro gain per extra node from `h100` to `h200` is at least that from `h200` to `h350` | held | +2.30 against +0.94 points per 100 extra nodes of macro mean pool |
| H8 at least five of the ten sets reach 0.95 at the choice (`base`: four) | not held | 4 sets (`base`: 4) |

Of the eight priors, 3 held and 5 did not.

### 7.5 Reading

At the choice (`h700`) 5 sets gain over the walk's pool (MetaQA +6.8, MAG +2.6, Prime +2.4, WebQSP +1.6, MuSiQue +1.3) and none is below it (a joined pool holds every gold of the walk's pool; G-H1); 5 are level (2Wiki, HotpotQA, MultiHop-RAG, SQuAD, Amazon).

The upper reference `h2000` reads +3.20 points of macro ALL at 988 more nodes than `base` on average. UNI3's chosen PPR pool (`dA`, 2,100 nodes) reads 90.55 at 1,950 nodes on the same chunks, and this page's `fill` (the walk's pool brought to 2,100 nodes by PPR extras) reads 90.05 at 1,963. UNI5 reads how one budget is split between the two orders and UNI6 the cost curve of that split.

The extras already inside the walk's pool (macro mean pool added by the first M nodes of the PPR order, and the share of those M nodes that was in the walk's pool already): M = 100: 3 added, 97 percent already in; M = 350: 52 added, 85 percent already in; M = 700: 190 added, 73 percent already in; M = 2,000: 988 added, 51 percent already in. The two orders overlap most at the head of the PPR order, where the walk's pool already holds nearly all of it.

Nothing is adopted. No held-out number of a joined pool is claimed on this page.
