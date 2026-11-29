# UNI3: pools from a truncated personalised PageRank, one function for all ten datasets

Declared 29 Nov 2026 04:49 IST, before any question-level number of a PPR pool. Development on the three screen chunks of every set (the chunks of UNI1 and UNI2), then, only if a PPR variant is chosen, one read on the others in an amendment; nothing is adopted. Module: `outputs/mp_unified/zuni3.py` (new; sha256 prefix `9cc79bdb1bc5483d`; self-test PASS on the laptop before any row; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl5g.py` and `zuni1.py` and edits none of them.

## 1. Why

The user's ruling of 29 Nov is that parameter-free work is exhausted before the learned walk, pool and ranking stage, and that nothing is a rule for one dataset. UNI1 gave the universal baseline (`bfh3fu`, development macro ALL 89.76, four of ten sets at 95), UNI2 found no graph-relative row rule that improves it (section 7 of that page), and GST1 (section 7 of its page) found a lead that this page follows: a truncated personalised PageRank from the five dense seeds, scored over the same two stores, puts at least as many golds in its top 2,000 as the dense top 200 holds on nine of the ten sets, fewer on Amazon (gold-level shares on one chunk of 128 questions per set; the union of the dense top 200 and the PPR top 2,000 gains at least 5 points on eight sets, +76.1 on MetaQA and +82.8 on WebQSP). On the development chunks the walk's pool of `bfh3fu` holds 65.9 percent of the golds on MetaQA and 63.8 on WebQSP (UNI1's `golds_in_pool`), against 78.0 and 94.9 for the PPR top 2,000 on chunk 0 of the same sets (a different slice of questions, so only a lead). BRG2 found the support and PPR orders worse than the question's cosine as the order a walk follows; a pool is a set and not an order, so the question here is whether PPR pools at the walk's size reach every gold of a question (ALL, the quantity of the 95 target) as often as the walk's pool, as one function on all ten sets. This page is declared after GST1's figures were seen (they are its reason); the priors in section 5 are written before any question-level ALL of a PPR pool exists.

## 2. What runs

**The scores.** From the five dense top seeds (uniform mass; UNI1's `SEEDS`) over the pooled structural and ner stores (the dense-only arm; knn empty): mass x_0 uniform on the distinct seeds, x_(t+1)(v) = sum over u of x_t(u) times the entries from u to v over u's pooled row length, the walk ends when no row is left or when a step would gather more than 40 million entries (GST1's cap; the steps done are kept and the question is counted as cut); score(v) = sum over t = 0 to s of alpha (1 - alpha)^t x_t(v). Ties go to the lower node id.

**The pool.** `pprA`: the 2,100 nodes of highest score. A variant that starts from the head (`dA` to `dD`): the dense top 200, then the nodes in score order that are not in it, until 2,100 distinct nodes (so a pool holds every gold of the dense top 200, G-V1). When fewer nodes are scored than the pool size the pool is every scored node. 2,100 is the size UNI1's pools average on the sets that fill them (2,036 to 2,126; MultiHop-RAG's whole graph is 612 nodes).

| variant | head | steps s | alpha |
| --- | --- | --- | --- |
| `base` | UNI1's `bfh3fu`, read from `outputs/uni1`, not run again | | |
| `pprA` | no | 3 | 0.15 |
| `dA` | dense top 200 | 3 | 0.15 |
| `dB` | dense top 200 | 2 | 0.15 |
| `dC` | dense top 200 | 3 | 0.5 |
| `dD` | dense top 200 | 3 | 0.05 |

`dA` uses GST1's setting. All five variants share one walk per question (the per-step masses are kept and re-weighted), so the cost of five is about the cost of one. Per chunk of 128 questions the golds in each pool and the pool size per question are written. Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (UNI1's). After the choice (section 4) the chosen variant alone is run on every other chunk (`--only VARIANT --chunks 0`), in an amendment declared after the choice.

## 3. Gates

- **G-U0.** As in UNI1: the golds in a pool are between 0 and the question's golds and every pool is non-empty, on every chunk and variant.
- **G-V1.** A variant that starts from the head holds every gold of the dense top 200, on every question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The questions of the development chunks of this page are exactly those of UNI1's development chunks (same question ids), on every set; `choose` stops when they differ.
- **G-V4.** The module names no dataset in any branch (its only dataset names are UNI1's two tuples, imported); the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over the six variants (`base` first): eligible = mean pool at most 2,500 nodes on every set; among the eligible the largest macro mean of ALL over the ten sets; ties to the smaller macro mean pool, then to the earlier variant in the table. Written to `outputs/uni3/choice.json` before any held-out chunk is run. If `base` is chosen, nothing is run further: PPR pools at the walk's size do not beat the walk as one configuration.

**Read.** Per set: ALL and mean pool of every variant on the development part, beside `base`, as differences; the number of sets at 0.95 within 2,500 nodes; the gold-level share beside ALL. If a PPR variant is chosen: its held-out and whole-split figures per set, with the call of the 1.0-point line (`zdrp2.gain_call`, 2,000 bootstrap resamples, seed 20261128, paired on questions) against `base`, in an amendment. Nothing is adopted; the UNI1 and UNI3 choices are baselines for the learned stage.

## 5. Priors (written before any row)

- **P1.** G-U0, G-V1, G-D1 and G-V3 hold on all ten sets.
- **P2.** The best of the five variants (by macro ALL) lifts WebQSP's development ALL over `base` (87.0) by at least 3 points.
- **P3.** The best of the five lifts MetaQA's development ALL over `base` (81.5) by at least 3 points.
- **P4.** On at least two of 2Wiki, HotpotQA and SQuAD the best of the five is at least 1 point below `base`.
- **P5.** `dA` has a higher macro ALL than `pprA` (the head helps).
- **P6.** `dB` and `dC` are each below `dA` in macro ALL (a more local score is worse).
- **P7.** The choice is not `base` and its macro ALL is at least 1.0 point above `base`'s (89.76).
- **P8.** If a PPR variant is chosen, on the held-out part it reaches 95 within 2,500 nodes on at most five of the ten sets.

## 6. Rows

`screen --chunks 3` on the three development chunks of the ten sets, sharded by chunk position (MultiHop-RAG on the laptop; on the host the long-row graphs cost the most: 20 s per question on MAG in GST1's contended run); then `read` per set and `choose`. The held-out run of the chosen variant, if not `base`, follows in an amendment declared after the choice. PL8 stays undeclared; no link is changed here.

## 7. Results

Read 29 Nov 2026 05:52 IST, after the development screens on all ten sets, `read` per set and `choose` (`outputs/uni3/choice.json`, module sha256 prefix `9cc79bdb1bc5483d`). The held-out run was not made (7.5). Development = three chunks of 128 questions per set (384; Prime 369).

### 7.1 Gates

- **G-U0** and **G-V1** hold on all ten sets: the three development chunks (positions 0, 1, 2) are in the gate files, every pool non-empty, every count of golds in a pool between 0 and the question's golds, and every head variant holds every gold of the dense top 200 on every question. On MAG a gate file of a shard that was started beside two others (a stream that would have run the same positions again) still says RUNNING; its chunks are in the union and all verdicts are PASS or RUNNING.
- **G-D1** holds on all ten sets: `zuni3.py screen` stops before its first chunk when an identity of `arm_fails` fails, and no gate file carries the verdict FAIL.
- **G-V3** holds on all ten sets: the development question ids of UNI3 and of UNI1 are equal (`choice.json` records it per set); `base` has UNI1's `bfh3fu` development ALL to the stored digits on every set (macro 89.76).
- **G-V4** holds: outside its docstrings the module has no string and no name that is a dataset's (the generator parses the module and checks).
- Questions whose PPR search stopped at the 40-million-entry cap (cut): 2Wiki 0, HotpotQA 0, MetaQA 0, MultiHop-RAG 0, MuSiQue 0, SQuAD 0, WebQSP 0, Prime 0, MAG 2, Amazon 0.

### 7.2 Development: ALL and pool per variant (three development chunks of every set)

ALL in percent for `base` (UNI1's `bfh3fu`), the change in points against `base` for the five variants; the last row is the macro mean over the ten sets.

| set | base | pprA | dA | dB | dC | dD |
| --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 97.1 | -4.9 | -0.3 | -0.5 | -0.3 | -0.3 |
| HotpotQA | 97.9 | -2.9 | -1.0 | -0.8 | -1.0 | -1.0 |
| MetaQA | 81.5 | +12.5 | +12.0 | -11.2 | +9.6 | +12.2 |
| MultiHop-RAG | 100.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| MuSiQue | 78.6 | -27.9 | -7.6 | -6.8 | -7.8 | -7.6 |
| SQuAD | 99.5 | -9.1 | -0.3 | -0.3 | -0.3 | -0.3 |
| WebQSP | 87.0 | +3.4 | +2.9 | +1.8 | +2.6 | +2.6 |
| Prime | 85.6 | +0.8 | +2.7 | +3.3 | +3.5 | +2.7 |
| MAG | 90.9 | -1.3 | +2.1 | +2.3 | +2.3 | +1.8 |
| Amazon | 79.4 | -12.5 | -2.6 | -1.6 | -2.3 | -2.6 |
| **macro** | 89.76 | -4.19 | +0.79 | -1.37 | +0.64 | +0.77 |

Mean pool per question (nodes), same chunks:

| set | base | pprA | dA | dB | dC | dD |
| --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 2,126 | 2,100 | 2,100 | 2,082 | 2,100 | 2,100 |
| HotpotQA | 2,122 | 2,100 | 2,100 | 2,072 | 2,100 | 2,100 |
| MetaQA | 2,124 | 2,100 | 2,100 | 1,761 | 2,100 | 2,100 |
| MultiHop-RAG | 608 | 608 | 608 | 608 | 608 | 608 |
| MuSiQue | 2,042 | 2,100 | 2,100 | 2,100 | 2,100 | 2,100 |
| SQuAD | 2,036 | 2,100 | 2,100 | 2,091 | 2,100 | 2,100 |
| WebQSP | 2,095 | 2,100 | 2,100 | 2,080 | 2,100 | 2,100 |
| Prime | 2,070 | 2,100 | 2,100 | 1,955 | 2,100 | 2,100 |
| MAG | 2,042 | 2,100 | 2,100 | 2,097 | 2,100 | 2,100 |
| Amazon | 2,065 | 2,095 | 2,095 | 2,064 | 2,095 | 2,095 |

The pool of `dA` is 2,100 nodes except where the scored nodes run out first (MultiHop-RAG 608, Amazon 2,095); `base`'s mean pool is 1,933 over the ten sets and `dA`'s 1,950, so `dA` holds 17 nodes more on average.

### 7.3 The choice

| variant | eligible | macro ALL | macro nodes | largest set mean pool | lowest set ALL | sets at 0.95 |
| --- | --- | --- | --- | --- | --- | --- |
| `base` | yes | 89.76 | 1,933 | 2,126 | 78.6 | 4 |
| `pprA` | yes | 85.57 | 1,950 | 2,100 | 50.8 | 2 |
| `dA` | yes | 90.55 | 1,950 | 2,100 | 71.1 | 4 |
| `dB` | yes | 88.39 | 1,891 | 2,100 | 70.3 | 4 |
| `dC` | yes | 90.40 | 1,950 | 2,100 | 70.8 | 4 |
| `dD` | yes | 90.53 | 1,950 | 2,100 | 71.1 | 4 |

All six variants are eligible (every set's mean pool is at most 2,500). The declared choice is `dA`: macro development ALL 90.55 against 89.76 for `base` (+0.79 points), at 1,950 nodes on average against 1,933; sets at 0.95: 4 (`base`: 4). `dD` and `dC` follow within 0.03 and 0.15 points; `dB` (two steps) and `pprA` (no dense head) are 2.16 and 4.98 points below.

### 7.4 Priors

| prior | called | the number |
| --- | --- | --- |
| P1 gates hold on all ten sets | held | section 7.1 |
| P2 the best of the five (`dA`) lifts WebQSP by at least 3 points | not held | +2.9 points (87.0 to 89.8) |
| P3 the best of the five lifts MetaQA by at least 3 points | held | +12.0 points (81.5 to 93.5) |
| P4 on at least two of 2Wiki, HotpotQA, SQuAD the best is at least 1 point below `base` | not held | 2Wiki -0.3, HotpotQA -1.0, SQuAD -0.3 |
| P5 `dA` has a higher macro ALL than `pprA` | held | 90.55 against 85.57 |
| P6 `dB` and `dC` are each below `dA` | held | `dB` 88.39, `dC` 90.40, `dA` 90.55 |
| P7 the choice is not `base` and its macro ALL is at least 1.0 point above `base`'s | not held | +0.79 points |
| P8 the chosen variant reaches 95 on at most five of ten sets held-out | not read | the held-out run was not made (7.5) |

Of the seven priors that can be read here (P1 to P7), 4 held and 3 did not.

### 7.5 Reading

`dA` is above `base` on 4 sets (MetaQA, WebQSP, Prime, MAG), below on 5 (2Wiki, HotpotQA, MuSiQue, SQuAD, Amazon) and level on 1 (MultiHop-RAG). The largest gains are MetaQA +12.0, WebQSP +2.9, Prime +2.7 points and the largest losses MuSiQue -7.6, Amazon -2.6, HotpotQA -1.0 points.

As one configuration the PPR pool of 2,100 nodes is +0.79 points of macro ALL above the walk's pool, which is under the 1.0-point line of P7: it does not carry on its own. It is a different pool, not a better one: the walk's pool holds more golds on 2Wiki, HotpotQA, MuSiQue, SQuAD, Amazon and the PPR pool on MetaQA, WebQSP, Prime, MAG. UNI4 (the walk's pool with PPR extras) and UNI5 (one budget spent on both orders) read that complementarity on the same chunks; the held-out run of `dA` is not made on this page, since those pages put pools built from the same PPR order beside `dA` and `base` and carry the comparison.

Nothing is adopted. No held-out number of a PPR pool is claimed on this page.
