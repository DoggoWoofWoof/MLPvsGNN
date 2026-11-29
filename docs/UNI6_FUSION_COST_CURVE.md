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

None yet.
