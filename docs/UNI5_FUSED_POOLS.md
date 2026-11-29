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

None yet.
