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

None yet.
