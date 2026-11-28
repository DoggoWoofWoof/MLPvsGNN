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

None yet.
