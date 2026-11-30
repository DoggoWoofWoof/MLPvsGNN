# UNI10: one fusion of the even, the question-weighted and the fed-back PPR orders, one function for all ten datasets

Declared 30 Nov 2026 17:20 IST, before any question-level number of this page. No smoke run was made: every list here has been run before, on the same chunks, by UNI6, UNI7 or UNI9. Development on the three screen chunks of every set (the chunks of UNI1 to UNI9); nothing is adopted. Module: `outputs/mp_unified/zuni10.py` (new; sha256 prefix `59dec4492f8d68a6`; self-test PASS on the laptop, 12 checks; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py`, `zuni6.py`, `zuni7.py` and `zuni9.py` and edits none of them. Rows run through `zfastx.py` (5811c36c), as UNI7 to UNI9 did.

## 1. Why

The user's rulings stand:
- parameter-free work is exhausted before the learned walk, pool and ranking stage, which is not started (30 Nov);
- nothing is a rule for one dataset (29 Nov);
- link work goes on until the unreachable golds are few and the links are precise (29 Nov); PL8 stays undeclared until the user says so;
- the question guides the walk (25 Nov).

On 30 Nov the user said "Yes, declare UNI10", then "stop waiting for my permission if it improves or works then do it".

The findings this page acts on, all on the same development chunks:
- **UNI7 section 7.** `fm50`, the fusion of A, B, C, D with a fifth list E (the even PPR order seeded from the first 50 nodes of the fused order), reaches 93.48 against `r4d`'s 93.14. It lifts 2Wiki (+0.5), WebQSP (+1.6), MAG (+0.5) and Prime (+1.4) and lowers Amazon (−1.1).
- **UNI9 section 7.** `qrank`, the fusion of A, C and the two PPR orders with each row's mass split by 1 / rank of the target's cosine to the question, reaches 93.46. It lifts MuSiQue (+1.8), Prime (+1.9), Amazon (+2.1) and WebQSP (+0.5) and lowers MetaQA (−3.4) and MAG (−0.5).
- **UNI9 section 7, the walk alone.** MetaQA's even PPR order alone holds 95.1, above every fused pool; every weighting lowers it.
- **UNI8 section 8.** A switch between orders by a graph number splits off only MetaQA and WebQSP, and does not transfer when one graph is left out (93.11).

So `fm50` and `qrank` reach the same macro by lifting different sets, and the set that loses under `qrank` (MetaQA) keeps its best with the even orders. UNI10 keeps every list in one reciprocal rank fusion, with no switch and nothing fitted: a node the even split ranks well, a node the rank split ranks well and a node the fed-back walk ranks well can each enter the pool. The cost is that each list's share of the fused score falls as lists are added; the variants below read that cost directly.

## 2. What runs

**The lists** (each cut to its first 5,000 nodes):
- A, the walk's order: the dense top 200 in dense rank, then the nodes of UNI1's `bfh3fu` expansion in descending cosine to the question (G-F0).
- B, D: UNI3's `dA` PPR orders with the even split (five dense seeds, three steps, alpha 0.15 and 0.05; UNI6).
- C: the dense list.
- Br, Dr: the same walk with UNI9's rank split (alpha 0.15 and 0.05): at each step a node gives each entry of its row a share in proportion to 1 / r, r the entry's rank in the row by cosine to the question (e3v, float32), ties to the earlier entry. The nodes reached are the even walk's (G-Q1).
- E: the even PPR order (three steps, alpha 0.15) from the first 50 nodes of F = RRF(A, B, C, D) with k = 60 (UNI7's `F50` list).

**The variants** (RRF with k = 60, then the first 2,500 nodes; lists fused in the order shown):

| variant | the lists fused | from |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed here (G-W1) | UNI1 |
| `r4d` | A, B, C, D | UNI6's choice, recomputed here (G-R1) |
| `fm50` | A, B, C, D, E | UNI7's choice, recomputed here (G-R2) |
| `qrank` | A, Br, C, Dr | UNI9's choice, recomputed here (G-R3) |
| `u6` | A, B, Br, C, D, Dr | new |
| `u7` | A, B, Br, C, D, Dr, E | new |
| `qf50` | A, Br, C, Dr, E | new |

The three recomputed variants fuse their lists in their own pages' order, so their pools can be compared question by question. Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (384 questions; Prime 369).

## 3. Gates

- **G-U0.** The golds in a pool are between 0 and the question's golds, and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, with no node twice, on every question.
- **G-F1.** Every fused pool has at most 2,500 nodes and at least min(2,500, the walk's nodes), on every question.
- **G-Q0.** The rank-split kernel's even split equals the engine's walk on the first four questions of every chunk (UNI9's gate).
- **G-Q1.** At every step of the rank-split walk the nodes reached are the even walk's; the stream stops otherwise.
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1, G-R2, G-R3.** This page's `r4d`, `fm50` and `qrank` equal the recorded pools of UNI6, UNI7 and UNI9 (golds and nodes) on every development question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions are exactly UNI1's (same ids). `choose` stops when they differ, or when G-W1, G-R1, G-R2 or G-R3 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over `r4d`, `fm50`, `qrank`, `u6`, `u7`, `qf50`, in that order:
- eligible means a mean pool of at most 2,500 nodes on every set;
- among the eligible, the largest macro mean of ALL over the ten sets wins;
- ties go to the smaller macro mean pool, then to the earlier variant, so a tie goes to `r4d`.

The result is written to `outputs/uni10/choice.json`. If the choice is `r4d`, `fm50` or `qrank`, nothing more is run here: their held-out runs are UNI6 Amendment 1, UNI7 Amendment 2 and UNI9 Amendment 1. Otherwise the chosen variant alone, with the walk beside it, runs on every other chunk under an amendment declared after the choice, read paired against `r4d`, `fm50` and `qrank` on the held-out questions.

**Read (description; it chooses nothing).**
- Per set: ALL and mean pool of every variant on the development chunks, as differences from `r4d`; the macro row; the sets at 0.95.
- What adding a list does: `u6` against `r4d` and `qrank`; `u7` against `u6` and `fm50`; `qf50` against `qrank`.
- Seconds per chunk, with the node scores, the rank-split walk and E apart, beside UNI9's development seconds.

## 5. Priors (written before any row)

- **P1.** G-U0, G-F0, G-F1, G-Q0, G-Q1, G-W1, G-R1, G-R2, G-R3, G-D1 and G-V3 hold on all ten sets.
- **P2.** The choice is a new variant (`u6`, `u7` or `qf50`).
- **P3.** The choice's macro development ALL is at least 93.8 (0.32 points above `fm50`'s 93.48).
- **P4.** On MetaQA the choice is within 1 point of `r4d` (91.4).
- **P5.** The choice reaches 0.95 on at least five sets.
- **P6.** `u7`'s macro development ALL is above `u6`'s.
- **P7.** The choice is no more than 0.5 points below `r4d` on any set.
- **P8.** A development chunk takes at most 1.25 times UNI9's development seconds on every host set (UNI9 ran three weighted walks; UNI10 runs one, plus E).

## 6. Rows

`screen --chunks 3` runs on the three development chunks of the ten sets:
- MAG: three shards by chunk position;
- every other host set: one shard;
- MultiHop-RAG: on the laptop.

The streams queue beside UNI7 Amendment 2's, UNI8's and UNI9 Amendment 1's held-out streams. Then `read` runs per set, then `choose`. All variants share one walk, one even PPR search, one rank-split search and one E search per question. No link is changed here.
