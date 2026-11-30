# UNI9: the PPR orders with each node's mass split by the question, one function for all ten datasets

Declared 30 Nov 2026 14:11 IST, before any question-level number of this page. One smoke run of six MultiHop-RAG development questions was made on the laptop to time the module and check its gates; it printed the gate counts, the seconds and the pool sizes only (no gold counts, no ALL) and wrote no file. Development on the three screen chunks of every set (the chunks of UNI1 to UNI8); nothing is adopted. Module: `outputs/mp_unified/zuni9.py` (new; sha256 prefix `6bf69591134ce6cf`; self-test PASS on the laptop, 15 checks; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py` and `zuni6.py` and edits none of them. Rows run through `zfastx.py` (5811c36c), as UNI7 and UNI8 did.

## 1. Why

The user's rulings stand: parameter-free work is exhausted before the learned walk, pool and ranking stage, which is not started (30 Nov); nothing is a rule for one dataset (29 Nov); link work goes on until the unreachable golds are few and the links are precise (29 Nov); the question guides the walk (25 Nov), with SEM2's lessons carried into semantic walks (27 Nov). PL8 stays undeclared until the user says so.

The findings this page acts on:

- **LNK1 (section 7).** The missed golds of the weakest sets are not cut off. NO_PATH holds at most 1.3 percent of a set's questions. CROWDED holds 62 to 80 percent of the weighted missed golds on MuSiQue, WebQSP, Prime and Amazon: a path from the seeds exists, but the best single path carries 5 to 200 times less than one 2,500th of the walk's mass.
- **LNK2 (section 8).** No gold-free family of added edges lifts the pool (NO_LINK_FAMILY). `sck`'s edges from golds are precise (9 to 13 percent on the knowledge graphs) but reach at most 6.9 percent of gold pairs. More entries in a row spread its mass further: WebQSP lost 1.56 points.
- **UNI7 (section 7).** Under the fused order F the misses of MuSiQue, Amazon and Prime are mostly golds in none of the four lists.
- **SEM2 R8 (section 16).** Question cosine finishes 14 to 61 percent of the completable questions, against 1.5 to 21.5 percent for a random pick of the same size.

The two PPR orders of `r4d` (B and D) split a node's mass evenly over its row, so a gold behind a long row starves however good its link is. The walk's own order (A) already ranks its expansion by cosine to the question, but the PPR orders ignore the question when they split mass. This page keeps the links as they are and changes one thing: the split. Each entry of a row gets mass in proportion to a weight of its target that depends on the question. The function is parameter-free in the sense of UNI1 to UNI8: nothing is fitted, and the one constant of the exponential weight is SEM2 R1's, not tuned here.

## 2. What runs

**The lists** (UNI6's, each cut to its first 5,000 nodes):
- A, the walk's order: the dense top 200 in dense rank, then the nodes of UNI1's `bfh3fu` expansion in descending cosine to the question (G-F0).
- B: UNI3's `dA` PPR order (five dense seeds, uniform on the distinct seeds, three steps, alpha 0.15, the structural and ner stores, the knn slot empty, 40-million-entry cap per step, ties to the lower node id).
- C: the dense list.
- D: the same walk's mass with alpha 0.05.

**The question-weighted walk, mode m.** It uses the same seeds, steps, stores and cut as B's walk. At every step a node u with mass x(u) gives each entry e of its row the share x(u) · w_m(e) / Σ_row w_m. The row is every store, in store order, then row order; an entry that appears twice counts twice, as in the even walk. The score s(v) is the inner product of the unit question vector with the unit vector of the entry's target v (e3v, float32). The three weights:
- `lin`: w = max(s(v), 0); a row whose weights are all 0 is split evenly.
- `exp`: w = exp((s(v) − the row's largest s) / 0.05). The temperature is SEM2 R1's and is not tuned here.
- `rank`: w = 1 / r, where r is the entry's rank in its row by s, highest first, ties to the earlier entry.

The nodes that hold mass after each step are the even walk's (G-Q1), so the cut and the reach are unchanged; only the mass moves. B_m and D_m are the weighted walk's scores with alpha 0.15 and 0.05; a node whose weighted score is 0 is left out of their order.

The node scores of a question are computed for every node at once: 32 questions per pass, in blocks of 65,536 node rows.

| variant | the pool | N |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed here (G-W1) | its own |
| `r4d` | RRF (k = 60) of A, B, C, D, first N (UNI6's choice, recomputed here, G-R1) | 2,500 |
| `qlin` | RRF of A, B_lin, C, D_lin, first N | 2,500 |
| `qexp` | RRF of A, B_exp, C, D_exp, first N | 2,500 |
| `qrank` | RRF of A, B_rank, C, D_rank, first N | 2,500 |
| `pB` | the first N of B (the even walk alone) | 2,500 |
| `pBlin`, `pBexp`, `pBrank` | the first N of B_lin, B_exp, B_rank | 2,500 |

The four `pB` rows read the walk without the fusion; they are not candidates for the choice.

Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (384 questions; Prime 369).

## 3. Gates

- **G-U0.** The golds in a pool are between 0 and the question's golds, and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, with no node twice, on every question.
- **G-F1.** A fused pool has at most N nodes and at least min(N, the walk's nodes); a `pB` pool has at most N nodes; on every question.
- **G-Q0.** The kernel's even split equals the engine's walk (`zuni3.expand` through `zfastx`): the same nodes at every step and masses within 1e-9, on the first four questions of every chunk. The self-test checks the same on 80 random graphs.
- **G-Q1.** At every step of every weighted walk, the nodes reached are those of the even walk; the stream stops otherwise.
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1.** This page's `r4d` equals UNI6's recorded `r4d` (golds and nodes) on every development question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions are exactly UNI1's (same ids). `choose` stops when they differ, or when G-W1 or G-R1 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over `r4d`, `qlin`, `qexp`, `qrank`, in that order:
- eligible means a mean pool of at most 2,500 nodes on every set;
- among the eligible, the largest macro mean of ALL over the ten sets wins;
- ties go to the smaller macro mean pool, then to the earlier variant, so a tie goes to `r4d`.

The result is written to `outputs/uni9/choice.json`. If the choice is `r4d`, nothing more is run here. Otherwise the chosen variant alone, with the walk beside it, runs on every other chunk under an amendment declared after the choice. UNI7's `fm50` (93.48) is shown beside the choice as a reference; it is not a candidate here. Combining the feedback seeds of `fm50` with a weighted split would be a new variant on a new page.

**Read (description; it chooses nothing).**
- Per set: ALL and mean pool of every variant on the development chunks, beside `base` and `r4d`, as differences; the macro row.
- The walk alone: `pB` against `pBlin`, `pBexp`, `pBrank` per set.
- Seconds per chunk: the node scores and the weighted walks apart, beside UNI6's development seconds.
- Beside these, GST1's per-set features and LNK1's per-set CROWDED share, as description.

## 5. Priors (written before any row)

- **Q1.** G-U0, G-F0, G-F1, G-Q0, G-Q1, G-W1, G-R1, G-D1 and G-V3 hold on all ten sets.
- **Q2.** The choice is a weighted variant (`qlin`, `qexp` or `qrank`).
- **Q3.** The choice's macro development ALL is at least 0.5 points above `r4d`'s 93.14.
- **Q4.** The choice is above `r4d` on at least three of the four crowded sets (MuSiQue, WebQSP, Prime, Amazon).
- **Q5.** On MetaQA, whose misses are mostly order (LNK1), the choice is within 1 point of `r4d`.
- **Q6.** `qexp` has a higher macro development ALL than `qlin`, because the sharper split concentrates more mass.
- **Q7.** `pBexp` is above `pB` on at least seven of the ten sets.
- **Q8.** A development chunk takes at most three times UNI6's development seconds on every host set.

## 6. Rows

`screen --chunks 3` runs on the three development chunks of the ten sets:
- MAG: three shards by chunk position;
- every other host set: one shard;
- MultiHop-RAG: on the laptop.

The streams run beside UNI6 Amendment 1's MAG held-out stream and UNI7 Amendment 2's held-out streams. Then `read` runs per set, then `choose`. All variants share one walk, one even PPR search and three weighted searches per question. No link is changed here.
