# UNI12: UNI10's union of orders with UNI11's link-precision orders fused beside it, one function for all ten datasets

Declared 30 Nov 2026 22:26 IST, before any question-level number of this page. Development on the three screen chunks of every set (the chunks of UNI1 to UNI11); nothing is adopted. Module: `outputs/mp_unified/zuni12.py` (new; sha256 prefix `9a6be3aa9a3c21e8`; self-test PASS on the laptop, 13 checks of its own, after the self-tests of `zuni10.py` and `zuni11.py`, which it runs; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py`, `zuni6.py`, `zuni7.py`, `zuni9.py`, `zuni10.py` and `zuni11.py` and edits none of them. Rows run through `zfastx.py` (5811c36c), as UNI7 to UNI11 did. An implementation smoke ran on six MultiHop-RAG questions (timings, gate counts and pool sizes only; no gold was counted); it wrote no file.

## 1. Why

The standing instruction of 30 Nov is "stop waiting for my permission if it improves or works then do it". The user's rulings stand:
- nothing is a rule for one dataset (29 Nov);
- the parameter-free line is exhausted before the learned walk, pool and ranking stage, which is not started (30 Nov); PL8 stays undeclared until the user says so.

The findings this page acts on:
- **UNI11 section 7.** The pair-and-question split (`pqrank` = A, Bpq, C, Dpq) is not a universal weight: its macro is 0.40 below `qrank`'s, and WebQSP, Prime, MAG and MetaQA fall. On MuSiQue it is the best fusion of the UNI line (85.7, against `u7`'s 83.1 and `qrank`'s 84.1). Its reading ends: folding the pair orders into the full fusion would test whether the gain carries without the losses elsewhere; that was not declared there.
- **UNI10 section 7.** A rank-split order fused beside the even ones keeps what the even orders hold: `qrank` alone lost 3.4 points on MetaQA, while `u7`, which fuses both, gained 0.8 there against `r4d`. `u7` is the development choice of the UNI line (93.77); its held-out run (UNI10 Amendment 1) is in progress.

UNI12 adds the two pair-and-question orders to `u7`'s seven lists. One fusion, no switch, nothing fitted: the question is whether MuSiQue's gain carries into the union while the even and question orders hold the other sets.

## 2. What runs

**The lists** (each cut to its first 5,000 nodes):
- A, B, C, D, Br, Dr and E exactly as UNI10 (`zuni10.py`): the walk's order, the even PPR orders (alpha 0.15 and 0.05), the dense list, UNI9's question rank split (run by UNI9's kernel), and the even PPR order seeded from the first 50 nodes of F = RRF(A, B, C, D).
- Bpq, Dpq exactly as UNI11 (`zuni11.py`): at each step a node gives each entry of its row a share in proportion to 1 / r, r the entry's rank in its row by p(u, t) + s(t), with p the pair cosine of the link's two stored e3v rows and s the tail's cosine to the question.

**The pair cosines** are read from UNI11's files (`outputs/uni11/<set>/pair_<store>.npy` and `pairs.json`, never committed), with UNI11's load check (G-P0). This page computes no pair cosine and writes nothing under `outputs/uni11`; a job that finds no pair record stops.

**The variants** (RRF with k = 60, then the first 2,500 nodes; the fusion does not depend on the order of the lists, and ties go to the lower node id):

| variant | the lists | from |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed (G-W1) | UNI1 |
| `u7` | A, B, Br, C, D, Dr, E | UNI10's choice, recomputed (G-R1) |
| `pqrank` | A, Bpq, C, Dpq | UNI11, recomputed (G-R2); a reference, not a candidate |
| `u9` | A, B, Br, Bpq, C, D, Dr, Dpq, E | new |

Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (384 questions; Prime 369).

## 3. Gates

- **G-P0.** UNI11's pair record names the stores as loaded (entries, indptr and col sha256), every file is the recorded one (sha256), and 1,024 random entries per store (every entry of a smaller store) recompute, as plain float64 inner products of the two rows, to the stored value within 1e-6, at every job's load. Any failure stops the stream.
- **G-U0.** The golds in a pool are between 0 and the question's golds, and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, with no node twice, on every question.
- **G-F1.** Every fused pool has at most 2,500 nodes and at least min(2,500, the walk's nodes), on every question.
- **G-Q0.** Both split kernels' even splits (UNI9's and UNI11's) equal the engine's walk on the first four questions of every chunk.
- **G-Q1.** At every step of every split walk the nodes reached are the even walk's; the stream stops otherwise (UNI9's and UNI11's own checks).
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1.** `u7` equals UNI10's recorded pools on every development question.
- **G-R2.** `pqrank` equals UNI11's recorded pools on every development question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions are exactly UNI1's (same ids). `choose` stops when they differ, or when G-W1, G-R1 or G-R2 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over `u7` and `u9`, in that order:
- eligible means a mean pool of at most 2,500 nodes on every set;
- among the eligible, the largest macro mean of ALL over the ten sets wins;
- ties go to the smaller macro mean pool, then to the earlier variant, so a tie goes to `u7`.

The result is written to `outputs/uni12/choice.json`. If the choice is `u7`, nothing more runs here (its held-out run is UNI10 Amendment 1). If it is `u9`, its held-out run is declared later as an amendment on this page, before any held-out chunk, and is not run under this declaration.

**Read (description; it chooses nothing).**
- Per set: ALL and mean pool of `u7`, `pqrank` and `u9` on the development chunks; `u9` against `u7` and against `pqrank`; the macro row; the sets at 0.95.
- Seconds per chunk with the node scores, the rank walk, the pair-and-question walk and E apart, beside UNI10's development seconds.

## 5. Priors (written before any row)

- **P1.** G-P0, G-U0, G-F0, G-F1, G-Q0, G-Q1, G-W1, G-R1, G-R2, G-D1 and G-V3 hold on all ten sets.
- **P2.** On MuSiQue `u9` is at least 1.0 point above `u7`.
- **P3.** On MuSiQue `u9` is below `pqrank` (the union dilutes the pair orders' gain).
- **P4.** `u9`'s macro development ALL is above `u7`'s.
- **P5.** `u9` is at most 0.5 points below `u7` on every set.
- **P6.** On MetaQA `u9` is below `u7` (the pair orders point the wrong way there).
- **P7.** The choice is `u9`.
- **P8.** A development chunk takes at most 1.4 times UNI10's development seconds for the same chunk on every host set (UNI12 runs UNI10's lists plus one split walk, which cost about as much as the rank walk in UNI11's run; host load differs between runs, so the ratio is indicative).

## 6. Rows

`screen --chunks 3` runs on the three development chunks of the ten sets:
- MAG: three shards by chunk position (`u12d-mag-0` to `u12d-mag-2`, 9 GB each);
- every other host set: one job, `u12d-<set>` (2Wiki 18 GB, HotpotQA 16, WebQSP 9, Amazon 5, Prime, MuSiQue, SQuAD and MetaQA 2: the measured peaks of UNI10's and UNI11's development rows plus the pair arrays);
- MultiHop-RAG: on the laptop.

The host jobs queue behind UNI10's held-out stream. Then `read` runs per set, then `choose`. All variants share one walk, one even PPR search, the question node scores, two split searches and one fed-back search per question. No link is added, removed or changed here.
