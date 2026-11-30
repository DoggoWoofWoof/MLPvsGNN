# UNI14: the relation split in the fed-back list E, one function for all ten datasets

Declared 1 Dec 2026 04:08 IST, before any question-level number of this page. Development on the three screen chunks of every set (the chunks of UNI1 to UNI13); nothing is adopted. Module: `outputs/mp_unified/zuni14.py` (new; sha256 prefix `144d67b6a44d8ef9`; self-test PASS on the laptop, 13 checks of its own after `zuni13.py`'s self-test, which it runs; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py`, `zuni6.py`, `zuni7.py`, `zuni9.py`, `zuni10.py` and `zuni13.py`, and edits none of them. Rows run through `zfastx.py` (5811c36c), as UNI7 to UNI13 did.

## 1. Why

The user's rulings stand:
- nothing is a rule for one dataset (29 Nov);
- the parameter-free line is exhausted before the learned walk, pool and ranking stage, which is not started (30 Nov); PL8 stays undeclared until the user says so;
- 30 Nov: "stop waiting for my permission if it improves or works then do it".

The findings this page acts on:
- **UNI13.** The relation-name split is the development choice of the UNI line: `u7n` reads 94.87 against `u7`'s 93.77 and puts seven sets at 0.95. Prime (94.6) is 0.4 short. `u7n` replaced each split order of `u7` by its relation split, but kept E as UNI10 built it: the even walk seeded from the first 50 nodes of F = RRF(A, B, C, D), the fusion of the base orders. E's seeds and E's walk do not see the relation split.
- **UNI10 section 7.4.** E added to `u6` gives +0.5 on MetaQA, WebQSP and Prime, -0.5 on Amazon and 0.0 to -0.3 elsewhere (+0.08 macro). Its seeds come from the fusion, so better fused orders could give it better seeds.
- **UNI13 section 9.4.** The walk alone gains from the relation split on MetaQA (+2.1), WebQSP (+5.2) and Prime (+3.3) and loses on Amazon (-1.3).

UNI14 carries the relation split into E in two steps: first E's seeds (from the fusion of the relation split orders), then E's walk as well. Nothing else changes: the links, the stores, the steps, the cut, the other six lists and the fusion stay as `u7n` has them. One function, no switch, nothing fitted. On a set whose links carry one type the new lists are E by construction.

## 2. What runs

**The lists** (each cut to its first 5,000 nodes):
- A, B, C, D, E as UNI10 (`zuni10.py`); Bn, Dn, Bnq, Dnq as UNI13 (`zuni13.py`, its step as amended in section 7);
- Fn = RRF(A, Bn, C, Dn), k = 60, uncut: F with each even order replaced by its relation split;
- **Ef**: the even walk (alpha 0.15) from the first 50 nodes of Fn. This is `zuni7.e_list`'s construction of E with Fn in place of F: the same steps, the same cut, the same order;
- **En**: the relation split of Ef's walk (UNI13's step on the even base, the question's cosine to each relation name), over the same node sets; nodes of score 0 are left out, as in UNI13's relation split lists.

The relation names, their vectors and the relation arrays are UNI13's records (`outputs/uni13/<set>/names.json`, `relvec.npy`, `rels.json`, `rels.npz`), checked at every load; nothing is rebuilt here.

**The variants** (RRF with k = 60, then the first 2,500 nodes; a single list is its first 2,500 nodes; the fusion does not depend on the order of the lists, and ties go to the lower node id):

| variant | the lists | from |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed (G-W1) | UNI1 |
| `u7n` | A, Bn, Bnq, C, Dn, Dnq, E | UNI13, recomputed (G-R1) |
| `u7nf` | A, Bn, Bnq, C, Dn, Dnq, Ef | new: `u7n` with E seeded from the relation split fusion |
| `u7nE` | A, Bn, Bnq, C, Dn, Dnq, En | new: `u7nf` with E's walk relation-split too |
| `pE`, `pEf`, `pEn` | E; Ef; En | walk-alone reads |

**Sets with one relation type (G-L1).** On a set whose structural vocabulary has at most one name (2Wiki, HotpotQA, MuSiQue, SQuAD, MultiHop-RAG, as UNI13's names records say), Bn is B and Dn is D, so Fn is F, and Ef and En are E for every question. `u7nf` and `u7nE` are `u7n` there, which is UNI10's `u7` (UNI13 section 2). No row runs on these sets; a screen job stops. The choice reads UNI13's development row for them (UNI10's record) for all three variants.

Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (384 questions; Prime 369).

## 3. Gates

- **G-L0.** At every load, UNI13's relation record names the structural store as loaded (entries, indptr and col sha256), the file is the recorded one, and the arrays fit the store (`zuni13.load_rels`). The names file is the recorded one (`zuni13.load_names`). Any failure stops the stream.
- **G-L1.** A set's vocabulary has at most one name, or its rows run. UNI13's `names` record says which.
- **G-U0.** The golds in a pool are between 0 and the question's golds, and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, with no node twice, on every question.
- **G-F1.** Every pool has at most 2,500 nodes. Every fused pool has at least min(2,500, the walk's nodes), on every question.
- **G-Q0.** On the first four questions of every chunk: the relation kernel without the split equals the even walk on the first search and on Ef's search, layer for layer; and Ef equals `zuni7.e_list` run on Fn.
- **G-Q1.** At every step of every relation split walk, the nodes reached are the even walk's; the stream stops otherwise.
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1.** `u7n` equals UNI13's recorded pools (golds and nodes) on every development question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions are exactly UNI1's (same ids). `choose` stops when they differ, or when G-W1 or G-R1 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over `u7n`, `u7nf` and `u7nE`, in that order:
- eligible means a mean pool of at most 2,500 nodes on every set;
- among the eligible, the largest macro mean of ALL over the ten sets wins;
- ties go to the smaller macro mean pool, then to the earlier variant, so a tie goes to `u7n`, and a tie between the new two goes to `u7nf`.

The sets of G-L1 enter with UNI13's values. The result is written to `outputs/uni14/choice.json`.

If the choice is `u7n`, nothing more runs here; `u7n`'s held-out run is UNI13 Amendment 2. Otherwise the chosen variant's held-out run is declared later as an amendment on this page, before any held-out chunk, and is not run under this declaration. Only the five typed sets would run there.

**Read (description; it chooses nothing).**
- Per typed set: ALL and mean pool of every variant on the development chunks. The differences `u7nf - u7n`, `u7nE - u7n`, `u7nE - u7nf`, `pEf - pE` and `pEn - pEf`. The questions whose Ef differs from E and whose En differs from Ef.
- The macro row over the ten sets and the sets at 0.95.
- Seconds per chunk, with the node scores, the two relation split walks, E, Ef and En apart, beside UNI13's development seconds for the same chunk.

## 5. Priors (written before any row)

- **P1.** G-L0, G-L1, G-U0, G-F0, G-F1, G-Q0, G-Q1, G-W1, G-R1, G-D1 and G-V3 hold on every set.
- **P2.** Ef differs from E on at least 90% of the development questions of every typed set (UNI13's Bn moved on every question).
- **P3.** `u7nE` is within 1.0 point of `u7n` on every typed set (E is one list of seven; UNI10 measured E's whole contribution at -0.5 to +0.5 on the typed sets).
- **P4.** The choice is `u7nE`.
- **P5.** Prime reaches 0.95 under the choice.
- **P6.** `pEn` is at least `pEf` on MetaQA, WebQSP and Prime, the three sets where `pBn` gained 2 points or more over `pB`.
- **P7.** On Amazon the choice is at most 0.5 points above `u7n`: this page does not reach Amazon.
- **P8.** A development chunk takes at most 1.3 times UNI13's development seconds for the same chunk on every typed set. UNI14 drops UNI10's rank walk (Br, Dr) and adds one search (Ef) and one relation split walk (En); host load differs between runs, so the ratio is indicative.

## 6. Rows

- **`screen --chunks 3`** on the three development chunks of the five typed sets:
  - MAG: three shards by chunk position (`u14d-mag-0` to `u14d-mag-2`, 10 GB each);
  - WebQSP 10 GB, Amazon 6, Prime 3 and MetaQA 3: `u14d-<set>`, one job each. These are UNI13's measured peaks; the new lists add two 5,000-node orders per question.
- No row on the five one-type sets (G-L1).

The host jobs queue behind UNI13 Amendment 2's held-out stream. Then `read` runs per typed set, then `choose`. All variants share one walk, one even PPR search, the question node scores, two relation split walks, the fed-back search E and the new search from Fn with its relation split walk, per question. No link is added, removed or changed here.
