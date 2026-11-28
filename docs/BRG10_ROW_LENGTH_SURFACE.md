# BRG10: the (L, H) surface of the row-length cap on the per-row-cap cells (whole split)

Declared 28 Nov 2026 22:08 IST, before any number of this page. Whole split of MetaQA, HotpotQA and SQuAD; nothing is adopted. Module: `outputs/mp_unified/zbrg10.py` (new; imports `zbrg9.py`, which is not edited and keeps the walk, the replacement cap functions, the gates G-S0 and G-S1 and the paired aggregate; its self-test runs first; sha recorded in section 6).

## 1. Why

BRG8 and BRG9 (`docs/BRG8_ROW_LENGTH_CAP.md`, `docs/BRG9_ROW_LENGTH_CAP_ALL.md`) found that a cap on the neighbours of a node that depends on the length of the row, with nothing fitted and no gold used, acts on the cells whose walk is capped by a small per-row constant: MetaQA's whole split goes from 93.3 at 2,485 nodes to 98.9 at 2,283 (rows of at most 50 entries whole, longer rows cut at 10), and on HotpotQA and SQuAD the same cut holds ALL within one point at pools 22 to 36 percent smaller on the screen. The seven pairs (L, H) of BRG9 are two pairs inherited from BRG8 and five more; they are a handful of points on a surface, and the best of them, V7 (50, 10), is the corner of the set. The user's target is 95 and above at the smallest pool (about 2,500 nodes or fewer), with one rule on all ten datasets. This page asks two things on the three per-row-cap sets whose whole split is cheap (MetaQA 3.5 seconds per chunk of 128 questions with nine variants): how small the pool can go while ALL holds, and whether one pair serves all three sets (the rule is one form, two constants).

A selection among many grid points on one read is not a rule, so the selection is made on one half of the chunks and checked on the other half (section 4), and the whole-split table is reported as a surface, not as a result of the chosen point.

## 2. What runs

**Sets and cells.** The cells of BRG9 section 2: MetaQA `rrf1000_b800+STRUCT:h3_c25_v2000` (cap 25), HotpotQA `rrf1000_b1600+STRUCT:h2_c100_v5000~cs-vr` and SQuAD `rrf1000_b1600+STRUCT:h2_c100_v5000~cs+top800` (cap 100). e3v dense-only first stage, no K, no SPLADE.

**Instrument.** BRG9's: `zpl4g.capped_parts` replaced for the duration of one variant's pass by the length rule (a row of at most L entries kept whole, a longer row cut at H entries by the cell's own order), the engine's states loop and its grader `zpl3g.grade3`; `eng` is the engine unpatched and `same` the length-rule functions with the cell's own cap (G-S0). Variants are named `L<L>H<H>`.

**Grids.** MetaQA: L in {25, 40, 50, 75, 100, 150} and H in {3, 5, 8, 10, 15, 25} with H at most L, without (25, 25): 35 pairs. HotpotQA and SQuAD: L in {50, 100, 200, 400} and H in {3, 5, 10, 25, 50, 100} with H at most L, without (100, 100) (the cell itself): 22 pairs. BRG9's seven pairs are all grid points of the two 100-cap sets, and four of them, (50, 25), (100, 25), (100, 10) and (50, 10), are grid points of MetaQA's. Eight pairs are in all three grids: (50, 3), (50, 5), (50, 10), (50, 25), (100, 3), (100, 5), (100, 10), (100, 25).

**Rows.** `screen --ds D --chunks 0` on the whole split of each set (MetaQA 77 chunks, HotpotQA 58, SQuAD 93; 128 questions per chunk). BRG10 writes its own folder and runs every chunk, the first three included (G-S1 compares those with BRG9's rows).

## 3. Gates (no number is read unless all hold)

- **G-S0.** On every question `same` equals `eng`: 0 differences.
- **G-S1.** On the first three chunks of each set, `eng` and every grid point that is one of BRG9's seven variants equal BRG9's rows of the same questions (`outputs/brg9/<set>/scr_c*.npz`): 0 differences (this ties the new module to the filed one).
- **G-S2.** The self-test of `zbrg10.py` (BRG9's own self-test first; the grids; the selection rule on synthetic cases: the smallest eligible pool is picked, a smaller ineligible one is rejected, a point fails on the check half when its ALL falls, nothing is returned when nothing is eligible) passes before any row.
- **G-S3.** Every chunk of every set is read (the gate file gives PASS only when complete).
- **G-S4.** The whole-split question count and `eng`'s ALL equal DRP1 section 17's filed values within 0.15 point (MetaQA 9,785 questions and 93.3, HotpotQA 7,405 and 98.5, SQuAD 11,873 and 99.6); if not, no number of that set is used.

## 4. What the read may say

Per set: the table of every grid point on the whole split (ALL, mean pool and its ratio to `eng`'s, the paired difference to `eng` with a bootstrap of 2,000 resamples, seed 20261128, and the call at the 1.0-point line, `zdrp2.gain_call`), labelled a surface (descriptive; every point is read on the same questions).

**The declared choice.** Chunks are split by the parity of their position in the set's chunk order: `fit` is the even positions, `check` the odd ones. On `fit` a grid point is eligible when its ALL is at least max(0.95, `eng`'s ALL on `fit` minus 0.005); the choice is the eligible point with the smallest mean pool (ties: the smaller H, then the smaller L); none if none is eligible. On `check` the choice **holds** when its ALL is at least 0.95, its paired call against `eng` is not BELOW, and its pool ratio is at most its pool ratio on `fit` plus 0.03. The sentence that may be written for a set is "the rule picked (L, H) on `fit` and it holds (or does not hold) on `check`, ALL ... at ... nodes, ... of `eng`'s"; nothing else is called a result.

**Common pairs.** For each of the eight pairs in all three grids: eligible on `fit` of a set by the same threshold, and holding on `check` of the set by the same three clauses (ALL at least 0.95 and not BELOW; the pool clause is not applied). A pair is common when it is eligible and holding on all three sets. A common pair is a candidate for one rule on the per-row-cap cells, not an adoption: the five budget-following sets are BELOW under any pair of BRG9 (WebQSP, Amazon) or LEVEL (the rest), and no rule here touches them.

## 5. Priors (written before any number of this page)

- **U1.** G-S0, G-S1, G-S3 and G-S4 hold on all three sets.
- **U2 (MetaQA).** The rule picks a point on `fit` that holds on `check`, and its whole-split pool ratio is at most 0.90 (2,236 nodes or fewer against 2,485), with a whole-split ALL of at least 97.5.
- **U3 (HotpotQA).** The rule picks a point that holds on `check` with a whole-split pool ratio of at most 0.55 (1,037 nodes or fewer against 1,885).
- **U4 (SQuAD).** The same with a pool ratio of at most 0.55 (about 854 or fewer against 1,552).
- **U5.** On HotpotQA and SQuAD no grid point is ABOVE `eng` on the whole split (both are at the ceiling); on MetaQA at least ten of the 35 points are ABOVE.
- **U6.** At least one of the eight common pairs is eligible and holding on all three sets.
- **U7.** The choices of the three sets are not all the same pair (HotpotQA and SQuAD, which share a cell and a grid, pick the same pair or neighbours; MetaQA's pair has a smaller L).

## 6. Rows

Three streams on the host (CPU only, two threads each), `zbrg10.py screen --ds D --chunks 0 --host`, then `read` on the laptop after `rx fetch` of `outputs/brg10/<set>/` and the `common` table; records `outputs/brg10/<set>/` (per-chunk `scr_c*.npz`, `gate_s.json`) and `outputs/brg10/read_<set>.json`. Module sha256 prefix `f3c92fc99b03ef68` (self-test PASS before any row; local = host before the rows).

## 7. Results (29 Nov 2026 00:45 IST)

`zbrg10.py screen --ds D --chunks 0` on the whole split of MetaQA (77 chunks, 9,785 questions), HotpotQA (58 chunks, 7,405) and SQuAD (93 chunks, 11,873), then `read`, `surface` and `common`; module sha256 prefix `f3c92fc99b03ef68`, unchanged (local = host). Three streams on the host (CPU only, two threads each): all three started 22:12; MetaQA finished 22:24, HotpotQA 00:00, SQuAD 00:42 (BRG9's, BRG11's and BRG12's streams ran beside them). Gates: G-S0 0 differences on every chunk of the three sets; G-S1 0 differences on the first three chunks of each (`eng` and every grid point that is one of BRG9's variants equal BRG9's rows per question); G-S3 every chunk read; **G-S4** the whole-split `eng` ALL equals DRP1 section 17's filed value within 0.15 point and the question counts are the filed ones: MetaQA 93.32 (filed 93.3, 9,785 questions); HotpotQA 98.54 (filed 98.5, 7,405 questions); SQuAD 99.59 (filed 99.6, 11,873 questions). Records: `outputs/brg10/<set>/gate_s.json`, `scr_c*.npz`, `outputs/brg10/read_<set>.json`.

### MetaQA: whole split, 9,785 questions, 77 chunks, `eng` 93.32 @ 2,485

Cell: ALL, then in brackets the paired difference to `eng` (points) with its call (A above, L level, B below) and the pool ratio. `-` = not in the grid (H above L, or the cell's own pair: (25, 25) of MetaQA's, (100, 100) of the 100-cap sets).

| L \ H | 3 | 5 | 8 | 10 | 15 | 25 |
| --- | --- | --- | --- | --- | --- | --- |
| 25 | 89.2 (-4.08 B, 0.686) | 89.7 (-3.62 B, 0.734) | 90.5 (-2.80 B, 0.802) | 90.9 (-2.37 B, 0.844) | 91.9 (-1.46 B, 0.924) | - |
| 40 | 97.4 (+4.08 A, 0.806) | 97.5 (+4.17 A, 0.837) | 97.5 (+4.22 A, 0.879) | 97.6 (+4.26 A, 0.904) | 97.6 (+4.30 A, 0.951) | 97.1 (+3.79 A, 1.004) |
| 50 | 98.9 (+5.61 A, 0.833) | 98.9 (+5.61 A, 0.860) | 98.9 (+5.59 A, 0.897) | 98.9 (+5.57 A, 0.919) | 98.7 (+5.42 A, 0.959) | 98.2 (+4.83 A, 1.007) |
| 75 | 99.6 (+6.24 A, 0.875) | 99.5 (+6.20 A, 0.894) | 99.4 (+6.13 A, 0.921) | 99.4 (+6.07 A, 0.937) | 99.1 (+5.83 A, 0.970) | 98.3 (+4.99 A, 1.011) |
| 100 | 99.2 (+5.91 A, 0.930) | 99.1 (+5.83 A, 0.943) | 99.0 (+5.68 A, 0.961) | 98.9 (+5.58 A, 0.971) | 98.6 (+5.31 A, 0.993) | 97.6 (+4.25 A, 1.023) |
| 150 | 98.0 (+4.69 A, 0.994) | 97.8 (+4.53 A, 1.003) | 97.6 (+4.24 A, 1.011) | 97.4 (+4.04 A, 1.016) | 96.8 (+3.44 A, 1.027) | 95.4 (+2.10 A, 1.043) |

Over the 35 grid points: 30 ABOVE, 0 LEVEL, 5 BELOW.

The declared choice on the even chunks (4,921 questions; eligible = ALL at least 95.00; 30 of 35 points eligible): **(L, H) = (40, 3)**, fit ALL 97.40 at 1,963 nodes (0.806 of `eng`'s). Check on the odd chunks (4,864 questions): ALL 97.39 at 2,044 nodes (0.806), `eng` 93.54, difference +3.84 ABOVE; holds: **True**. Whole split: ALL 97.39 at 2,003 nodes (0.806), +4.08 ABOVE.

### HotpotQA: whole split, 7,405 questions, 58 chunks, `eng` 98.54 @ 1,885

Cell: ALL, then in brackets the paired difference to `eng` (points) with its call (A above, L level, B below) and the pool ratio. `-` = not in the grid (H above L, or the cell's own pair: (25, 25) of MetaQA's, (100, 100) of the 100-cap sets).

| L \ H | 3 | 5 | 10 | 25 | 50 | 100 |
| --- | --- | --- | --- | --- | --- | --- |
| 50 | 98.0 (-0.53 L, 0.622) | 98.1 (-0.49 L, 0.627) | 98.2 (-0.38 L, 0.643) | 98.3 (-0.23 L, 0.698) | 98.5 (-0.07 L, 0.802) | - |
| 100 | 98.2 (-0.31 L, 0.690) | 98.3 (-0.28 L, 0.694) | 98.3 (-0.23 L, 0.706) | 98.4 (-0.16 L, 0.750) | 98.5 (-0.07 L, 0.829) | - |
| 200 | 98.5 (-0.08 L, 0.786) | 98.5 (-0.07 L, 0.789) | 98.5 (-0.04 L, 0.800) | 98.5 (-0.04 L, 0.835) | 98.5 (-0.04 L, 0.900) | 98.5 (+0.00 L, 1.035) |
| 400 | 98.6 (+0.03 L, 0.939) | 98.6 (+0.03 L, 0.942) | 98.6 (+0.04 L, 0.950) | 98.6 (+0.04 L, 0.980) | 98.6 (+0.04 L, 1.032) | 98.6 (+0.04 L, 1.142) |

Over the 22 grid points: 0 ABOVE, 22 LEVEL, 0 BELOW.

The declared choice on the even chunks (3,712 questions; eligible = ALL at least 97.86; 22 of 22 points eligible): **(L, H) = (50, 3)**, fit ALL 97.93 at 1,174 nodes (0.620 of `eng`'s). Check on the odd chunks (3,693 questions): ALL 98.10 at 1,171 nodes (0.624), `eng` 98.73, difference -0.62 LEVEL; holds: **True**. Whole split: ALL 98.01 at 1,173 nodes (0.622), -0.53 LEVEL.

### SQuAD: whole split, 11,873 questions, 93 chunks, `eng` 99.59 @ 1,574

Cell: ALL, then in brackets the paired difference to `eng` (points) with its call (A above, L level, B below) and the pool ratio. `-` = not in the grid (H above L, or the cell's own pair: (25, 25) of MetaQA's, (100, 100) of the 100-cap sets).

| L \ H | 3 | 5 | 10 | 25 | 50 | 100 |
| --- | --- | --- | --- | --- | --- | --- |
| 50 | 99.5 (-0.11 L, 0.653) | 99.5 (-0.11 L, 0.654) | 99.5 (-0.10 L, 0.657) | 99.5 (-0.09 L, 0.675) | 99.5 (-0.07 L, 0.768) | - |
| 100 | 99.5 (-0.08 L, 0.748) | 99.5 (-0.08 L, 0.751) | 99.5 (-0.08 L, 0.756) | 99.5 (-0.08 L, 0.777) | 99.5 (-0.07 L, 0.842) | - |
| 200 | 99.5 (-0.05 L, 0.963) | 99.5 (-0.05 L, 0.964) | 99.5 (-0.05 L, 0.967) | 99.5 (-0.05 L, 0.977) | 99.5 (-0.04 L, 0.999) | 99.6 (+0.00 L, 1.033) |
| 400 | 99.6 (+0.02 L, 1.046) | 99.6 (+0.02 L, 1.046) | 99.6 (+0.02 L, 1.048) | 99.6 (+0.02 L, 1.052) | 99.6 (+0.02 L, 1.059) | 99.6 (+0.03 L, 1.069) |

Over the 22 grid points: 0 ABOVE, 22 LEVEL, 0 BELOW.

The declared choice on the even chunks (6,016 questions; eligible = ALL at least 99.03; 22 of 22 points eligible): **(L, H) = (50, 3)**, fit ALL 99.42 at 1,028 nodes (0.646 of `eng`'s). Check on the odd chunks (5,857 questions): ALL 99.54 at 1,027 nodes (0.660), `eng` 99.64, difference -0.10 LEVEL; holds: **True**. Whole split: ALL 99.48 at 1,028 nodes (0.653), -0.11 LEVEL.

**Common pairs.** The eight pairs in all three grids: per set `fit` ALL / `check` ALL, then the whole-split pool ratio to `eng`'s; `yes` = eligible on `fit` (ALL at least max(0.95, `eng`'s minus 0.005)) and holding on `check` (ALL at least 0.95 and not BELOW `eng`); the last column is `yes` when that holds on all three sets.

| pair | MetaQA | HotpotQA | SQuAD | common |
| --- | --- | --- | --- | --- |
| (50, 3) | 99.0 / 98.9 @ 0.833 yes | 97.9 / 98.1 @ 0.622 yes | 99.4 / 99.5 @ 0.653 yes | yes |
| (50, 5) | 99.0 / 98.8 @ 0.860 yes | 98.0 / 98.1 @ 0.627 yes | 99.4 / 99.5 @ 0.654 yes | yes |
| (50, 10) | 99.0 / 98.8 @ 0.919 yes | 98.0 / 98.3 @ 0.643 yes | 99.4 / 99.5 @ 0.657 yes | yes |
| (50, 25) | 98.3 / 98.0 @ 1.007 yes | 98.1 / 98.5 @ 0.698 yes | 99.5 / 99.5 @ 0.675 yes | yes |
| (100, 3) | 99.4 / 99.0 @ 0.930 yes | 98.1 / 98.4 @ 0.690 yes | 99.5 / 99.5 @ 0.748 yes | yes |
| (100, 5) | 99.3 / 98.9 @ 0.943 yes | 98.1 / 98.4 @ 0.694 yes | 99.5 / 99.5 @ 0.751 yes | yes |
| (100, 10) | 99.1 / 98.6 @ 0.971 yes | 98.1 / 98.5 @ 0.706 yes | 99.5 / 99.5 @ 0.756 yes | yes |
| (100, 25) | 97.8 / 97.3 @ 1.023 yes | 98.2 / 98.5 @ 0.750 yes | 99.5 / 99.5 @ 0.777 yes | yes |

**Calls on the priors.**

- **U1 HELD.** G-S0, G-S1, G-S3 and G-S4 hold on all three sets (above).
- **U2 NOT HELD as worded.** The rule picked (40, 3) on `fit` and it holds on `check` (ALL 97.39 against `eng`'s 93.54, +3.84 ABOVE, pool ratio 0.806 against 0.806 on `fit`), and the whole-split pool ratio is 0.806 (at most 0.90 was expected, 2,003 nodes against 2,485); the whole-split ALL is 97.39, 0.11 under the 97.5 that was expected.
- **U3 NOT HELD.** HotpotQA: the rule picked (50, 3) and it holds on `check`; the whole-split pool ratio is 0.622 (at most 0.55 was expected, 1,173 nodes against 1,885).
- **U4 NOT HELD.** SQuAD: the rule picked (50, 3) and it holds on `check`; the whole-split pool ratio is 0.653 (at most 0.55 was expected, 1,028 nodes against 1,574).
- **U5 HELD.** No grid point is ABOVE `eng` on HotpotQA or SQuAD (22 LEVEL on each); on MetaQA 30 of the 35 points are ABOVE (at least ten were expected), 5 BELOW.
- **U6 HELD.** All eight common pairs are eligible on `fit` and hold on `check` on all three sets.
- **U7 HELD.** The choices are (40, 3), (50, 3) and (50, 3): not all the same pair, HotpotQA's and SQuAD's equal, and MetaQA's L is the smaller.

**What it says.** One pair, (50, 3) (a row of at most 50 entries whole, a longer row cut at 3), is common to the three long-row sets and reads on the whole split: MetaQA 98.93 at 2,070 nodes (0.833 of `eng`'s, +5.61 ABOVE), HotpotQA 98.01 at 1,173 (0.622, -0.53 LEVEL), SQuAD 99.48 at 1,028 (0.653, -0.11 LEVEL). The row-length rule is a pool rule where the cell was at the target (HotpotQA and SQuAD: ALL within 0.6 point of `eng` across the whole grid, every point LEVEL, pools down to 0.62 and 0.65) and a coverage rule where it was not (MetaQA: 93.3 to 98.9 at 0.833 of the pool, 30 of 35 points ABOVE; the five BELOW are the five L = 25 pairs, so rows of 26 to 40 entries must stay whole: L = 40 is ABOVE). The declared choice is the conservative end of the surface: on MetaQA it takes (40, 3), 97.39 at 2,003 nodes, where (50, 3) gives 98.9 at 2,070 and (75, 3) 99.6 at 2,174; the rule's floor was 0.95, not `eng`'s ALL. On MetaQA ALL is flat in H at L = 50 from H = 3 to H = 10 (98.9) and the pool grows with H, and on HotpotQA and SQuAD the pool is smallest at the smallest H: the floor of the pool along H is at the grid's edge (H = 3), so H = 1 and 2 are not read. On the other two cells with a per-row cap, 2Wiki and MultiHop-RAG, BRG9's pair (50, 10) changed ALL by at most 0.35 point (LEVEL) and the pool by +0.1 and -2.6 percent (BRG9 sections 7 and 9; the pair (50, 3) was not read there), and on the budget-following sets it is BELOW or LEVEL (BRG9 section 7): it is a rule for the cells where long rows are cut, not one of ten. Nothing is adopted.
