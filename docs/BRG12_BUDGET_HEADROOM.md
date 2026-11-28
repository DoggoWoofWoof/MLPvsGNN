# BRG12: the visited budget raised toward the 2,500-node line (screen)

Declared 28 Nov 2026 23:17 IST, before any number of this page. Screen on the first three chunks of WebQSP, Prime and MAG; nothing is adopted. Module: `outputs/mp_unified/zbrg12.py` (new; imports `zbrg9.py`, `zbrg1.py`, `zpl3g.py`, `zpl5g.py`, none edited; its self-test passed before this page was written; sha recorded in section 6).

## 1. Why

The target is 95 or more of the gold nodes in the pool at the smallest node count near 2,500. The cell of the dense-only arm on the three three-hop budget-following sets, `dense_top200+STRUCT:h3_bf_v2000~cs-fu` (DRP1 section 17), visits at most 2,000 nodes and ends at 2,043 (MAG), 2,073 (Prime) and 2,099 (WebQSP) mean nodes on the whole split: 16 to 18 percent under the line. The filed best cell within 2,500 is chosen from a grid of budgets 2,000, 2,500, 5,000, 10,000 and 40,000, so the budgets between 2,000 and 2,500 were never walked; the 2,500 cells end above the line (2,500 plus the seeds and the rows that overshoot).

BRG1 (`docs/BRG1_BRIDGE_TRACE.md`) traced the missed golds of the three sets. Prime: 64.7 percent of the 85 missed golds are budget cuts, median 2.58 times the budget at the cutting hop (about 880 nodes there), 41 of 55 within 4 times. MAG: 80.6 percent of the 72 missed golds are budget cuts, median 2.25 times a hop budget of about 810. WebQSP: budget cuts are 37.5 percent of the missed golds (the window is the larger cause, 57.6 percent). A cut at 2 to 3 times the hop budget is far from what 400 more visited nodes buy, so the expected effect of using the headroom is small; this page measures how small. It is the only part of the walk's cost that the target allows and that has not been used: the order, the window, the depth, the beam, the row length and the hop split have been varied (BRG2 to BRG11), the budget has not.

## 2. What runs

`zbrg12.py screen --chunks 3` on WebQSP (384 questions), Prime (369) and MAG (384), the same three chunk positions as BRG5 and BRG11. Per question, six variants of one cell; nothing else changes (order key `fu`, window 512, families STRUCT, three hops, hop shares ceil(rem / (H - h + 1)), the first stage `dense_top200`):

| variant | visited budget |
| --- | --- |
| `eng` | the cell's own, 2,000 (the engine unpatched) |
| `same` | the wrapper with the cell's own budget (G-S0: equals `eng` on every question) |
| `v22` | 2,200 |
| `v23` | 2,300 |
| `v24` | 2,400 |
| `v25` | 2,500 (over the line by design: 2,500 plus the seeds' overshoot; read for the slope, not a candidate) |

MuSiQue and Amazon are not run: their cells (`rrf1000_b800+FULL:h2_bf_v2000~cs-vr-rr`) end at 2,467 and 2,440 mean nodes with the first stage's 800, 1 and 2.5 percent under the line.

The wrapper replaces `zpl5g.expand5` for the duration of a variant's pass over a chunk and restores it after (also after an error); it calls the engine's function with `visited_cap` set to the variant's budget when the setting is budget-following, and with the setting unchanged otherwise.

## 3. Gates

- **G-C0.** The declared cell of each set is the filed best cell within 2,500 nodes (`outputs/drp1e/read_webqsp.json`, `outputs/drp1/read_<kb>.json`); `zbrg9.py` stops if not.
- **G-S0.** `same` equals `eng` per question (golds in the pool and pool size): 0 differences per chunk; the 128-question smoke prints this before the rows and nothing else of the smoke is used.
- **G-S1.** `eng` equals BRG5's control rows per question on the screen chunks: 0 differences.
- **G-S2.** The self-test of `zbrg12.py` passes before any row (BRG9's self-test; on 180 toy budget-following walks the wrapper with the cell's own budget equals `zpl5g.expand5` element for element, a raised budget keeps distinct fresh nodes inside the raised budget, 531 raised-budget runs differ from the engine's, the function is restored after a block and after an error, a non-budget-following setting is passed through): PASS, 28 Nov 2026.
- **G-S3.** The three chunks of every set are read.
- **G-S4** (for an amendment to the whole split, read time, no code). The whole-split `eng` ALL equals DRP1 section 17's filed value within 0.1 point and the question count is the filed one.

## 4. The read

`zbrg12.py read`: per set and variant ALL, the mean pool, the paired difference to `eng` in points with its interval and its call (ABOVE if the lower end of the 95 percent bootstrap interval is above +1.0, BELOW if the upper end is below -1.0, else LEVEL; 2,000 resamples, seed 20261128; `zdrp2.gain_call`). The `reached` flag of BRG9 does not apply (it asks for a pool of at most 1.05 times `eng`'s; here the pool is 1.17 to 1.22 times by design): the question is the ALL at a pool near 2,500, so the page also states each variant's mean pool in nodes. The 1.0-point rule needs a paired difference of about 2.5 points on 370 questions to call ABOVE, so a gain of 1 to 2 points reads LEVEL; the page therefore gives the point estimate, the interval and the number of questions that changed in each direction, and a gain of at least +1.0 on a set that its interval keeps above 0 is sent to the whole split (an amendment declared before its rows), as BRG11 did.

## 5. Priors (written before any row)

- **Z1.** G-S0 and G-S1 hold: 0 differences on every chunk of the three sets.
- **Z2.** `v24`'s mean pool is 2,430 to 2,530 on each of the three sets (the pool is the visited budget times the cell's ratio of 1.022 to 1.049, or the budget plus a constant of 43 to 99).
- **Z3.** `v25`'s ALL is at least `eng`'s on each set (point estimates), and `v24`'s point gain over `eng` is positive on each set and at most +3.0 points.
- **Z4.** No variant is ABOVE `eng` on any of the three sets.
- **Z5.** No variant reaches 95 on any set: WebQSP's best ALL stays under 92, Prime's under 90, MAG's under 95.
- **Z6.** The gain is not the same on the three sets: the largest of the three `v24` gains is at least twice the smallest (positive) one. (An expectation of a small, uneven effect; it fails if the three gains are alike.)

## 6. Rows

Three streams on the host, CPU only, two threads each: `zbrg12.py screen --ds webqsp | --kb prime | --kb mag --chunks 3 --host`. Module sha256 prefix `3cd07fb2e8ffb652` (host must equal local before the rows).

## 7. Results of the screen (29 Nov 2026 00:19 IST)

`zbrg12.py screen --chunks 3` on WebQSP, Prime and MAG, module sha256 prefix `3cd07fb2e8ffb652` (local = host; committed 08af13b1; self-test PASS), three streams on the host 23:18 to 00:16 (two threads each, with the BRG10 and BRG11 streams beside them; the WebQSP and MAG streams and BRG11's MAG stream stopped when the laptop's connection to the relay broke at 23:33 (the host's process list at 00:03 showed none of the three; the cause is read from that, not traced) and were resumed from their written chunks at 00:06, which the screen's per-chunk files allow; no written chunk was recomputed, the chunk in progress at the stop was). All gates PASS on every set: G-C0, G-S0 (`same` equals `eng` on every question of the three chunks: 0 differences), G-S1 (`eng` equals BRG5's control rows per question: 0 differences), G-S3. Records: `outputs/brg12/<set>/gate_s.json`, `scr_c*.npz`, `read_<set>.json`.

Per set, first cell: ALL and mean nodes of `eng` (the cell of DRP1 section 17 on these questions). Then the four budgets: ALL, and in brackets the paired difference to `eng` in points and its call (A above, L level, B below at the 1.0-point line, 2,000 bootstrap resamples, seed 20261128).

| set | questions | `eng` (2,000) | v22 | v23 | v24 | v25 |
| --- | --- | --- | --- | --- | --- | --- |
| WebQSP | 384 | 87.8 @ 2,097 | 88.3 (+0.52 L) | 89.3 (+1.56 L) | 89.6 (+1.82 L) | 89.6 (+1.82 L) |
| Prime | 369 | 86.7 @ 2,076 | 87.3 (+0.54 L) | 87.8 (+1.08 L) | 87.8 (+1.08 L) | 88.1 (+1.36 L) |
| MAG | 384 | 92.4 @ 2,045 | 93.0 (+0.52 L) | 93.2 (+0.78 L) | 93.2 (+0.78 L) | 93.2 (+0.78 L) |

Mean pool in nodes (the pool is about the budget plus 96, 74 and 43 nodes on WebQSP, Prime and MAG; the 2,500 line is the target):

| set | `eng` | v22 | v23 | v24 | v25 |
| --- | --- | --- | --- | --- | --- |
| WebQSP | 2,097 | 2,296 | 2,396 | 2,496 | 2,596 |
| Prime | 2,076 | 2,275 | 2,374 | 2,473 | 2,572 |
| MAG | 2,045 | 2,243 | 2,343 | 2,442 | 2,542 |

The 95 percent interval of the paired difference to `eng` in points, then the number of questions that `eng` misses and the variant completes (the number of questions `eng` completes and the variant loses is 0 for every variant on every set):

| set | v22 | v23 | v24 | v25 |
| --- | --- | --- | --- | --- |
| WebQSP | [+0.00, +1.30], +2 | [+0.52, +2.86], +6 | [+0.52, +3.39], +7 | [+0.52, +3.39], +7 |
| Prime | [+0.00, +1.36], +2 | [+0.27, +2.17], +4 | [+0.27, +2.17], +4 | [+0.27, +2.71], +5 |
| MAG | [+0.00, +1.30], +2 | [+0.00, +1.82], +3 | [+0.00, +1.82], +3 | [+0.00, +1.82], +3 |

**Calls on the priors.**

- **Z1 HELD.** G-S0 and G-S1: 0 differences on every chunk of the three sets.
- **Z2 HELD.** `v24`'s mean pool is 2,496, 2,473, 2,442 on WebQSP, Prime and MAG (2,430 to 2,530 was expected).
- **Z3 HELD.** `v25` is at least `eng` on each set (+1.82, +1.36, +0.78 points) and `v24`'s gain is positive on each set and at most +3.0 (+1.82, +1.08, +0.78).
- **Z4 HELD.** No variant is ABOVE `eng` on any set: all twelve calls are LEVEL (the largest, WebQSP's v24 and v25, +1.82 with its interval [+0.52, +3.39]).
- **Z5 HELD.** No variant reaches 95: WebQSP's best ALL is 89.6 (under 92), Prime's 88.1 (under 90), MAG's 93.2 (under 95).
- **Z6 HELD.** The largest `v24` gain (WebQSP +1.82) is 2.3 times the smallest (MAG +0.78); at least 2 was expected.

**What it says.** The budget between 2,000 and 2,500 is free: no question that `eng` completes is lost under any raised budget on any set (0 of 384, 369 and 384 for each of the four variants), and 7, 4 and 3 questions are gained at `v24`, the budget that ends at the 2,500 line (pool 2,496, 2,473 and 2,442). The gain stops by v24: from 2,400 to 2,500 WebQSP and MAG gain nothing more and Prime one question (+0.27), so the cut golds that sit just beyond the budget are few and the rest sit far beyond it (BRG1: a median of 2.25 to 2.58 times the hop budget). The 1.0-point rule calls all twelve LEVEL on 369 to 384 questions; the point estimates are +1.82, +1.08 and +0.78 at `v24`. ALL stays at 89.6, 87.8 and 93.2, far from 95: the budget is not the main limit of these three sets; the missed golds are ranked past the budget, which is the order (BRG2: a perfect order of the walk's own candidates would give Prime +9.8, WebQSP +5.4 and MAG +5.0 points). Nothing is adopted; the whole split of the three sets decides whether a constant budget of 2,400 is worth its 400 nodes (Amendment 1, section 8).

## 8. Amendment 1 (declared 29 Nov 2026 00:20 IST, before any row of it): the whole split of WebQSP, Prime and MAG

Why. The screen finds the budget between 2,000 and 2,500 free (no question lost under any variant on any set; gains of +1.82, +1.08 and +0.78 points at `v24`, pools 2,496, 2,473 and 2,442) and the 1.0-point rule calls every variant LEVEL on 369 to 384 questions (section 7). Whether a constant budget of 2,400 is a gain of its own is read on the whole split of the three sets: WebQSP (1,503 questions, 12 chunks), Prime (2,801, 22 chunks) and MAG (2,665, 21 chunks). No code change: `screen --chunks 0` with the same module (sha `3cd07fb2e8ffb652`), which keeps the chunk files of the screen and adds the others, then `read`; all four budgets are computed (the module has one variant list).

Gate G-S4 (read time, no code): the whole-split `eng` ALL of a set equals DRP1 section 17's filed value within 0.1 point (WebQSP 86.6, Prime 85.0, MAG 91.7) and the question count is the filed one (1,503, 2,801, 2,665); if not, no number of that set is used. G-S0 holds per chunk as before, and G-S1 on the three screen chunks.

Read. As in BRG9 section 8 and BRG11 section 8: the whole split, the unseen part (every chunk outside the three screen chunks) and its two halves (even and odd chunk positions) per set, the same calls and bootstrap, and the number of questions gained and lost against `eng`.

Priors (written before any row of this amendment).

- **Y1.** G-S0 and G-S4 hold on the three sets.
- **Y2.** `v24`'s mean pool on the whole split is 2,430 to 2,530 on each set.
- **Y3.** `v24`'s whole-split ALL is within 1.0 point of `eng`'s whole-split ALL plus the screen's gain (WebQSP 86.6 + 1.82 = 88.4, Prime 85.0 + 1.08 = 86.1, MAG 91.7 + 0.78 = 92.5): the screen's gain carries to the whole split.
- **Y4.** On the unseen part `v24` is ABOVE `eng` on WebQSP and LEVEL on Prime and MAG.
- **Y5.** The questions lost under `v24` number at most a quarter of the questions gained, on each set.
- **Y6.** `v25` gains at most +0.5 point over `v24` on each set (the gain flattens at the line).
- **Y7.** No variant brings ALL to 95 or above on any of the three sets.

Rows: three streams on the host (CPU only, two threads each), `zbrg12.py screen --ds webqsp | --kb prime | --kb mag --chunks 0 --host`, started with the resumable wrapper (three streams stopped when the laptop's connection to the relay broke on 28 Nov at 23:33; the screen's per-chunk files let a stream continue where it stopped).

## 9. Results of Amendment 1 (29 Nov 2026 03:37 IST)

`zbrg12.py screen --chunks 0` on the whole split of WebQSP (12 chunks, 1,503 questions), Prime (22 chunks, 2,801) and MAG (21 chunks, 2,665), then `read`; module sha256 prefix `3cd07fb2e8ffb652`, unchanged. G-S0: 0 differences on every chunk of the three sets; G-S1: 0 on the three screen chunks of each; G-S4: the whole-split `eng` ALL is 86.6, 85.0 and 91.7 (DRP1 section 17: 86.6, 85.0, 91.7) on the filed question counts.

These are whole-split reads of a budget on the per-dataset cells of BRG1 (`eng` is each set's own cell of DRP1 section 17), so under the ruling of 29 Nov they are development numbers: they say what the headroom below the line is worth on these cells and do not count toward the 95 target.

Whole split, per set: ALL of `eng` at its mean pool, then the four budgets: ALL, in brackets the paired difference to `eng` in points and its call (A above, L level, B below at the 1.0-point line, 2,000 bootstrap resamples, seed 20261128).

| set | questions | `eng` (2,000) | v22 | v23 | v24 | v25 |
| --- | --- | --- | --- | --- | --- | --- |
| WebQSP | 1,503 | 86.6 @ 2,099 | 87.0 (+0.40 L) | 87.4 (+0.73 L) | 87.8 (+1.20 L) | 88.2 (+1.53 L) |
| Prime | 2,801 | 85.0 @ 2,073 | 85.5 (+0.57 L) | 85.9 (+0.96 L) | 86.1 (+1.14 L) | 86.5 (+1.50 A) |
| MAG | 2,665 | 91.7 @ 2,043 | 92.3 (+0.56 L) | 92.5 (+0.71 L) | 92.6 (+0.83 L) | 92.8 (+1.01 L) |

Mean pool of each (the visited budget plus the seeds and the overshoot of the last hop):

| set | `eng` | v22 | v23 | v24 | v25 |
| --- | --- | --- | --- | --- | --- |
| WebQSP | 2,099 | 2,299 | 2,398 | 2,498 | 2,598 |
| Prime | 2,073 | 2,271 | 2,370 | 2,470 | 2,569 |
| MAG | 2,043 | 2,242 | 2,342 | 2,441 | 2,541 |

The interval of each difference, and the questions that gain (+) and lose (-) all their golds against `eng`:

| set | v22 | v23 | v24 | v25 |
| --- | --- | --- | --- | --- |
| WebQSP | [+0.13, +0.73] +6/-0 | [+0.33, +1.20] +11/-0 | [+0.67, +1.73] +18/-0 | [+0.93, +2.20] +23/-0 |
| Prime | [+0.29, +0.86] +16/-0 | [+0.61, +1.32] +27/-0 | [+0.75, +1.54] +32/-0 | [+1.07, +1.96] +42/-0 |
| MAG | [+0.30, +0.86] +15/-0 | [+0.41, +1.05] +19/-0 | [+0.49, +1.20] +22/-0 | [+0.68, +1.43] +27/-0 |

The unseen part (every chunk outside the three screen chunks): the difference to `eng` and its call, in brackets the calls on its even and odd halves:

| set | unseen questions | v22 | v23 | v24 | v25 |
| --- | --- | --- | --- | --- | --- |
| WebQSP | 1,119 | +0.36 L (LL) | +0.45 L (LL) | +0.98 L (LL) | +1.43 L (LL) |
| Prime | 2,432 | +0.58 L (LL) | +0.95 L (LL) | +1.15 L (LL) | +1.52 A (LL) |
| MAG | 2,281 | +0.57 L (LL) | +0.70 L (LL) | +0.83 L (LL) | +1.05 L (LL) |

**Calls on the priors.**

- **Y1 HELD.** G-S0 and G-S4 hold on the three sets.
- **Y2 HELD.** `v24`'s mean pool is 2,498, 2,470 and 2,441 on WebQSP, Prime and MAG (2,430 to 2,530 was expected).
- **Y3 HELD.** `v24`'s whole-split difference is +1.20, +1.14 and +0.83 against the screen's +1.82, +1.08 and +0.78 (within 1.0 point on each; the screen's WebQSP gain shrinks by 0.62).
- **Y4 NOT HELD.** On the unseen part `v24` is LEVEL on WebQSP (+0.98), LEVEL on Prime (+1.15) and LEVEL on MAG (+0.83); ABOVE was expected on WebQSP. Of the twelve calls on the whole split 1 is ABOVE (Prime v25); on the unseen part 1 (Prime v25).
- **Y5 HELD.** The questions lost under `v24` are 0, 0 and 0 against 18, 32 and 22 gained (at most a quarter was expected).
- **Y6 HELD.** `v25` over `v24`: +0.33, +0.36 and +0.19 points (at most +0.5 was expected).
- **Y7 HELD.** No variant brings ALL to 95: the best are 88.2 (WebQSP), 86.5 (Prime) and 92.8 (MAG), 6.8, 8.5 and 2.2 points short.

**What it says.** The budget between 2,000 and 2,500 is free on the whole split too: no question that `eng` completes is lost under any budget on any set (0 lost over the twelve cells) and `v24`, the budget that ends under the 2,500 line, gains 18, 32 and 22 questions (+1.20, +1.14, +0.83 points, pools 2,498, 2,470, 2,441). The gain is small and the 1.0-point rule calls it LEVEL on all three sets at `v24` (the interval's lower end is positive on each: +0.67, +0.75, +0.49). The slope continues to the line and past the rule's threshold only at `v25`, which is over the line by design and ABOVE on Prime alone. The headroom is worth about one point of ALL and leaves the three sets 6.8 to 2.2 points short of 95: the gap is not the budget. Whether one configuration carries to all ten sets is the question of UNI1.
