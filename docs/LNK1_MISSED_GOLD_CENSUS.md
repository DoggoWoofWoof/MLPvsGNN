# LNK1: for every gold the pool misses, is there no path, a crowded path, or a cheap path the order leaves out; one census on all ten datasets

Declared 30 Nov 2026 11:50 IST, before any row of this page. One smoke run of one MultiHop-RAG development chunk was made before this page was committed, to check the module on real data; it printed the gate verdicts, the seconds and whether G-N0 and G-N3 held (they did), no count and no share, and its files were removed. Development chunks only (the three chunks of every set that UNI1 to UNI8 use); a gold-reading diagnostic: nothing is adopted, no link, pool or rule changes. Module: `outputs/mp_unified/zlnk1.py` (new; sha256 prefix `de74156e319c5e46`; self-test PASS on the laptop, 12 checks; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni6.py` and `zuni7.py` and edits none of them.

## 1. Why

The user, 30 Nov: "for the link improvement see the bridge work etc and think about how we can get it done", then "Yes, declare both" (this census and the link screen LNK2, `docs/LNK2_SHORTCUT_LINK_SCREEN.md`).

The link work so far closes most levers on the existing links:
- **No universal filter.** UL3, UL4 and GP1 to GP3: no rule that removes links carries to every set; a one-hop label-and-dot filter removes at most about one candidate in seven.
- **No walk setting.** BRG3 (depth, beam), BRG11 (how the budget is split over hops), BRG12 (a larger budget): nothing above the cell on any set.
- **The row-length cap fixes MetaQA only** (BRG8 to BRG10).
- **A fitted order is above on Prime only** (BRG5, BRG6).

UNI8's development read (interim, not filed) shows how many questions no order completes within 2,500 nodes: MuSiQue 15.9 percent, Amazon 12, Prime 8.2, WebQSP 7.8, MetaQA 4.9. On the first four no ordering can reach 0.95. UNI1 found reach is not the limit as such (at most 1.7 percent of golds are not reached; at least 94 percent of questions complete within three hops of the walk). So the golds are connected but the paths are too long or too crowded to fit in 2,500 nodes, or a cheap path exists and only the order leaves the gold out. Which of the three holds decides the next step:
- **NO_PATH**: a new link rule (one that connects what is not connected);
- **CROWDED**: a shortcut link over long rows;
- **ORDER**: not a link question; the learned walk, pool and rank stage (the user's offered alternative, after the rules).

This page counts them, per set, before any link family is built.

## 2. What runs

**The pool.** Per question the four lists and the fused order F of UNI7 (the same functions and constants): A the walk's order, B the PPR order with alpha 0.15 from the five dense seeds (three steps, structural and ner stores, the 40-million-entry cap per step), C the dense list, D the same walk's mass with alpha 0.05, each cut to 5,000 nodes; F = reciprocal rank fusion of A, B, C, D (k = 60). The pool is F's first 2,500 nodes, UNI6's `r4d` (G-N0). A gold outside it is a **missed gold**.

**The walks.** Over the walk stores (structural and ner; the knn slot empty, the dense-only arm of DRP1), following each store's rows in their stored direction, as the PPR walk does. A walk of at most three steps carries, along one path, the product of 1 / (row length) over the nodes it leaves (row length = the node's entries over the stores, the PPR walk's own divisor): the share of a unit of mass that the single path keeps. For each missed gold:
- `p_seed`: the largest such product over the walks from one of the five dense seeds (each seed starting with a whole unit); `d_seed` the fewest steps (none within three = 255);
- `p_gold`: the same from the question's golds that are inside the pool (the chain's earlier hops); `d_gold`.

Steps one and two run forward from the anchors; the third step is read backwards over the gold's in-edges, so the third step's frontier is never gathered. A forward step that would gather more than 40 million entries stops the search (GST1's cap) and flags the question.

**The classes** (TAU = 1 / 2,500, the pool's size as a share of a unit of mass):

| class | rule | what it says |
| --- | --- | --- |
| ORDER | max(p_seed, p_gold) >= TAU | a path keeps at least one 2,500th of the mass; the order still puts the gold after 2,500 nodes |
| CROWDED | 0 < max(p_seed, p_gold) < TAU | paths exist, but each passes rows long enough to thin the mass under one 2,500th |
| NO_PATH | no walk within three steps, no search cut | not connected within three steps of the seeds or the pool's golds |
| CUT | no walk found and a search was cut | unknown |

A question that misses a gold takes the most severe class among its missed golds, in the order NO_PATH, CUT, CROWDED, ORDER (it completes only when every missed gold is fixed). Shares are given three ways: by missed gold, by missed gold with each incomplete question's weight split over its missed golds (so that a few questions with very large answer sets do not decide a set), and by question.

Nothing names a dataset; every constant is the same on all ten.

## 3. Gates

- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, no node twice, on every question (UNI7's G-F0).
- **G-N0.** The pool's golds and size equal UNI6's recorded `r4d` on every development question (checked at the read).
- **G-N2.** On every chunk: missed golds = golds minus golds in the pool; one row per missed gold; a distance within three steps exactly when its product is positive; every class follows from its products and every question's class from its golds' classes.
- **G-N3.** The completion position of F equals UNI7's recorded one on every development question both hold (checked at the read).
- **G-V.** The module names no dataset; the self-test checks the walk against a brute-force enumeration of every walk on 60 random three-store graphs (exact floats and distances), the cap, the classes and the summaries.

## 4. The read (description; it chooses nothing)

Per set: questions, ALL of `r4d`, missed golds, the shares of the four classes (counted, weighted, by question, and the share of all development questions that each question class holds), the distances from the seeds and from the pool's golds, the quantiles of log10 of the products per class, the share of missed golds whose best path starts at a pool gold rather than a seed, and the share of missed golds in none of A, B, C, D. The ten-set table is `outputs/lnk1/table.json`, shown beside GST1's buckets (`outputs/gst1/buckets.json`).

What the read is used for is declared on LNK2's page (its triage rule reads `questions_of_class_share_of_all`).

The development chunks are three of each set's chunks; UNI1 section 10 found them more than 1.5 points from the held-out figure on MuSiQue, Prime and Amazon.

## 5. Priors (written before any row)

- **K1.** G-F0, G-N0, G-N2 and G-N3 hold on all ten sets.
- **K2.** NO_PATH and CUT together hold under 10 percent of the weighted missed golds on every set except MuSiQue and Amazon.
- **K3.** On MuSiQue, NO_PATH and CROWDED together hold at least 60 percent of the weighted missed golds (BRG1: its lever is links).
- **K4.** On Prime and MAG, ORDER is the largest class by weight (BRG1: budget cuts; BRG5/6: a fitted order helps Prime).
- **K5.** On MetaQA and WebQSP, CROWDED is the largest class by weight (long rows: BRG4 and BRG8 on MetaQA, window and budget on WebQSP).
- **K6.** On Amazon, NO_PATH holds at least 25 percent of the weighted missed golds (BRG1: 35 percent of its misses had no path).
- **K7.** On MuSiQue, at least half of the missed golds are within two steps of a pool gold (d_gold <= 2).
- **K8.** On every set, at least one missed gold in four has a better path from a pool gold than from the seeds.

## 6. Rows

`screen` on the three development chunks of the ten sets through `zfastx.py run` (the bit-identical PPR search of UNI7 Amendment 1): detached `rx run` jobs on the host (MAG three shards by chunk position, every other host set one), MultiHop-RAG on the laptop; then `read` per set and `table`. PL8 stays undeclared; no link is changed here.

## 7. Results

Read 12:55, after `census` on the three development chunks of every set (MAG in three shards; MultiHop-RAG on the laptop) and `table` (`outputs/lnk1/table.json`, module sha256 prefix `de74156e319c5e46`). Every class is read over the walk stores of UNI6's `r4d` (dense-only arm, no K), three steps at most, the third over in-edges.

### 7.1 Classes of the missed golds

Development chunks (three per set). Shares are percent. Missed golds are counted, then weighted (each incomplete question splits one unit over its missed golds). The last group is the share of ALL development questions whose class is CROWDED or NO_PATH.

| set | questions | ALL r4d | missed golds | ORDER | CROWDED | NO_PATH | CUT | questions CROWDED (of all) | questions NO_PATH (of all) | d_gold <= 2 | better from pool golds | in no list |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2Wiki | 384 | 97.4 | 10 | 40.0 | 50.0 | 10.0 | 0.0 | 1.3 | 0.3 | 40.0 | 40.0 | 70.0 |
| HotpotQA | 384 | 98.7 | 5 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 | 80.0 |
| MetaQA | 384 | 91.4 | 482 | 71.9 | 28.1 | 0.0 | 0.0 | 4.7 | 0.0 | 44.2 | 45.4 | 12.2 |
| MultiHop-RAG | 384 | 100.0 | 0 | - | - | - | - | - | - | - | - | - |
| MuSiQue | 384 | 82.3 | 81 | 38.2 | 61.8 | 0.0 | 0.0 | 11.2 | 0.0 | 51.9 | 56.8 | 70.4 |
| SQuAD | 384 | 99.5 | 2 | 0.0 | 100.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 50.0 |
| WebQSP | 384 | 91.1 | 699 | 30.0 | 66.3 | 3.7 | 0.0 | 5.5 | 1.3 | 92.1 | 92.7 | 92.3 |
| Prime | 369 | 89.4 | 70 | 17.4 | 80.0 | 2.6 | 0.0 | 8.7 | 0.3 | 47.1 | 35.7 | 68.6 |
| MAG | 384 | 95.1 | 37 | 50.9 | 49.1 | 0.0 | 0.0 | 2.6 | 0.0 | 62.2 | 43.2 | 62.2 |
| Amazon | 384 | 86.5 | 125 | 16.5 | 77.3 | 6.2 | 0.0 | 10.9 | 1.3 | 73.6 | 64.0 | 68.0 |

Quantiles (5, 25, 50, 75, 95 percent) of log10 of the best single-path product, CROWDED golds (TAU = 1/2,500 is -3.40):

- 2Wiki: -6.32, -4.68, -4.53, -4.00, -3.88
- MetaQA: -3.99, -3.79, -3.65, -3.51, -3.44
- MuSiQue: -6.76, -5.90, -5.73, -4.35, -3.60
- SQuAD: -6.01, -5.87, -5.63, -5.39, -5.24
- WebQSP: -5.67, -4.99, -4.08, -3.94, -3.61
- Prime: -5.73, -5.19, -4.56, -4.14, -3.75
- MAG: -5.78, -5.51, -5.40, -4.45, -4.23
- Amazon: -5.84, -5.10, -4.67, -4.27, -3.91

### 7.2 Gates

 G-F0 and G-N2: every chunk PASS on 2Wiki (PASS), HotpotQA (PASS), MetaQA (PASS), MultiHop-RAG (PASS), MuSiQue (PASS), SQuAD (PASS), WebQSP (PASS), Prime (PASS), MAG (PASS/PASS/PASS), Amazon (PASS).
G-N0: 2wiki True (384), hotpotqa True (384), metaqa True (384), multihoprag True (384), musique True (384), squad True (384), webqsp True (384), prime True (369), mag True (384), amazon True (384).
G-N3 (questions both hold): 2wiki True (384), hotpotqa True (384), metaqa True (384), multihoprag True (384), musique True (384), squad True (384), webqsp True (384), prime True (369), mag True (384), amazon True (384).

### 7.3 Priors

- **K1 held.** gates hold on all ten.
- **K2 did not hold.** NO_PATH + CUT under 10 percent weighted outside MuSiQue and Amazon; fails on 2Wiki.
- **K3 held.** MuSiQue NO_PATH + CROWDED 61.8 (>= 60).
- **K4 did not hold.** largest class: Prime CROWDED, MAG ORDER (ORDER on both).
- **K5 did not hold.** largest class: MetaQA ORDER, WebQSP CROWDED (CROWDED on both).
- **K6 did not hold.** Amazon NO_PATH 6.2 (>= 25).
- **K7 held.** MuSiQue d_gold <= 2 51.9 (>= 50).
- **K8 did not hold.** at least one in four missed golds better from pool golds on every set with missed golds; fails on SQuAD.

### 7.4 Reading

- **Few golds lack a path.** CUT is zero on every set, and NO_PATH is at most 6.2 percent of the weighted missed golds outside 2Wiki (one gold of ten there). As a share of all development questions, NO_PATH is at most 1.3 percent (WebQSP, Amazon). So a rule that only adds paths to golds with none can raise ALL by at most 1.3 points on any set; the relaxed mention family of LNK2 is not triggered.
- **The weakest sets are crowded.** CROWDED holds 61.8 percent of MuSiQue's weighted missed golds, 66.3 of WebQSP's, 80.0 of Prime's and 77.3 of Amazon's (11.2, 5.5, 8.7 and 10.9 percent of all their questions). There is a path of at most three steps, but its best single path keeps a median of 10^-5.7 (MuSiQue) to 10^-4.1 (WebQSP) of a walk's mass, about 5 to 200 times below the line of one 2,500th.
- **MetaQA is order.** 71.9 percent of its weighted missed golds are ORDER, and its CROWDED golds sit just under the line (median 10^-3.65, within a factor of two). 87.8 percent of its missed golds are in some list. Its loss is the budget and the ranking, not links.
- **So link work must concentrate mass, not add reach.** On the sets below 0.95, what a link rule can change is how much of a walk's mass reaches golds already within three steps. Shortcut edges over existing paths do that, and LNK2 screens them on all ten sets.

