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

None yet.
