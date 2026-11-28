# GST1: graph statistics of the ten datasets and the buckets they fall into

Declared 29 Nov 2026 03:24 IST, before any bucket of this page. Descriptive: no walk, no pool and no coverage target is run here; the page reads graph statistics that need no model and the figures UNI1 already filed. Module: `outputs/mp_unified/zgst1.py` (new; sha256 prefix `16727bbd5e6163a8`; self-test PASS before any row; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zpl5g.py`, `zuni1.py` and edits none of them.

## 1. Why

The user, 29 Nov: "use the graph statistics to help yourself determine we can divide all 10 graphs into buckets depending on their properties for proper analysis and understanding will help us later". UNI1 and UNI2 ask what one configuration does on ten graphs that differ a great deal (the length rule that lifts MetaQA by 14 points lowers WebQSP by 35). A bucket of graphs that behave alike is the unit in which a universal rule can be understood, a failure explained and a learned walk's training set designed. The buckets are made from the graphs' own numbers by a rule fixed here, not from the datasets' names or from how any walk did on them.

## 2. What is measured (per set)

From the graph and the questions, no walk (`zgst1.py collect`, the dense-only arm's stores: structural and ner, as in UNI1; the row of a node in a store is its neighbour list):

| id | feature | definition |
| --- | --- | --- |
| F1 | nodes | log10 of the number of nodes |
| F2 | mean row | log10 of the mean length of the non-empty rows (both stores pooled) |
| F3 | p99 row | log10 of the 99th percentile of the non-empty row lengths (pooled) |
| F4 | hub mass | the share of all entries that lie in rows longer than 50 (pooled) |
| F5 | empty nodes | the share of nodes with no row in either store |
| F6 | golds per question | the mean number of distinct gold nodes per question (all questions of the set) |
| F7 | gold row rank | the mean, over the gold nodes of all questions, of the share of nodes whose pooled row length is at most the gold's (0.5 = a gold's row is as long as the median node's; near 1 = golds are hubs) |

From UNI1's reach files (the figures UNI1 section 7 reads; the golds' distance from the five dense seeds over the same stores, uncapped, on the development chunks, to the depth searched):

| id | feature | definition |
| --- | --- | --- |
| F8 | head share | the share of golds in the dense top 200 |
| F9 | near share | the share of golds in the dense top 200 or within two hops of the seeds |

Also stored, not used for the buckets: the number of questions, the stores' entry counts, the row-length percentiles 50, 90, 95, 99, 99.9 and the maximum, the share of rows longer than 25 and 50.

## 3. The buckets (the rule)

`zgst1.py buckets`: the nine features of the ten sets are standardised (mean 0, population standard deviation 1 over the ten sets; a feature with no spread is dropped) and clustered by Ward's agglomerative method on Euclidean distance (`scipy.cluster.hierarchy.linkage`). The primary buckets are the cut into k = 3; the cuts at k = 2 and k = 4 are shown. Ties between merges go to the pair with the smaller set indices in the order of UNI1's `SETS`. The output also gives, per set, its distance to its bucket's centre in standard deviations, and the merge heights.

Joined afterwards as description (not used to build the buckets): UNI1's development table per set (ALL and pool of the choice `bfh3fu`, the change when the fixed length rule is added, the best of the sixteen variants and its family) and, when filed, the held-out figures.

## 4. Gates

- **G-G0.** Every set has its statistics file and its reach figures (UNI1 `read_<set>.json`, development part, with the reach block); a set with a missing input stops the page for that set, it is not filled in.
- **G-G1.** The module names no dataset in any branch (the ten names only come from UNI1's tuples).
- **G-G2.** The recomputed pooled row-length percentiles equal UNI2's `rowstats` figures on every set (same graph, same definition).

## 5. Priors (written before any bucket)

Disclosure: two of the pooled row-length lines that UNI2's `rowstats` printed were seen before this page was declared, MetaQA's (the median row 3 entries, the 99th percentile 27, 15.8 percent of the entries in rows longer than 50) and SQuAD's (median 30, 99th percentile 407, 77.9 percent of the entries in rows longer than 50). No other statistic of this page and no bucket had been seen; G5 was written with those two figures in view.

- **G1.** At k = 3 Prime, MAG and Amazon are in one bucket, and no other set is in it.
- **G2.** At k = 3 2Wiki, HotpotQA, SQuAD and MultiHop-RAG are in one bucket (MuSiQue may be with them).
- **G3.** At k = 3 MetaQA is not in the same bucket as WebQSP, Prime or Amazon (the sets on which the fixed length rule's sign is opposite).
- **G4.** F7 is above 0.8 on at least two sets (golds are hubs there), and the sets with F7 above 0.8 include WebQSP.
- **G5.** F4 (hub mass) ranges over more than a factor of 5 between the smallest and the largest set.
- **G6.** Within a k = 3 bucket the development ALL of `bfh3fu` spans less than 12 points, and between the buckets' means more than 5 points.

## 6. Rows

`collect` on the ten sets (graph loads on the host, minutes each; MultiHop-RAG on the laptop), `buckets` on the laptop. No other row.

## 7. Results

None yet.
