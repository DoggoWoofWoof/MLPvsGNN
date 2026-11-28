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

`collect` on the ten sets (graph loads on the host, minutes each; MultiHop-RAG on the laptop), `buckets` on the laptop. No other row (Amendment 1, section 8, adds `ppr`).

## 7. Results

None yet.

## 8. Amendment 1: every statistic, three views of the buckets, the rank correlations, one scoring read

Declared 29 Nov 2026 03:33 IST, before any row of this page (no `collect`, `ppr` or `buckets` has been run; the first module, sha `16727bbd5e6163a8`, was never run on a set). The user, 29 Nov, after section 1: "see every single statistic, avg words per node, degrees, link density, hop types, scoring or some PPR whatever can help us". The module of the page is, from here on, `outputs/mp_unified/zgst1.py` with sha256 prefix `5aff923c78bbcb0b` (self-test PASS); it also imports `zworld.py` (node texts, questions, the package record) and `zstk2.py`, and edits none of them. Sections 1 to 6 stand; this section adds to them, and section 5's priors G1 to G6 are read on the primary view (8.2).

**8.1 What `collect` stores per set** (`outputs/gst1/stats_<set>.json`; no walk, no model but the first stage's lists; the graph is the dense-only arm's, structural and ner, knn empty; MultiHop-RAG on the laptop):

| group | statistics |
| --- | --- |
| text | words per node (mean, median, 90th and 99th percentile, maximum; whitespace-separated), characters per node, the share of nodes of at most 3 words (name-only nodes) |
| questions | words per question; distinct golds per question (mean, median, maximum, share of questions with two or more); words per gold node; the lexical cover: per question the share of its distinct tokens (lower-case letters and digits, length at least 4, no stop list) that occur in some gold's text, mean over the questions |
| graph, per store (structural, ner, pooled) | entries, mean degree, link density (entries over n(n-1)), share of nodes with an empty row, row length of the non-empty rows (mean, percentiles 50, 90, 95, 99, 99.9, maximum), the share of rows and of entries in rows longer than 25 and longer than 50, the Gini of the row lengths, the largest in-degree, the share of the entries that point at the 1 percent of nodes with the largest in-degree, the correlation of log row length with log in-degree |
| hop types | from the package record: directed or not, reverse rows, self-loops, relation vocabulary; from the structural file's relation column: relation types in use, the commonest one's share, the entropy in bits; the share of ner entries also in structural and of structural entries also in ner (not computed above 150 million entries a store) |
| connectivity | weakly connected components of the pooled graph: their number, the largest one's share of the nodes, the share of nodes alone (not computed above 250 million pooled entries) |
| golds in the graph | the gold nodes' pooled row length against all nodes (the share of nodes with a row at most as long as the gold's, and the length against the mean), the same for in-degree, the share of gold nodes with no row; for the first 200 questions with two or more distinct golds (at most six golds each) the share of gold pairs adjacent in structural, in ner, in either, and within two hops (adjacent or a common neighbour over both stores) |
| dense first stage | the share of golds at rank at most 5, 20, 50, 200 and the list's depth; the share of questions with every gold in the top 200; top-1 precision; the share of the five seeds that are golds; the seeds' row length against the mean row length |

**8.2 Three views of the buckets** (`buckets`; each is Ward on standardised features as in section 3, k = 3 primary, 2 and 4 shown; population standard deviation over the ten sets; a feature with no spread or a missing value on any set is dropped and listed). Count-like and length-like features enter as log10. Primary view, `core`: the nine of section 2 (F1 to F9), the one priors G1 to G6 are read on. `graph_only`: every statistic of 8.1 that a graph has before any question (the nodes, text and graph groups): the view a dataset not yet seen would be placed in. `all`: every statistic of 8.1 with the reach figures of UNI1 (within 1, 2, 3 hops and not reached, development chunks) and, when read, the PPR figures of 8.3; about 80 features for ten sets, so a description, not a test. The page also stores, per feature, the Spearman rank correlation over the ten sets with (a) the development ALL of `bfh3fu` and (b) the change the fixed length rule makes to it (`bfh3fu_rl` minus `bfh3fu`, UNI1 section 7.1), with the uncorrected p-value and the number of sets used. At ten sets a |rho| of 0.7 is p near 0.024 and of 0.8 near 0.005, and of about 80 features about two reach 0.7 by chance, so a correlation is a lead only when the graph also explains it, never a rule by itself.

**8.3 One scoring read, `ppr`** (`outputs/gst1/ppr_<set>.json`; the 128 questions of chunk position 0 of the set's seeded order, UNI1's first development chunk). A truncated personalised PageRank from the five dense seeds over the pooled stores: the mass starts uniform on the seeds, each step passes a node's mass equally to its row's entries (pooled row length), and the score is the sum over steps 0 to 3 of 0.15 times 0.85 to the step times the mass of the step; a step that would gather more than 40 million entries stops the search for that question and the steps done are kept (counted per set). Read per set: the share of golds in the first 200 and in the first 2,000 scored nodes (ties to the lower node id), the share in the dense top 200 on the same questions, the share in the dense top 200 or the PPR top 2,000, and the share not scored. This describes what a seed-PPR scoring would add to the dense head; BRG2 found the support and PPR orders worse than the question's cosine as a walk order on five sets, and nothing here changes that.

**8.4 Gates added.** G-G3: the self-test passes on the host's copy (sha equal to the laptop's) before the first `collect`. G-G4: `collect`'s share of golds in the dense top 200 and UNI1's development head share differ by at most 0.03 on every set (the development chunks are not a different population); a set that fails stops being read until the cause is stated here.

**8.5 Priors added (before any row).** G1 to G6 are on the primary view; G13 on `graph_only`.

- **G7.** Words per node: the largest mean over the ten sets is more than 20 times the smallest; MetaQA and WebQSP have a mean of at most 6 words; SQuAD, MuSiQue, HotpotQA, 2Wiki and MultiHop-RAG each have a mean of at least 40.
- **G8.** The share of gold nodes with no row in the pooled stores is above 5 percent on at least one set and zero on at least three.
- **G9.** The largest weakly connected component holds at least 90 percent of the nodes on at least six sets and under 50 percent on at least one.
- **G10.** Of the sets with gold pairs, at least four have at least 50 percent of the pairs within two hops and at least two have under 20 percent.
- **G11.** G-G4 holds on all ten sets.
- **G12.** The PPR top 200 holds fewer golds than the dense top 200 on at least seven sets, and the dense top 200 or PPR top 2,000 exceeds the dense top 200 by at least 5 points on at least five sets.
- **G13.** On `graph_only` at k = 3 Prime, MAG and Amazon are in one bucket.
- **G14.** At least one `graph_only` feature has |rho| of at least 0.8 with the length rule's effect (b) over the ten sets.

**8.6 Rows added.** `collect` and `ppr` on the ten sets (host; MultiHop-RAG on the laptop), then `buckets` on the laptop.

## 9. Amendment 2: in-degree is row length, the pooled definition, and the two gates written into `buckets`

Declared 29 Nov 2026 03:44 IST, after eight of the ten `collect` files were read and before any `buckets` row and before the other two `collect` files and six of the `ppr` files were read. What had been read: the statistics files of Amazon, MAG, MetaQA, MultiHop-RAG, MuSiQue, Prime, SQuAD and WebQSP, and the `ppr` lines of MetaQA, MuSiQue, SQuAD and MultiHop-RAG; no bucket and no rank correlation. Module sha256 prefix `dd6d2c22afd912db` (self-test PASS); `collect` and `ppr` are unchanged (the rows already run stand), only `buckets` and its self-test changed.

**9.1 In-degree equals row length.** On all eight statistics files read the share of nodes whose in-degree is at most the gold's equals the share for the row length, to every printed digit, and the in-degree's correlation with the row length is 1: the stores the walk reads hold every link in both directions, so a node's in-degree is its row length. The in-degree columns of section 8.1 (`G_*_in_max_log10`, `QG_gold_in_rank`, `G_*_inout_corr`) therefore repeat the row columns and would count the same information twice in a Ward distance. The rule, applied to every view by the same code: a column that equals an earlier column (by name order) on every set to 1e-9 is listed under `duplicates` with the column it repeats and is not counted; a column with no spread or a missing value on a set is dropped as before. The in-degree figures stay in the statistics files (they are not an error, they are a fact about the stores), and the page's wording "in-degree" in 8.1 reads "in-degree (equal to the row length in the symmetric stores)".

**9.2 What "pooled" means, and G-G2.** On this page a node's pooled row length is the sum of its row lengths in the structural and the ner store (one value per node; `rows` = nodes with a non-empty pooled row). UNI2's `rowstats` pools differently: it lists the non-empty rows of every store as separate rows of one population (a node with a row in both stores counts twice), so its pooled percentiles are not comparable with this page's and G-G2 of section 4 as worded (pooled percentiles equal) cannot hold by construction. G-G2 is read per store instead: the structural and the ner store's number of non-empty rows, entries and row-length percentiles (50, 90, 95, 99, 99.9) equal UNI2's `rowstats` figures for the same store on every set (same graph, same definition). The correction stands as written here; section 4 is not rewritten.

**9.3 Gates in the code.** `buckets` computes G-G2 (9.2) and G-G4 (8.4) per set, writes them under `gates` in `buckets.json` and prints a PASS or the failing sets; a failing set is named on this page before its figures are used.

**9.4 One prior already known not to hold, stated now.** G7's clause "MetaQA and WebQSP have a mean of at most 6 words per node" is not held for WebQSP: the statistics file shows a mean of 12.2 words and 24 percent of nodes of at most 3 words (MetaQA: 2.3 words and 91 percent). The clause is called NOT HELD in the results; no prior is rewritten.
