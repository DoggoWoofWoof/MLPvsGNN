# UNI7: the completion curve of the four orders, the lists that hold each gold, and PPR seeds fed back from the fused order, one function for all ten datasets

Declared 30 Nov 2026 09:17 IST, after UNI6's development choice (`r4d`, UNI6 section 7) and before any question-level number of this page. One smoke run of one MultiHop-RAG development chunk was made at 09:15 IST to time the module and check its gates; it printed the gate verdicts and the seconds only, no ALL, and its files were removed before this page was committed. Development on the three screen chunks of every set (the chunks of UNI1 to UNI6); nothing is adopted. Module: `outputs/mp_unified/zuni7.py` (new; sha256 prefix `817bc1ccd4863ee4`; self-test PASS on the laptop, 23 checks; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py` and `zuni6.py` and edits none of them.

## 1. Why

The user's rulings stand: parameter-free work is exhausted before the learned walk, pool and ranking stage (29 Nov); nothing is a rule for one dataset (29 Nov); the target is ALL of 0.95 at as few nodes as possible near 2,500, with the bound and the cost of getting there stated (26 Nov); and the user asked (29 Nov, 30 Nov) for the statistics that say what each dataset needs, read with the graph statistics of GST1.

UNI6 chose `r4d` (the fusion of the walk's order, two PPR orders and the dense list): development macro ALL 93.14 at 2,311 nodes, five sets at 0.95; its three-list cost curve reads 95.44 at 4,559 nodes. Two questions are left for the parameter-free stage, and this page reads both from one pass:

1. **The bound and the need per set.** How many nodes each set needs before 0.95 of its questions have every gold in the pool, under each list alone and under the fused orders, and which of the four lists holds each gold. A gold in none of them is out of reach of every pool built from these lists, whatever the size: that share is where link work has to act (the unreachable nodes the user named on 29 Nov). A gold held by one list alone says which part of the function carries it.
2. **One more parameter-free change.** A second PPR order seeded from the head of the fused order (its first 10, 20 or 50 nodes) rather than from the five dense seeds. The fused head holds the walk's and the PPR's best nodes, so the second walk starts from the second hop of the question's chain. The control seeds the same walk from the dense top 20: more seeds without the feedback.

## 2. What runs

**The lists** (UNI6's, each cut to its first 5,000 nodes). A, the walk's order: the dense top 200 in dense rank, then the nodes of UNI1's `bfh3fu` expansion in descending cosine to the question (its set is the walk's pool, checked per question, G-F0). B: UNI3's `dA` PPR order (five dense seeds, uniform, three steps, alpha 0.15, structural and ner stores, 40-million-entry cap per step, ties to the lower node id). C: the dense list. D: the same walk's mass with alpha 0.05 (UNI3's `dD`).

**The fused orders** (reciprocal rank fusion, k = 60, over every node in any of the fused lists; ties to the lower node id): F3 = A, B, C (UNI6's `r3x` and `r3n*` pools are its heads); F = A, B, C, D (UNI6's `r4d` is its first 2,500 nodes).

**E, the fed-back order.** The PPR walk of B (three steps, alpha 0.15, the same stores and cap, uniform on the distinct seeds) from other seeds, cut to its first 5,000 nodes, then fused with A, B, C, D (k = 60): F10, F20, F50 seed E with the first 10, 20 or 50 nodes of F; Fd20 seeds it with the dense top 20.

| variant | the pool | N |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed here (G-W1) | its own |
| `r4d` | the first N of F (UNI6's choice, recomputed here, G-R1) | 2,500 |
| `dm20` | the first N of Fd20 | 2,500 |
| `fm10` | the first N of F10 | 2,500 |
| `fm20` | the first N of F20 | 2,500 |
| `fm50` | the first N of F50 | 2,500 |
| `fm20n2100` | the first N of F20 | 2,100 |

**The completion position.** For each question and each of the ten orders A, B, C, D, F3, F, Fd20, F10, F20, F50: the smallest N such that the first N nodes of the order hold every gold of the question (none when a gold is in no position of it). The share of questions whose completion position is at most N is the question-level ALL of the pool of size N, for every N at once; read at N = 500, 1,000, 1,500, 2,000, 2,500, 3,500, 5,000, 7,500, 10,000 and 15,000. The ceiling of an order is the share of questions whose every gold is somewhere in it.

**The membership of every gold.** For each gold of each question: in A or not, in B or not, in C or not, in D or not (sixteen patterns, counted per set).

Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (384 questions; Prime 369).

## 3. Gates

- **G-U0.** The golds in a pool are between 0 and the question's golds and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, no node twice, on every question.
- **G-F1.** A pool has at most N nodes and at least min(N, the walk's nodes), on every question.
- **G-C1.** A pool holds every gold exactly when its order's completion position is at most N, on every question and variant (the completion positions and the pools are computed apart and must agree).
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1.** This page's `r4d` equals UNI6's recorded `r4d` (golds and nodes) on every development question.
- **G-R2.** UNI6's recorded three-list pools (`r3n1000`, `r3n1500`, `r3x`, `r3n3500`, `r3n5000`) hold every gold exactly when this page's completion position of F3 is at most their size, on every development question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions are exactly UNI1's (same ids); `choose` stops when they differ or when G-W1, G-R1 or G-R2 fails.
- **G-V4.** The module names no dataset in any branch; the self-test checks the variant and order names.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over the seven variants (`base` first): eligible = mean pool at most 2,500 nodes on every set; among the eligible the largest macro mean of ALL over the ten sets; ties to the smaller macro mean pool, then to the earlier variant in the table. Written to `outputs/uni7/choice.json`. If the choice is `base` or `r4d`, nothing more is run here (UNI6 Amendment 1 runs `r4d` held-out). Otherwise the chosen variant alone, with the walk beside it, is run on every other chunk in an amendment declared after the choice.

**Read (description; it chooses nothing).**
- Per set: ALL and mean pool of every variant on the development chunks, beside `base` and `r4d`, as differences; the macro row.
- The completion curve: per set and order, ALL at every N of the grid, the ceiling, the median and the 90th percentile of the completion position among the questions that complete; the macro curve of F and of F3.
- The need per set: the smallest N of the grid at which F (and each other order) reaches 0.95 ("over 15,000" when none does).
- The membership table: per set, the shares of golds in none of the four lists, in A only, B only, C only, D only, and in two or more.
- Beside these, GST1's per-set features and its bucket at k = 3 (`outputs/gst1/buckets.json`), as description.

The development chunks are three of each set's chunks; UNI1 section 10 found that on MuSiQue, Prime and Amazon they are more than 1.5 points from the held-out figure, so per-set needs on those sets carry that caveat.

## 5. Priors (written before any row)

- **J1.** G-U0, G-F0, G-F1, G-C1, G-W1, G-R1, G-R2, G-D1 and G-V3 hold on all ten sets.
- **J2.** The choice is one of the fed-back variants (`fm10`, `fm20`, `fm50`, `fm20n2100`).
- **J3.** `fm20` has a higher macro development ALL than `dm20` (the feedback beats the same number of dense seeds).
- **J4.** The choice's macro development ALL is at least 0.5 points above `r4d`'s.
- **J5.** The choice reaches 0.95 on at least six of the ten sets (`r4d`: five).
- **J6.** Under F at least eight of the ten sets reach 0.95 within 10,000 nodes, and F's ceiling is at least 0.97 on every set.
- **J7.** The golds in none of A, B, C, D are under 2 percent of the golds on every set.
- **J8.** The golds in C alone (the dense list beyond what the walk and both PPR orders hold) are at least 2 percent of the golds on Amazon and under 1 percent on 2Wiki, HotpotQA and SQuAD.

## 6. Rows

`screen --chunks 3` on the three development chunks of the ten sets (MAG three shards by chunk position, every other host set one; MultiHop-RAG on the laptop), beside UNI6 Amendment 1's held-out streams; then `read` per set and `choose`. All variants share one walk, one first PPR search and four E searches per question. PL8 stays undeclared; no link is changed here.

**Amendment 1 (30 Nov 2026 11:16 IST, implementation only; written before any row runs it).** Chunks not yet written are computed with `outputs/mp_unified/zfastx.py` (5811c36c), which swaps `zuni3.expand` and `zuni3.scores` for versions that give the same result bit for bit. The PPR search took 84 percent of a question (90.3 of 107.8 s on four MuSiQue questions on the host), most of it in a sort of the frontier (`np.unique`). The fast version adds the same entries in the same order into an array indexed by node id, so every mass is the same float and the node list is the same sorted array. Checks:
- the self-test (60 random graphs, cut and uncut);
- MuSiQue, 6 questions with 5, 10, 20 and 50 seeds: 24 searches and 48 re-weightings equal, 16.3 times faster;
- WebQSP on the host (2.6 million nodes), 3 questions: 12 searches and 24 re-weightings equal, 3.8 times faster;
- in every stream, the first 24 calls also run `zuni3`'s own functions, and the stream stops on any difference;
- the declared gates still check the end result: G-C1 and G-F0 on every chunk, and at the read G-R1 and G-R2, which compare the rows with UNI6's records question by question.

Nothing in the rule, the gates or the module (`zuni7.py` 817bc1ccd4863ee4) changes. Chunks already written stay as they are. The streams still running at 11:10 are stopped and started again under the fast version, which loses the work on their unfinished chunk.

## 7. Results

None yet.
