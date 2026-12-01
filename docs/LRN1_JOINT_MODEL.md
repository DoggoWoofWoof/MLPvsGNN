# LRN1: the joint model of each family on V0 (L1 of docs/LRN0_LEARNED_STAGE_PLAN.md)

Declared 1 Dec 2026 07:20 IST, in parts. **This commit declares part (b), the candidate tables, and what is built from them before any model exists. Parts (c) to (g), the models, the loss, the controls, the three reads and the calls, are one amendment each, committed before the first model row.** Nothing is trained and nothing is adopted here.

## 1. What L1 is, and what these parts leave to it

The plan's L1 trains, for each family, one model whose one score picks a question's 2,500 nodes out of a candidate set and orders them, beside a label-shuffled arm, and reads it three ways: the walk's coverage at 5,000, the pool at 2,500 against `u7n` (this read decides the carry) and the rank at 5 and 20.

L1 is built in two halves, in this order.
- **L1a, the score.** The candidate set is built by the parameter-free walks LRN0 L0 measured; the model learns the score over it. The reads are the three above, with the candidate set's own ceiling beside them.
- **L1b, the walk.** The learned, question-gated edge scorer and beam that generate candidates the lists do not hold. It is declared after L1a is read, because L0 found that most of what `u7n` misses is held by the union of the lists and lost to the order (union ALL 97.68 against `u7n`'s 94.87, its own RRF order 94.62 at 2,500), so the score is the first thing to measure. It is not dropped: MuSiQue (union 90.4) and Amazon (93.2) reach 0.95 only in a 50,000-node set.

LRN0 L0(c) (docs/LRN0_L0_CENSUS.md, sections 7 to 9) built the training questions' first-stage lists. Their cost per question, measured on 64 questions of each training carve, is in its section 9.

## 2. The candidate tables (part b)

**Module** `outputs/mp_unified/zlrn1b.py` (sha256 prefix `6fca4f716d6e09be`, self-test PASS, 26 checks). It imports `zbrg1`, `zdrp1`, `zgst1`, `zlrn0`, `zlrn0c`, `zpl3g`, `zpl5g`, `zuni1`, `zuni3`, `zuni6`, `zuni7`, `zuni9`, `zuni13` and edits none. Nothing here names a dataset.

**The question's candidates.** The 11 lists of UNI10 and UNI13 (A, B, C, D, Br, Dr, Bn, Dn, Bnq, Dnq, E) built by `zlrn0.census_range`'s own code, line for line, without the walker. The set's distinct lists are fused by RRF (k = 60, uncut; on a one-type set the seven distinct lists, G-L1). The first **M = 10,000** nodes of that order are the question's candidates. This is the order LRN0 L0 read. The share of development questions with every gold inside its first nodes (ALL, macro over ten sets) is 94.62 at 2,500, 96.52 at 5,000 and 97.60 at 10,000 (`u7n`: 94.87 at 2,500). A model that only reorders these candidates cannot pass 97.60, so the models are read at 5,000 and 10,000 as well as at the pool, and each read is set beside its ceiling. At 10,000, MuSiQue is 90.4 and Amazon 93.2; the other eight sets are 97.7 or more.

**A row of a table** holds, for one candidate:
- `pos`, its place in the fused order (0-based); `ids`, its node;
- `rk`, its rank in each of the 11 lists (1-based; 0 = not in the list; the lists as built, A uncut; ranks above 65,535 stored as 65,535);
- `cos`, its e3v cosine with the question (fp16);
- in a training table only, `lab` (1 = a gold of the question) and `w`, the weight of the row in the loss.

**A question's record** holds its e3v question vector (fp16), four numbers from the lists alone (the top-1 and the mean top-5 dense cosine; log(1 + the walk's size); log(1 + the fused order's size)), its number of golds, the golds inside the first 2,500, 5,000 and 10,000 candidates (`cov`), the golds inside `u7n`'s pool (`pool_u7n`; `u7` on a one-type set), and the non-gold candidates per position band (`bneg`).

**No gold enters a row at read time.** `lab`, `cov`, `pool_u7n` and `ng` are the question's answers; the models read none of them (the leakage gate of the plan's section 4).

**Two kinds of table.**
- **full:** every one of the first 10,000 candidates, weight 1. Questions that are read (development, select, held-out) are full tables, so is any question whose graph a model message-passes over.
- **sampled:** a training question. Every gold among the candidates is kept at weight 1. The other candidates are sampled in six position bands, [0,25), [25,100), [100,500), [500,2,500), [2,500,5,000), [5,000,10,000), up to 25, 75, 128, 160, 96 and 64 of each (a band with fewer non-golds keeps all of them). A kept non-gold's weight is its band's non-gold count over the number kept, so a band's weights sum to the band's size and a sampled listwise loss estimates the full one (gate G-B1). The draw is `numpy.random.default_rng([crc32(set name), question])`, so a re-run draws the same rows. About 550 rows per question.

**Row-level graph table** (`rows`): per node of the graph, from the graph alone, seven numbers (float16): log(1 + row length) in each of the three walk stores, log(1 + in-degree over the three), log(1 + distinct relation types in the node's row of the typed store), the relation entropy of that row in bits and the top relation's share. An empty row is (0, 0, 1). A graph with one relation type at most has distinct = 1 on a non-empty row, entropy 0, share 1 (the plan's table of relation features). A model reads a candidate's row by its node id.

**The populations and the rows.** Training and select questions are LRN0 L0(c)'s populations (`pops`, gates G-T0, all PASS); the development questions are the three development chunks (positions 0 to 2 of the eval carve).

| population | sets | questions | kind | rows (questions per row) |
| --- | --- | --- | --- | --- |
| fit / train | MetaQA 5,959, SQuAD 5,856, MuSiQue 4,601, HotpotQA 5,930, 2Wiki 5,928, WebQSP 1,202, MultiHop-RAG 224 (s1sel; laptop), Prime 6,162, MAG 7,993, Amazon 5,910 | 49,765 | sampled | MetaQA 2,000; SQuAD 1,500; MuSiQue 800; HotpotQA 300; 2Wiki 250; WebQSP 200; Prime 500; MAG 150; Amazon 400 |
| select / dev | the nine sets with one: the first 384 of each (WebQSP's 305 are all) | 3,377 | full | 384 each |
| development chunks | all ten | 3,825 | full | one row per set (three chunks) |

The select and dev rows (STaRK's `dev` split, the six package sets' select carves) are the early-stopping reads of the models; no weight is trained on them. MultiHop-RAG's 224 train questions are its fit (its select and dev reads are the development chunks only; the plan's section 4 fixes it as zero-shot in the left-one-graph-out read).

**Gates.**
- **G-B0 (development chunks):** every development chunk's table agrees with LRN0 L0's own chunk file (outputs/lrn0/<set>/scr_dev_c*.npz) for the same chunk: the same questions, the golds inside `u7n`'s pool, the gold counts, and the golds among the first 2,500, 5,000 and 10,000 of the fused order equal to L0's `r_fall` counts. So the lists are L0's.
- **G-B1 (every shard):** rows strictly increasing in `pos` and inside 10,000; a node once per question; every candidate in at least one list; every gold among the candidates kept at weight 1; `cov` nests and stays within `ng`; a full table has every position from 0; a sampled table's weights sum to each band's non-gold count.
- **G-F0 (every shard):** list A equals the engine's walk pool on every question (L0's G-F0).
- A shard that fails a gate writes its record and no table.

**Priors, written before the rows (what the tables will show, not what the models will do).**
- **B1:** G-B0 passes on all ten sets' development chunks.
- **B2:** the training questions' tables look like the development questions': per set, the share of questions whose every gold is inside the first 10,000 candidates differs from the development chunks' by at most 5 points, on every set. (A distribution shift between the training and the evaluation carve would show here first.)
- **B3:** seconds per question of the build are within 25% of LRN0 L0(c)'s `cost` figure of the same set (the table adds the rank matrix and the draw only).
- **B4:** the tables of all populations together take at most 10 GB.
- **B5:** the held-in golds: on MuSiQue and Amazon fewer than 95% of the training questions have every gold inside 10,000 candidates, and on the other eight sets 95% or more (L0's figures were 90.4 and 93.2 against 98.4 to 100 for the other sets at the full union).

**What is read from the rows.** Per set, per population: questions, rows, golds, the golds inside the first 2,500, 5,000 and 10,000 candidates and inside `u7n`'s pool, the share of questions with every gold inside each, the seconds per question and the CPU-hours. Nothing is trained and nothing is adopted: the figures say what the models can reach (the ceiling) and whether the training questions resemble the development ones.
