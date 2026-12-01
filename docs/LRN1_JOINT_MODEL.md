# LRN1: the joint model of each family on V0 (L1 of docs/LRN0_LEARNED_STAGE_PLAN.md)

Declared 1 Dec 2026 07:20 IST, in parts. **Part (b), the candidate tables, and what is built from them were declared before any model existed (section 2). Parts (c) to (g), the models, the loss, the controls, the three reads and the calls, are one amendment per family, committed before that family's first model row: section 3 is the MLP's (declared 07:38 IST); section 4 is the GNN's (declared 07:52 IST).** Nothing is adopted here.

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

## 3. Amendment 1: the MLP (L1a), declared 1 Dec 2026 07:38 IST, before any model row

**Modules.** `outputs/mp_unified/zlrn1d.py` (sha256 prefix `d5f8853df4758934`, self-test PASS, 28 checks): the tables per set, the 31 row numbers, the graph vector, the shuffled labels, the reads and the calls. `outputs/mp_unified/zlrn1m.py` (`5115a1de9e886826`, self-test PASS, 18 checks): the model, the loss, the training loop, the report. A code check ran on MultiHop-RAG's 224 training questions for 20 steps (one epoch, the true arm; its dev chunks sit at ALL 100.00 at every K, so it says nothing about the model); no figure of any other set was read. Nothing below was tuned.

### 3.1 The model

**Input of a row** (31 numbers, from the table and the row-level graph table; no node vector, no gold): for each of the 11 lists the log of 1 + the rank over the log of 65,536 (0 if absent) and a presence flag (22); the log of 1 + the position in the fused order over the log of 10,001; the e3v cosine of the question and the node; the seven row-level graph numbers of section 2, each scaled (the six logs and the entropy by 0.1, the share as it is).

**Input of a question** (83 numbers): the e3v question vector's linear projection to 32; the four list numbers (top-1 and mean top-5 cosine, log walk size over 12, log fused size over 10); the graph's vector, 47 numbers = EXH1's G view (outputs/exh1/taxonomy.json) without its two question columns (`Q_words_per_question`, `D_seed_row_ratio_log10`), standardised by the mean and the standard deviation of the graphs the model is trained on. The row order of the ten graphs is read against three known values at load, and the load stops if it differs.

**Network:** the row goes through a linear layer to 128 units and a ReLU; the question input goes through a linear layer to 64 and a ReLU and a linear layer to 256, which is read as a scale and a shift of the row's 128 units (the question gates the row); then 128 to 64, a ReLU and 64 to 1. 71,329 weights. The score of a row reads that row and its question's numbers only: no other candidate, no node state, **no message passing, no normalisation over the question's other rows** (the self-test changes one row and checks the others' scores do not move).

### 3.2 The loss: one score, a rank term and a pool term

For a question with golds G among its rows (a question with no gold among its candidates is not trained on), rows j with weight w_j (a gold 1; a sampled non-gold its band's non-gold count over the number kept, so the sampled sums estimate the full table's):
- **rank term:** the mean over golds g of -log( e^{s_g} / ( sum over golds e^{s} + sum over non-golds w_j e^{s_j} ) ), the listwise softmax;
- **pool term:** C_g = sum over non-golds w_j · sigmoid(s_j - s_g), the soft count of non-golds above gold g in the full table's units; the term is the mean over golds of max(0, log(1 + C_g) - log 2,500), zero for a gold whose soft rank is inside 2,500 and growing with the log of how far outside it is.

The loss of a question is the sum of the two terms, of a batch the mean over its questions, with no other weight. The same score therefore ranks the candidates and cuts the pool.

### 3.3 Training

Set-balanced sampling: a draw picks one of the training sets uniformly, then one of its questions that holds a gold among its candidates; 64 draws a step, 800 steps an epoch (a question may repeat). Adam, learning rate 2e-3, no weight decay, at most 12 epochs, the best epoch kept by the macro ALL at 2,500 over the select tables (the nine sets' select/dev tables, full, true labels, 3,377 questions; a set without one adds none), stopping after three epochs without a rise. Torch seeds and the sampler's seed are the run's seed. The numbers in this paragraph and in 3.1 are fixed here and not searched.

### 3.4 Arms and folds

| arm | what differs from the true model |
| --- | --- |
| `true` | as above |
| `shuf` | the labels of the kept rows are permuted within each question and position band, the gold count of each band kept and the weights following the labels (`zlrn1d.shuffled_labels`); the select reads use the true labels. It can learn only what the position bands alone say: the fused order's own prior |
| `nograph` | the graph vector is zero in training and reading |
| `swap` | every set's rows get the next set's graph vector (the ten sets in the order of D.SETS, cyclic) in training and reading |

| fold | trained on | read on | runs |
| --- | --- | --- | --- |
| `in` | all ten sets' training tables | the ten development chunk tables | 4 arms x seeds 0, 1, 2 = 12 |
| `logo-<set>` | the other nine | the held-out set | `true` and `shuf`, seed 0, ten sets = 20 |
| `stress` | the eight sets without MetaQA and WebQSP | MetaQA and WebQSP | `true` and `shuf`, seed 0 = 2 |

MultiHop-RAG trains on its 224 fit questions in every fold that holds it and has no select table. In `logo-multihoprag` it is read zero-shot. The graph vectors are standardised by the graphs of each fold's training sets.

### 3.5 Reads and calls

**Reads** (development chunks, full tables, the first K of the model's order, per set and as the macro over the sets read): the share of questions with every gold inside the first 2,500 (ALL, the pool read), 5,000 and 10,000; ALL and the mean share of golds (PR) inside the first 5 and 20; beside them `u7n`'s ALL, the fused order's ALL at 2,500 and 5,000 and the candidate set's ceiling at 10,000 (the table's own columns). In `in` a question's flag is the mean over the three seeds of the arm. The rank read against the MLP and the GNN of record (`zrckpn`, GNX) on their fixed pools is a later reading, made from these files.

**Calls.** The unit is the question. For each set and for the macro (each set's questions resampled on their own, then the mean over sets): the paired difference in points with a paired bootstrap of 2,000 resamples (seed 0): ABOVE if the lower end of the interval is above +1.0, BELOW if the upper end is below -1.0, LEVEL otherwise (the JNT1 convention). Pairs read: `true` against `u7n`; `true` against the fused order; `shuf`, `nograph` and `swap` against `true`.

**Carry** (the plan's section 4), decided on `in`: (a) the macro of `true` is at least +1.0 above `u7n`; (b) no set of `true` is more than 1.0 below `u7n`; (c) `shuf` is BELOW `true` on every set **with room**, a set with room being one whose candidate ceiling at 10,000 is at least 1.0 above `u7n` on the development chunks (on any other set a model has less than a point to gain and the call cannot be BELOW). The reading lists the sets without room. `nograph` and `swap` are read as the plan's section 3 says: if either is LEVEL with `true` the graph-level inputs carry nothing. `logo` and `stress` are the generalisation claim and are read beside it, without a carry of their own here. Held-out chunks are not read.

### 3.6 Priors, written before the rows

- **M1:** on the select tables, `true`'s best epoch beats the fused order's macro ALL at 2,500 (the select tables' own `cov` column).
- **M2:** the macro of `in` `true` at 2,500 is at least 0.5 above `u7n` (94.87 on the development chunks) and less than 2.0 above it.
- **M3:** `shuf` is within 0.5 of the fused order's 94.62 macro, because it can learn only the band prior.
- **M4:** `nograph` and `swap` are each within 0.5 of `true` on the macro (a graph vector of 47 numbers on rows of 31 adds little at V0).
- **M5:** `logo` `true` is within 1.0 of `in` `true` on the macro of the ten held-out sets.
- **M6:** the gain over `u7n` sits on the sets with room (MuSiQue, Amazon, MetaQA, Prime, MAG), and no set outside them is more than 0.5 above `u7n`.
- **M7:** the model's order at 5,000 is above the fused order's macro 96.52, and at 10,000 it equals the candidate ceiling, 97.60, by construction.

### 3.7 Rows

One row per run: `lrn1m-<fold>-<arm>-s<seed>`, 4 CPUs, a size asked from the measured peak of the first (in the files `outputs/lrn1/m/<fold>/<arm>_s<seed>/`: `model.pt`, `record.json`, `read_<set>.npz`). They start when the tables of every training set and of the select and development reads they use exist on the host (the tables' own gates have passed: a shard that failed has no file). The report is `zlrn1m.py report --fold in|logo|stress`.

## 4. Amendment 2: the GNN (L1a), declared 1 Dec 2026 07:52 IST, before any GNN row

The GNN scores the same candidates with the same inputs as the MLP and adds message passing over the edges among them. What separates the two families is message passing and nothing else, so the arm `noedge` (the GNN with its edges deleted) is the control that isolates it.

**Modules.** `outputs/mp_unified/zlrn1e.py` (sha256 prefix `a9326f2561e13180`, self-test PASS, 11 checks): the edges. `outputs/mp_unified/zlrn1g.py` (`a7edb7c5b2e1bca0`, self-test PASS, 8 checks): the model, the training loop, the report. It imports `zlrn1d.py` (`d5f8853df4758934`) and `zlrn1m.py` (`5115a1de9e886826`) as declared in section 3 and edits neither.

### 4.1 The edges

For a full table (a question's first 10,000 candidates), every entry (u, v) of one of the walk's three stores (the stores of `zlrn0`'s walk, in the engine's order) with both ends among the question's candidates is an edge. Then:
- **one edge per pair:** a pair found in several stores is one edge whose numbers are the largest of each;
- **the cap:** each node keeps its **8** incoming edges from the candidates that stand first in the fused order (a candidate's row index is its position, so the smallest source); a node with fewer keeps all.

**An edge's 8 numbers** (float16), from the graph and the question vector alone, never a gold: three store flags (several-hot); 0.5 · log(1 + the relation ids on the entry); the mean over the entry's relation ids of three relation numbers (0.1 · log(1 + the relation's entries), 0.1 · log(1 + entries per distinct source), 0.1 · log(1 + entries per distinct target), from the graph's typed store); the largest cosine between the question vector and the name vector of the entry's relations. A graph with one relation type has 0.5 · log 2 on a typed entry and zero for the other four; an entry of a structural store has no relation and zeros. The model adds a ninth number, the direction (every edge is read both ways).

**Probe** (the measurement that sized the cap, 16 development questions each, run before this declaration; no table was changed). Before the cap, the pairs among a question's candidates: MetaQA 71,357 (9,558 candidates; 7.5 a node), SQuAD 784,052 (7,562 candidates; 104 a node), MultiHop-RAG 50,160 (609 candidates; 82 a node). After it: 46,582, 58,478 and 4,856; 0.93, 1.17 and 0.10 MB a question; 0.04, 0.47 and 0.01 seconds a question; the share of candidates with an incoming edge 98.9%, 98.0%, 99.8%. The other seven sets are probed with the same module when their tables exist and are read in the results.

### 4.2 The GNN's tables

The MLP's training tables are sampled (about 550 rows a question), which cuts the graph a message crosses, so the GNN trains on **full** tables:
- **training:** the first 512 questions of each training population (the fit carve; STaRK's train split; MultiHop-RAG's 224 whole; WebQSP's 512 of 1,202), 5,120 questions built full by `zlrn1b.py build --full --out outputs/lrn1g`, in shards of 128 questions;
- **select and development:** the select/dev tables of section 2 (3,377 questions) and the development chunk tables (3,825), which are already full, in `outputs/lrn1`.

Their edges are files `<root>/e/<set>/<stem>.npz` (the questions' ids, `eoff`, `src` and `dst` as int16, `ef` float16) next to the table of the same stem. **G-E1** (every edge file): the question ids equal the table's, every edge end is inside its question's rows, and the weights of the GNN's training tables are 1 (the builder's own gates G-B1 and G-F0 hold on every shard). A shard or edge file that fails a gate has no file.

### 4.3 The model, the loss, the training

**Inputs** are the MLP's: a row's 31 numbers and a question's 83 (section 3.1). **Network:** the row and the question gate go through the MLP's first stage (a linear layer to 128 units and a ReLU, the question-gated scale and shift) to give each node's state; then **two rounds** of message passing. In a round the message from u to v is a linear map of u's state, weighted by a gate in (0, 1) from a 32-unit layer on u's state, v's state, the edge's 9 numbers and v's question context; v's new state is the ReLU of its old state plus a linear map of its old state and the gate-weighted mean of the messages (their sum over 1 plus the sum of the gates). The score is the MLP's last two layers on the final state. 191,331 weights. The scores of the rows of a question read that question's edges, not another question's (the self-test checks a batch scores each question as it does alone, and that the scores follow a permutation of the nodes).

**Loss** is section 3.2's, on a full table: every gold weight 1 and every non-gold weight 1, so the rank and pool terms are exact. **Training** is section 3.3's, with one question a draw: 4 draws a step, 1,000 steps an epoch, Adam at learning rate 1e-3, at most 12 epochs, best epoch by the macro ALL at 2,500 over the select/dev tables, patience 3. Fixed here, not searched. The GNN trains on 5,120 questions a pass against the MLP's 49,765, so a gap between the two families is read beside `noedge`, which has the GNN's training questions and no edges.

### 4.4 Arms, folds, reads and calls

Arms as section 3.4 and one more: **`noedge`**, the same network with every edge deleted in training and reading. Folds as section 3.4. Seeds: `true` and `noedge` 0, 1, 2; `shuf`, `nograph` and `swap` 0. Runs: `in` 3 + 3 + 1 + 1 + 1 = 9; `logo` `true` and `shuf` ten sets each, seed 0 = 20; `stress` 2. Reads and calls: section 3.5, plus two pairs, `noedge` against `true` (what message passing adds, set by set and as the macro) and the GNN's `true` against the MLP's `true` (the same 3 seeds' flags). The carry rule is section 3.5's, decided on `in` for the GNN on its own.

### 4.5 Priors, written before the rows

- **G1:** after the cap every set has at least 1.0 edge a candidate on average and at least 80% of its candidates with an incoming edge.
- **G2:** extracting the edges takes at most 1 second a question on every set; the GNN's tables and edges together take at most 25 GB.
- **N1:** `noedge` is within 1.0 of the MLP's `true` on the macro (it has the MLP's inputs and loss and a deeper network).
- **N2:** `true` is at least 0.5 above `noedge` on the macro; the gain is largest on the sets whose candidate graphs are densest and most informative (the multi-hop sets), and no set loses more than 1.0.
- **N3:** `shuf` is within 0.5 of the fused order's 94.62 on the macro, as the MLP's.
- **N4:** `nograph` and `swap` are each within 0.5 of `true`.
- **N5:** the GNN's `true` is not more than 2.0 above `u7n` on the macro of `in`.

### 4.6 Rows

Tables: `lrn1g-<set>-<label>-<lo>`, 1 CPU, memory asked from the sampled builder's measured peaks (2Wiki and HotpotQA 20 GB, WebQSP 10, MAG 11, Amazon 8, Prime 5, the others 4). Edges: `lrn1e-<set>`, 1 CPU, after every table of the set exists. Models: `lrn1g-<fold>-<arm>-s<seed>`, a quarter of the GPU, 20 GB of memory (each holds about 14 GB of tables and edges); files `outputs/lrn1/g/<fold>/<arm>_s<seed>/`. The report is `zlrn1g.py report --fold in|logo|stress`.
