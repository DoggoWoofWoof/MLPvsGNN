# LRN2: the learned walker, from the dense list over S and R

Declared 1 Dec 2026 17:51 IST, before any pack or model row. Nothing is adopted here.

## 1. What LRN2 is

LRN1 scores a fixed candidate table: the first 10,000 nodes of the 11 lists' fused order, built by the parameter-free walks. LRN2 takes that table away. The model starts from one list, the question's dense top 1,000 (e3v), and walks the S+R graph itself: each round it decides which nodes of its set to expand, scores what the expansion reached together with what it holds, keeps the best, and goes on. After the last round its set is ordered by its own score; the first 2,500 nodes are the pool and the order is the ranking. The walk, the pool and the order are one model's.

What the model never sees: no rule-walk list, no fused order, no list of the 11 but the dense one, no rule pool and no stored walk. Its graph is the walk stores of the canonical layout (S, and R = rule links and rule NER); the kNN store K is empty and stays out. One configuration runs on all ten sets; nothing in the code names a dataset. Relation numbers of the typed store are inputs, as graph features.

LRN1's rows go on as the reference: the same training, select and development questions, so the two compare question by question.

## 2. The packs (module `zlrn2p.py`)

The walker reads no engine at training time. `zlrn2p.py pack` builds, per set, from the engine's own arrays:

- **The graph pack** `outputs/lrn2/g/<set>/`: each walk store's rows (`s<k>_indptr.npy`, `s<k>_col.npy`), the in-rows of their union (`t_*.npy`, for the training labels only), the relation name vectors of the typed store (`rv.npy`), and `graph.json`, which points by path and sha256 to the relation arrays (`outputs/uni13/<set>/rels.npz`), the e3v node vector shards and LRN1's row table (`outputs/lrn1/t/<set>/rowfeat.npy`, seven graph numbers per node, no gold). Node vectors are not copied. **Gate G-W0:** the kNN store holds 0 entries; the vector shards hold one row per node; the row table is [nodes, 7]; the relation file is the recorded one; every stored column is a node; each store reloads equal to the engine's.
- **The question packs** `outputs/lrn2/q/<set>/{train,select,eval}.npz`: question ids, vectors (fp16), the dense top 1,000 and their cosines, the golds; `eval` also holds the gold count inside `u7n`'s pool (a comparison column, never an input). `train` and `select` are LRN1's training (fit/train) and select (select/dev) questions, in the order of LRN1's tables; `eval` is the development chunks (`order[0:3]` of the eval carve). **Gate G-W2:** `eval`'s questions are the three chunks' ranges; every population's questions, gold counts and vectors equal LRN1's tables'.

## 3. The walk (module `zlrn2w.py`)

A question's walk holds a set P, at first the dense top 1,000 (N0). Then three rounds (R = 3), each:

1. **Frontier.** The unexpanded nodes of P with at least one store entry, ordered by the expansion head e (ties to the earlier node), are taken in turn up to 512 nodes (KMAX) and 20,000 store entries (EBUD); a node whose row does not fit what is left of the entry budget is passed over and stays unexpanded.
2. **Expansion.** Every store entry of the frontier is followed. A reached node not in P joins the scored set S = P plus the reached nodes. Each reached node's walk numbers grow (below), and each followed entry becomes an edge of the walk (one per node pair; the largest of each edge number over the stores).
3. **Score and keep.** The model scores S. P keeps all it held, then the 2,000 reached nodes with the highest r (BR) and the next 1,000 by e (BE). So P holds at most 1,000 + 3 x 3,000 = 10,000 nodes.

After round 3 the model scores P once more; P ordered by r (ties to the earlier node) is the walk's answer: its first 2,500 nodes are the pool, its first 5 and 20 the rank reads.

The budgets were set from a trial probe (section 9): on 32 questions of a set, the dense top 128 nodes cost a median of 1,360 store entries on MetaQA and 14,440 on SQuAD, and MetaQA's golds two hops out hang off dense seeds ranked 233 at the median. A node count binds on the sparse graphs and the entry budget on the dense ones.

## 4. The model

**A node's 22 numbers** (computed before scoring, from the node and from how the walk reached it): its e3v cosine with the question; in the dense list (flag) and log(1 + dense rank)/log(1,001) (1 when absent); the hop at which it was reached (one-hot 0 to 3); LRN1's seven row numbers (scaled as in LRN1); log(1 + entries reaching it)/5 in all and per store; the largest cosine and the largest dense flag among the nodes it was reached from; the largest question-relation cosine on the typed entries reaching it; expanded (flag).

**The question context:** a projection of the question vector (1,152 to 32); three numbers (the dense top-1 cosine, the mean of the top 5, the round over 3); the set's graph vector (EXH1's 47 graph numbers, standardised over the training sets' graphs, as LRN1).

**Two families, two heads each** (r: the node is a gold; e: expanding it leads to a gold the walk does not hold).
- **wm**, no message passing: the node's numbers to 128 units, gated by the question context (a scale and a shift, LRN1's form), then 64 units, then the two heads. 70,178 weights.
- **wg**, its own encoder and two rounds of LRN1's question-gated message passing (`zlrn1g.Layer`) over the walk's own edges, both directions, each edge with its 8 numbers (LRN1 section 4.1: store flags, relation count, the three relation numbers, the largest question-relation cosine) and a direction flag. 190,180 weights. It is trained from its own start, not from wm.

## 5. Labels, losses and training

**States.** A walk has four scored states, s_0 (the dense set) to s_3. Each training state keeps its numbers and two labels: y (the node is a gold) and ye (the node lies within 3 - t hops of a gold P does not hold after the keep, along the stores' edge directions; a search back from those golds over the in-rows, at most 2,000,000 entries a depth, a depth past that cut and counted). Labels are made from the training question's own golds and never enter a read.

**Loss per state:** LRN1's rank and pool terms (`zlrn1m.question_loss`, every node of S weighted 1) on r; and, for t < 3, a listwise term on e over S's unexpanded nodes (minus the mean log-softmax of the ye nodes). A state with no gold in S has no rank or pool term; one with no ye node has no e term. The loss of a batch is the sum over its walks' states over the batch size.

**Training** (DAgger-style, on-policy): a step walks 8 training questions with the current model and no gradient, recording each state; then the recorded states are scored again with the gradient and one Adam step is taken. In epoch k a walk is, with probability 0.5^(k+1), led by the labels: its frontier takes the ye nodes first and its keep keeps every gold and ye node reached. An epoch is 3,000 walks, sets drawn evenly, then a question at random among those with a gold. Learning rate 2e-3 (wm), 1e-3 (wg). At most 12 epochs; after each, 48 fixed select questions per set are walked by the model alone and the macro ALL@2500 picks the best epoch (patience 3). MultiHop-RAG trains on its fit questions and has no select questions, as in LRN1.

## 6. Arms, folds, reads and calls

### 6.1 Arms and folds

- wm: `true` (seeds 0, 1, 2); `shuf` (each training question walks to the golds of another question of its set, a fixed derangement per seed: the walk and the score can learn only what does not depend on the question); `fixfront` (the frontier and the e part of the keep by e3v cosine, not learned; no e loss): is the learned frontier worth anything.
- wg: `true` (seeds 0, 1, 2); `shuf`; `noedge` (the walk's edges removed: wg's encoder without message passing).

Fold `in` (train on every set's training questions, read every set's development chunks). Leave-one-set-out is a later amendment, after `in` is read.

### 6.2 Reads

Development chunks of all ten sets (3,825 questions), each question walked by the trained model alone. Per set and as the macro over sets: ALL at 5, 20, 2,500, 5,000 and 10,000 of the walk's order (a gold outside the order is not found); PR at 5 and 20; beside them `u7n`'s ALL@2500 (macro 94.87), the dense top 1,000's ALL, seconds per question, and LRN1's MLP and GNN of record (fold `in`, `true`) on the same questions. In `in` a question's flag is the mean over the arm's seeds.

### 6.3 Calls and the carry

The calls are LRN1's (its section 3.5): the unit is the question; for each set and for the macro (each set's questions resampled on their own), the paired difference in points with a paired bootstrap of 2,000 resamples (seed 0): ABOVE if the lower end is above +1.0, BELOW if the upper end is below -1.0, LEVEL otherwise. Pairs: `true` against `u7n`; each control against `true`; `true` against LRN1's MLP and GNN (beside, not part of the carry).

**Carry**, per family, decided on `in`: (a) the macro of `true` is at least +1.0 above `u7n`; (b) no set of `true` is more than 1.0 below `u7n`; (c) `shuf` is BELOW `true` on every set with room, a set with room being one where `u7n`'s ALL@2500 on the development chunks is at most 99.0 (elsewhere a model has less than a point to gain). The report lists the sets without room. Held-out chunks are not read.

## 7. Priors, written before the rows

- **W1:** wm `true`'s ALL@10000 (its whole kept set, which always holds the dense 1,000) is at least 3.0 above the dense top 1,000's ALL on MetaQA and WebQSP.
- **W2:** wm `true`'s macro ALL@2500 lies between 93.87 and 96.87 (`u7n` -1.0 to +2.0).
- **W3:** on WebQSP, wm `true` is ABOVE `u7n` (92% of its one-hop golds hang off a dense seed among the first 8).
- **W4:** MuSiQue stays below 95 at 2,500 for both families (its misses are in the order among nodes the dense list already holds).
- **W5:** `shuf` is BELOW `true` on every set with room, for both families.
- **W6:** `fixfront` is BELOW wm `true` on MetaQA (its two-hop golds hang off seeds a cosine frontier ranks late).
- **W7:** wg `true` is LEVEL with wm `true` on the macro; `noedge` is LEVEL with wg `true`.
- **W8:** a read walk takes under 1 second a question on eight of the ten sets.

## 8. Rows

- **Packs:** `lrn2p-<set>`, one per set, 1 CPU, `zlrn2p.py pack --ds|--kb <set> --host`; MultiHop-RAG's needs its laptop-only first-stage file pushed first.
- **Models:** `lrn2-<family>-in-<arm>-s<seed>`, 4 CPUs (4 torch threads), env `mpr-cpu`: wm `true` s0 to s2, `shuf`, `fixfront`; wg `true` s0 to s2, `shuf`, `noedge`. Files in `outputs/lrn2/<family>/in/<arm>_s<seed>/`: `model.pt`, `record.json` (epochs, losses, label cuts, select macro), `read_<set>.npz`. They start when every pack's gates have passed.
- **Report:** `zlrn2w.py report --fold in` writes `outputs/lrn2/report_in.json`.
- **Cost** (trial, untrained, 16 MetaQA training questions, 2 threads): wm reads a question in 0.19 s and a training walk with its loss costs 0.29 s (P 9,201 nodes, 1,391 nodes expanded, 23,574 entries followed); wg 0.31 s and 1.20 s. Gathering 20,000 node vectors costs 0.09 to 0.13 s on seven sets (section 9). So roughly 15 to 30 minutes an epoch for wm and 1 to 2 hours for wg, and 15 to 40 minutes for the read of 3,825 questions. The size of the first row is measured and the others asked from it.

Modules: `zlrn2p.py` (sha 42922f3741a29e45, self-test PASS 5 checks), `zlrn2w.py` (sha 7169c6a35d62e7cf, self-test PASS 33 checks on a toy graph: the frontier's two budgets, expansion, labels, keep by r then e, the oracle's forced keep, compaction, both families' rollouts and gradients, the weight counts, the reads and the report's carry).

**Checkpoints (added 1 Dec 2026 17:53 IST, before any row; the method is unchanged).** A row saves its model, optimizer, random states and place every 25 steps (200 walks) and after each epoch, and writes each set's read file whole; rerun under the same command it resumes there and keeps the reads it finished. `zlrn2w.py` sha 112abb3c6980dfab, self-test PASS 40 checks (the 33 above; training end to end on the toy; a run stopped in its second epoch and resumed ends with weights equal to an unbroken run's).

**Short dense lists (1 Dec 2026 17:56 IST, before any row).** MultiHop-RAG's graph has fewer than 1,000 nodes, so its dense list holds every node (609). The question pack pads such a list with -1 and G-W2 asks for min(1,000, nodes) distinct nodes; the walk drops the padding. A pack of full lists is the same under either version (the first sets' packs were built under `zlrn2p.py` 42922f3741a29e45). `zlrn2p.py` sha 6159e9c0b4c26b1a (PASS 5 checks), `zlrn2w.py` sha de16f064c0001381 (PASS 41 checks: adds a padded start).

**Gradients state by state (1 Dec 2026 18:25 IST, before any row; the method is unchanged).** A step's gradients are taken one recorded state at a time: each state's terms, divided by the batch's 8 questions, go backward on their own and the gradients add up in the weights, instead of one backward over the loss of all 8 questions' 32 states. The gradient is the same up to floating-point rounding (the self-test compares both on the toy for both families with `allclose`, rtol 1e-5); only one state's graph is held at a time. Its cause: a first smoke run (GNN walker, five sets, 80 training questions) peaked at 8.01 GB private with the whole-batch backward; the same run on eight sets with this change peaked at 2.90 GB (load of all ten sets: 2.89 GB held, 4.11 GB at its peak while WebQSP's relation arrays load). Row asks: wm 6 GB, wg 7 GB. `zlrn2w.py` sha 5edbf031093d6205, self-test PASS 43 checks (adds this equality and the two rollouts' gradients). The smoke runs are trials, not records (`outputs/lrn2_trial`, not committed): a GNN row's training walk with its loss cost 2.4 s a question on the busy host with 4 threads (about 2 hours for 3,000 questions an epoch), a read 0.2 to 2.1 s a question (2Wiki slowest).

**Device (1 Dec 2026 21:19 IST, before any row's read; the method is unchanged).** `train` and `time` take `--device cpu|cuda` (default cpu, so a row started without it is as before). On `cuda` the model, its tensors and the graph vectors live on the card; the walk, the labels and the data stay numpy on the CPU, as the rollout hands each state's numbers to the model and takes its scores back. A checkpoint loads on either device (`map_location` cpu; `model.pt` is saved from the CPU), so a row started on the CPU continues from its checkpoint on the card and the reverse; the epoch history records each epoch's device. The CPU path computes what it did; a row that changes device keeps its weights and optimizer, but its continuation is not bit-equal to an unmoved row's (scatter adds on the card are not bitwise repeatable). The self-test adds, on a host with a card, that one rollout's losses and gradients on the card equal the CPU's (rtol 1e-4 for the losses, 1e-3 for the gradients). `zlrn2w.py` sha 777e33b61f5a883b, self-test PASS 43 checks on the CPU path.

## 9. The trial probe (not a record)

`outputs/lrn2_trial/probe_hops.py`, 32 questions of development chunk 0 per set, nothing trained: the shortest distance over the S+R stores from the dense top 1,000 to each gold.

| set | golds | in the dense 1,000 | 1 hop | 2 hops | 3 hops | top 128's entries (median) |
|---|---:|---:|---:|---:|---:|---:|
| 2Wiki | 78 | 74.4% | 23.1% | 2.6% | 0.0% | 3,584 |
| HotpotQA | 64 | 93.8% | 6.2% | 0.0% | 0.0% | 2,446 |
| MetaQA | 519 | 14.1% | 33.3% | 42.2% | 10.4% | 1,360 |
| MuSiQue | 96 | 94.8% | 4.2% | 1.0% | 0.0% | 10,905 |
| SQuAD | 32 | 90.6% | 9.4% | 0.0% | 0.0% | 14,440 |
| WebQSP | 169 | 21.9% | 76.9% | 1.2% | 0.0% | 1,918 |
| Prime | 58 | 63.8% | 27.6% | 8.6% | 0.0% | 6,894 |
| MultiHop-RAG | 82 | 100.0% | 0.0% | 0.0% | 0.0% | 10,864 |
| Amazon | 144 | 93.1% | 6.2% | 0.7% | 0.0% | 2,618 |
| MAG | 102 | 78.4% | 17.6% | 3.9% | 0.0% | 6,118 |

Every gold of these 320 questions lies within 3 hops of the dense top 1,000. MultiHop-RAG's dense list holds all 609 nodes, so its golds are all in it and its gain can only come from the order; Amazon and MAG reach every gold within 2 hops. The last three rows were probed after the declaration (MultiHop-RAG's first try stopped on a laptop-only input, since pushed). Reach alone is not a pool: on MetaQA the median new nodes at hops 1, 2 and 3 are 8,048, 21,142 and 13,238 of 43,234, so three unpruned hops hold nearly the whole graph and what the walk keeps and how it orders it decide. The trial files stay in `outputs/lrn2_trial/` and are not committed.

## 10. Version 2 (declared 2 Dec 2026 01:15 IST, before any version-2 row)

**Why.** Version 1's first reads (development chunks, ALL@2500, macro over the ten sets; `u7n` 94.87): wg true s0 93.18, wm true s0 92.03, wm true s1 91.81, wm fixfront 91.93, wg shuf about 38.8. Version 1 is NOT carried on these reads. The learned frontier is level with the cosine frontier (fixfront) and spends the 20,000-entry budget of a round on a few long rows (MuSiQue: 73 nodes expanded in a whole walk, SQuAD 75, MAG 178; fixfront 800 to 1,500), and the expansion loss stays at 7.3 to 7.5 through training. The rows still running for version 1 were stopped as superseded (wg true s1, true s2, noedge s0; LRN1's GNN shuf s0 and noedge s2, user's call); their checkpoints are kept.

**Trial probes behind the changes (not records; `outputs/lrn2_trial`, not committed; nothing trained).** (a) Cost-aware frontier on the saved version-1 models, every question of the development chunks: the frontier takes unexpanded nodes by `e - 0.5 * log(1 + row length)` and nothing else changes. wg true s0: macro 93.18 to 94.84 (MAG 90.89 to 96.35, MetaQA 87.24 to 92.19, MuSiQue 80.73 to 85.42, WebQSP about 93.0 to 95.31, Prime 93.22 to 92.41, Amazon 89.58 to 89.32, HotpotQA 100 to 99.48), ALL@10000 macro 97.18. wm true s0: 92.03 to 92.76 (MuSiQue +6.5, MAG +1.6, WebQSP 93.23 to 89.84). The 0.0 setting of the probe equals each row's saved read. (b) The expansion label on the model's own walks over 24 training questions a set (wg true s0): at round 0 the declared label marks 8 to 34% of the 1,000 candidates and the learned frontier's picks are barely richer in positives than the candidates (MetaQA 31.8% against 30.8%, 2Wiki 29.4 against 21.9, Amazon 30.4 against 26.1, MAG 8.3 against 8.3); after round 0 almost no candidate is a positive, and the positives that remain are long rows (median row length 300 to 1,940 against 15 to 150 for all candidates). The declared label is also cut by the label search's budget at depth 3, so it misses positives that the one-hop-shorter search below finds (Prime round 0: 19.2% against 32.8%). MuSiQue's training walks have no positive at all.

**The changes** (module `outputs/mp_unified/zlrn2v.py`, which runs `zlrn2w.py` with these three changes and nothing else):
1. Cost-aware frontier: the unexpanded nodes are taken by `score - LAMF * log(1 + row length)`, LAMF = 0.5, in every walk (reads, select reads and training walks); KMAX and EBUD as declared.
2. Gain label for the expansion head: a node is an e positive when it is unexpanded and its expansion reaches at least one node the kept set does not hold that lies within (rounds left - 1) hops of a gold the kept set does not hold (0 hops: the gold itself). The label search reads at most GBUD = 4,000,000 store entries a state, candidates by ascending row length; the rest count as no gain and the state as cut. The loss, the oracle's frontier and the oracle's forced keep read this label where version 1 read its own.
3. Select: 128 fixed questions a set (was 48).

A row may start from the version-1 `model.pt` of its own family and arm (`--init`; the record names the file and its sha256). Rows write to `outputs/lrn2/v2/<family>/in/<arm>_s<seed>/`; `zlrn2v.py report` reads that tree. Self-test PASS 16 checks (the frontier on the declared case and the cost turning the order; the gain label on the toy against the declared one, depth 1, held golds, the budget cut, clean scratch; oracle rollouts with gradients for both families; `--init`; an end-to-end training run writing the version-2 record; restoring `zlrn2w.py`). `zlrn2v.py` sha a7f5d795808d9065 on `zlrn2w.py` 777e33b61f5a883b.

**Rows and the order of work (user, 2 Dec: no controls before the true model improves).** First `true` s0 of each family on the card, each from its own version-1 model: `lrn2v-wm-in-true-s0` and `lrn2v-wg-in-true-s0`. The bar for a version-2 row is its own starting point under change 1: the full-chunk probe above (wg 94.84, wm 92.76), and then `u7n` +1.0. A row whose select macro does not rise over its first three epochs is stopped. Seeds 1 and 2 and the controls (shuf, fixfront, noedge) are submitted only after a `true` row clears its bar; the carry (section 6.3) is unchanged and needs them.

## 11. Version 3: the final ranker (declared 2 Dec 2026 02:12 IST, before any version-3 row)

**Why.** Inside the walker's final kept set the order is the lever: under version 2's frontier the saved version-1 wg true s0 walker's whole kept set holds every gold on 97.18% of the development-chunk questions (macro ALL@10000) but its own r puts them in the first 2,500 on 94.84%. A trial ranking bench (`outputs/lrn2_trial/rank_dump.py`, `rank_bench.py`; not records, not committed) froze that walker's final sets (300 random trainable training questions a set; every development-chunk question) and fitted second models on them alone. Each fit picks its epoch on 50 held-out training questions a set (ALL@2500 + 0.01 R@20); the development chunks were read once per fit, so the choice below was also seen on the questions version 3 will be read on, and the version-3 row is read on more training data under a larger walk, not on the bench's numbers.

| ranker (development chunks, macro) | ALL@2500 | R@5 | R@20 | MRR | held-out ALL@2500 / R@20 at the pick |
|---|---:|---:|---:|---:|---:|
| the walker's own r | 94.84 | | 73.91 | | 89.00 / 64.69 |
| GNN, 2 layers, the walker's 22 numbers, from scratch | 95.50 | 57.43 | 75.38 | 63.97 | |
| + 10 set numbers (from scratch) | 96.10 | 58.71 | 76.20 | 65.10 | 91.20 / 67.04 |
| + the walker's r as 2 inputs (from scratch) | 96.00 | 59.13 | 76.88 | 64.43 | 91.20 / 66.41 |
| + the walker's r, from the walker's weights (LR 3e-4) | 96.13 | 59.82 | 78.06 | 65.19 | 91.20 / 68.81 |
| the walker's 22 numbers from its weights, no extras | 95.97 | 59.86 | 78.04 | 64.88 | 90.60 / 68.72 |
| no message passing (10 set numbers + r) | 95.39 | 56.74 | 75.06 | 62.44 | 89.80 / 65.23 |
| half the training questions (22 numbers, scratch) | 93.22 | 53.74 | 72.28 | 59.37 | 84.40 / 63.49 |

`u7n` on the same questions: 94.87. The picked ranker (from the walker's weights, all 34 inputs) per set against `u7n`: 2Wiki +0.26, HotpotQA +0.52, MetaQA +1.83, MultiHop-RAG 0, MuSiQue +3.39, SQuAD +0.52, WebQSP -2.09, Prime +0.27, MAG +1.31, Amazon +6.51; macro +1.26. Held-out ALL@2500 was still rising at the last of 8 epochs in every fit, and halving the data cost 2.3 macro points, so version 3 trains on more questions. WebQSP fails the floor on reach, not order: the walker's whole kept set holds every gold on 95.83% of WebQSP's questions against `u7n`'s 97.40% at 2,500.

**Reach probes (trial, nothing trained; the same walker, 128 select questions of the six sets with misses: WebQSP, MetaQA, Prime, Amazon, MAG, MuSiQue).** Of the golds missing from the final sets, most hang off in-neighbours the walk never expanded (WebQSP 629 unexpanded, 40 dropped by a keep, 40 farther; MetaQA 152 / 0 / 0). Coverage (the final set holds every gold), macro over the six: declared walk (KMAX 512, EBUD 20,000, keep 2,000 by r + 1,000 by e) 95.96 at 0.17 s a question; KMAX 1,024 / EBUD 40,000: 96.74; the declared walk with 4 rounds: 96.48; KMAX 2,048 / EBUD 80,000: 96.61 at 0.40 s; **KMAX 1,024 / EBUD 40,000 with keep 3,000 by r + 1,500 by e: 97.14** (WebQSP 91.41 to 95.31, Amazon 91.41 to 92.97; final set 14,234 nodes on average; 0.27 s); the same with 4 rounds: 97.14 at 0.35 s. The keep must grow with the expansion: the larger expansion alone is cut back by the keep.

**The change** (module `outputs/mp_unified/zlrn2r.py`; the walker, its frontier and its stores as version 2):
1. The walk of version 3: KMAX 1,024, EBUD 40,000, keep 3,000 by r + 1,500 by e (WALK3); N0 1,000, 3 rounds and version 2's cost-aware frontier unchanged. The walker's weights are not retrained.
2. The final ranker orders the walker's final kept set and its first 2,500 are the pool. Inputs per node: the walker's 22 numbers at its final state, 10 set numbers (the cosine standardised and ranked within the set; in and out degree over the walk's edges; the neighbours' cosine mean, max and standardised max; the best in-edge; a relation path score and that score per hop) and the walker's own r as 2 numbers (standardised, log rank). Model: the walker's r path (FiLM by question projection, 3 question numbers and graph vector; 2 rounds of zlrn1g message passing over the walk's edges; one score), started from the walker's own weights (new inputs at zero weight, the output its r row). Loss rank + pool (zlrn1m.question_loss) on the final set's gold marks. Data: the final sets of 1,000 fixed random trainable training questions a set (fewer where a set has fewer), the last 50 of each set held out to pick the epoch by ALL@2500 + 0.01 R@20; 8 epochs of Adam at 3e-4, 8 questions a step.
3. The ranker passes messages, so it is a GNN-family model only. The MLP family (wm) gets no ranker: the set numbers are aggregates over neighbours and over the set, which the MLP family may not read, and on the bench the MLP-admissible ranker (the walker's 22 numbers, no message passing, from scratch) read 93.90, below the walker's own r.

**Rows.** Dumps first: `lrn2r-dump-<set>`, one per set on the card (`zlrn2r.py dump --walker outputs/lrn2/wg/in/true_s0 --set <set> --device cuda`), writing `outputs/lrn2/v3/wg-in-true_s0/dump/`. Then `lrn2r-wg-in-true-s0` (`zlrn2r.py train --walker outputs/lrn2/wg/in/true_s0 --arm true --seed 0 --device cuda`), writing `outputs/lrn2/v3/wg-in-true_s0/wg/in/true_s0/` (`model.pt`, `ckpt.pt` after every epoch, `record.json`, `read_<set>.npz` in zlrn2w's format so `zlrn2r.py report` runs zlrn2w's report and calls). The walker is version 1's wg true s0 (version 2's starting model); when version 2's wg true s0 finishes, its walker is dumped and ranked the same way and the better of the two by held-out ALL@2500 goes on. The bar for the `true` s0 row: `u7n` +1.0 macro with no set below -1.0. Seeds 1 and 2 and `shuf` (another trainable question's golds as marks) follow only after `true` s0 clears it; the carry (section 6.3) is unchanged and needs them.

Self-test PASS 19 checks on the toy (the set numbers on a hand case; the dump walks under WALK3 and its final sets and order are the rollout's; the walker's r as inputs; the ranker starts from the walker's weights; every ranker weight gets a gradient; the read keys; the record; a resumed run ends where an unbroken one does; shuf marks and the shuf arm). `zlrn2r.py` sha f9f64e824038c548 on `zlrn2w.py` 777e33b61f5a883b and `zlrn2v.py` a7f5d795808d9065.

### 11.1 Amendment: the walk of version 3 (2 Dec 2026 02:42 IST, before any version-3 ranker row)

**Why.** The declared walk (KMAX 1,024, EBUD 40,000) was chosen on 128 select questions a set, where MetaQA's coverage read 100%. Nine of the ten dumps ran under it (2Wiki's stopped on a Windows file lock at its rename) and the trial probe on every development-chunk question of the six sets with misses (`outputs/lrn2_trial/probe_budgetE.py`, not a record) shows MetaQA losing golds under it: the wider expansion fills the keep with second-hop nodes and drops first-hop golds. Coverage (the walker's whole kept set holds every gold), development chunks, the same saved walker, version 2's frontier, 3 rounds:

| walk (KMAX / EBUD / keep by r + by e) | WebQSP | MetaQA | Prime | Amazon | MAG | MuSiQue | final set, mean nodes |
|---|---:|---:|---:|---:|---:|---:|---:|
| version 1-2 (512 / 20,000 / 2,000 + 1,000) | | 97.40 | 97.02 | 95.05 | | | 9,409 |
| declared (1,024 / 40,000 / 3,000 + 1,500) | | 91.93 | 97.83 | 95.57 | | | 14,092 |
| 1,024 / 40,000 / 2,000 + 1,000 | | 91.41 | 96.75 | 94.79 | | | 9,991 |
| 512 / 20,000 / 3,000 + 1,500 | 95.83 | 97.40 | 97.56 | 95.83 | 98.70 | 90.36 | 12,789 |
| 512 / 20,000 / 4,000 + 2,000 | 95.83 | 97.40 | 97.56 | 95.83 | 98.96 | 90.89 | 15,508 |
| 1,024 / 40,000 / 6,000 + 3,000 | 97.40 | 92.97 | 98.64 | 96.35 | 99.48 | 92.97 | 24,705 |
| **768 / 30,000 / 3,000 + 1,500** | **96.88** | **96.35** | 97.29 | 95.57 | 98.44 | 91.93 | 13,860 |

A final ranker cannot put a gold the walk lost into the pool, so the walk must hold every gold at least as often as `u7n`'s 2,500 less 1.0 on each set (MetaQA 94.57, WebQSP 96.40); only the last walk clears both (macro over the six 96.08, 0.17 s a question). **This choice was made on the development-chunk questions, the questions the version-3 rows are read on**; it reads coverage only (no ranker was fitted under it) and is disclosed as such.

**The change.** WALK3 is KMAX 768, EBUD 30,000, keep 3,000 by r + 1,500 by e; nothing else in version 3 changes. The nine dumps under the declared walk are overwritten by ten new ones (same command and folder); `train` now refuses a dump whose walk or walker differs from WALK3 and the walker it is given (the dump's record holds both). Every rename of a dump, checkpoint, model and read retries while Windows holds the file (2Wiki's failure). Self-test PASS 21 checks (adds: the retried rename; train refuses a dump under another walk). `zlrn2r.py` sha 10520334aec720d4.

### 11.2 Amendment 2: the ranker's inputs and its epoch pick (2 Dec 2026 03:20 IST, before any version-3 ranker row)

**Why.** Two lessons from this project's earlier trained models apply to the ranker as declared.

1. *An input scored by a model that trained on the same questions is read in sample.* GNS's first pass read R@5 0.8190 on WebQSP's training carve against 0.6632 on its s1eval carve (docs/GNS_SELF_ANCHORED_ATTENTION_GNN.md); LTG's next-hop scorer fitted its own training questions' golds and was filed NOT_ADOPTED, and its successor LTX cross-fitted the scorer by gold components (docs/STK_GNN_STACK.md). The declared ranker reads the walker's r as 2 inputs on training questions the walker trained on. Replaying the walker's draws (seed 0, 3,000 a epoch, a set drawn uniformly, then a trainable question of it; its weights are those of epoch 2), the share of the 1,000 dumped training questions a set (224 on MultiHop-RAG) that the walker had trained on:

| 2Wiki | HotpotQA | MetaQA | MultiHop-RAG | MuSiQue | SQuAD | WebQSP | Prime | MAG | Amazon |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14.7 | 12.5 | 14.2 | 97.3 | 16.3 | 14.1 | 53.3 | 13.5 | 10.4 | 12.2 |

On those questions the walker's r is better than it is on the questions the ranker is read on, so the ranker would learn to lean on it more than it should (most on MultiHop-RAG and WebQSP, the set that fails `u7n`'s floor). The r inputs bought nothing on the bench from scratch (96.10 without, 96.00 with, section 11), and the ranker still starts from the walker's own weights, which is where its r enters.

2. *The epoch pick needs more questions, and no shared golds with the fit.* The declared pick is the last 50 questions of each set; version 2's select, on 128 questions a set, moves 0.35 to 0.43 macro points between neighbouring epochs (wg 96.27, 95.92, 95.49), and a set's ALL@2500 on 50 questions moves in steps of 2 points. Questions that share a gold put the same answer on both sides of a positional split (MetaQA's 1,000 dumped questions form 310 gold-sharing groups, the largest 216 questions; WebQSP's 555, the largest 202).

**The change** (module `zlrn2r.py`; the walk, the walker, the dumps, the model's form, its start, its loss and the reads unchanged):
1. NRIN = 0: the walker's r is not an input. The ranker reads the walker's 22 numbers and the 10 set numbers (32); the walker's r stays in the dumps and in the read's report.
2. The pick questions of each set are whole gold-sharing groups (questions joined when they share a gold), drawn in a fixed random order seeded by the set's name while they fit 20% of the set's dumped questions, at most 200 (`gold_components`, `pick_split`); the rest fit. The pick key is unchanged (ALL@2500 + 0.01 R@20, macro over the sets with pick questions). Per set (fit / pick): 800 / 200 on every set but MultiHop-RAG (179 / 45: its 224 questions form 68 groups, the largest 100).
3. The record adds `pick_questions` per set and the constants VAL_FRAC 0.2 and VAL_CAP 200 (NVAL removed).

Node vectors are not added here: on the bench (300 training questions a set), the walker's numbers + set numbers + r + each node's e3v vector through a learned 64-wide projection times the question's read development macro ALL@2500 95.71 to 95.94, R@20 76.92 to 78.22, MRR 65.80 to 65.91, against 96.13 / 78.06 / 65.19 without them: higher at the very top (Prime Hit@1 17.3 to 21.7) and no gain in the pool.

Self-test PASS 25 checks (adds: the gold-sharing groups on a hand case; the pick takes whole groups, is disjoint from the fit and fixed; a set of one group has no pick questions). `zlrn2r.py` sha c0c201bfe2d058ef on `zlrn2w.py` 777e33b61f5a883b and `zlrn2v.py` a7f5d795808d9065.

### 11.3 Result: version 3 CARRIES on fold `in` (filed 2 Dec 2026 06:08 IST)

Rows, all under `zlrn2r.py` c0c201bfe2d058ef, walker `outputs/lrn2/wg/in/true_s0` (version 1's wg true s0) under version 2's frontier and WALK3 (11.1): `lrn2r-wg-in-true-s0` (picked epoch 6), `-s1`, `-s2`, `lrn2r-wg-in-shuf-s0`. Report `zlrn2r.py report --walker outputs/lrn2/wg/in/true_s0` wrote `outputs/lrn2/v3/wg-in-true_s0/report_in.json`. Development chunks, 3,825 questions; a question's flag is the mean over the three `true` seeds.

| set | `u7n` ALL@2500 | `true` ALL@2500 | `true` - `u7n` | `shuf` - `true` | ALL@10000 | PR@5 | PR@20 | against LRN1 MLP / GNN of record |
|---|---:|---:|---|---|---:|---:|---:|---|
| 2Wiki | 97.66 | 97.66 | +0.00 [-1.04, +1.04] LEVEL | -92.19 BELOW | 98.18 | 80.10 | 93.88 | LEVEL / LEVEL |
| HotpotQA | 98.96 | 99.65 | +0.69 [-0.09, +1.65] LEVEL | -60.07 BELOW | 99.74 | 86.85 | 94.01 | LEVEL / LEVEL |
| MetaQA | 95.57 | 96.09 | +0.52 [-1.56, +2.60] LEVEL | -48.96 BELOW | 96.35 | 67.64 | 82.62 | -2.00 LEVEL / +8.07 ABOVE |
| MultiHop-RAG | 100.00 | 100.00 | +0.00 LEVEL (no room) | +0.00 LEVEL | 100.00 | 60.30 | 93.14 | LEVEL / LEVEL |
| MuSiQue | 83.07 | 87.50 | +4.43 [+2.08, +6.86] ABOVE | -87.50 BELOW | 91.93 | 45.33 | 63.23 | LEVEL / LEVEL |
| SQuAD | 99.48 | 99.91 | +0.43 [-0.17, +1.30] LEVEL (no room) | -9.55 BELOW | 100.00 | 81.86 | 90.36 | LEVEL / LEVEL |
| WebQSP | 97.40 | 96.79 | -0.61 [-2.08, +0.78] LEVEL | -55.12 BELOW | 96.88 | 63.46 | 82.59 | LEVEL / LEVEL |
| Prime | 94.58 | 95.84 | +1.26 [-0.81, +3.25] LEVEL | -74.98 BELOW | 97.11 | 41.46 | 63.84 | LEVEL / LEVEL |
| MAG | 96.35 | 97.74 | +1.39 [-0.09, +3.04] LEVEL | -95.66 BELOW | 98.44 | 57.00 | 79.43 | LEVEL / LEVEL |
| Amazon | 85.68 | 92.53 | +6.86 [+4.25, +9.64] ABOVE | -92.27 BELOW | 95.57 | 37.43 | 58.26 | LEVEL / LEVEL |
| **macro** | **94.87** | **96.37** | **+1.50 [+0.95, +2.02] LEVEL** | -61.63 BELOW | 97.42 | 62.14 | 80.14 | |

Seeds (macro ALL@2500): s0 96.26, s1 96.47, s2 96.39; `shuf` s0 34.74. **Carry (6.3): (a) macro +1.50 >= +1.0 yes; (b) lowest set WebQSP -0.61, none below -1.0, yes; (c) `shuf` BELOW `true` on all eight sets with room, yes (no room: MultiHop-RAG, SQuAD). Version 3 CARRIES on fold `in`.** The macro's own call is LEVEL (its lower end +0.95 is under +1.0): the carry asks for the point difference, and that is what is filed.

What this does and does not show. WALK3 was chosen on these same development-chunk questions (11.1, coverage only, no ranker fitted under it); the 3 seeds share one walker and one set of dumps, so the seed spread (0.21) is the ranker's alone. Held-out chunks and whole splits are not read (6.3); a read there is the next record for this version. The ranker is level with LRN1's MLP and GNN of record on nine of ten sets (ABOVE the GNN on MetaQA). Its top of the order is weak against published systems: PR@5 Prime 41.5, Amazon 37.4, MuSiQue 45.3 (see `outputs/lrn2_trial/board.py` for the absolute-best published numbers). Nothing is adopted beyond this filing; the next versions are trials until declared.

## 12. Clean packs: S and R only, e3v only (declared 3 Dec 2026 20:30 IST, before any clean-pack row)

**Why.** An audit on 3 Dec found that the packs of sections 2 to 11 were not on one rule. On the six CRAG sets the `ner` store (s1) is the package's spaCy store (MuSiQue's 800,278 and SQuAD's 156,130 pairs equal pair for pair; the other four equal in count). MuSiQue's and SQuAD's `structural` store is the package's title mentions. No pack of the six holds W2_S, and `knn` (s0) is empty everywhere. Only Prime, MAG, Amazon and MultiHop-RAG carried the rule links (F0T, W2_S). The user, 3 Dec: every set on the e3v fusion and nothing else; links = S and R as declared (R = the rules' W2_S and F0T; S = the dataset's own edges); no spaCy; no dedup; no K. Every model of sections 2 to 11 (walkers, rankers, stage 2) learned on the old packs and is retrained here.

**The packs** (module `outputs/mp_unified/zlrn2c.py`, written to `outputs/lrn2c/g/<set>/` and `outputs/lrn2c/q/<set>/` in `zlrn2p`'s format, read by `zlrn2w` with `LRN2_OUT` set to `outputs/lrn2c`). Three stores, each one rule's pairs, both directions stored, no self pair. A pair made by two rules sits in both stores, and the store is the label the walker reads (its one-hot edge numbers):

| store | rule | source |
|---|---|---|
| s0 `R.mention` | W2_S, with the cap below | U2b's on the passage sets, ABL-U's on MetaQA and WebQSP, STK2's on STaRK, MHR1's on MultiHop-RAG |
| s1 `R.names` | F0T, df [2, 25] (U2r's CN_all and the title runs) | `outputs/ul1/<d>/f0t.npz` + `outputs/u2r/<d>/names.npz` on the six; STK2's and MHR1's `F0T.npz` |
| s2 `S` | the dataset's own edges, typed where they carry two or more relations (relation names as e3v vectors, `outputs/uni13/<s>/relvec.npy`) | the package's structural edges on 2Wiki, HotpotQA, MetaQA, WebQSP (GRAPH_MANIFEST) and STaRK (equal to STK2's `S.npz`); empty on MuSiQue, SQuAD and MultiHop-RAG |

*The mention cap* (one rule on all ten): R.mention keeps a W2_S pair when the smaller W2_S degree of its two ends is at most 1,000, so only hub-to-hub pairs are dropped. Why: the user (3 Dec) wants links that reach golds and stay small and fast. WebQSP's W2_S holds 500,445,467 pairs (8.5 GB in the pack), and the dense top 128's rows hold a median of 55,642 entries against 1,947 without it. The trial measurement (`outputs/lrn2_trial/lk/report.md`, not a record; missed golds one link from carried stage 2's top 5 and top 10) keeps 33,807,891 of WebQSP's pairs (6.8%) at -1.09 / -1.21 points of reach against the full W2_S. It keeps 99.2 to 100% of the pairs on the other measured sets, within 0.42 points everywhere (2Wiki's row was still running at the declaration). The closest alternative kept every set within 1 point, but at 116,667,380 WebQSP pairs (3.5 times as many): a node's 1,000 rarest W2_S neighbours.

*Gates* (G-C0, in each `graph.json`): every store is symmetric with no self entry; W2_S, F0T and S equal their rule records in pairs (2Wiki 71,483,746 / 39,863,302 / 28,208,857; HotpotQA 32,159,229 / 24,450,229 / 15,095,287; MuSiQue 2,343,920 / 973,013 / 0; SQuAD 878,200 / 176,454 / 0; MetaQA 245,144 / 12,605 / 124,669; WebQSP 500,445,467 / 997,211 / 5,882,501; MultiHop-RAG 2 / 25,080 / 0); the node vectors are e3v manifests of the set's node count; the row table is recomputed on the three stores. The question packs are copied with their sha256, and on 32 questions of each kind the stored dense cosines equal the e3v node vectors' cosines within 2.5e-4, in order.

*Reach, before the cap* (`outputs/lrn2_trial/probe_clean.py`, trial; the eval questions' golds outside the dense top 1,000, within 1 hop of it): 2Wiki 96.8% old to 98.4% clean, MuSiQue 74.7 to 83.3, MetaQA 54.8 to 56.6 (2 hops 93.1 to 97.7), WebQSP 78.5 to 83.2. HotpotQA, SQuAD, Prime, MAG and Amazon are equal. The median entries of the dense top 128's rows rise by 1.0 to 2.8 times on the nine sets other than WebQSP.

*Reach, after the cap* (the same probe on the built packs, 3 Dec 20:53; WebQSP, 2Wiki and MuSiQue, the sets the cap touches):
- WebQSP's missed golds within 1 / 2 / 3 hops: 82.9 / 99.1 / 99.6%. The old pack reached 78.5 / 97.0 / 99.3% and the uncapped clean pack 83.2 / 95.5 / 95.6%. Without the cap, the hub rows exceed the search budget, so 103 golds were cut against 9 now.
- The share of all WebQSP golds within 3 hops is 99.68% (old 99.43%).
- The median entries of the dense top 128's rows are 8,348 (uncapped 55,642, old 1,947).
- 2Wiki and MuSiQue are unchanged by the cap.
- So the clean packs reach at least as many golds as the old ones on all ten sets.

**Rows** (module sha recorded in each row's record):
- *Packs:* `lrn2c-pack2-<set>` (`zlrn2c.py pack --set <set> --host`) and `lrn2c-q-<set>` (`zlrn2c.py q --set <set>`).
- *Walkers:* version 2's training (`zlrn2v.py train`, section 10) on the clean packs from scratch, without `--init`, because version 1's weights learned store meanings these packs no longer have. `lrn2c-wg-in-true-s0` runs on the card; `lrn2c-wm-in-true-s0` runs on the CPU (4 threads). Both write under `outputs/lrn2c/v2/`.
- *Ranker:* version 3 (section 11 with amendments 11.1 and 11.2) on the clean wg walker: dumps, `true` s0 to s2 and `shuf` s0.
- *Stage 2* (the trial `tm_stage` line) follows on the clean ranker.

**The bar.** The filed version 3 (macro ALL@2500 96.37) and `u7n` (94.87) on the same development chunks, with the carry of 6.3. The old line was retired by the user's ruling whatever these rows read, and its numbers are reported beside the clean line's.

### 12.1 Result: version 3 on the clean packs CARRIES on fold `in` (filed 4 Dec 2026 04:58 IST)

**The walker.** `lrn2c-wg-in-true-s0` (`zlrn2v.py` a7f5d795808d9065 on `zlrn2w.py` 777e33b61f5a883b, packs `zlrn2c.py` b7ecae01c1c25fc2) picked epoch 4 at select ALL@2500 95.57 (epochs 0 to 7: 92.88, 93.14, 92.19, 94.44, 95.57, 93.92, 95.40, 94.27). The old pack's best was 93.52.

**The ranker rows.** All run under `zlrn2r.py` c0c201bfe2d058ef (the filed version 3's code, unchanged) on that walker under WALK3 (11.1).
- `lrn2c-v3-true-s0` ran the ten dumps, then `true` s0 (picked epoch 2).
- `lrn2c-v3-seeds` ran `true` s1 and s2 (both picked epoch 5) and `shuf` s0.
- `zlrn2r.py report --walker outputs/lrn2c/v2/wg/in/true_s0` wrote `outputs/lrn2c/v3/v2-wg-in-true_s0/report_in.json`.

The development chunks hold 3,825 questions. A question's flag is the mean over the three `true` seeds. The old-pack column is 11.3's `true`.

| set | `u7n` ALL@2500 | old packs (11.3) | clean `true` ALL@2500 | `true` - `u7n` | `shuf` - `true` | ALL@10000 | PR@5 | PR@20 | against LRN1 MLP / GNN of record |
|---|---:|---:|---:|---|---|---:|---:|---:|---|
| 2Wiki | 97.66 | 97.66 | 99.22 | +1.56 [+0.52, +2.86] LEVEL | -83.85 BELOW | 99.48 | 80.56 | 94.21 | LEVEL / LEVEL |
| HotpotQA | 98.96 | 99.65 | 99.74 | +0.78 [+0.00, +1.82] LEVEL | -43.49 BELOW | 99.74 | 86.33 | 93.53 | LEVEL / LEVEL |
| MetaQA | 95.57 | 96.09 | 96.18 | +0.61 [-1.30, +2.52] LEVEL | -51.39 BELOW | 97.05 | 67.88 | 81.35 | LEVEL / +8.16 ABOVE |
| MultiHop-RAG | 100.00 | 100.00 | 100.00 | +0.00 LEVEL (no room) | +0.00 LEVEL | 100.00 | 61.39 | 93.34 | LEVEL / LEVEL |
| MuSiQue | 83.07 | 87.50 | 89.93 | +6.86 [+4.08, +9.81] ABOVE | -89.93 BELOW | 93.40 | 45.37 | 63.43 | LEVEL / +3.56 ABOVE |
| SQuAD | 99.48 | 99.91 | 99.74 | +0.26 [+0.00, +0.78] LEVEL (no room) | -80.47 BELOW | 99.74 | 82.73 | 90.62 | LEVEL / LEVEL |
| WebQSP | 97.40 | 96.79 | 97.57 | +0.17 [-0.95, +1.30] LEVEL | -43.40 BELOW | 97.66 | 63.45 | 82.26 | LEVEL / LEVEL |
| Prime | 94.58 | 95.84 | 96.03 | +1.45 [-0.54, +3.52] LEVEL | -76.51 BELOW | 97.56 | 42.15 | 65.01 | LEVEL / LEVEL |
| MAG | 96.35 | 97.74 | 98.18 | +1.82 [+0.52, +3.39] LEVEL | -96.88 BELOW | 98.70 | 59.16 | 80.22 | LEVEL / LEVEL |
| Amazon | 85.68 | 92.53 | 92.01 | +6.34 [+3.91, +9.20] ABOVE | -92.01 BELOW | 96.09 | 37.98 | 59.66 | LEVEL / LEVEL |
| **macro** | **94.87** | **96.37** | **96.86** | **+1.98 [+1.44, +2.50] ABOVE** | -65.79 BELOW | 97.94 | 62.70 | 80.36 | |

**Seeds** (macro ALL@2500): s0 96.91, s1 96.75, s2 96.91. `shuf` s0 31.07.

**Carry (6.3): version 3 on the clean packs CARRIES on fold `in`.**
- (a) The macro is +1.98, at least +1.0: yes. The macro's own call is ABOVE (lower end +1.44). The old packs' call was LEVEL.
- (b) No set is below `u7n` at the seed mean. Of the sets with room, the lowest is WebQSP at +0.17 (old packs -0.61): yes.
- (c) `shuf` is BELOW `true` on all eight sets with room: yes. MultiHop-RAG and SQuAD have no room.

**Against the old packs** (point differences of the seed means):
- MuSiQue +2.43, WebQSP +0.78, 2Wiki +1.56, MAG +0.44, Prime +0.19, HotpotQA +0.09 and MetaQA +0.09 are higher.
- Amazon -0.52 and SQuAD -0.17 are lower. SQuAD has no room.
- The macro is +0.49 higher. PR@5 is +0.56 and PR@20 +0.22.

**What this does and does not show.**
- Same questions as the choices:
  - WALK3 (11.1) was chosen on these same development-chunk questions.
  - The mention cap's reach measurement (section 12) also read development questions.
  - Both choices used coverage only; no ranker was fitted under them.
- What the seed spread measures: the three seeds share one walker and one set of dumps, so the spread (0.16) is the ranker's alone.
- Unread so far:
  - The held-out chunks and whole splits are not read. A read there is the next record for this line.
  - The retroactive train/eval leak audit (`outputs/lrn2_trial/one/leak.py`, 4 Dec) of what the walker and ranker trained on is not yet read.
- The top of the order is still weak against published systems: PR@5 Prime 42.2, Amazon 38.0, MuSiQue 45.4. The loss ledger (`outputs/lrn2_trial/ledger/v2/report.md`, trial) places 86 to 98% of the lost points on 8 of 10 sets in the order, not the pool.
- This line replaces the old-pack line (11.3) as the walker and ranker of record on fold `in`. Nothing else is adopted.
