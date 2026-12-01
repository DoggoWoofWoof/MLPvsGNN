# LRN0: the plan of the learned stage

Written 1 Dec 2026, after EXH1's results (section 10 of docs/EXH1_UNLEARNED_EXHAUSTION.md).

This is a plan, not a declaration. Nothing runs from this page; each stage below gets its own page with gates and priors before any row. On 1 Dec the user asked for every parameter-free lever to be exhausted first, and then gave permission to plan the learned stage.

## 1. What is left to learn

**The parameter-free line, as filed.** One fixed configuration, no switch:
- **Development:** `u7n`, macro ALL 94.87, with seven sets at 0.95 (UNI13).
- **Held-out:** `u7n` reads 94.43 (UNI13 Amendment 2, 88831f2f; `u7` reads 93.50, UNI10 Amendment 1). On the whole split `u7n` reads 94.56 with six sets at 0.95.
- **Held-out, below 0.95 under `u7n`:** WebQSP 94.0, Prime 93.3, MuSiQue 86.3, Amazon 82.2. The distance to the target is 0.57 points of macro.
- **UNI14 (585d0d9b)** changed nothing: a better fed-back list E leaves the pool where it was, so `u7n` stays the reference.

**What EXH1 closed:**
- **Choosing among the 65 recorded configurations per set,** by graph kind, cluster, nearest graph or feature threshold. Its ceiling is +0.83 over `u7n`, and left one graph out no rule carries (the best is +0.62).
- **Choosing per question.** The ceiling is +2.35. UNI8's question numbers reach +0.07 to +0.25 of it left one out.
- **The earlier pages,** per the ledger of 53 pages: link removal and tightening (UL3, UL4, GP1, GP2); link addition (UL2, LNK2); walk caps, depth, beam and budget (UNI1, UNI2, BRG3-12); pools above 2,500 (PL6, PL7); parameter-free candidate orders (BRG2, PL3, PL4); splitting PPR mass (UNI9, UNI11, SEM2); fusion (UNI4-7, UNI10, UNI12); seeds (UNI7, DRP1, SPL1); feature switches (UNI8, GST1, UL5); semantic operators (SEM1, SEM2).

**Where the misses are.** These are LNK1's census figures, taken under `r4d`; L0 below measures them again under `u7n`.

| set | missed golds | in no list's first 5,000 | in the fused list beyond the pool | CROWDED | ORDER | NO_PATH |
| --- | --- | --- | --- | --- | --- | --- |
| MuSiQue | 81 of 1,280 | 70% | 30% | 65% | 35% | 0% |
| Amazon | 125 of 1,957 | 68% | 32% | 77% | 18% | 5% |
| Prime | 70 of 809 | 69% | 31% | 69% | 30% | 1% |
| MAG | 37 of 1,064 | 62% | 38% | 54% | 46% | 0% |
| WebQSP | 699 of 2,784 | 92% | 8% | 84% | 15% | 2% |
| MetaQA | 482 of 2,901 | 12% | 88% | 41% | 59% | 0% |

Shares are of the missed golds (outputs/lnk1/read_<set>.json, `class_golds`). The other four sets miss at most 10 golds each: 2Wiki 10, HotpotQA 5, SQuAD 2, MultiHop-RAG 0.

**So two things are left to learn, and links are a small third.**
- **The walk's transitions (generation).** Most misses on MuSiQue, Amazon, Prime, MAG and WebQSP are reachable within three steps but carry under 1/2,500 of the walk's mass (CROWDED), and lie in no list. No choice among recorded pools reaches them: MuSiQue's and Amazon's per-question ceilings are 91.7 and 91.1. The fix is a walk that weighs a row's entries by the question, learned.
- **The order of the candidates (ranking).** MetaQA's misses lie mostly in the fused list beyond the 2,500 cut (ORDER), and about a third of the others' do too. This also absorbs the per-question choice of configuration: a model that sees every list's rank of a node needs no switch between lists.
- **Links.** NO_PATH is at most 5 percent of the missed golds on each of the six sets above (2Wiki's one NO_PATH gold is 1 of 10). Link work continues beside the learned stage (the user, 30 Nov: unreachable nodes are to be minimised with precise links); the open link item is a rule on a path, not a hop (UL4 section 10.5).

**What EXH1 says about generalisation.**
- On ten sets the stable kinds of graph are only MultiHop-RAG apart and the name-only pair MetaQA with WebQSP. The passage sets and the STaRK sets separate, but not stably.
- The one graph property that tells what a graph needs is the spread of its relation types (Mantel +0.72, exact p 0.0007). Relations are features of the graph itself, computed from its edges with no gold and no name, so the model takes them as inputs at every level (section 3).

## 2. What was learned before, and its lesson

- **JNT1** (docs/JNT1_LEARNED_WALK.md): an MLP link score fitted on train-split gold paths, ordering a budgeted S+R walk.
  - MuSiQue: NOT_CARRIED, LEVEL or BELOW the question-cosine order at every width.
  - MetaQA: unread. Its label-shuffled control was also ABOVE the cosine order at four of five widths, so the gain was the budgeted walk, not the learned score.
- **The lesson.** Every learned stage carries a shuffled-label arm. A learned call counts only when the true model is above the shuffled arm on the set read.
- **The paper line's models** (the MLP `zrckpn` and the GNN GNX/`zg6r`) ranked fixed pools, R@k. They never built a pool.

## 3. The two systems (the user's form, 26 and 27 Nov)

"instead of having fixed pools we have one module that actually ingests the graphs the same learns the walk depending on the question constructs better pools and ranks accordingly in one single system for mlp and another for gnn".

**One model per family, and one score that does both jobs** (the user, 1 Dec: the models trained here "should do two things refine the pool and rank it at the same one").
- The score that picks a question's 2,500 nodes out of the candidate set is the score that orders them: one pass per question gives the pool and its ranking together. There is no separate ranker and no fixed pool under it.
- **Training uses one loss with two terms on that score:**
  - a pool term, listwise over the whole candidate set, that pulls golds inside the first 2,500;
  - a rank term, listwise over the head of the order, that pulls golds to the top 5 and 20.

  Their weights are fixed in the family's declaration, chosen on the select carves.
- Each family's pool and ranking are graded on their own.

| | MLP (no message passing at read time) | GNN (its own encoder, message passing) |
| --- | --- | --- |
| walk (which candidates enter) | learned and question-gated: an MLP scores each entry of a row on its own, from the question vector, the frozen vectors of the source and target, the relation name's vector, the link label and the relation features (below). A beam keeps the best entries per hop inside the node budget, and a path's score is the sum of its edges' log scores | learned and question-gated: a weight on each entry of a row from the question and the nodes' hidden states, a top-k beam per hop inside the node budget |
| score (pool and rank at once) | an MLP score per candidate from the question vector, its frozen vector, its compiled path features (mass by link label S, R, K and by relation type; each list's rank; row lengths) and its best path's edge scores. The first 2,500 nodes are the pool, in this order | the GNN's readout over the candidates; the first 2,500 are the pool, in this order |
| inputs | the question, e3v vectors (frozen), the graph's fixed structure, relation features (below), the vector arms (below) | the same, plus hidden states passed over the edges |

**What separates the two families is message passing, and nothing else** (the user, 1 Dec: the MLP "should still be able to use the questions like the gnn", "only message passing is not allowed").
- **Both read the question at every step**, of the walk and of the score.
- **The GNN** updates each node's hidden state from its neighbours' states, hop after hop, and its scores read those states.
- **The MLP** keeps no node state:
  - each edge and each candidate is scored from the question and frozen inputs fixed before scoring;
  - the beam only selects which entries to follow. A beam over frozen vectors is not message passing (the user, 2 Nov).
  - At read time no score is normalised over the other candidates' scores (z-score, softmax or rank as an input; the user, 14 Oct). A listwise loss in training is allowed.

- **The candidate set** a model scores may hold more than 2,500 nodes: the union of the 13 lists' first 5,000 and the nodes a capped three-step expansion reaches. The pool it outputs holds at most 2,500 per question (30 Nov).

**Relation and graph features as inputs** (the user, 1 Dec: relations come as graph features themselves, so they can be used). They enter at three levels, all computed from the graph alone:
- **Per edge:** the relation type, its name's e3v vector, and the link label (S, R or K).
- **Per row:** for each node, its number of distinct relations, their entropy, the top relation's share and the row's length.
- **Per graph:** EXH1's G view, built from the graph alone, led by its relation family. The view's two question columns are left out here; question numbers enter per question instead.

| set | relation types | relation entropy (bits) | top relation's share |
| --- | --- | --- | --- |
| 2Wiki, HotpotQA, MuSiQue, SQuAD | 1 | 0 | 1.00 |
| MultiHop-RAG | 0 | 0 (fill) | 1.00 (fill) |
| MAG | 4 | 1.78 | 0.36 |
| Amazon | 5 | 2.17 | 0.31 |
| MetaQA | 9 | 2.65 | 0.25 |
| Prime | 18 | 2.39 | 0.38 |
| WebQSP | 7,058 | 8.43 | 0.05 |

These values come from outputs/exh1/taxonomy.json. It stores the type count as log10(1 + types); the entropy is zgst1's `entropy_bits`. MultiHop-RAG has no structural store, so its two values are EXH1's fills.

**Never as an input:** a dataset id or name, a statistic that uses golds (EXH1's T view), or a switch per set.

**Vector arms: improving the vectors and the graph in semantic space inside the model** (the user, 1 Dec: these may be tried here).
- **The rules carried in:**
  - the encoder stays e3v and frozen;
  - learned weights on the vectors are fair (the user, 20 Nov);
  - the user's choice of e3v came with "then improve the vectors itself in semantic space" (21 Nov, ENC section 19.9).
- **The arms:**
  - **V0, base:** the frozen e3v vectors as they are.
  - **V1, learned vector maps:** the model's own trained maps of the question vector and of the node vectors over frozen e3v, starting from the identity and trained with the joint loss.
    - Before: E2S's map of the question vector alone, fitted apart from any retrieval model, read NO for mpnet (ENC section 14.8).
    - Here the map is trained on the pool and rank loss itself.
  - **V2, relation operators (SEM2, edges as operators):** each link label and relation type gets an operator on the vectors (SEM2 R1's form, a block rotation with extra dimensions), and an edge's inputs gain the operator-moved source's cosine with the target and with the question.
    - Starting point: R1's trained operators where they exist (seven sets, e3v), then trained with the joint loss.
    - Before: R1 LEARNS on all seven sets (link recovery against cosine). Used as a parameter-free first stage it added little (R2a PARTIAL; R8 Part B NOT_CARRIED, where the flat question cosine chose as well). So the operators here are inputs to a trained score, not a stage of their own.
    - For the MLP an operator acts on one edge's own vectors, which is not message passing. For the GNN the messages are operator-moved states.
  - **V3, graph-smoothed node vectors (SEM1, the database-side augmentation form):** for each node, a fixed mean of its neighbours' vectors per link label, computed once per graph before any question.
    - It is a static graph-derived input (the user, 9 Nov: not message passing), and has no weights and no question.
    - Before: SEM1 closed it as a first-stage channel (NOT_HELD); here it is only an extra input.
  - **V4, text windows (E6):** the question's best window cosine per node. It enters only once E6's windows exist on all ten sets, because an input present on some sets only would mark them. It is not in L1's first declaration.
- **How an arm enters:** V1 to V3 are read on development one at a time, each against the family's V0 model. An arm joins the family's model only if it carries by section 4's calls. The family's final model is V0 plus the arms that carried, read once more together.

**The caveat at ten graphs.** Each graph's vector is distinct, so in-domain a graph-level input could stand in for the set's name. Three reads keep it honest:
1. **Left one graph out.** The held-out graph's vector is never seen in training.
2. **An arm without graph-level inputs.**
3. **A swapped arm.** The graph vectors are permuted among the sets at read time. If it reads level with the true arm, the graph-level inputs carry nothing.

## 4. Protocol

- **Where the screening questions come from.** The development chunks (positions 0 to 2) and the held-out chunks (positions 3 and up) are both chunks of the eval carve: s1eval for the seven sets (`zbrg1.load`), the test split for the STaRK sets (`zstk3`). Development chunks select; held-out chunks are read once per declared model. **No eval-carve or test question is ever trained on.**
- **Training questions** come from the train side, disjoint by carve:
  - **The six sets with a train split:** M3b's fit carve (outputs/m3b/carves.json): MetaQA 5,960, SQuAD 5,856, MuSiQue 4,601, HotpotQA 5,930, 2Wiki 5,928, WebQSP 1,239. WebQSP's is the non-holdout half; WebQSP trains (the user, 27 Oct).
    - The select carve (about 1,500 per set; WebQSP 310) is for early stopping and choice and never trains a weight.
    - A larger fit carve may be drawn from the train splits (MetaQA 329,282 questions; WebQSP has only 1,549) only by a declared rule.
  - **STaRK:**
    - the train split (Prime 6,162, MAG 7,993, Amazon 5,910) trains;
    - the dev split (2,241, 2,665, 1,548) is for early stopping.
  - **MultiHop-RAG** has no train split. Its only questions outside the eval carve are s1sel's 224. JNT1 split those 112 to fit and 112 to read. L0 states whether MultiHop-RAG trains on them or is read zero-shot only.
- **First-stage lists for the training questions do not exist yet.**
  - The e3v dense lists exist for the eval carve only; `zpl2g.load_source` stops on any other carve.
  - STaRK's `first.npz` covers only the test rows.
  - L0(c) builds them: e3v query vectors and dense top-5,000 lists for every training and select question, in the same form as the eval carve's. JNT2 built its e3v seeds for s1sel this way (outputs/jnt2/<ds>/seeds5.npz).
- **Three reads per model:**
  1. **In-domain:** one model trained on all ten train splits. This is the main number.
  2. **Left one graph out:** ten models, each trained without one set and read on it. This is the generalisation claim. EXH1 supports no finer folds.
  3. **Stress:** {MetaQA, WebQSP} held out together, the one two-set kind EXH1 finds stable in both the graph and the task views.
- **Controls:**
  - the shuffled-label arm (section 2);
  - the arm without graph-level inputs and the swapped arm (section 3);
  - `u7n` fixed, the parameter-free reference;
  - EXH1's ceilings;
  - L0's candidate-set ceiling, the most any model over that set can reach.
- **Calls.** Paired bootstrap (2,000 resamples) with the 1.0-point call per set. A stage carries when:
  - its macro is at least 1.0 above `u7n`;
  - no set is more than 1.0 below `u7n`;
  - the shuffled arm is BELOW the true model on every set read.
- **Leakage gates:**
  - train question ids are disjoint from every screening chunk's;
  - no gold enters a feature at read time;
  - the encoder's vectors are the frozen e3v ones, and any learned map acts on them inside the model (V1);
  - no input names a set;
  - graph-level inputs come from the graph's nodes and edges alone, never from its questions or golds.

## 5. Stages: one model per family, read three ways

- **L0, measure (no training; host CPU).**
  - **(a) EXH1 Part D, the census under `u7n`.**
    - For every missed gold: its rank in each of the 11 lists of UNI10 and UNI13 (A, B, C, D, Br, Dr, Bn, Dn, Bnq, Dnq, E), each as built and cut at 5,000. UNI14's Ef and En are read too only if L0's measured seconds allow: they moved the pool by one question at most and cost the most per chunk, but a learned model may still find them useful as inputs.
    - Its LNK1 walk class under `u7n`'s pool. LNK1 hard-codes `r4d`'s pool, and a class depends on the pool through the walk from the golds inside it. L0 therefore imports `zlnk1`'s `Walker` and `classify` and does not edit `zlnk1`.
    - Whether the fused union of the lists holds it within 2,500, 5,000, 10,000 or 20,000 nodes.
    - On the five one-type sets `u7n` is `u7` (UNI13 `SAME_AS`), and the relation lists are the plain ones.
  - **(b) The candidate set's ceiling.** The share of golds in the union plus a capped three-step expansion (20,000 and 50,000 nodes), and its size per question. Nothing above this ceiling is learnable without new links.
  - **(c) Training data.**
    - The e3v query vectors and dense lists for the fit and select carves (section 4).
    - The host seconds per question to build the 13 lists and compile the MLP's path features, to size the training sets.
    - No helper yet splits a candidate's mass by link label or relation type. The nearest are `zlnk1.Walker.best`, `zuni13.rlayers` and `zjnt1.feats`, so L0 measures that cost on new code.

  L0 says how much of the gap is generation (in no list) and how much is ordering (in some list), under the current configuration.
- **L1, the joint model of each family on V0.** The family's walk and its one score (section 3), trained with the joint loss, beside its label-shuffled arm. The user's order (walks, then pools, then ranking) becomes the order of the reads of this one model:
  - **(i) Walk:** gold coverage of the visited or scored set at 5,000 nodes per question, against `u7n`'s lists.
  - **(ii) Pool:** development ALL at 2,500 per set against `u7n`, with section 4's calls. This read decides the carry.
  - **(iii) Rank:** R@5, R@20 and the paper line's metrics of the same order, against the MLP and GNN of record (`zrckpn`, GNX) on their fixed pools.
- **L2, the vector arms.** V1, V2 and V3 (section 3) on each family's L1 model, one at a time, then together, with the same three reads.
- **L3, held-out and generalisation.** The family's final model on the held-out chunks (once), then the left-one-graph-out and stress reads (section 4).

## 6. Compute

- **The GPU is held by another user** (76 to 97 percent on 1 Dec). `gpu_guard` yields to them and nothing preempts them.
- **CPU-first.**
  - L0 runs on the host's CPU.
  - The MLP family trains on CPU.
  - The GNN family takes the GPU only when it is free; the two Kaggle GPU sessions are the fallback.
- **Training sets are sized from L0(c).** Every gold plus stratified negatives per question, by list rank and walk class, kept in shards with checkpoints (a loss costs minutes).

## 7. What stays as it is

- PL8 undeclared.
- The name rule out (28 Nov).
- BM25 never.
- The D85 LLM reader much later.
- The encoder: e3v.
- One model per family.
- Link work continues beside the stage.
- The parameter-free reference stays `u7n` (UNI14 did not change it).

## 8. The order of work (the user, 1 Dec)

- **The order.**
  1. File UNI14 and `u7n`'s held-out read. **Done 1 Dec** (585d0d9b, 88831f2f); no row of the parameter-free line is left.
  2. Restart the host.
  3. Declare and run L0.
  4. Declare L1.
- **The families run side by side.** The GNN family (the user's stated priority, 31 Oct) trains on the GPU when the card is free; the MLP family trains on the CPU beside it. If the card is held, the MLP family goes first.
- **The stress fold {MetaQA, WebQSP}** is read beside the left-one-graph-out reads.
