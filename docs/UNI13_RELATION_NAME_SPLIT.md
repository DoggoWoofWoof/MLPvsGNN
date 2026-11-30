# UNI13: the relation-name split, one function for all ten datasets

Declared 1 Dec 2026 00:09 IST, before any question-level number of this page. Development on the three screen chunks of every set (the chunks of UNI1 to UNI12); nothing is adopted. Module: `outputs/mp_unified/zuni13.py` (new; sha256 prefix `f5ba430a0ee38a47`; self-test PASS on the laptop, 20 checks of its own after `zuni10.py`'s self-test, which it runs; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zgst1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni4.py`, `zuni6.py`, `zuni7.py`, `zuni9.py`, `zuni10.py`, `zuni11.py` and `zworld.py`; its `names` step also imports `zenc.py`, `zenc3.py` and `zenc3v.py`. It edits none of them. Rows run through `zfastx.py` (5811c36c), as UNI7 to UNI12 did.

Before this page, two checks ran on the laptop; neither read a question:
- the relation arrays of MetaQA and WebQSP, built from their packages' structural edge files, reproduce the walk's cached structural stores entry for entry (G-L0);
- the `names` step and the lock-guarded build ran end to end into a scratch folder: the one-type sets 2Wiki, MuSiQue and MultiHop-RAG, and MetaQA's arrays.

## 1. Why

The user's rulings stand:
- nothing is a rule for one dataset (29 Nov);
- the parameter-free line is exhausted before the learned walk, pool and ranking stage, which is not started (30 Nov); PL8 stays undeclared until the user says so;
- 30 Nov: "stop waiting for my permission if it improves or works then do it".

On 30 Nov the user asked what the per-dataset issues are and how they can be fixed, then "Yes, declare it" to the relation-name split, then "how can we fix amazon?".

The findings this page acts on:
- **LNK1.** On the sets below 0.95 the missed golds are mostly reachable but CROWDED: the best single path carries far less than 1/2,500 of the walk's mass, because each node splits its mass over a long row. WebQSP, Prime and Amazon are CROWDED for 66 to 80% of the weighted missed golds; MetaQA and MAG are split between ORDER and CROWDED.
- **LNK2, UL4 and GP2.** No gold-free family of added links lifts the pool, and no universal link rule exists; the link set stays the base set. The lever is how the walk orders what the links reach.
- **UNI9 and UNI10.** Splitting a row by the question's cosine to each target (`qrank`) helps where the targets' own texts tell them apart. It lost 3.4 points on MetaQA, where many targets share near-identical texts. Fused beside the even orders (`u7`), it keeps what those orders hold. `u7` is the development choice of the UNI line (93.77).
- **The graphs' relation types (GST1).** MetaQA's structural links carry 9 relation types, WebQSP's 7,058, Prime's 18, MAG's 4 and Amazon's 5. 2Wiki and HotpotQA carry one type (hyperlink), MuSiQue and SQuAD one (title mention), and MultiHop-RAG has no structural store. On a typed graph a row also says how each target is linked, and a question often names the relation it follows: "directed by", "has genre", "also buy", "has brand", "indication". The laptop check found 21,186 of MetaQA's 43,234 rows and 1,610,324 of WebQSP's 2,592,894 rows with links of two or more types.

UNI13 lets the question pick among a row's relation types by their names. Nothing else changes: the links, the seeds, the steps, the stores, the cut and the targets' order within a relation stay as they were. One function, no switch, nothing fitted. On a set whose links carry one type it is the base walk by construction.

## 2. What runs

**The relation split** (one step of the walk; node u holds mass x(u)):
- **Base weights.** The base split gives each entry e of u's row (all stores, in store order, then row order) the weight b(e). Two bases are used:
  - the even split: b = 1;
  - UNI9's question rank split: b = 1 / the entry's rank in its row by s(target), the target's cosine to the question, highest first, ties to the earlier entry.
- **An entry's relation type.** The entries of the structural store carry relation types. An entry stands for every edge between its two nodes, in either direction, and carries each of their relations. Its type is the one of its relations whose name is closest to the question, ties to the lower relation id.
- **The split.** Let S be the row's structural entries, P_S the sum of b over S, and P_r the sum of b over the entries of type r.
  - Rank the types present in S by the cosine of the question to the type's name, highest first, ties to the lower relation id.
  - The type of rank k gets the share pi(r) = (1/k) / (the sum of 1/k' over the types present).
  - A structural entry e of type r gets the weight P_S * pi(r) * b(e) / P_r. Every other entry (the ner store's; the knn store is empty in this arm) keeps b(e).
- **What it keeps.** The row's total weight and the non-structural entries' shares are unchanged. Within a type, the base proportions are kept. A row whose structural entries carry one type is split exactly as the base splits it. The nodes reached at every step are the even walk's (G-Q1).

**Relation names and vectors (`zuni13.py names`, the host's CPU env).**
- The names are the package's structural relation vocabulary, with every `_` read as a space and runs of spaces collapsed; nothing else is changed.
- Each name is encoded with e3v: `zenc.load_model` and `zenc.encode_texts` for each part at its pinned revision (gte-modernbert-base `e7f32e3c`, granite-embedding-small-english-r2 `2ab6fa8e`), on the CPU, with no prompt; the parts are fused by `zenc3v.fuse`. No model is downloaded.
- The question's vector is the engine's e3v query vector. The cosine is a float32 inner product.
- Written to `outputs/uni13/<set>/names.json` and `relvec.npy`.

**Relation arrays.**
- **How they are built.** From the package's structural edge file (src, dst, rel), both directions, sorted by head, then tail, then relation, with parallel edges collapsed. This is the order and collapse of the walk's structural store (`m3a_headroom.FamilyCSR`). Each entry gets its distinct relation ids.
- **Where they are built.** The `names` job builds them under a lock, against the store as the engine builds it: the seven sets read `zpl2g.load_family`'s cached files; a STaRK set builds its store from its layout as `zstk3.families_of` does. A screen job that finds no record builds them under the same lock. A job that finds the lock held waits for the record.
- **Where they are written.** `outputs/uni13/<set>/rels.npz` and `rels.json`, with the store's indptr and col sha256 as int64.

**The lists** (each cut to its first 5,000 nodes):
- A, B, C, D, Br, Dr and E exactly as UNI10 (`zuni10.py`): the walk's order, the even PPR orders (alpha 0.15 and 0.05), the dense list, UNI9's question rank split, and the even PPR order seeded from the first 50 nodes of F = RRF(A, B, C, D);
- Bn, Dn: the relation split of the even walk, alpha 0.15 and 0.05;
- Bnq, Dnq: the relation split of UNI9's question rank walk, alpha 0.15 and 0.05.

**The variants** (RRF with k = 60, then the first 2,500 nodes; a single list is its first 2,500 nodes; the fusion does not depend on the order of the lists, and ties go to the lower node id):

| variant | the lists | from |
| --- | --- | --- |
| `base` | the walk alone (A), recomputed (G-W1) | UNI1 |
| `r4d`, `qrank`, `u7` | A B C D; A Br C Dr; A B Br C D Dr E | UNI10, recomputed (G-R1) |
| `nr4` | A, Bn, C, Dn | new: `r4d` with the relation split |
| `nqrank` | A, Bnq, C, Dnq | new: `qrank` with the relation split |
| `u7n` | A, Bn, Bnq, C, Dn, Dnq, E | new: `u7` with each split order replaced by its relation split (E unchanged) |
| `pB`, `pBrank` | B; Br | UNI9's walk-alone reads, recomputed (G-R2) |
| `pBn`, `pBnq` | Bn; Bnq | new walk-alone reads |

**Sets with one relation type (G-L1).** On a set whose structural vocabulary has at most one name (2Wiki, HotpotQA, MuSiQue, SQuAD, MultiHop-RAG), Bn is B, Dn is D, Bnq is Br and Dnq is Dr, by construction. So `nr4`, `nqrank` and `u7n` are `r4d`, `qrank` and `u7` there, for every question. No row runs on these sets: the `names` step records their vocabulary, a screen job stops, and the choice reads UNI10's filed development record for them (G-W1 and G-V3 from that record). This is a property of the graph, read from the package, not a switch by dataset name: the function is the same everywhere, and it has nothing to split where links carry one type.

Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (384 questions; Prime 369).

## 3. Gates

- **G-L0.** The relation arrays describe the structural store as loaded. When they are built, the entries built from the package's edge file are the store's entries in the store's order. At every load, the record names the store (entries, indptr and col sha256), the file is the recorded one, and the arrays fit the store. Any failure stops the stream.
- **G-L1.** A set's vocabulary has at most one name, or its rows run. The `names` record says which.
- **G-L2.** The cleaned names of a set are distinct.
- **G-U0.** The golds in a pool are between 0 and the question's golds, and every pool is non-empty, on every chunk and variant.
- **G-F0.** A is the walk's pool: its size and its golds equal the engine's own count, with no node twice, on every question.
- **G-F1.** Every pool has at most 2,500 nodes. Every fused pool has at least min(2,500, the walk's nodes), on every question.
- **G-Q0.** On the first four questions of every chunk, the relation kernel without the split equals the engine's walk (even base) and UNI9's rank walk (rank base).
- **G-Q1.** At every step of every relation split walk, the nodes reached are the even walk's; the stream stops otherwise.
- **G-W1.** The walk-alone column equals UNI1's recorded `bfh3fu` (golds and nodes) on every development question.
- **G-R1.** `r4d`, `qrank` and `u7` equal UNI10's recorded pools on every development question.
- **G-R2.** `pB` and `pBrank` equal UNI9's recorded walk-alone pools on every development question.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-V3.** The development questions are exactly UNI1's (same ids). `choose` stops when they differ, or when G-W1, G-R1 or G-R2 fails.
- **G-V4.** The module names no dataset in any branch. The self-test checks the variant names. The package-name map (`prime` to `stark_prime`, and so on) only locates files.

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over `u7` and `u7n`, in that order:
- eligible means a mean pool of at most 2,500 nodes on every set;
- among the eligible, the largest macro mean of ALL over the ten sets wins;
- ties go to the smaller macro mean pool, then to the earlier variant, so a tie goes to `u7`.

The sets of G-L1 enter with their UNI10 values, `u7n` equal to `u7`. The result is written to `outputs/uni13/choice.json`.

If the choice is `u7`, nothing more runs here. If it is `u7n`, its held-out run is declared later as an amendment on this page, before any held-out chunk, and is not run under this declaration. Only the five typed sets would run there; the other five keep `u7`'s held-out pools by construction.

**Read (description; it chooses nothing).**
- Per typed set: ALL and mean pool of every variant on the development chunks. The differences `u7n - u7`, `nr4 - r4d`, `nqrank - qrank`, `pBn - pB` and `pBnq - pBrank`. The questions whose Bn differs from B and whose Bnq differs from Br.
- The macro row over the ten sets and the sets at 0.95.
- Seconds per chunk, with the node scores, the rank walk, the two relation split walks and E apart, beside UNI10's development seconds.

## 5. Priors (written before any row)

- **P1.** G-L0 to G-L2, G-U0, G-F0, G-F1, G-Q0, G-Q1, G-W1, G-R1, G-R2, G-D1 and G-V3 hold on every set. In particular, G-L0 holds on Prime, MAG and Amazon, whose stores are built from the STaRK layout and have not been checked against their edge files.
- **P2.** On Amazon `u7n` is at least 1.0 point above `u7`.
- **P3.** On MetaQA `u7n` is at least `u7` (its questions name their relations).
- **P4.** `u7n`'s macro development ALL is above `u7`'s (the choice is `u7n`).
- **P5.** `u7n` is at most 0.5 points below `u7` on every typed set.
- **P6.** The walk alone gains: `pBn` is at least `pB` on four or more of the five typed sets.
- **P7.** On MetaQA `nqrank` is at least 1.0 point above `qrank` (the relation split gives back part of what the question rank lost there).
- **P8.** A development chunk takes at most 1.5 times UNI10's development seconds for the same chunk on every typed set. UNI13 runs UNI10's lists plus two relation split walks; host load differs between runs, so the ratio is indicative.

## 6. Rows

- **`u13n`.** One host job on the CPU env, 6 GB, 2 CPUs: `zuni13.py names` for MetaQA, WebQSP, Prime, MAG and Amazon. It encodes the names, then builds and checks the relation arrays where the store is at hand. It is submitted before the screens, so it is older in the queue.
- **`names` on the laptop** for 2Wiki, HotpotQA, MuSiQue, SQuAD and MultiHop-RAG: vocabulary records only (no model, no array).
- **`screen --chunks 3`** on the three development chunks of the typed sets:
  - MAG: three shards by chunk position (`u13d-mag-0` to `u13d-mag-2`, 10 GB each);
  - WebQSP 10 GB, Amazon 6, Prime 3 and MetaQA 3: `u13d-<set>`, one job each. These are UNI10's and UNI12's measured peaks plus the relation arrays.

The host jobs queue behind UNI10's held-out stream and UNI12's development rows. Then `read` runs per typed set, then `choose`. All variants share one walk, one even PPR search, the question node scores, the rank walk, two relation split walks and one fed-back search per question. No link is added, removed or changed here.

## 7. Amendment 1: entries without a relation (1 Dec 2026, 03:04 IST)

Written after G-L0 stopped the STaRK rows, before any STaRK chunk ran. MetaQA's development rows had finished and WebQSP's were running; none of their numbers had been read.

**What stopped.** G-L0 failed on Prime, Amazon and MAG, in the `names` job (`u13n`) and in every STaRK screen job, before any chunk. The structural store built from the STaRK layout has more entries than the package's structural edge file gives:

| set | entries built from the edge file | store entries | S pairs in the layout | R pairs in the layout |
| --- | --- | --- | --- | --- |
| Prime | 8,099,284 | 8,153,684 | 4,049,642 | 27,200 |
| Amazon | 9,443,802 | 11,698,656 | 4,721,794 | 1,127,534 |
| MAG | 39,802,116 | 45,941,766 | 19,901,058 | 3,069,825 |

**Why.** A read-only host check (no question read) found the following:
- The STaRK layout (`zstk3.py layout`) puts two kinds of pair in the structural store. Label 0 marks the S links. Label 1 marks the R rule links (`W2_S`), which the link rules added between two S hops; dedup is S > R.
- On all three sets, the edge file's pairs without self-loops equal the layout's S pairs exactly, and none of them is an R pair.
- Amazon's edge file also holds 221 self-loop edges, which give 214 self entries. The layout leaves them out, as it leaves out every self pair.
- The R rule links carry no relation of the package, so the declared rule gives them no type. The seven sets' structural stores hold only edge-file pairs: G-L0 passed there as declared.

**The amended rule.** One function for all ten sets, as before.
- **An entry without a relation.** A structural entry that carries no relation of the package keeps its base weight b(e), as the ner entries do. On the STaRK sets these are the R rule links; on the seven sets there are none.
- **The split.** S is now the row's structural entries that carry a relation. P_S, the types present, pi(r) and P_r are taken over these entries only; everything else in section 2 is unchanged. A row whose entries with a relation carry one type, or which has at most one such entry, is the base split.
- **G-L0, amended.** When the arrays are built:
  - every entry built from the edge file is a store entry, except a node's entry with itself that the store does not hold, which is dropped;
  - the built entries take the store's order;
  - a store entry that the edge file does not give must be an R rule link of the STaRK layout (label 1, in either direction), and it carries no relation;
  - on the seven sets the store must equal the built entries, as declared.
  
  The load checks are unchanged. The record adds the self entries dropped and the entries without a relation.
- **Reading the layout.** A STaRK set reads only the layout's structural keys and labels, with the `layout.npz` sha256 checked against its record. It is the same store as `zstk3.read_layout` gives, without loading the ner and knn tables.

**What stands.** On MetaQA and WebQSP every store entry carries a relation, so the amended step equals the declared one bit for bit (self-test). MetaQA's finished development rows, WebQSP's running ones and their relation arrays (built and checked under the declared G-L0) stand as they are.

**Code** (`zuni13.py`, amended; sha256 prefix `58898468871c7796`; self-test PASS on the laptop, 25 checks of its own after `zuni10.py`'s):
- `align_rels` places the built entries on the store's entries; `layout_struct` reads the layout's structural keys.
- The step skips entries without a relation when it splits. The declared step is kept as `_rstep_declared_py`, for the self-test only.
- A `rels` command builds the relation arrays without encoding names; the names records written by `u13n` are kept.
- The self-test adds checks:
  - the amended step against the plain reference, with entries without a relation;
  - the amended step equals the declared step bit for bit when every entry carries a relation;
  - a worked row with one rule link;
  - G-L0's new cases: self entries dropped, rule links accepted, any other store entry or stray built entry failing, and the seven-set mode failing on any store entry the edge file lacks.

**Rows.**
- `u13r`: `zuni13.py rels --set prime --set amazon --set mag` on the host CPU env, 2 CPUs and 10 GB. It is submitted before the screens and builds under the lock; a screen that finds the lock held waits.
- STaRK screens: `u13d-prime2`, `u13d-amazon2` and `u13d-mag2-0` to `u13d-mag2-2`, with the declared memory.
- MetaQA and WebQSP: nothing reruns.

**Priors.** P1's clause on the STaRK stores did not hold as declared, and the read reports it as not held. P2 to P8 are unchanged and are read under the amended rule.

## 8. Amendment 2 (1 Dec 2026 03:47 IST, declared after the choice and before any held-out chunk): the held-out run of `u7n`

`choose` ran over the ten sets on the development chunks and wrote `outputs/uni13/choice.json`: the choice is **`u7n`** (macro development ALL 94.87, against `u7`'s 93.77; 0.95 on seven sets). The choice record, the five typed sets' reads and the development gate files are committed with this amendment. The development results are filed as section 9. Section 4 puts the held-out run of a new choice in an amendment declared after the choice; this is it. The module is unchanged (sha256 prefix `58898468871c7796`), and so are the variant, the lists, the constants, the relation arrays and the gates.

**Rows.** `zuni13.py screen --only u7n --chunks 0` runs through `zfastx.py run` (5811c36c) on every chunk outside the development positions 0, 1, 2 of the five typed sets. It computes the walk alone (`base`) beside `u7n`, which needs A, B, D (for E's seeds), Bn, Bnq, C, Dn, Dnq and E. The rows are sharded by chunk position, from the development rows' measured seconds per chunk:
- MAG six shards (`u13h-mag-0` to `u13h-mag-5`, 10 GB each), WebQSP three (`u13h-webqsp-0` to `-2`, 10 GB each), Prime two (`u13h-prime-0`, `-1`, 3 GB each);
- MetaQA (`u13h-metaqa`, 3 GB) and Amazon (`u13h-amazon`, 6 GB) one each.

The relation arrays are the ones the development rows loaded (G-L0 at every load). The chunk files go to `outputs/uni13/<set>/scr_u7n_c*.npz`, the gate files to `gate_u7n_*.json`.

On 2Wiki, HotpotQA, MuSiQue, SQuAD and MultiHop-RAG, `u7n` is `u7` for every question (G-L1). Their held-out pools are UNI10 Amendment 1's held-out `u7` pools, and nothing runs there.

**Gates.** G-L0 at every load. G-U0, G-F0, G-F1, G-Q0 and G-Q1 on every held-out chunk (the screen stops at the first failure). G-W1 on every held-out question: the walk-alone column against UNI1's recorded whole-split `bfh3fu`, and against the walk column of UNI10 Amendment 1's held-out records, question by question.

**Read.**
- Per typed set: `read` gives ALL and the mean pool of `base` and `u7n` on the held-out questions and on the whole split.
- Per typed set on the held-out questions, two paired differences on the same questions:
  - `u7n` minus `u7`, with `u7` from UNI10 Amendment 1's held-out chunk files;
  - `u7n` minus `base`.
- Each difference gets an interval: a paired bootstrap over questions, by the formula of `zpl2g.paired`, with 2,000 resamples from a generator seeded 20261201 for each set and each comparison. Each also gets the call of the 1.0-point line (`zdrp2.gain_call`): ABOVE when the lower end is above +1.0 point, BELOW when the upper end is below −1.0 point, else LEVEL.
- Over the ten sets: the macro held-out ALL of `base`, `u7` and `u7n` (the five one-type sets entering `u7n` with `u7`'s held-out values), and the number of sets at 0.95 on the whole split.

Nothing is adopted here: the read is the held-out figure of the development choice.

**Priors (written before any held-out row of `u7n`; `u7`'s held-out read had been run, with macro 93.50 and 0.95 on five sets on the whole split).**
- **H1.** G-L0, G-U0, G-F0, G-F1, G-Q0, G-Q1 and G-W1 hold on every held-out chunk of the five typed sets.
- **H2.** The held-out macro ALL of `u7n` is above `u7`'s (93.50).
- **H3.** Against `u7` the call is ABOVE on at least two of MetaQA, WebQSP and Prime (development: +3.4, +3.9 and +3.0).
- **H4.** Against `u7` the call is BELOW on no set (development: no typed set below `u7`).
- **H5.** The held-out macro ALL of `u7n` is within 1.0 point of its development macro (94.87).
- **H6.** On the whole split `u7n` reaches 0.95 on at least seven of the ten sets (development: seven).
