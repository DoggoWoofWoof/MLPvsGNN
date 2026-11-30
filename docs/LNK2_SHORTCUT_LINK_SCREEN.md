# LNK2: shortcut and bridge link families, each one gold-free rule on all ten datasets, screened for missed golds, gold links and the pool

Declared 30 Nov 2026 12:04 IST, before any row of this page. One smoke run on MultiHop-RAG was made before this page was committed: two families built, stage 1 run, and stage 2 run on one development chunk. It printed only whether each step ran, the gate verdicts and the seconds. Every step ran and G-L0 and the chunk gates held. No count, share or edge number was printed, and its files were removed.

Module: `outputs/mp_unified/zlnk2.py` (new; sha256 prefix `00f582418b4bb28b`; self-test PASS on the laptop, 10 checks; edit only through an amendment on this page). It imports `zbrg1.py`, `zdrp1.py`, `zdrp2.py`, `zgst1.py`, `zlnk1.py`, `zpl2g.py`, `zpl3g.py`, `zpl5g.py`, `zuni1.py`, `zuni3.py`, `zuni6.py` and `zuni7.py` and edits none of them.

## 1. Why

The user, 30 Nov: "for the link improvement see the bridge work etc and think about how we can get it done", then "Yes, declare both". "Both" means this screen and the census LNK1 (`docs/LNK1_MISSED_GOLD_CENSUS.md`).

The standing rulings this page follows:
- Rules are universal: one configuration on all ten sets, no rule that names or detects a dataset (29 Nov).
- Links are added, never removed (28 Nov).
- Every edge carries the label of the rule that made it (25 Nov).
- The arm is dense-only without K (27 Nov).
- The name rule at question time is out (28 Nov).

Earlier link work closed the levers on the existing links: no universal filter (UL3, UL4, GP1 to GP3), no walk setting (BRG3, BRG11, BRG12), no universal one-hop rule (UL4). What is left is **adding** links where the golds' paths are long or crowded. LNK1 says, per set, how many missed golds sit behind crowded paths (CROWDED), behind no path (NO_PATH), or on a cheap path the order leaves out (ORDER). This page builds the candidate families and screens them, cheapest read first.

## 2. The families

Notation:
- S = the structural store, R = the ner store, as filed.
- K = the filed knn store (e3v), the one the dense-only arm leaves out.
- "u points at m" = m is in u's row of S or R.
- in(m) = the number of nodes that point at m.

| family | label | rule | needs at ingest |
| --- | --- | --- | --- |
| `sck` | SCK | K's edges u -> v kept only where S and R already hold a two-step walk u -> m -> v and no direct edge u -> v (and v is not u); K's own row order (by cosine) | K's neighbour search, as now |
| `co5` | CO5 | u -> v for every two distinct nodes u, v that point at one node m with 2 <= in(m) <= 5, unless S or R already hold u -> v (both directions come out of the rule) | S and R only |
| `co20` | CO20 | the same with in(m) <= 20 | S and R only |
| `scn` | SCN | per node, the 10 nodes of its two-step neighbourhood over S and R (not itself, not its direct neighbours) closest to it by e3v cosine, ties to the lower id | a cosine search inside each two-step neighbourhood (GPU) |

- **What the families do.**
  - `sck` is K narrowed to shortcuts over an existing path.
  - `co5` and `co20` are bridges. Two nodes that name the same rarely named node get a direct edge, which skips that node's row, however long it is. This is not a name rule: it reads only the filed S and R, at ingest.
  - `scn` is a shortcut chosen by content inside the two-step neighbourhood.
- **Row order.** The walk scores only the first 512 entries of a row (`zpl5g`, best by cosine within them), so the order of a long row matters.
  - `sck` keeps K's own order.
  - A `co` row is ordered by the smallest in(m) over the nodes the pair shares (the rarest shared node first), then by node id.
- **The scn builder** comes in an implementation-only amendment before any `scn` row. Its store is built once, and its file's sha is recorded; the rows read that file.
- **Slot and labels.**
  - Each family is placed alone in the walk's knn slot, which is empty in the dense-only arm. The walk (A) and both PPR orders (B, D) of the pool read it, because the FULL regime walks all three slots.
  - Each family is its own store file under `outputs/lnk2/<set>/store_<family>.npz`, so every added edge keeps its family's label.
  - No filed edge is removed or changed.
- **The cost bound.** A family's written edges may not outnumber K's edges on a set, because the dense-only arm dropped K partly for its size. Over the bound on any set, the family cannot be chosen.
  - `co` counts its pairs before removing repeats. Over 4 x K's edges, it writes nothing on that set: a memory guard, and the family is then over the bound there.
  - `sck` is inside K by construction.
- **The relaxed mention family** (a looser title and alias match for R, aimed at NO_PATH) is declared here but built only through ING1 amendment A3, and only if the triage (section 4) triggers it. It is an ingest-time link rule, not the question-time name rule the user ruled out.

Nothing names a dataset; every constant is the same on all ten.

## 3. Gates

- **G-L0.** With the knn slot empty, the first 16 development questions of the first chunk give UNI6's recorded `r4d` exactly (golds in the pool and pool size). The stage-2 screen stops otherwise.
- **G-F0.** A is the engine's walk pool on every question (UNI7's G-F0), with the family in the slot.
- **G-U0/G-C1.** On every chunk: golds in the pool <= golds; pool <= 2,500; complete exactly when F's completion position is within 2,500.
- **G-V.** The self-test checks the following, and no constant names a dataset:
  - the union and transpose against brute force on 40 random graphs;
  - `sck` (Python and numba) and `co` (with row order) against brute force;
  - the guard and the bound;
  - the slot wrapper;
  - the gold-link counts;
  - the triage rule and the choice rule.

## 4. Stage 1: cost, missed golds and gold links (development chunks; reads golds; cheap)

Per set and family:
- **Cost:**
  - edges written;
  - edges per node;
  - nodes with an edge;
  - K's edges;
  - pairs before removing repeats (`co`);
  - over the bound or not.
- **Missed golds.** LNK1's walk (`zlnk1.Walker`, three steps, the third read over in-edges) is re-run with the family in the knn slot and the row lengths it brings. It runs over LNK1's missed golds (its census files), from the five dense seeds and from the pool's golds. It reports:
  - per LNK1 class (ORDER, CROWDED, NO_PATH, CUT), the share of missed golds that end at ORDER (p >= 1 / 2,500), weighted per incomplete question as in LNK1;
  - the weighted share at ORDER before and after.

  Longer rows thin the mass on old paths, so golds can also leave ORDER; the ORDER row shows how many stay.
- **Gold links (recall and precision against the gold).** Over the development questions, for the base (S and R) and for the family:
  - the entries in gold nodes' rows;
  - how many of them point at another gold of the same question;
  - the ordered gold pairs of the questions.

  The family's precision is its share of gold-to-same-question-gold entries beside the base's. Its recall of the gold links is the pairs it links over the pairs.

**Triage** (`zlnk2.py triage`, after LNK1's table and stage 1 on all ten):
- A family goes to stage 2 when it is within the cost bound on every set and raises the weighted share of missed golds at ORDER by at least 2 points on at least one set.
- The relaxed mention family is built when LNK1's NO_PATH questions are at least 2 percent of some set's development questions (`questions_of_class_share_of_all`).

## 5. Stage 2: the pool (development chunks)

- **What runs.** UNI6's pool `r4d` (F's first 2,500 nodes, F = reciprocal rank fusion with k = 60 of the walk order, PPR alpha 0.15, the dense list and PPR alpha 0.05, each cut to 5,000) is rebuilt with the family in the knn slot. It runs on the three development chunks of every set, with UNI7's functions and constants.
- **The comparison.** It is paired with UNI6's recorded `r4d` on the same questions:
  - ALL and mean pool of both;
  - the paired interval of the ALL difference: `zpl2g.paired`, 1,000 resamples, generator `[zpl2g.BOOT_SEED, 600, set index]`;
  - `zdrp2.gain_call`: ABOVE if the lower end is above +1.0 point, BELOW if the upper end is below -1.0 point, else LEVEL.

**The choice** (`zlnk2.py choose`):
- A family is eligible when it is built within the bound on all ten and every gate passes.
- It carries when its macro development ALL over the ten sets is above the base's macro, it is ABOVE on at least one set and BELOW on none.
- Among the carriers, the largest macro ALL wins; ties go to fewer edges per node, then to the earlier family in the order `sck`, `co5`, `co20`, `scn`.
- The chosen family's held-out read comes by an amendment after the choice.
- If none carries, the verdict is **NO_LINK_FAMILY**. The link set stays base, and the user may declare it final (PL8), with `r4d` the baseline of the learned stage.

## 6. Priors (written before any row)

- **M1.** G-L0, G-F0 and G-U0/G-C1 hold on every set and family screened.
- **M2.** `co5` is within the cost bound on all ten sets; `co20` is over it on at least one.
- **M3.** `sck` keeps between 10 and 60 percent of K's edges on every set.
- **M4.** In stage 1 on MuSiQue, at least one family raises the weighted share of missed golds at ORDER by at least 5 points.
- **M5.** Every built family's share of gold-to-same-question-gold entries is above the base's on at least seven of the ten sets.
- **M6.** At least one family goes to stage 2.
- **M7.** No family carries (NO_LINK_FAMILY): a family that helps the sets with crowded or missing paths is BELOW on a set with long rows.
- **M8.** The relaxed mention family is triggered (NO_PATH questions at least 2 percent on some set).

## 7. Rows

1. **`build`** of `sck`, `co5` and `co20` on all ten sets: detached `rx run` jobs on the host, MultiHop-RAG on the laptop.
2. **`links`** per set and family, once that set's LNK1 census is complete.
3. **`triage`**, after LNK1's `table`.
4. **`screen`** of the families that go on, on the development chunks, through `zfastx.py run` (the bit-identical PPR search; MAG in three shards by chunk position).
5. **`read`** per set, then **`choose`**.

The `scn` builder and the relaxed mention family come only through the amendments named above. PL8 stays undeclared.

## 8. Results

None yet.

## Amendment 1 (30 Nov 2026 12:12 IST; cost and implementation only, no gold read)

1. **`scn` is over the cost bound on MultiHop-RAG, so it cannot be chosen, and its builder is not written.** The count of the edges `scn` would write was made without vectors: per node, the smaller of 10 and its two-step candidates over S and R, excluding itself and its direct neighbours. On MultiHop-RAG it is 6,080 edges (609 nodes, one with fewer than 10 candidates), against K's 526. The cost bound needs every set, so no `scn` row runs, and the GPU builder named in section 2 is dropped.
2. **The host builds run through a small driver outside the repository.** For each host set, it loads the set's stores once and calls `zlnk2.cmd_build` for `sck`, `co5` and `co20` in turn (jobs `l2b-<set>`). The build records and store files are the module's own. MultiHop-RAG was built on the laptop with the module's own command. There, `co20` stopped at the memory guard: its pairs before removing repeats are more than 4 x K's edges. It is therefore over the bound on that set and cannot be chosen.
