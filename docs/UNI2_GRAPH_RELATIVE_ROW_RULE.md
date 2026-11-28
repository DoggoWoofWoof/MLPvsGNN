# UNI2: the row-length rule with the length taken from the graph, one function for all ten datasets

Declared 29 Nov 2026 03:19 IST, before any number of this page. Development on the three screen chunks of every set, then one read on the others; nothing is adopted. Module: `outputs/mp_unified/zuni2.py` (new; sha256 prefix `03e2cf0836805dc5`; self-test PASS before any row; edit only through an amendment on this page). It imports `zuni1.py`, `zbrg1.py` and `zbrg9.py` and edits none of them.

## 1. Why

UNI1 (`docs/UNI1_UNIVERSAL_CELL_AND_REACH.md`, section 7.1) found that the fixed length rule of BRG8 to BRG10 (a row of at most 50 entries kept whole, a longer one cut at 3) does not carry as one option: on the same three-hop cell it takes MetaQA from 81.5 to 95.8 and WebQSP from 87.0 to 52.3, Prime from 85.6 to 71.5 and Amazon from 79.4 to 71.4 (development chunks). A fixed number of entries is a hub on one graph and an ordinary row on another, so a rule that names the number is a rule that has to be switched per dataset, which the user's ruling of 29 Nov excludes.

The same rule can be written as a function of the graph: a row is long when it is longer than most of the graph's own rows. UNI2 takes L as the p-th percentile of the lengths of the non-empty rows of the walk's own stores (structural and ner, pooled), the same p on every set, and cuts a longer row at H. One function, identical code on all ten, nothing fitted: the graph supplies L.

## 2. What runs

**Part A (description, no coverage number).** `zuni2.py rowstats` per set: the number of non-empty rows, the maximum, the percentile lengths (50, 90, 95, 99, 99.9), the share of rows and of entries in rows longer than 25 and longer than 50, per store and pooled, and the three lengths L the variants below use. This says what the fixed 50 was on each graph.

**Part B (screen).** The cell is UNI1's choice, `dense_top200+FULL:h3_bf_v2000~cs-fu` (the three-hop budget-following walk, fused order), under seven rules:

| variant | rule |
| --- | --- |
| `base` | none (the cell as it is) |
| `p95h3`, `p95h10` | L = the 95th percentile of the graph's row lengths, a longer row cut at 3 or 10 |
| `p99h3`, `p99h10` | L = the 99th percentile, cut at 3 or 10 |
| `p99.9h3`, `p99.9h10` | L = the 99.9th percentile, cut at 3 or 10 |

The length rule is `zbrg9.Rule(L, H)` (imported, as in UNI1). Per chunk of 128 questions every variant is run in its own pass; the golds in the pool and the pool size per question are written. Development = the chunks at positions 0, 1, 2 of the set's seeded chunk order (the chunks of UNI1). After the choice (section 4) the chosen variant alone is run on every other chunk (`--only VARIANT --chunks 0`). First stage, stores, budget and gates as in UNI1.

## 3. Gates

- **G-U0.** As in UNI1: the golds in the pool are between 0 and the question's golds and every pool is non-empty, on every chunk and variant.
- **G-D1.** The dense-only arm's identities of DRP1 (`arm_fails`) hold on every set.
- **G-U1.** `base` equals UNI1's `bfh3fu` on the development chunks of every set: the same ALL and the same mean pool to the printed digits (`outputs/uni1/read_<set>.json`, variant `bfh3fu`, development part).
- **G-U2.** The module names no dataset in any branch (its only dataset names are UNI1's two tuples, imported).

## 4. The choice and the read

**Choice (once, over the ten sets, on development chunks only).** The rule of UNI1 section 4 over the seven variants: eligible = mean pool at most 2,500 nodes on every set; among the eligible the largest macro mean of ALL over the ten sets; ties to the smaller macro pool, then to the earlier variant in the table. Written to `outputs/uni2/choice.json` before any held-out chunk is run. If `base` is chosen, nothing is run further and the result is that no graph-relative row rule helps as one configuration.

**Read.** Per set: ALL on the development part, the held-out part and the whole split of the chosen variant, its mean pool, beside `base` and beside UNI1's choice (the same variant), as differences with the call of the 1.0-point line (2,000 bootstrap resamples, seed 20261128, paired on questions) on the held-out part; the number of sets at 0.95 within 2,500 nodes. Part A as its own table. Nothing is adopted; the UNI1 and UNI2 choices are baselines for the learned stage.

## 5. Priors (written before any row)

- **R1.** G-U0, G-D1 and G-U1 hold on all ten sets.
- **R2.** Part A: the 99th percentile of the pooled row lengths is above 50 on at least five of the ten graphs and below 25 on at least one; the share of entries in rows longer than 50 ranges over more than a factor 10 across the ten graphs.
- **R3.** At least one `pXhY` variant lifts MetaQA's development ALL over `base` (81.5) by at least 5 points.
- **R4.** The variants with p = 99.9 lose under 2 points of development ALL against `base` on every set; at least one of `p95h3` and `p99h3` loses more than 5 points on at least one of WebQSP, Prime and Amazon.
- **R5.** The choice is not `base` and its macro development ALL is at least 1.0 point above `base`'s (89.76).
- **R6.** On the held-out part the chosen variant reaches 95 within 2,500 nodes on at most five of the ten sets.

## 6. Rows

`rowstats` on the ten sets (cheap); `screen --chunks 3` on the three development chunks of the ten sets (MultiHop-RAG on the laptop), sharded by chunk position as in UNI1; then `read` per set and `choose`. The held-out run of the chosen variant (if not `base`) follows in an amendment declared after the choice.

## 7. Results

None yet.

## 8. Amendment 1: the choice command's tie-break

Declared 29 Nov 2026 04:30 IST, after the development screens and the `read` of all ten sets (their per-variant development figures were printed by `read` and seen) and before any `choose` ran to the end. `zuni2.py choose` stopped with an error before it wrote `choice.json`: it calls `zuni1.choose_rule`, whose last tie-break takes the variant's place from UNI1's own variant tuple (`zuni1.VN`, sixteen names, no `base`), so the first UNI2 variant not in it raised `ValueError: tuple.index(x): x not in tuple`. No choice was computed. The rule of section 4 is not changed. `zuni2.py` gets its own `choose_rule(table, names)` that applies section 4 exactly (eligible = mean pool at most 2,500 nodes on every set; the largest macro mean of ALL over the ten sets; ties to the smaller macro mean pool, then to the earlier variant of the table in section 2); `cmd_choose` calls it; the self-test gets three checks (a tie on ALL and pool goes to the earlier variant; a set over 2,500 makes a variant ineligible however high its ALL; none eligible gives no choice). Nothing else in the module changes: `rowstats`, `screen` and `read` are byte-for-byte the code that produced the files already read (the sha below differs from section 1's only through these lines). Module sha256 prefix `3498d5a073b56db5` (self-test PASS on the laptop and on the host, shas equal).

UNI1's `choose` is not affected (its names are UNI1's own tuple).
