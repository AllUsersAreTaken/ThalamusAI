# Part 33 — Broad circuit mining: 18 new behaviour families, all 448 heads

Every part so far discovered circuits **one behaviour at a time**: induction,
previous token, duplicate suppression, brackets, capitals, arithmetic, override,
negation, indirect objects, code variables, antonyms, subject–verb agreement.
That is 12 families out of an open-ended space. This pass does the opposite: it
proposes new behaviours first, measures all 448 heads on each, and asks what
circuits the old atlas never looked for.

Nothing is trained. Every number below is a forward pass on the frozen
checkpoint, on this one RTX 4060, and belongs to this machine only.

Harness: `harness/cx_mine.py`. Tables: `mine_pairs`, `mine_dla`, `mine_family`,
`mine_profile`, `mine_cover`, `mine_newheads`, `mine_thr`, `mine_half`.

## Method

1. **Battery.** 33 candidate families were written before any measurement. Each
   is (prompt, target, foil); the target and foil must each be exactly one
   token and must differ. Numeric answers are bare digits (`5`, not ` 5`),
   matching the published arithmetic family, because this tokenizer splits
   ` 5` into `Ġ` + `5`.
2. **Floor.** A family enters the map only with at least 6 pairs and mean
   answer-metric accuracy at least 0.60 nats. 18 families passed; the rest are
   listed below with their measured base so the exclusions are auditable.
3. **Exact attribution.** For each kept family and prompt, the direct logit
   attribution of the target-minus-foil metric was computed per head, exactly:
   with `u = (E[target] − E[foil]) · g_norm / rms(x)`, the write of head `h` at
   layer `l` contributes `u · (x_h W_O)`. Embedding + all head writes + all
   MLP writes were summed and compared with the metric; the largest identity
   gap over all kept families is **4.5e-05 nats**, i.e. float32 precision.

## Table 1 — families that entered the map

| family | n | base (nats) | top head | identity gap |
|---|---|---|---|---|
| `alphabet_order` | 22 | +0.625 | L24H7 | 2.3e-05 |
| `category` | 20 | +6.394 | L26H15 | 2.0e-05 |
| `conditional` | 8 | +2.280 | L25H4 | 2.1e-05 |
| `day_next` | 21 | +1.128 | L21H6 | 4.5e-05 |
| `double_negation` | 10 | +4.704 | L25H12 | 1.4e-05 |
| `elem_symbol` | 6 | +9.437 | L22H9 | 2.1e-05 |
| `first_letter` | 24 | +5.790 | L22H12 | 1.8e-05 |
| `group_noun` | 6 | +2.379 | L26H0 | 1.2e-05 |
| `largest_of` | 12 | +1.046 | L24H12 | 9.5e-06 |
| `loop_count` | 8 | +1.124 | L25H9 | 2.2e-05 |
| `month_number` | 8 | +2.072 | L24H12 | 9.9e-06 |
| `number_word` | 8 | +2.912 | L22H9 | 2.1e-05 |
| `object_colour` | 7 | +1.332 | L27H15 | 1.9e-05 |
| `opposite_dir` | 6 | +1.826 | L23H11 | 1.3e-05 |
| `pronoun_to` | 16 | +4.881 | L25H5 | 1.8e-05 |
| `seq_next` | 8 | +3.702 | L21H6 | 1.2e-05 |
| `tense` | 20 | +5.682 | L25H5 | 1.9e-05 |
| `tense_irregular` | 10 | +4.634 | L23H1 | 1.4e-05 |

## Table 2 — families rejected by the pre-declared guards

| family | n | base (nats) | verdict |
|---|---|---|---|
| `animal_legs` | 4 | -- | fewer than 6 pairs |
| `bool_eval` | 9 | +0.304 | base below 0.60 |
| `colour_mix` | 6 | +0.126 | base below 0.60 |
| `count_animals` | 24 | -0.002 | base below 0.60 |
| `currency` | 4 | -- | fewer than 6 pairs |
| `french` | 4 | -- | fewer than 6 pairs |
| `last_letter` | 24 | +0.521 | base below 0.60 |
| `letter_position` | 8 | +0.383 | base below 0.60 |
| `month_next` | 24 | +0.510 | base below 0.60 |
| `planet_next` | 5 | -- | fewer than 6 pairs |
| `plural` | 2 | -- | fewer than 6 pairs |
| `sub_1digit` | 24 | +0.036 | base below 0.60 |
| `weekday_ordinal` | 7 | +0.227 | base below 0.60 |

Two of these are informative rather than merely weak. `sub_1digit` at +0.036
and `count_animals` at −0.002 say the model does not do two-term subtraction
or counting of stated animals as a next-token preference, whatever it can do in
a chain of thought. `month_next` at +0.510, `weekday_ordinal` at +0.227 and
`last_letter` at +0.521 say ordered series and letter identity are real but
below the floor this atlas requires, so they stay out of the map rather than
entering it with a weak metric.

## Table 3 — overlap with the old 12-family atlas

`frac` is the share of a new family's top-`k` heads (by |DLA|) that already
appear in the union of the old 12 families' top-`k`.

| k | mean share already in old atlas | min | max |
|---|---|---|---|
| 5 | 0.689 | 0.20 | 1.00 |
| 10 | 0.800 | 0.40 | 1.00 |
| 25 | 0.936 | 0.80 | 1.00 |

So the 12-family atlas is not wrong, it is **incomplete in a specific way**: at
five heads per family it already owns 69 % of what 18 brand-new behaviours
recruit, and the remainder is concentrated in a small number of heads.

## Newly implicated heads (22)

Heads in a new family's top-8 that are in no old family's top-8. Largest share
of its family's absolute head mass first:

| head | best new family | share | best old |DLA| (nats) |
|---|---|---|---|---|
| L22H12 | `first_letter` | 0.173 | 0.23 |
| L23H1 | `tense_irregular` | 0.091 | 0.07 |
| L21H10 | `loop_count` | 0.089 | 0.19 |
| L24H7 | `alphabet_order` | 0.082 | 0.16 |
| L25H7 | `tense_irregular` | 0.061 | 0.08 |
| L21H11 | `alphabet_order` | 0.060 | 0.35 |
| L25H10 | `tense_irregular` | 0.058 | 0.17 |
| L26H14 | `category` | 0.055 | 0.75 |

## The negative result that reshaped the pass

The obvious next step was to build a head–head graph from these 18 profiles
and cut communities out of it. That failed, and the failure is the finding:

| thr | edges | components | with >=3 heads | largest |
|---|---|---|---|---|
| 0.3 | 57121 | 1 | 1 | 448 |
| 0.4 | 51380 | 1 | 1 | 448 |
| 0.5 | 45051 | 1 | 1 | 448 |
| 0.6 | 37546 | 8 | 2 | 436 |
| 0.7 | 28945 | 30 | 4 | 405 |

At every threshold up to 0.5 the graph is **one component containing all 448
heads**, so "community detection" returns the whole model. The half-split check
confirms this is structure, not noise: communities built from even prompts
recover 0.996 of their within-pairs in the odd-prompt graph, and the
permutation null is 0.996 +- 0.001 — a degenerate graph reproduces perfectly
because it cannot fail.

A reproducible degeneracy admits only one reading: the head-profile matrix is
low rank. Parts 34 and 35 test that directly instead of picking a threshold
until something appears.

## What this changes for a patch

- A patch aimed at one of the 12 old families can silently move a new behaviour
  whose heads it shares: at `k=5` the overlap is 0.689, so check the listed 18
  families, not only the old 12.
- The 22 heads above are the only place where a patch can buy a *new* behaviour
  without touching an existing circuit.
- Do not build a circuit by thresholding a head-correlation graph on this model.
  See Part 34 for the measured reason and Part 35 for what to do instead.

## Not checked

- Families with fewer than 6 pairs are absent from the map, so `french`,
  `currency`, `planet_next`, `animal_legs` and `plural` are unmeasured beyond
  their build-time base, not measured and found weak.
- The battery is English, single-token-answer, and short-prompt. Long-form
  behaviour is not represented at all.
- `mine_pairs` stores prompts as text; the DLA is per prompt, so a prompt-level
  outlier can move a family mean. Per-family prompt SD is stored in
  `mine_profile` but no per-prompt trimming was applied.
- Nothing here says how a family's metric is computed in the model's own
  chain-of-thought; these are next-token preferences only.

## What to run next

1. Part 34: does centring each head across families remove the global axis?
2. Part 35: measure the rank of the profile matrix against a permutation null.
