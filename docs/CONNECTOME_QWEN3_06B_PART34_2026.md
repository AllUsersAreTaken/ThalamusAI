# Part 34 — The centred head graph is still degenerate; the behaviour graph is not

Part 33 ended with a graph whose every threshold up to 0.5 returned a single
component of all 448 heads. The natural diagnosis is a global mode: head-level
DLA is dominated by how much a head writes to the answer direction at all, so
every head correlates positively with every other. The standard fix is to centre
each head across families and keep only its family-specific pattern. This part
runs that fix, and it does not rescue the head graph — which is the result.

Harness: `harness/cx_connect.py`. Tables: `spec_thr`, `spec_comm`, `spec_half`,
`behav_thr`, `behav_comm`, `behav_pairs`.

## Method

The profile matrix is 18 families x 448 heads from `mine_profile`. Each family
is z-scored across heads (per-family scale), then each **head** is centred
across families (removes its global output magnitude). The result measures only
"which behaviours this head specialises in". Two graphs follow:

- **head graph** — cosine similarity between centred head profiles, 448 nodes;
- **behaviour graph** — cosine similarity between family profiles, 18 nodes.

Both use the same pre-declared 0.5 threshold with a sweep beside it. The head
graph is checked by rebuilding it independently from even and from odd prompts
and asking whether the even-prompt communities reappear in the odd-prompt graph,
against a permutation null that draws random head sets of the same sizes.

## The head graph after centring

| thr | edges | components | with >=3 heads | largest |
|---|---|---|---|---|
| 0.3 | 33709 | 1 | 1 | 448 |
| 0.4 | 26055 | 1 | 1 | 448 |
| 0.5 | 19033 | 1 | 1 | 448 |
| 0.6 | 12734 | 9 | 1 | 439 |
| 0.7 | 7566 | 45 | 2 | 380 |

Centring removed 57 % of the edges at 0.5 (45,051 → 19,033) and changed nothing
qualitative: still one component of all 448 heads. Structure only appears at
0.6 and 0.7, i.e. only after choosing a threshold that the data did not choose.

| graph | thr 0.5 edges | components | half-split coherence | null |
|---|---|---|---|---|
| raw (Part 33) | 45051 | 1 | 0.996 | 0.996 +- 0.001 |
| centred (Part 34) | 19033 | 1 | 1.000 | 1.000 +- 0.000 |

The centred graph reproduces even more perfectly across halves than the raw one
(1.000 vs 1.000 +- 0.000) precisely because it is degenerate: a single component
is trivially stable. This is exactly the case where a reproducibility check
without a null would have been misleading, and with a null it is uninformative.

Interpretation: thresholding head–head similarity is the wrong instrument on
this model. "Head communities" in the sense of densely connected subgroups do
not exist here; there is one axis, not many modules. Part 35 measures that axis
and its rank.

## The behaviour graph

The same profiles read the other way — 18 behaviours compared to each other —
are structured, and much more sharply.

| thr | edges | components | with >=2 families | largest |
|---|---|---|---|---|
| 0.3 | 59 | 1 | 1 | 18 |
| 0.4 | 39 | 2 | 1 | 17 |
| 0.5 | 26 | 3 | 2 | 14 |
| 0.6 | 15 | 4 | 2 | 13 |
| 0.7 | 7 | 11 | 4 | 4 |
| 0.8 | 0 | 18 | 0 | 1 |

Two networks at the declared 0.5:

| comm | size | members |
|---|---|---|
| 0 | 14 | `alphabet_order` `category` `conditional` `double_negation` `elem_symbol` `first_letter` `group_noun` `largest_of` `month_number` `number_word` `object_colour` `pronoun_to` `tense` `tense_irregular` |
| 1 | 3 | `day_next` `loop_count` `seq_next` |

The strongest and weakest behaviour pairs are the content of the map:

| pair | similarity |
|---|---|
| `month_number` / `number_word` | 0.792 |
| `largest_of` / `month_number` | 0.757 |
| `day_next` / `seq_next` | 0.756 |
| `double_negation` / `pronoun_to` | 0.734 |
| `pronoun_to` / `tense` | 0.721 |
| `tense` / `tense_irregular` | 0.706 |
| `largest_of` / `opposite_dir` | 0.013 |
| `conditional` / `opposite_dir` | -0.022 |
| `seq_next` / `tense` | -0.073 |
| `seq_next` / `tense_irregular` | -0.107 |

The 3-family network at 0.5 is `day_next` / `loop_count` / `seq_next`: three
different surface forms of "continue an ordered series". The 14-family network
is everything else, which is too broad to be a circuit and is the same rank
problem seen from the family side. The pairwise numbers are more useful than
the components: adjacent members of a paradigm (`number_word`/`month_number`,
`tense`/`tense_irregular`, `pronoun_to`/`double_negation`) sit at 0.7–0.8, while
series continuation and tense sit at −0.07 to −0.11, i.e. they **anti-correlate**.

## What this changes for a patch

- Do not use "which heads cluster together" to pick a patch site on this model.
  The measured answer is "all of them".
- Use the behaviour graph instead: a patch that touches the
  `day_next`/`loop_count`/`seq_next` network should be expected to move all
  three and to leave `tense` alone, and the anti-correlation is the prediction
  to falsify.
- Treat any head-community result on this checkpoint that lacks a permutation
  null as unverified: a single component is perfectly reproducible.

## Not checked

- The behaviour graph is 18 nodes, so a 0.5 threshold on 26 edges is a small
  object; the sweep is reported so nobody has to trust the one threshold.
- Similarity is cosine on family-mean profiles. Per-prompt variation is not
  modelled, so a family with high prompt variance contributes a noisy node.
- The 13 rejected families from Part 33 are absent, so the behaviour graph is
  conditional on the floor.

## What to run next

Part 35 measures the rank of the profile matrix directly against a permutation
null, and if the space is low rank, reads the circuits off its poles instead of
its clusters.
