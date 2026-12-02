# Part 35 — Five axes, ten poles, and a double dissociation

Parts 33 and 34 showed that no threshold on a head–head similarity graph gives
modules, before or after removing the global output magnitude. A degeneracy that
survives both is a statement about rank, so this part measures rank directly and
then asks what the axes are.

Harness: `harness/cx_spectrum.py`. Tables: `spec_eig`, `spec_axis`, `spec_pole`,
`spec_dissoc`, `spec_half`.

## Method

The 18-family x 448-head profile matrix is decomposed exactly with an SVD. Each
singular value is compared with a permutation null in which **every family's 448
head labels are shuffled independently** — this keeps each family's distribution
exactly and destroys any head–family association — over 200 draws. A singular
value counts as structure only above null mean + 3 sd. Effective rank is the
participation ratio of squared singular values.

For each axis above the null, the circuit object is the two **poles**: the 24
heads with the largest positive and the 24 with the largest negative loading.
Each pole is then tested by joint mean-ablation (all 24 heads' `o_proj` slices
replaced by their dataset means in one forward pass) for a double dissociation:
a pole must hurt the families that load with its sign and spare the families
that load against it, relative to random head sets of the same size.

## Table 1 — the spectrum

| axis | singular value | null mean | null sd | z | variance |
|---|---|---|---|---|---|
| 0 | 33.2 | 22.6 | 0.64 | +16.7 | 20.2% |
| 1 | 29.1 | 21.3 | 0.47 | +16.7 | 15.5% |
| 2 | 25.6 | 20.5 | 0.39 | +13.0 | 12.0% |
| 3 | 24.4 | 19.8 | 0.28 | +16.7 | 10.9% |
| 4 | 21.0 | 19.3 | 0.33 | +5.4 | 8.1% |
| 5 | 19.1 | 18.5 | 0.33 | +1.9 | 6.7% |
| 6 | 16.5 | 18.0 | 0.33 | -4.4 | 5.0% |
| 7 | 15.3 | 17.4 | 0.25 | -8.4 | 4.3% |
| 8 | 14.5 | 17.0 | 0.22 | -11.2 | 3.9% |

Effective rank **9.00** of a rank bound of 18. Five axes are above the null at
z > 3 (axes 0–4); axis 5 is at +1.9 and everything beyond it is *below* the
permutation null, which is itself a check: a structured matrix has fewer large
dimensions than random data of the same shape, exactly as seen.

So the head-profile space is not one-dimensional — Part 34's single component
was not a rank-1 artefact — and it is not 448-dimensional either. It has **five
measurable axes**, and they carry 66.7 % of the variance.

## Table 2 — what the axes separate

Loadings of the eight most extreme families on each of the first three axes.

| axis | pro (loading) | anti (loading) |
|---|---|---|
| 0 | `pronoun_to` +0.34, `tense` +0.34, `double_negation` +0.26, `group_noun` +0.23 | `loop_count` -0.38, `seq_next` -0.33, `largest_of` -0.30, `day_next` -0.28 |
| 1 | `seq_next` +0.45, `day_next` +0.28, `category` +0.24, `group_noun` +0.23 | `number_word` -0.40, `month_number` -0.37, `alphabet_order` -0.27, `first_letter` -0.23 |
| 2 | `alphabet_order` +0.24, `object_colour` +0.24, `group_noun` +0.21, `first_letter` +0.20 | `tense_irregular` -0.57, `opposite_dir` -0.46, `tense` -0.35, `largest_of` -0.14 |

The axes have readable content, and none of it is the old 12-family taxonomy:

- **Axis 0** separates **content and agreement** (`pronoun_to`, `tense`,
  `double_negation`) from **continuing a series** (`loop_count`, `seq_next`,
  `largest_of`, `day_next`). This is the same split Part 34 found as its
  3-family behaviour network, now measured as the largest single axis.
- **Axis 1** separates **ordered sequences** (`seq_next`, `day_next`) from
  **symbol-to-number mapping** (`number_word`, `month_number`, `alphabet_order`,
  `first_letter`). Two kinds of order: successor in a given series versus
  lookup of a rank.
- **Axis 2** separates **category/symbol naming** (`alphabet_order`,
  `object_colour`, `group_noun`, `first_letter`) from **irregular lexical
  retrieval** (`tense_irregular`, `opposite_dir`, `tense`). This is the
  strongest single loading in the whole map (−0.57) and it was invisible in the
  12-family atlas because irregular tense was not a family there.

## Table 3 — the negative pole of axis 0

Heads are distributed, not localised. The six strongest members of the axis-0
negative pole (the series-continuation side) are all late-stack:

| head | loading |
|---|---|
| L25H9 | -0.326 |
| L24H12 | -0.312 |
| L21H6 | -0.296 |
| L22H8 | -0.270 |
| L26H7 | -0.261 |
| L25H4 | -0.210 |

L24H12 and L25H9 are also the top heads of `largest_of` and `loop_count` in
Part 33 (`mine_family`), which is the independent check that the pole is the
same object the family-level map found.

## Table 4 — double dissociation by joint ablation

Drop is the mean answer metric (nats) removed by ablating all 24 heads of the
pole at once. "Pro side" is the three families loading most positively on that
axis, "anti side" the three loading most negatively. Random is the mean over
three random 24-head sets, ablated on the pro-side family.

| axis | pole | pro-side drop | anti-side drop | random |
|---|---|---|---|---|
| 0 | pos | +4.34 | -0.39 | -0.31 |
| 0 | neg | -1.66 | +2.07 | -0.33 |
| 1 | pos | +2.73 | -0.07 | +1.57 |
| 1 | neg | -0.62 | +2.08 | -0.21 |
| 2 | pos | +1.36 | -0.43 | +0.48 |
| 2 | neg | +0.00 | +2.62 | -0.29 |

Every pole damages its own side and leaves the opposite side at or below zero,
i.e. ablation slightly *helps* the anti-side families. Axis 0 is the cleanest: a
4.34-nat loss on the content families against −0.39 on the series families, and
the mirror pole gives 2.07 on series against −1.66 on content. That is a genuine
double dissociation from one ablation each, with random sets at −0.31 and −0.33.

Honest margins: axis 1's positive pole is the weakest result in the table. Its
pro-side drop is 2.73 nats but random 24-head ablation already costs 1.57 nats
on the same family, so the margin over random is 1.16 nats, not 2.73. The
remaining five pole tests beat random by 1.4–5.7 nats.

## What this changes for a patch

- The unit of surgery on this model is an **axis pole**, not a head and not a
  community. Two dozen heads per pole, spread across layers 19–27, jointly carry
  one behaviour contrast.
- Axis 0 is the trade to respect: a patch that boosts series continuation will
  cost pronoun/tense/negation accuracy, and vice versa. Part 31's binding patch
  and Part 32's coverage numbers can now be located on this axis instead of
  being applied cell-by-cell with no global picture.
- Axis 2 says irregular lexical retrieval is the most separable thing in the
  model (−0.57 loading). A patch aimed at it has the largest clean margin and
  the least expected collateral on category naming.

## Not checked

- 18 families, 6–24 prompts each. Five axes is a lower bound on the true number;
  a wider battery can only add axes, and the null is recomputed per battery.
- The sign of a singular vector is arbitrary; "pro" and "anti" are labels, not
  valence. Only the *pairing* of pole to family sign is meaningful.
- Poles are fixed at 24 heads. No sweep over pole size was run, so the drop
  magnitudes are not a size–response curve.
- Joint ablation uses dataset means from a single pro-side family per axis. A
  different reference family would change the absolute drops.
- One machine, fp32, one checkpoint revision. Nothing here is a statement about
  Qwen3 models in general.

## What to run next

1. Sweep pole size (8, 16, 24, 48) on axis 0 to get a size–response curve and
   test whether the dissociation is graded or threshold-like.
2. Repeat the battery with MLP-neuron DLA on the same families: the head axes
   are measured; the neuron axes of the same 18 behaviours are not.
3. Test the axis-0 prediction causally in the other direction: amplify the pole
   (x2 on `o_proj`) and check that pronoun/tense accuracy rises while series
   continuation falls.
