# Part 40 — Loading predicts within-band impact everywhere except axis 2

Part 39 asked, for four poles, whether a pole costs more perplexity than 24
heads with its own layer counts but none of its loading. Axes 0 and 1 negative
did; axis 2's two poles did not. That left the claim resting on two poles, both
negative, both on axes with a single tested side. This part adds axis 1's
positive pole and **both** poles of axis 3 — above the permutation null at
z = +16.7 and never lesion-tested at all.

Harness: `harness/cx_ppl4.py`. Tables: `ppl_wiki3`, plus `spec_axis3` /
`spec_pole3` (axis 3 was not stored by Part 35, which kept only its top three
axes; this harness recomputes the same centred SVD and stores axis 3).
Checker: `harness/cx_ppl4_check.py`. Part 39's table and checker are untouched.

## Method

Same text, chunking and hook as Parts 37–39 (4096 held-out wiki tokens, 7 chunks
of 512, pooled ppl, base 34.2234). For each pole: x2 on its 24 heads, 10
layer-matched off-axis draws (exact per-layer head counts, none of the pole's
heads), and f = −2 on the identical heads as the direction diagnostic. The
global random x2 control is the same three Part 37/38 sets.

Axis 3's content, from the recomputed SVD (s = 24.4, 10.9 % of variance, rank 3):
pro `first_letter` +0.49, `alphabet_order` +0.39, `opposite_dir` +0.31,
`day_next` +0.15; anti `largest_of` −0.41, `month_number` −0.34, `category`
−0.28, `object_colour` −0.21. The sign of a singular vector is arbitrary, so
"pos"/"neg" here are labels, not valence.

## Table 1 — the three new poles against their layer-mates

`SE` is the control's standard error over 10 draws; the last column is
`(pole − same-layer) / SE`.

| pole | pole ppl | pole delta % | same-layer mean ± sd | same-layer delta % | pole − same-layer | in SE |
|---|---|---|---|---|---|---|
| axis1_pos | 39.7379 | +16.11% | 38.2517 ± 1.0097 | +11.77% | +1.4862 | +4.7 |
| axis3_neg | 41.2257 | +20.46% | 39.4532 ± 1.3127 | +15.28% | +1.7725 | +4.3 |
| axis3_pos | 41.2409 | +20.50% | 38.9283 ± 1.3444 | +13.75% | +2.3126 | +5.4 |

All three beat their layer-mates, by 1.5–2.3 nats at 4.3–5.4 SE. Two consequences:

- **Axis 1 is now two-sided.** Its negative pole beat its layer-mates by
  +2.53 nats (6.2 SE, Part 39) and its positive pole by +1.49 (4.7 SE), so the
  axis-1 result is not a property of one side.
- **Axis 3's loading is causally informative without any ablation test.** The
  axis that was above the null at z = +16.7 but had never been intervened on
  now has both poles measured: each costs ~+20.5 % perplexity, and each is
  1.8–2.3 nats worse than matched heads from its own band. Whatever axis 3
  carries, its top-loading heads are the impactful ones in their layers.

## Table 2 — all seven tested poles

Part 39's four poles and this part's three, same metric, same 10-draw control.
"Predicts" means the pole costs significantly more than its layer-mates.

| pole | pole ppl | pole − same-layer | in SE |
|---|---|---|---|
| axis0_neg | 43.4676 | +4.5326 | +9.4 |
| axis1_neg | 41.1233 | +2.5254 | +6.2 |
| axis1_pos | 39.7379 | +1.4862 | +4.7 |
| axis3_neg | 41.2257 | +1.7725 | +4.3 |
| axis3_pos | 41.2409 | +2.3126 | +5.4 |
| axis2_neg | 38.2170 | -0.6238 | -2.8 |
| axis2_pos | 37.7877 | -0.8189 | -1.9 |

**Five of seven poles, on three of four axes, show loading > layer-mates. The
exception is axis 2, on both of its poles.** So "loading predicts within-band
impact" generalises across the axes tested — with one axis that is the exact
opposite: on axis 2 the top-loading 24 heads are, if anything, *cheaper* than 24
heads from the same layers.

Three explanations for axis 2 are now excluded by measurement:

- **not its content:** axis 1's negative pole is also a naming/symbol-mapping
  contrast (`number_word`, `month_number`, `alphabet_order`) and it predicts at
  6.2 SE;
- **not its layer band:** the layer-matched control removes that (Part 39);
- **not low write energy:** axis 2's positive pole writes 21 % *more* than its
  layer peers and is still cheapest (Part 39, Table 3).

What remains is a property of axis 2's particular subspace. Nothing measured
here says what it is.

## Table 3 — direction diagnostic on the new poles

| pole | +2 ppl | -2 ppl | -2 delta % |
|---|---|---|---|
| axis1_pos | 39.7379 | 1051.3887 | +2972.13% |
| axis3_neg | 41.2257 | 184.8144 | +440.02% |
| axis3_pos | 41.2409 | 340.5359 | +895.04% |

As on the other four poles, −2 on the identical heads destroys the model
(185–1051 ppl), so the +2 costs are sign-dependent, not properties of a head
subset. The −2 damage also ranks the poles differently from +2 (axis 1's
positive pole is the worst at −2, third at +2), which is a warning against
reading these off-manifold magnitudes as anything but a direction check.

## What this changes for the plan

- **Loading is a usable avoidance signal on axes 0, 1 and 3**: their top-24 heads
  cost 1.5–4.5 nats more than matched heads from the same layers, so a patch
  that touches them pays collateral that a layer-matched patch would not.
- **On axis 2 it is not**: axis 2's loading does not identify expensive heads,
  so choosing axis 2 heads buys no cost advantage over the layer band itself.
  The cheap region is layers 19–27, not axis-2 membership (Part 39).
- **Axis 3 enters the atlas as measured, not merely detected.** It was the one
  above-null axis with no intervention; it now has a gain measurement on both
  poles. Its lesion dissociation is still unrun, so "axis 3 carries X" remains
  a loading statement, not a causal one.

## Not checked

- Axis 3's poles are stored in new tables (`spec_axis3`, `spec_pole3`) from a
  fresh centred SVD. That decomposition is deterministic and matches Part 35's
  construction, but Part 35 never wrote axis 3, so there is no stored row to
  diff against; the "pos"/"neg" labels are arbitrary by the sign convention.
- No ablation (joint mean-ablation double dissociation) on axis 3 or on axis 1's
  positive pole. Only gain and its layer control are measured here.
- 10 draws, standard errors 0.32–0.43 nats; differences under ~0.7 nats remain
  unresolved.
- Axis 4 (z = +5.4) and axis 5 (below null) are untouched. Axis 2's exception is
  measured, not explained.
- One corpus, 4096 tokens, 7 chunks, adjacent chunks not independent; x2 only;
  −2 is off-manifold. No generation, one machine, fp32, one checkpoint.

## Reproduction

```
cd harness
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_ppl4.py --stage all  # 42 s, 259 rows
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_ppl4.py --stage report               # tables
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_ppl4_check.py                         # Part 40
```
