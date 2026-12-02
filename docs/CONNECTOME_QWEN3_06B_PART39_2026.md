# Part 39 — Axis 2's cheapness is its layer band, and direction is essential

Part 38 gave a 2.6x ordering across four 24-head poles (10.4 % to 27.0 %
held-out perplexity at x2). Two confounds could produce that ordering without
axis 2 doing anything: its heads might simply live in quieter layers, or the
lowest-cost pole might be a head subset that is cheap to write regardless of
direction. This part runs both controls, plus a direct measurement of the layer
confound.

Harness: `harness/cx_ppl3.py`. Tables: `ppl_wiki2`, `head_energy`.
Checker: `harness/cx_ppl3_check.py`. Parts 37 and 38 keep their own tables and
checkers.

## Method

Identical text, chunking and hook to Parts 37–38 (4096 held-out wiki tokens, 7
chunks of 512, pooled ppl, same three random x2 sets reused as the same-scale
control, base bit-identical at 34.2234).

1. **Layer-matched off-axis control.** For each pole, 10 sets of 24 heads drawn
   with the pole's own layers but excluding its 24 heads from those layers: a head
   set that shares the pole's layer distribution exactly and none of its loading.
   Three draws were not enough (two independent 3-draw runs of the same control
   gave means of 38.50 and 40.55, a 2.0-ppl disagreement), so 10 draws are used;
   the standard error of each control mean is `sd / sqrt(10)`.
2. **Sign flip.** f = -2 on the *identical* 24 heads of the same pole. This is a
   diagnostic, not a steering operation, and it is deliberately off-manifold: x2
   doubles a signed contribution, so if the cheap pole is a low-write-energy head
   subset, its sign should not matter and -2 should be about as cheap.
3. **Layer energy.** The mean L2 norm of each head's `o_proj` input slice on the
   same 7 chunks, for all 448 heads: the direct measurement of whether the poles
   sit in quieter heads.

## Table 1 — layer-matched off-axis control

`SE` is the control's standard error over 10 draws. `pole − same-layer` is the
pole's pooled ppl minus the control mean, and the last column divides that by the
SE.

| pole | pole ppl | pole delta % | same-layer mean ± sd | same-layer delta % | pole − same-layer | in SE |
|---|---|---|---|---|---|---|
| axis0_neg | 43.4676 | +27.01% | 38.9350 ± 1.5175 | +13.77% | +4.5326 | +9.4 |
| axis1_neg | 41.1233 | +20.16% | 38.5979 ± 1.2977 | +12.78% | +2.5254 | +6.2 |
| axis2_neg | 38.2170 | +11.67% | 38.8409 ± 0.6927 | +13.49% | -0.6238 | -2.8 |
| axis2_pos | 37.7877 | +10.41% | 38.6066 ± 1.3585 | +12.81% | -0.8189 | -1.9 |

**Axis 2's advantage is its layer band, not its loading.** Both axis-2 poles are
at or slightly *below* 24 heads drawn from their own layers with none of their
loading (-2.8 and -1.9 SE). Any 24 heads from layers 19–27 cost about as little
as axis 2's poles do. The residual axis-2 advantage is 0.6–0.8 nats and is not
established at 10 draws.

**Axes 0 and 1 survive layer matching and are genuinely expensive.** Axis 0's
pole costs +4.53 nats (+9.4 SE) more than off-axis heads from the same layers,
axis 1's +2.53 (+6.2 SE): those loadings pick the heads whose removal actually
matters inside their own bands. So the Part 38 ordering was two effects added
together — a **layer-band effect worth ~4 nats that applies to any head set in
L19–27** (13–14 % versus 24.5 % for random heads anywhere) and a
**loading effect that only axis 0 and axis 1 carry**.

That is the practical inversion of Part 38: axis 2 is the axis whose loading you
should *not* trust to find a gentle patch, and axes 0–1 are where loading is
informative about collateral.

## Table 2 — f = -2 on the identical heads

| pole | +2 ppl | -2 ppl | -2 delta % |
|---|---|---|---|
| axis0_neg | 43.4676 | 12015.7884 | +35009.86% |
| axis1_neg | 41.1233 | 808.4238 | +2262.20% |
| axis2_neg | 38.2170 | 197.1102 | +475.95% |
| axis2_pos | 37.7877 | 278.2104 | +712.92% |

Direction is essential for every pole: flipping the sign on the same 24 heads
destroys the model (198–12016 ppl), so no pole is a head subset that is cheap
whatever it does. The +2 numbers are cheap **only with the correct sign**, and
the -2 spread (197 to 12016, a factor of 61 between poles) says the head sets
are not interchangeable in the off-manifold regime either. This rules out the
"axis 2 is a low-write-energy subset" reading directly.

## Table 3 — head output norms, the layer confound measured

Mean L2 norm of each head's `o_proj` input slice on the same text; layer-matched
off-axis is the mean over the pole's layers minus its own heads.

| pole | pole heads norm | layer-matched off-axis | ratio |
|---|---|---|---|
| axis0_neg | 12.2691 | 11.2740 | 1.088 |
| axis1_neg | 14.2865 | 11.2240 | 1.273 |
| axis2_neg | 10.6654 | 11.6978 | 0.912 |
| axis2_pos | 13.6437 | 11.2568 | 1.212 |

Head energy does not explain the effect: axis 2's positive pole writes **21 %
more** energy than its layer peers and is still the cheapest pole in the table,
and axis 1's pole writes 27 % more and is expensive. The one pole whose heads
are quieter than its peers (axis 2 negative, 0.91) is cheap, but so are its
layer peers — the cheapness travels with the layer band, not the norm.

## What this changes for the plan

- **Do not choose a patch site by loading alone.** Layer-matched heads from
  L19–27 cost ~13 % perplexity whatever their loading; axis 0's loaded heads
  cost 27 %. Use axis 0/1 loadings to *avoid* expensive heads, and use the layer
  band (19–27) to find cheap ones.
- **Part 38's "axis 2 is the cheap axis" becomes "layers 19–27 are cheap".** The
  reusable object is a layer band, not an axis, and the control is 10 head sets
  per pole, not three.
- **Direction cannot be dropped from any claim about a pole.** x2 and -2 on the
  same heads differ by 4 to 200 x in perplexity.

## Not checked

- 10 draws per control, standard errors 0.22–0.48 nats. Differences below
  ~0.7 nats are not resolved, which includes every axis-2 residual claim here.
- Only the negative pole of axes 0 and 1. Axis 1's positive pole and axes 3–4
  have no layer-matched control, so "loading is informative" is shown for two
  poles on two axes.
- One corpus, 4096 tokens, 7 chunks, adjacent chunks not independent. No
  generation, no instruction prompts, no second corpus.
- x2 only for the cheapness claim; -2 is an off-manifold diagnostic and its
  magnitudes cannot be read as a dose-response.
- The control is layer-*distribution*-matched: `band_heads` draws each set with
the pole's exact per-layer head counts, not uniformly across L19–27. A uniform
  draw would be a weaker control and is not run here.
- One machine, fp32, one checkpoint revision.

## Reproduction

```
cd harness
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_ppl3.py --stage all   # 49 s, 343 rows
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_ppl3.py --stage report                # tables
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_ppl3_check.py                          # Part 39
```
