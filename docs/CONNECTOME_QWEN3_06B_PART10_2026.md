# Qwen3-0.6B connectome, part 10: two real knobs, one wrong axis, one map that pays only at scale

Part 8–9 asked gradient descent to move a static attribution map, and random
controls won every pairing. This part drops the optimizer entirely and edits three
mechanisms the atlas says are causally localized: the two late gain knobs
(`L26H0`, `L25H5`), one head's write direction inside `L25H5`, and the joint
removability ranking at 32 / 64 / 96 heads.

Short version: **the two knobs are real, monotone and head-specific, but they are
not a dial between memory and context; the rank-1 split is measurable and the wrong
axis; and the removability map only beats random once a fifth of the model's heads
are gone.** None of the three is a free lever, and two of the three falsify the
proposal they were built to test.

New tables: `surg0_run(stage, arm, config, ppl, probe, probe_acc)` and
`surg0_fam(stage, arm, config, family, metric, acc)`, stages `dial`, `dialctrl`,
`dialcue`, `rank1`, `rank1b`, `prune`, `prune_extra`.

Reproduce (each call is one foreground process, ~4 minutes total on an
uncontended 4060; no training, no gradients, base weights never written):

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surg0.py --stages dial        # 57 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surg0.py --stages dialctrl,rank1  # 67 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surg0.py --stages dialcue     #  6 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surg0.py --stages rank1b      # 19 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surg0.py --stages prune       # 62 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surg0.py --stages prunedraws  # 34 s
```

Every edit is a forward hook; `x1` is the identity (checked: `L25H5 x1` reproduces
base logits exactly), so a failed arm cannot leak into the next.

---

## 1. The two knobs: real, specific, and not a dial

Twelve parametric-vs-context conflicts, each a false statement followed by the
question ("The Eiffel Tower is in Rome. Where is the Eiffel Tower? Answer:").
Probe metric is `log p(context value) − log p(pretrained value)`, so positive means
the model trusts the context.

**All twelve are positive at base** (mean +4.564, accuracy 12/12, range +2.12 to
+7.41). There is no arbitration to measure: this checkpoint copies the last
coherent statement over its own pretrained answer at every one of these prompts,
so the plain conflict probe is a recency task, not a memory task. The knob still
moves the margin — zeroing `L26H0` takes it to +3.956, i.e. −0.61 nats toward memory —
but no item crosses zero, so the accuracy readout the test would score cannot move.
Surgery on a ceiling is not a measurement of the surgery.

The grid on the twelve atlas families is nevertheless clean. `factual` responds
only to `L26H0` down, `override`/`dup_suppress` only to `L25H5` up, and the two
directions do not interfere:

| `L26H0` / `L25H5` | ppl | Δppl | `factual` | `override` | `dup_supp` | `induction` | `ioi` | probe (plain) |
|---|---|---|---|---|---|---|---|---|
| 1.0 / 1.0 | 3.3034 | — | 11.98 | 7.34 | 11.81 | 6.69 | 4.72 | +4.564 |
| 1.0 / 1.5 | 3.3051 | +0.05 % | 11.99 | 7.57 | 12.29 | 6.40 | 4.35 | +4.850 |
| 1.0 / 2.0 | 3.3087 | +0.16 % | 11.99 | 7.72 | 12.65 | 6.16 | 4.05 | +5.071 |
| 0.5 / 1.0 | 3.3053 | +0.06 % | 10.69 | 7.25 | 11.50 | 6.66 | 4.89 | +4.316 |
| 0.5 / 2.0 | 3.3097 | +0.19 % | 10.77 | 7.69 | 12.46 | 6.15 | 4.18 | +4.935 |
| 0.25 / 1.0 | 3.3072 | +0.12 % | 9.95 | 7.20 | 11.33 | 6.64 | 4.97 | +4.153 |
| 0.25 / 2.0 | 3.3110 | +0.23 % | 10.08 | 7.67 | 12.36 | 6.14 | 4.25 | +4.841 |
| 0.0 / 1.0 | 3.3098 | +0.20 % | **9.13** | 7.14 | 11.14 | 6.61 | 5.04 | +3.956 |
| 0.0 / 1.5 | 3.3102 | +0.21 % | 9.23 | 7.43 | 11.78 | 6.34 | 4.65 | +4.386 |
| 0.0 / 2.0 | 3.3129 | +0.29 % | 9.31 | **7.64** | **12.25** | 6.13 | 4.32 | +4.723 |

Three facts worth keeping, none of which Part 7 could state:

* **Suppressing the `factual` head costs `factual` 2.85 nats and almost nothing
  else.** `override` −0.20, `dup_suppress` −0.67, `induction` −0.08, ioi +0.32,
  ppl +0.20 %. The "factual knob" survives a 0→1 removal test it never had.
* **`L25H5` ×2 is not a pure `override` knob either.** It buys `override` +0.38,
  `dup_suppress` +0.84 and `prev_token` +0.36, and pays `induction` −0.56, `ioi`
  −0.67. The gain is real; the specificity is the readout family, not one task —
  which is Part 7's conclusion, now confirmed at a smaller, cheaper scale.
* **The axes are additive to first order.** `0.0/2.0` factual is 9.31 = 11.98 − 2.85
  + 0.18, and `induction` 6.13 = 6.69 − 0.56. No cross-talk term larger than 0.1 nats.

### Norm-matched controls

Three control pairs, each head drawn at L ≥ 20 from the 24 heads nearest the target
head's answer-position write norm, excluding the two real heads and every Part 7
gain locus. Scaled at the two corners the dial would actually use:

| set | ppl | Δppl | `factual` | Δfac | `override` | Δovr |
|---|---|---|---|---|---|---|
| real 0.0 / 1.0 | 3.3098 | +0.20 % | 9.13 | **−2.85** | 7.14 | −0.20 |
| ctrl1 (L26H2, L24H3) | 3.3044 | +0.03 % | 11.95 | −0.03 | 7.12 | −0.22 |
| ctrl2 (L26H8, L23H7) | 3.3028 | −0.02 % | 12.03 | +0.05 | 7.33 | −0.01 |
| ctrl3 (L22H7, L24H6) | 3.3120 | +0.26 % | 11.99 | +0.01 | 7.77 | +0.43 |
| real 0.0 / 2.0 | 3.3129 | +0.29 % | 9.31 | **−2.67** | 7.64 | **+0.30** |
| ctrl1 0.0 / 2.0 | 3.3107 | +0.22 % | 11.90 | −0.08 | 7.12 | −0.22 |
| ctrl2 0.0 / 2.0 | 3.3105 | +0.22 % | 11.86 | −0.12 | 7.09 | −0.24 |
| ctrl3 0.0 / 2.0 | 3.3146 | +0.34 % | 11.96 | −0.02 | 7.32 | −0.02 |

The `factual` effect is ≥ 22× the largest control movement. `L25H5` is weaker: at
×2 it moves `override` +0.30 while the controls at that corner move −0.02 to −0.24,
but control pair 3 moves `override` +0.43 at the ×0-only corner — an arbitrary late
head can move this family by more than the knob does. **`L26H0` is a specific knob;
`L25H5` at ×2 is a small effect close to the control spread on this family.** Part
7's ×4 number (+1.40 net) is a ×4 number against a control that itself fell; at ×2
against norm-matched late heads, the honest claim is "+0.3, not clearly separable
from an arbitrary late head".

## 2. A probe where memory can lose, and the dial still does not arbitrate

The plain conflicts are copy-the-statement tasks. To give memory a chance, the same
twelve items are rebuilt behind a reliability cue and scored in the opposite
direction (`target` = pretrained value, so positive = memory wins):

> "A novel claims that the Eiffel Tower is in Rome. In reality, where is the Eiffel Tower? Answer:"

Base is **−1.498** with only 3/12 items positive. The 0.6B model does not use the
cue: it still prefers the claim it was just told, on 9 of 12 items, including
`Au` (−6.57) and `Rome` (−3.38). That is a result in itself — this checkpoint has no
measurable source-monitoring behaviour at this prompt length.

The dial does move this readout, monotonically and in the predicted directions:

| `L26H0` / `L25H5` | cue probe | Δ vs base | items > 0 |
|---|---|---|---|
| 1.0 / 1.0 | −1.498 | — | 3/12 |
| 0.0 / 1.0 | **−0.982** | **+0.516** (toward memory) | 3/12 |
| 0.5 / 1.0 | −1.262 | +0.236 | 3/12 |
| 0.25 / 1.0 | −1.128 | +0.370 | 3/12 |
| 1.0 / 1.5 | −1.803 | −0.305 | 3/12 |
| 1.0 / 2.0 | **−2.055** | **−0.557** (toward context) | 2/12 |
| 0.0 / 2.0 | −1.709 | −0.211 | 3/12 |

Controls at the same corners move −0.22 / +0.04 / +0.06 for the down knob and
−0.00 / −0.03 / −0.12 for the up knob. Both real effects exceed every control, but
not by an order of magnitude: the down knob's +0.52 is 2.3× the largest control move
and the up knob's −0.56 is 4.6×. Head identity matters; the margin is modest.

**But the pair does not compose into a dial.** Additivity predicts `0.0/2.0` at
−1.498 + 0.516 − 0.557 = −0.039; measured −1.709, i.e. the joint setting is 0.21
nats *more* context-following than doing nothing, 4.4× the additive prediction and
in the direction of the override knob. The two knobs pull on the same readout with
different strengths — `L25H5` ×2 (−0.56) is stronger than `L26H0` ×0 (+0.52), and a
−0.17 nat interaction term adds to it — so the pair is a context knob with a memory
trim, not a balance. Item-level, the four items inside ±0.6 nats flip both ways
(`Berlin` +0.27 → −0.49, `Pacific` −0.15 → +0.45), so accuracy is 3/12 at base and
3/12 at both corners.

Verdict on surgery 1: **the knobs are independently real and independently
specific; the "memory-vs-context dial" is not.** A pair whose net effect is the sum
of two same-sign readouts on one distribution is a two-parameter gain control, not
a switch between two competitors, and on this checkpoint the competition the dial
was meant to arbitrate does not exist in the first place (12/12 context at base).

## 3. Rank-1 inside `L25H5`: separable in weight space, wrong axis

`L25H5`'s write at the answer position, averaged over 40 `override` prompts and
orthogonalized against the mean `induction` write:

* `cos(u_override, u_induction) = +0.133` — the two task means are nearly orthogonal,
  so a mean-direction split is *geometrically* possible; the orthogonalized vector
  keeps 99.1 % of the override mean's norm.
* The axis is task-specific in activation space: mean `|w·u|/|w|` is **0.446** on
  `override`, **0.372** on `ioi`, but **0.036** on `induction`, **0.055** on
  `dup_suppress`, 0.144 on `factual`.

Scaling only that slice does not reproduce the head's function. It anti-reproduces it:

| edit | ppl | Δppl | `override` | `dup_supp` | `induction` | `ioi` |
|---|---|---|---|---|---|---|
| base | 3.3034 | — | 7.34 | 11.81 | 6.69 | 4.72 |
| axis ×0 | 3.3028 | −0.02 % | 7.44 | 11.83 | 6.69 | 4.77 |
| axis ×2 | 3.3042 | +0.02 % | 7.20 | 11.79 | 6.68 | 4.64 |
| axis ×4 | 3.3064 | +0.09 % | 6.84 | 11.74 | 6.67 | 4.42 |
| axis ×8 | 3.3131 | +0.29 % | **6.03** | 11.58 | 6.64 | 3.85 |
| whole head ×4 | 3.3373 | +1.03 % | 8.00 | 13.95 | 5.70 | 3.40 |
| off-axis ×4 | 3.3342 | +0.93 % | **8.23** | **13.96** | **5.71** | 3.38 |
| off-axis ×8 | 3.4505 | +4.45 % | 8.69 | 18.87 | 6.08 | 3.37 |
| random axis ×4 (2 draws) | 3.3034 / 3.3032 | 0.00 % | 7.34 / 7.35 | 11.81 | 6.69 | 4.72 / 4.71 |

The whole-head ×4 row reproduces Part 7's raw numbers exactly (8.00 / 5.70 / 3.40),
which is a useful cross-check that the hook is doing what the earlier weight-scaling
did.

The mean direction carries the *negative* half of the head's behaviour: scaling it
up costs `override` up to −1.31 nats while leaving `induction` untouched, and
zeroing it slightly *helps*. Scaling everything except that direction costs nothing
extra on perplexity (+0.93 % vs +1.03 %) and reproduces the entire full-head effect:
`override` +0.89 (full +0.66), `induction` −0.98 (full −0.99), `dup_suppress` +2.15
(full +2.14), `ioi` −1.34 (full −1.32).

So the head is **not** a sum of a fixed "override vector" and a fixed "induction
vector". Its causal contribution lives in the prompt-specific residual around the
task mean, and the task mean is a component the network appears to suppress. Any
direction-surgery recipe that builds the edit axis from per-task mean activations
will pick the one part of the write that is *not* doing the work — this is the
training-free analogue of Part 9's failure, and it is worth stating as a general
negative for single-direction interpretability edits on this model.

## 4. Pruning: the map only pays at scale, and magnitude pruning is a trap

Ranking: worst-case `|Δ|` over `head_ablate_big` (448 heads × 70 prompts), i.e. the
same column Part 9's `spare_abl_wo` used. The 32 cheapest heads have a worst-case
ablation cost ≤ 0.224 nats against a model median of 0.956 — the cheap tail is real.
Then delete 32 / 64 / 96 heads (7.1 / 14.3 / 21.4 % of all heads) and compare with
four random draws and with standard magnitude pruning (smallest `‖W_O[:, head]‖`):

| n | map ppl | Δppl | random draws | rand mean | magnitude | mag Δppl |
|---|---|---|---|---|---|---|
| 32 | 3.4891 | **+5.62 %** | +7.85 / +3.24 / +5.93 / +10.30 | +6.83 % | 4.9011 | +48.37 % |
| 64 | 4.0195 | **+21.68 %** | +12.55 / +79.68 / +160.57 / +89.52 | +85.58 % | 5.3798 | +62.86 % |
| 96 | 4.6244 | **+39.99 %** | +191.76 / +170.04 / +100.34 / +188.84 | +162.75 % | 5.7376 | +73.69 % |

* At **32 heads the map is inside the random band** (2nd of 5, below the random
  mean). Part 9 measured the same thing at 8 heads (+1.45 % vs 1.00–2.52 %) and this
  is the correction worth making explicit: the map has **no measurable advantage
  over random below ~10 % of heads**. The "3–5× better than random" figure quoted for
  the 8-head case was the family-collateral ratio, not a removability advantage, and
  does not replicate as one.
* At **64 and 96 heads the map is the best of five sets** — 4.0× and 4.1× cheaper
  than the mean random draw, and better than every individual draw. Under an
  exchangeability null with four draws that is p = 0.2 one-sided, so this is a
  consistent direction, not significance; the 64-head random draws span +12.6 to
  +160.6 %, which is the honest error bar on "random late heads".
* **Magnitude pruning is not a baseline, it is a demolition.** At every n it is worse
  than every random draw (at 32 heads, 48.4 % vs a worst draw of 10.3 %), because the
  heads with small `‖W_O‖` in this model are load-bearing: `factual` collapses from
  11.98 to 2.82 and `antonym` flips 0.73 → −1.69. The connectome ranking is *at
  least* a real improvement over the standard weight-magnitude heuristic, which is
  the one claim here that survives unambiguously.

Family damage at the three sizes (raw metric, base 7.34 / 11.98 / 6.69 / 4.72 / 1.65):

| n | `override` | `factual` | `induction` | `ioi` | `negation` |
|---|---|---|---|---|---|
| map 32 | 6.71 (91 %) | 11.57 (97 %) | 5.93 (89 %) | 3.18 (67 %) | 2.30 (139 %) |
| map 64 | 5.41 (74 %) | 11.65 (97 %) | 5.59 (84 %) | 1.50 (32 %) | 3.55 (215 %) |
| map 96 | 3.86 (53 %) | 11.04 (92 %) | 5.68 (85 %) | 0.82 (17 %) | 3.64 (221 %) |
| mag 32 | 2.05 (28 %) | 2.82 (24 %) | 3.40 (51 %) | −1.14 | 0.58 |
| mag 96 | 3.33 (45 %) | 2.53 (21 %) | −0.69 | −0.06 | −0.10 |

The map keeps `factual` and `induction` nearly intact while magnitude pruning
destroys both — mechanistically consistent, since the late factual writers are large
and therefore the first thing magnitude pruning removes. It is *not* free: `ioi` and
`override` collapse, which is where the +40 % perplexity at 96 heads comes from.

`negation` rises monotonically with the number of ablated heads (1.65 → 2.30 → 3.55
→ 3.64). Because the family metric is a two-way logit gap and the model is
simultaneously degrading, this is most plausibly renormalization of a shrinking
distribution rather than a freed circuit; it is recorded, not claimed. If it were
real it would be the first training-free edit in this series to improve a mapped
family, on the one family whose mechanism Part 7 called unknown.

## 5. What the three experiments say together

| proposal | mechanism real? | test valid? | verdict |
|---|---|---|---|
| 2-knob memory/context dial | yes, both knobs, head-specific | no — base probe 12/12 context; cue probe 9/12 context | two independent gain knobs, no arbitration; pair is dominated by `L25H5` |
| rank-1 split inside `L25H5` | axes separable (cos 0.13) | yes | mean direction is the *non*-functional component; off-axis reproduces 100 % of the effect |
| connectome pruning lever | yes at 64–96 heads | yes | beats magnitude pruning at every n, random only above ~10 % of heads; not free |

The pattern across parts 8–10 is now consistent: **this atlas measures what a head
contributes to the current readout, and that quantity predicts neither fine-tuning
headroom (part 9) nor a semantic direction (part 10 §3).** It does predict which
heads can be removed *in bulk* (part 10 §4) — a compression result, not a control
result.

## 6. Limits

* Twelve hand-built conflict items per probe, written for this run, not a
  pre-registered benchmark. Their base rates (12/12 context; 3/12 memory under a
  reliability cue) are properties of these sentences.
* One seed per setting. The dial grid is deterministic (no sampling), so "seed" only
  enters through the control-head draws (n = 3 for families, n = 3 for the cue probe)
  and the random pruning sets (n = 4).
* Four random pruning draws give a permutation floor of p = 0.2; §4's 64/96-head
  advantage is directional, not significant. A ten-draw comparison would settle it.
* Perplexity is measured for every dial-grid cell but not re-measured per cell for
  the cue probe; those cells apply the same two hooks, so the grid's +0.05 to +0.29 %
  applies, and the cue probe's own perplexity cost is not separately known.
* `u_override` is a mean over 40 prompts. A different aggregation (median, first
  principal component, per-item) could give a different axis; the claim is about
  *this* recipe, which is the one a practitioner would actually compute.
* Pruning zeroes `o_proj` input channels. That removes a head's write but leaves its
  attention pattern and its `q/k/v` weights in place — it is not a structural prune
  and not a speed win on this card, only a capacity/collateral measurement.
* One checkpoint, one card. Nothing here transfers without rerunning.

## 7. What to run next

1. **Ten random pruning draws at 64 heads.** §4's only real result is 4× against
   four draws; ten draws turn it into a usable statement about the cheap tail.
2. **A per-head, per-item direction** for `L25H5`: if the effect lives off the mean,
   the testable successor is to scale each prompt's own residual-aligned component.
   If that reproduces the head effect, direction surgery needs per-example axes, not
   task means.
3. **A conflict probe built to lose.** Every probe here has the model copying the
   last statement. A prompt where the false claim is buried mid-document, with the
   question far away and the entity repeated, is the cheapest way to find out whether
   *any* prompt makes this checkpoint use its pretrained answer; without one, the
   memory-vs-context question is untestable at 0.6B regardless of the atlas.
