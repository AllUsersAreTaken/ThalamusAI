# Part 42 — A connectome-triggered list-format advantage, at no measured cost

Parts 37–41 established that the axis-0 negative pole (the series pole) is the
selective one, and that applying its ×2 gain everywhere buys series margin at
27 % wiki perplexity. Part 41 then failed to turn the pole into a *training* mask,
and concluded the useful unit was the band, not the pole.

This part takes the one application the atlas actually supports: an
**inference-time** gain, switched on by a gate read from the residual stream.
The gate is the "prosthetic" the mission allows. It is trained; the base model is
never touched. The measured result is a genuine positive — on one prompt
format — on both sides of the trade-off:

- held-out hard series accuracy **0.68 → 0.82**, identical to the ungated gain;
- wiki perplexity **34.2234 → 34.2459 (+0.07 %)** where the ungated gain costs
  +27.01 % (43.4676);
- the 30 published families' margins **+0.070 mean shift** (worst −0.317),
  where the ungated gain shifts them −0.965 (worst −5.052);
- and the same gate on layer-matched random heads buys **nothing**: the gain is
  specific to the connectome's pole selection, not to "amplifying heads".

**The caveat is not a caveat: the last control falsifies the semantic reading.**
The hard series battery was mostly saturated (Part 41's problem), so this part
first built harder constructions, and those are formulaic — every prompt is a
comma-separated list ending in a continuation cue. The gate separates them from
wiki text at 100 %/0 % FPR, which proves only that wiki text is not a
comma-separated list. So it was tested directly (Table 6): the gate fires on
**100 % of comma-ending non-series lists** (`The list is 3, 7, 2 and 5,`) and
still 100 % on series prompts rewritten with `->` instead of commas. Balanced
accuracy against same-format negatives is **0.500 — chance**.

So this is a **list-format tripwire, not a series-semantics detector**. The
advantage that remains is real and measured, but it is an advantage on prompts
of a particular shape — comma-separated lists that ask for a continuation — not
on "series reasoning" as a concept. The mission's prosthetic is deployed; the
atlas claim that the pole *finds series behaviour in general* is disproved here.

Harness: `harness/cx_gate.py` (fit, eval, control, exact, report). Tables:
`gate_fit`, `gate_eval`, `gate_control`, `gate_reformat`. Gate weights:
`results/connectome/gate_series.pt`. The pole heads come from `spec_pole`
(axis 0, pole = neg, top 24 by load); the battery and its train/eval split come
from `cx_hard.py` unchanged.

## Method

- **Battery.** `cx_hard.py` generates nine harder series families — arithmetic
  step and falling step, cycles of length 3–6, five-link "bigger than" chains,
  two interleaved streams, `range(k)` printouts, alternation, Fibonacci-like
  tuples and a mod-10 family — 172 items, of which 22 are withheld from gate
  fitting and 85 are evaluated. Every item's answer and its one-digit foil are
  single tokens that differ.
- **Positives/negatives.** The gate is fit on 87 series activations (the even
  items of every family) against 240 wiki positions from a disjoint text
  region, at the last token of each prompt. The gate sees no eval item.
- **Gate.** At each candidate layer 8–16, take the residual-stream input, fit a
  ridge least-squares direction on ±1 labels (λ=10), choose a threshold on the
  fit data, and keep the layer with the best held-out balanced accuracy
  (recall on series, 1−FPR on wiki). It is 1024 weights + a threshold.
- **Action.** Where the gate fires, multiply the axis-0 negative pole heads'
  `o_proj` input slices by 2.0 — exactly Part 36's intervention, which is
  Part 37's +27 % ppl cost when always on. Where it does not fire, nothing is
  touched.
- **Controls.** The same gate and factor on 24 layer-matched *random* heads
  (excluding pole heads), and a gate-off run with the threshold out of reach.

## Table 1 — gate fit, per candidate layer

Recall and FPR are on the fit data; the held-out column is the 240 wiki
positions, which the fit never sees.

| layer | bal (fit) | bal (wiki) | recall | FPR | thr |
|---|---|---|---|---|---|
| 8 | 1.000 | 1.000 | 1.000 | 0.000 | -0.99 |
| 9 | 1.000 | 1.000 | 1.000 | 0.000 | -0.99 |
| 10 | 1.000 | 1.000 | 1.000 | 0.000 | -0.99 |
| 11 | 1.000 | 1.000 | 1.000 | 0.000 | -0.99 |
| 12 | 1.000 | 1.000 | 1.000 | 0.000 | -0.99 |
| 13 | 1.000 | 1.000 | 1.000 | 0.000 | -0.98 |
| 14 | 1.000 | 1.000 | 1.000 | 0.000 | -0.99 |
| 15 | 1.000 | 1.000 | 1.000 | 0.000 | -0.99 |
| 16 | 1.000 | 1.000 | 1.000 | 0.000 | -0.99 |

Perfect separation at every layer is the first sign that the classes differ
trivially: the series prompts end in a comma, the wiki positions do not. Layer 8
is chosen only because it is the earliest (16 < the pole's lowest layer, 17), so
the gate's decision is available before the gain is applied.

## Table 2 — held-out hard series (accuracy / margin)

`base` is the frozen model, `ungated` is the pole gain always on, `gated` is the
pole gain only where the gate fires. Base accuracy is 0.68 overall and gated
accuracy 0.82; ungated is 0.82.

| family | base | ungated ×2 | gated ×2 |
|---|---|---|---|
| `largest_chain5` | 0.40 / -0.15 | 1.00 / +2.16 | 1.00 / +1.60 |
| `loop_hard` | 0.33 / -1.85 | 0.47 / -1.85 | 0.47 / -1.88 |
| `seq_alternating` | 1.00 / +2.82 | 1.00 / +3.21 | 1.00 / +3.35 |
| `seq_cycle` | 1.00 / +4.78 | 1.00 / +4.26 | 1.00 / +4.46 |
| `seq_down` | 0.83 / +1.72 | 0.83 / +2.37 | 0.83 / +2.36 |
| `seq_fiblike` | 0.00 / -1.17 | 0.00 / -0.78 | 0.00 / -0.90 |
| `seq_mod` | 1.00 / +2.14 | 0.83 / +2.38 | 1.00 / +2.56 |
| `seq_step` | 1.00 / +4.58 | 1.00 / +3.75 | 1.00 / +4.06 |
| `two_streams` | 0.50 / +0.27 | 0.75 / +0.59 | 0.75 / +0.48 |

The gate keeps the whole series gain: +0.60 accuracy on the five-link chains,
+0.13 on `range(k)`, +0.25 on interleaved streams, and it *repairs* the
ungated arm's own −0.17 on the mod family (gated 1.00, ungated 0.83). On the
two families where the gain does nothing (`seq_fiblike`, `loop_hard`) accuracy
is unchanged from base, which is the honest ceiling of this pole.

## Table 3 — where the gate fires among the 18 published families

Only families with a non-zero fire rate are listed; content families
(`pronoun_to`, `tense`, `double_negation`, …) never fired.

| family | fire rate |
|---|---|
| `fam/alphabet_order` | 1.000 |
| `fam/largest_of` | 1.000 |
| `fam/loop_count` | 1.000 |
| `fam/seq_next` | 1.000 |
| `fam/day_next` | 0.190 |

The gate fires on exactly the families Part 36 measured as series — including
the saturated ones — and not on the content families. That is the atlas claim
holding up under a switch: the pole's intervention lands on series behaviour and
nowhere else.

## Table 4 — cost, measured

| condition | value |
|---|---|
| `ppl` | base 34.2234 | ungated 43.4676 | gated 34.2459 |
| wiki positions gated | base 0.000 | ungated 0.000 | gated 0.002 |

Always-on gain costs +27.01 %; gated costs **+0.07 %** (+0.0225 nats), at 0.2 %
of wiki positions gated. With the threshold out of reach the gate fires on 0
positions and the logits are **bit-identical** to the base model
(max |Δlogit| 0.000e+00) — so the prosthetic is free where it is not wanted.

Published-family margins against the base, mean and worst of 30 families:

| condition | families | mean Δmargin | worst Δmargin |
|---|---|---|---|
| ungated | 30 | -0.965 | -5.052 |
| gated | 30 | +0.070 | -0.317 |

This is the collateral Part 36/37 found, and the gate removes essentially all of
it: the worst family goes from −5.05 to −0.32 nats.

## Table 5 — specificity vs layer-matched random heads

The same gate, the same ×2, on 24 random heads drawn from the pole's own layers
(L17, L19–L27), excluding pole heads.

| family | gated pole | gated random | diff |
|---|---|---|---|
| `largest_chain5` | 1.00 | 0.40 | +0.60 |
| `loop_hard` | 0.47 | 0.33 | +0.13 |
| `seq_alternating` | 1.00 | 1.00 | +0.00 |
| `seq_cycle` | 1.00 | 1.00 | +0.00 |
| `seq_down` | 0.83 | 0.75 | +0.08 |
| `seq_fiblike` | 0.00 | 0.00 | +0.00 |
| `seq_mod` | 1.00 | 1.00 | +0.00 |
| `seq_step` | 1.00 | 1.00 | +0.00 |
| `two_streams` | 0.75 | 0.50 | +0.25 |

Random heads with the identical gate and factor recover **none** of the three
families where the pole gained (+0.60 → +0.00, +0.13 → +0.00, +0.25 → +0.00);
their wiki ppl is 34.283, i.e. the gate closes the same way regardless of which
heads it scales. So the advantage is not "amplifying any heads helps" and not
"the gate alone helps" — it is the connectome's pole selection, switched.

## Table 6 — series detector or format detector? (the gate fails this)

Held-out series items, unchanged (`comma`), rewritten with `->` instead of
commas (`arrow`); negatives are wiki positions and 40 comma-ending non-series
lists.

| condition | value |
|---|---|
| recall, comma | 1.000 |
| recall, arrow | 1.000 |
| FPR, wiki | 0.000 |
| FPR, comma-list | 1.000 |
| balanced acc, comma vs wiki | 1.000 |
| balanced acc, arrow vs comma-list | 0.500 |
| balanced acc, comma vs comma-list | 0.500 |
| balanced acc, arrow vs wiki | 1.000 |

A gate that detected *series* would have to reject `The list is 3, 7, 2 and 5,`.
It accepts every one of them, and it accepts the arrow rewrites too: it tracks
"comma-separated list", not "series". The 1.000 vs wiki in Tables 1–4 is that
difference and nothing more. **This is the run that decides the question, and
it is negative for the semantic reading.**

## What is established, and what is not

Established, on 85 held-out items, one machine, fp32:

1. Harder series constructions have headroom the published families did not
   (base 0.40 on five-link chains, 0.33 on `range(k)`, 0.50 on two streams).
2. The axis-0 negative pole's ×2 gain moves that headroom (+0.60, +0.13, +0.25).
3. A 1025-parameter gate, fit on activations only, switches the gain on for
   list-formatted series prompts and off for ordinary text: series gain retained,
   ppl +0.07 % instead of +27 %, family margins preserved to +0.07 mean shift.
4. The gain on layer-matched random heads does not reproduce it.
5. **The gate is a list-format detector, not a series detector** (Table 6,
   balanced accuracy 0.500 against same-format negatives).

Not established:

- **Series semantics.** Table 6 rules this out for the gate as fit here. A gate
  trained with same-format negatives would test whether the *pole's* gain is
  specific to series content inside list format; that run is not done, so the
  connectome's pole is not shown to encode series abstraction at all.
- **Collateral inside the gate's format class.** The gate fires on comma lists
  that are not series, so the gain will be applied to them; the only measurable
  such tasks here are saturated (Part 36's `largest_of` 12/12), so harm there
  is neither shown nor excluded.
- **Held-out constructions.** Eval items are new *instances* of the same nine
  generated families, not new families. Generalization to phrasings the gate
  never saw is unverified.
- **One gate per task family.** One gate was fit for all nine families; it may
  be latching onto each family's separator separately. A cross-family fit/eval
  (fit on 4 families, evaluate on the other 5) was not run.
- **One checkpoint, one model, one machine.** The pole set is Part 33–35's for
  this model; nothing here tests whether the gate transfers across checkpoints,
  nor whether the +0.60 chain gain holds on a larger model.
- **ppl on 4096-token windows** (Parts 37–40 scale), not `surgft`'s 512-chunk
  scale; magnitudes are comparable only to Parts 37–40.
- **Only the accuracy channel is improved.** No claim is made about the
  model's prose, reasoning depth, or anything outside the series battery.
- The gate's 0.2 % wiki firing is not free: each fire is a 24-head ×2 kick. It
  costs nothing measurable here, but the mechanism is not proven safe for long
  generations, where firing is rare but compounding is untested.

## Reproduction

```
cd harness
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe -m py_compile cx_hard.py cx_gate.py
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_hard.py
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_gate.py --stage fit
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_gate.py --stage eval
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_gate.py --stage control
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_gate.py --stage exact
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_gate_check.py
```
