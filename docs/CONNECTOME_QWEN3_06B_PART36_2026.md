# Part 36 — How big is a pole, and does gain mirror lesion?

Part 35 left two questions that decide what an axis pole actually is. First,
poles were fixed at 24 heads, so the dissociation could have been a threshold
effect: any 24 heads might do, and the loading order might be decoration.
Second, mean-ablation is only a lesion. It can show a pole is *necessary*; it
cannot show the pole *carries* the behaviour in the direction its loading
implies. This part measures the size–response curve and runs the causal
complement: amplify the same heads instead of removing them.

Harness: `harness/cx_amp.py`. Tables: `amp_sweep`, `amp_single`, `amp_head`.
Checker: `harness/cx_amp_check.py` (regenerates every table below from sqlite).

## Method

**Size sweep.** For each axis 0–2 and each pole, heads are sorted by signed
loading and k = 6, 12, 24, 48 are taken as **nested prefixes** of that order
(k=6 is a subset of k=24), so the four points are one dose curve rather than
four unrelated measurements. Each set is ablated jointly on the three families
loading most with the pole ("aligned") and the three loading most against it
("opposed").

Ablation here replaces a head's `o_proj` slice with that head's mean computed on
**the same family's batch** (signal removal). Part 35 instead used one family's
means as a shared patch vector; the k=24 rows are therefore also run in that
`shared` mode, as a cross-harness check rather than an assumption that the two
agree. Absolute drops are not comparable across the two modes; the shape is.

**Random control.** Ten random head sets per (axis, pole, k), each evaluated on
all three aligned families (so 30 measurements per point). Ten, not three,
because single random ablations are visibly heavy-tailed (see Table 1's sd
column and the caveat below).

**Amplification.** The same 24-head pole's `o_proj` input slices are multiplied
by f in {1.0, 1.5, 2.0}, where f = 1.0 is a pure hook-sanity run. Controls: 24
random heads drawn anywhere, or drawn only from the pole's own layer band, each
at f = 2.0 on the same six families. Prediction: aligned families gain margin,
opposed families lose it, and random sets do neither.

**Single-head dose.** Each of the 24 pole heads is ablated alone on two aligned
and two opposed families; the drop is correlated (Spearman) with |loading|.

All numbers are nats of answer margin (target minus foil logit), fp32, one RTX
4060, frozen checkpoint. Nothing is trained.

## Table 1 — size–response, own-family means

Drop in nats. Aligned/opposed are means over 3 families; random is the mean and
sd over 30 measurements (10 head sets x 3 families); the last column is the
aligned drop as a fraction of its value at k=48.

| axis | pole | k | aligned | opposed | random | % of k=48 |
|---|---|---|---|---|---|---|
| 0 | pos | 6 | +1.57 | -0.03 | +0.14 ± 0.42 | 25% |
| 0 | pos | 12 | +2.61 | -0.16 | +0.64 ± 1.74 | 41% |
| 0 | pos | 24 | +4.36 | -0.49 | +0.06 ± 0.57 | 69% |
| 0 | pos | 48 | +6.31 | -0.44 | +0.68 ± 0.92 | 100% |
| 0 | neg | 6 | +1.38 | -1.30 | +0.17 ± 0.33 | 69% |
| 0 | neg | 12 | +1.71 | -1.08 | +0.12 ± 0.33 | 85% |
| 0 | neg | 24 | +2.06 | -1.75 | +0.66 ± 1.10 | 102% |
| 0 | neg | 48 | +2.02 | -1.40 | +1.29 ± 1.31 | 100% |
| 1 | pos | 6 | +1.58 | -0.62 | +0.99 ± 1.80 | 42% |
| 1 | pos | 12 | +2.25 | -0.63 | +0.22 ± 0.60 | 60% |
| 1 | pos | 24 | +2.73 | -0.38 | +0.91 ± 1.46 | 73% |
| 1 | pos | 48 | +3.74 | -0.32 | +0.95 ± 1.56 | 100% |
| 1 | neg | 6 | +1.73 | -0.22 | +0.27 ± 0.53 | 76% |
| 1 | neg | 12 | +2.05 | -0.24 | +0.38 ± 0.80 | 90% |
| 1 | neg | 24 | +2.09 | -0.66 | +0.49 ± 0.70 | 92% |
| 1 | neg | 48 | +2.27 | -0.35 | +0.81 ± 0.88 | 100% |
| 2 | pos | 6 | +0.53 | -0.13 | +0.03 ± 0.13 | 30% |
| 2 | pos | 12 | +0.81 | -0.22 | +0.10 ± 0.25 | 46% |
| 2 | pos | 24 | +1.37 | -0.31 | +0.19 ± 0.34 | 78% |
| 2 | pos | 48 | +1.76 | +0.27 | +0.42 ± 0.68 | 100% |
| 2 | neg | 6 | +1.19 | -0.04 | +0.04 ± 0.24 | 36% |
| 2 | neg | 12 | +1.96 | -0.05 | +0.52 ± 1.30 | 60% |
| 2 | neg | 24 | +2.63 | -0.13 | +0.28 ± 0.47 | 80% |
| 2 | neg | 48 | +3.29 | -0.07 | +1.16 ± 1.68 | 100% |

Three different shapes, and the differences are the result:

- **Axis 0 positive pole is graded and not saturated at 48 heads.** 25% → 41% →
  69% → 100%, with the aligned drop still doubling between k=12 and k=48.   There is no plateau by 48 heads: every doubling of k still buys more damage
  (1.66x from 6→12, 1.67x from 12→24, 1.45x from 24→48), which is what a
  distributed code looks like when you remove it in loading order.
- **Axis 0 negative pole is nearly threshold-like.** It already delivers 69% of
  its k=48 effect with the top **6** heads and crosses 100% at k=24; k=48 buys
  nothing (2.02 vs 2.06). Six heads carry the contrast; forty-eight do not carry
  more of it.
- The other four poles sit in between (30–46% at k=6 for positives, 36–76% for
  negatives). At every k, on every pole, the aligned drop exceeds the random
  mean, and the opposed drop is negative or near zero: the *selectivity* is
  present at six heads already, it is the *magnitude* that grows.

Caveat that matters: random mean ablation is not a null of zero and its spread
is enormous — at axis 0, one random 12-head set cost **+5.65 nats**, more than the
real pole costs at 24 heads (4.36), though less than it costs at 48 (6.31).
Damage is heavy-tailed because some random sets catch
high-impact heads (attention sinks). So the pole is not the most damaging set
you can build; it is the most *selective* one. Every random comparison below is
against the random mean, and the sd is printed so the overlap is visible.

## Table 2 — cross-check against Part 35 (k=24, shared means)

Part 35's exact ablation mode, on this harness's pole and family sets.

| axis | pole | aligned | opposed | random |
|---|---|---|---|---|
| 0 | pos | +4.34 | -0.39 | -0.10 |
| 0 | neg | +2.00 | -1.56 | +0.23 |
| 1 | pos | +2.73 | -0.07 | +1.19 |
| 1 | neg | +2.05 | -0.42 | +0.15 |
| 2 | pos | +1.36 | -0.43 | +0.49 |
| 2 | neg | +2.64 | -0.02 | +0.22 |

Positive poles reproduce Part 35 to 0.01 nats (4.34 / -0.39, 2.73 / -0.07,
1.36 / -0.43). Negative poles differ by up to 0.2 nats because the shared
reference family changed: Part 35 always used the axis-positive top family,
this harness uses the pole's own aligned top family (e.g. `largest_of` instead
of `pronoun_to` for axis 0's negative pole). Same object, different patch
vector; the ordering of every row is identical.

## Table 3 — amplification of the axis-0 poles

Mean change in answer margin (nats, positive = the family improved) and mean
change in prompts answered correctly, per family averaged over the three
families on each side.

| pole | f | aligned Δ | opposed Δ | Δ acc aligned | Δ acc opposed |
|---|---|---|---|---|---|
| pos | 1.0 | +0.000 | +0.000 | +0.00 | +0.00 |
| pos | 1.5 | +0.540 | -0.239 | +0.00 | -0.33 |
| pos | 2.0 | +0.606 | -0.473 | +0.00 | -1.67 |
| neg | 1.0 | +0.000 | +0.000 | +0.00 | +0.00 |
| neg | 1.5 | +0.637 | -1.156 | +0.00 | -1.33 |
| neg | 2.0 | +0.880 | -2.607 | +0.00 | -3.00 |

f = 1.0 is exactly zero for all 12 measurements, so the hook itself is clean.
The crossover is present and monotone in f for both poles: each pole's gain
raises its own side's margin and lowers the opposite side's. The negative pole
is the large effect: +0.88 nats on series families against **-2.61** on content
families, i.e. doubling the series pole's heads makes the model much worse at
pronoun/tense/negation while making it more confident at series continuation.

Accuracy cannot rise on the positive pole's aligned side: those families are at
ceiling already (16/16, 20/20, 10/10 — Table 7). The negative pole's aligned
side is ceiling-bound too (12/12, 8/8) except `loop_count` at 6/8, and gain does
not fix its two errors either. So the prediction "accuracy goes up" is
untestable here, not confirmed; only the margin prediction is testable, and it
holds.

## Table 4 — the random-gain controls

24 random heads, f = 2.0, same six families. Mean ± sd over 9 measurements
(3 head sets x 3 families).

| pole | control | side | Δ margin | Δ prompts |
|---|---|---|---|---|
| pos | random anywhere | aligned | +0.386 ± 0.636 | +0.00 |
| pos | random anywhere | opposed | -0.383 ± 0.541 | -1.89 |
| pos | random in band | aligned | -0.178 ± 1.077 | +0.00 |
| pos | random in band | opposed | -0.464 ± 0.317 | -1.44 |
| neg | random anywhere | aligned | -0.693 ± 0.744 | -2.67 |
| neg | random anywhere | opposed | -0.008 ± 0.467 | +0.00 |
| neg | random in band | aligned | +0.118 ± 0.479 | -0.33 |
| neg | random in band | opposed | +0.040 ± 0.860 | -0.22 |

This is where the prediction splits in half, and the split is the finding.

- **The positive pole's gain is not selective.** Its aligned margin gain
  (+0.61) is inside the random-anywhere spread (+0.39 ± 0.64), its opposed loss
  (-0.47) is inside the random loss (-0.38 ± 0.54), and random gain damages the
  opposed families' accuracy *more* than the pole does (-1.89 vs -1.67 prompts).
  On this evidence, doubling the content pole's heads is indistinguishable from
  doubling 24 arbitrary heads: generic gain raises confident margins and hurts
  whatever is marginal.
- **The negative pole's gain is selective on both sides.** It gains +0.88 where
  random gain *costs* -0.69, and it loses -2.61 where random gain costs
  -0.01/+0.04. In accuracy the separation is total: the pole costs content
  families 3.00 prompts per family while leaving series families untouched,
  whereas random gain costs series families 2.67 prompts per family and leaves
  content untouched. That is the gain-direction double dissociation Part 35
  could only show by lesion, and it is on the axis-0 series pole.

Why the asymmetry is plausible, stated as a hypothesis and not a result: the
content families sit at large base margins (4.7–5.7 nats) and 100% accuracy, so
a further gain has nowhere to show up except a slightly larger margin, and any
generic perturbation also raises that margin. The series families sit near the
decision boundary (1.0–3.7 nats margin, 5/12 wrong on `largest_of`), so both
targeted gain and generic damage are visible there. A ceiling effect would
explain the positive pole's null without contradicting Part 35's lesion result.

## Table 5 — single-head dose–response inside the pole

Each of the 24 pole heads ablated alone; 48 measurements per row (24 heads x 2
families). rho is Spearman between |loading| and drop.

| axis | pole | side | mean drop | rho |
|---|---|---|---|---|
| 0 | pos | aligned | +0.132 | +0.052 |
| 0 | pos | opposed | -0.019 | +0.026 |
| 0 | neg | aligned | +0.142 | +0.147 |
| 0 | neg | opposed | -0.113 | +0.063 |
| 1 | pos | aligned | +0.085 | +0.177 |
| 1 | pos | opposed | -0.028 | -0.181 |
| 1 | neg | aligned | +0.085 | +0.282 |
| 1 | neg | opposed | -0.018 | -0.172 |
| 2 | pos | aligned | +0.038 | +0.196 |
| 2 | pos | opposed | +0.003 | +0.125 |
| 2 | neg | aligned | +0.091 | +0.207 |
| 2 | neg | opposed | +0.003 | -0.065 |

The pole effect is real at six heads but **not** decomposable into individually
important heads: one pole head costs only 0.04–0.14 nats on its own side, the
opposed side is at zero, and |loading| barely predicts which head costs more
(rho 0.03–0.28). Loading ranks heads for a joint intervention; it does not rank
them as single units.

## Table 6 — is the joint effect additive?

Sum of the 24 single-head drops on the aligned side, against the joint k=24
drop on the same two families (n=2 families: the single-head stage runs two
aligned families, not all three).

| pole | joint k=24 | sum of 24 singles | ratio |
|---|---|---|---|
| pos | +4.358 | +3.160 | 1.38 |
| neg | +2.064 | +3.406 | 0.61 |

Opposite signs of interaction on the two poles: the content pole is
superadditive at k=24 (joint damage 1.38x the sum of its parts), the series pole
subadditive (0.61x, i.e. redundant heads). With two families per row this is a
pointer, not a measurement of interaction structure; it is reported because it
is the opposite of what a "sum of independent features" picture predicts, and it
says the two poles are not the same kind of object.

## Table 7 — accuracy under gain, per family

Correct prompts out of the family's size; `u` is the family's axis-0 loading.

| family | u | base | pos pole x2 | neg pole x2 |
|---|---|---|---|---|
| `pronoun_to` | +0.34 | 16/16 | 16 | 11 |
| `tense` | +0.34 | 20/20 | 20 | 16 |
| `double_negation` | +0.26 | 10/10 | 10 | 10 |
| `largest_of` | -0.30 | 12/12 | 9 | 12 |
| `seq_next` | -0.33 | 8/8 | 7 | 8 |
| `loop_count` | -0.38 | 6/8 | 5 | 6 |

Five of the six families are at ceiling before the intervention (`loop_count`
starts at 6/8 and gain does not fix it), which is why the positive pole's
aligned column cannot improve. The damage is entirely on the opposed side: the content
pole breaks 5 of 26 series prompts, the series pole breaks 9 of 46
pronoun/tense prompts.

## What this changes for a patch

- **A pole's effect is not a threshold and not a sum of heads.** Size matters
  (25–100% of the k=48 effect across k=6..48 on the content pole) but individual
  loading does not predict single-head damage (rho <= 0.28). Plan interventions
  on the pole as one unit and expect redundancy, not an ordered list of knobs.
- **The series pole is the safer surgical target.** It is threshold-like (six
  heads carry 69% of its effect), it is subadditive, and it is the one pole whose
  gain is behaviourally selective in both directions. Boosting it buys series
  margin (+0.88 nats) at a measured cost of 9/46 content prompts, and random
  gain cannot mimic that trade.
- **The content pole is necessary but not sufficient.** Lesioning it costs 4.34
  nats; boosting it buys nothing distinguishable from generic gain. Whatever
  patch targets pronoun/tense/negation should remove an obstruction rather than
  add excitation, because added gain on those heads is not selective.
- **Ceiling is a design constraint, not a nuisance.** Five of six axis-0
  families are at 100% accuracy (`loop_count` is 6/8), so margin is the only live
  readout there. Any future claim about "accuracy improving" must start from
  families that are not already solved (the `largest_of`/`loop_count`/`seq_next`
  side).

## Not checked

- Only axis 0 was amplified. Axes 1–4 are untouched, and axis 3 (z = +16.7) has
  still never been lesion-tested at all.
- Size sweep uses 3 families per side; the aligned/opposed means have wide
  family-to-family spread (e.g. content families range 4.7–5.7 nats base).
- The additivity row has n=2 families. It is not a measured interaction term.
- No perplexity or natural-text check after x2 gain, so nothing here says the
  amplified model is in-distribution; only the behaviour margins are measured.
- f = 2.0 is one arbitrary magnitude; the curve in f is monotone over
  {1.0, 1.5, 2.0} but the functional form is not measured.
- Random-band controls exist only for amplification, not for the size sweep.
- One machine, fp32, one checkpoint revision. Nothing here generalises to other
  Qwen3 models.

## Reproduction

```
cd harness
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_amp.py --stage sweep   # 61 s
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_amp.py --stage single  # 31 s
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_amp.py --stage amp     #  7 s
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_amp.py --stage report                  # tables
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_amp_check.py                           # doc vs db
```
