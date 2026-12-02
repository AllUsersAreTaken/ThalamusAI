# Part 38 — cheap-to-amplify is axis 2, not irregular retrieval

Part 37 found that x2 gain on axis 2's irregular-retrieval pole costs +11.7 %
perplexity, 3.7 random sd below doubling 24 arbitrary heads — the only
intervention in three parts that is cheaper than generic gain. One pole cannot
separate two explanations: **irregular retrieval specifically** is cheap, or
**axis 2 as a whole** is cheap. This part adds the other three poles of the two
axes in question, each with its own f = 1.0 gate.

Harness: `harness/cx_ppl.py` (extended here; Part 37's conditions and their
numbers are unchanged). Tables: `ppl_wiki`. Checker: `harness/cx_ppl2_check.py`.
Part 37's checker pins its seven conditions and still passes.

## Method

Identical to Part 37: 4096 held-out wiki tokens, 7 non-overlapping 512-token
chunks, pooled ppl, per-chunk values stored. Four poles at x2, each also run at
f = 1.0: axis 0 negative (series continuation), axis 1 negative
(symbol-to-number mapping; anti-loadings `number_word` −0.40, `month_number`
−0.37), axis 2 negative (irregular retrieval; `tense_irregular` −0.57) and
axis 2 positive (category/symbol naming; `alphabet_order` +0.24,
`object_colour` +0.24). Poles are the top 24 heads by signed loading in
`spec_pole`. Controls are the same three random 24-head x2 sets as Part 37, so
the z values are on the same scale as that doc.

## Table 1 — x2 gain across the four poles

| condition | ppl | delta | delta % | z vs random |
|---|---|---|---|---|
| base | 34.2234 | +0.0000 | +0.00% | -- |
| axis2_pos | 37.7877 | +3.5643 | +10.41% | -4.08 |
| axis2_neg | 38.2170 | +3.9936 | +11.67% | -3.71 |
| axis1_neg | 41.1233 | +6.8999 | +20.16% | -1.25 |
| axis0_neg | 43.4676 | +9.2442 | +27.01% | +0.74 |
| random 24 heads x2 (3 draws) | 42.5953 | +8.3719 | +24.46% | -- |

**The answer is axis 2 as a whole.** Both of axis 2's poles are cheap, on either
side of the same axis, and they cannot be ranked against each other:

- axis 2 **positive** (category/symbol naming): +10.41 %, **z -4.08**
- axis 2 **negative** (irregular retrieval): +11.67 %, **z -3.71**

Their difference is 0.43 nats, well inside one random sd (1.18), so the two poles
of axis 2 tie for cheapest. Irregular retrieval is not special: it is one end of
the one axis whose *both* directions are cheap to amplify. A patch that targets
either end of axis 2 is in the low-damage regime, and a claim for
`tense_irregular` specifically is not supported.

- **Axis 1's negative pole is not cheap.** Symbol-to-number mapping costs
  +20.16 % (z -1.25): lower than generic gain but inside the random draw range
  (41.03–43.87). So "cheap" does not follow from being a retrieval or naming
  pole: axis 1's naming side looks like ordinary gain damage.
- **Axis 0's series pole remains the expensive one** (+27.01 %, z +0.74), as in
  Part 37 — at or above generic gain, not below it.

The ordering across the four poles is graded, not a binary: 10.4 %, 11.7 %,
20.2 %, 27.0 %. That is the useful engineering statement — there is a
**damage ordering between axes** (axis 2 < axis 1 < axis 0) with a factor of 2.6
in perplexity cost between the cheapest and the most expensive pole of the same
size, measured with the same hook on the same text.

## Table 2 — the f = 1.0 gates, one per pole

| pole | ppl | delta | chunks identical |
|---|---|---|---|
| axis0_neg | 34.2234 | +0.0000 | yes |
| axis1_neg | 34.2234 | +0.0000 | yes |
| axis2_neg | 34.2234 | +0.0000 | yes |
| axis2_pos | 34.2234 | +0.0000 | yes |

Each pole's hook path is validated separately: a multiply-by-one reproduces base
to 0.0000 nats on all seven chunks for all four head sets. The rows in Table 1
are therefore the multiplication, not the hook.

## Table 3 — chunk spread for the new poles

Same seven chunks in the same order for every condition; base repeats Part 37's
values exactly.

| condition | min | max | sd |
|---|---|---|---|
| base | 25.30 | 42.42 | 4.734 |
| axis0_neg | 35.48 | 49.86 | 4.144 |
| axis1_neg | 31.34 | 49.25 | 5.532 |
| axis2_neg | 28.88 | 46.68 | 5.076 |
| axis2_pos | 27.50 | 45.81 | 5.032 |
| random 1 | 31.17 | 50.03 | 5.399 |
| random 2 | 30.88 | 52.01 | 5.965 |
| random 3 | 32.36 | 49.74 | 6.123 |

The two axis-2 poles have the lowest chunk maxima (45.81, 46.68) and the lowest
chunk minima after base (27.50, 28.88), i.e. their advantage is present in the
easy chunks as well as the hard one, not bought on one chunk. Axis 0's pole has
the highest maximum (49.86) and moves the hardest chunk most.

## What this changes for the plan

- **Patch on axis 2, either end.** Its 24-head poles cost 10–12 % perplexity
  versus 20–27 % for the same-size poles on axes 1 and 0, and versus 24 % for
  random heads. That is the first measured ordering for choosing an intervention
  site on this model.
- **Drop the "irregular retrieval is the safe knob" reading of Part 37.** The
  safe knob is axis 2, and Part 35's axis-2 lesion margin is consistent with
  that: the same axis is the cleanest to lesion and the cheapest to amplify,
  measured four ways.
- **Do not read the axis ordering as a mechanism.** Axis 1 and axis 0 poles
  differ from axis 2 by 2–2.6x in ppl cost; nothing here says why, and the
  0.43-nat gap between axis 2's two poles is unresolved.

## Not checked

- Still one corpus, 4096 tokens, 7 chunks; adjacent chunks are not independent,
  and three random draws only. The z values are descriptive ratios, not tests.
- Perplexity is insensitive to functional damage: a *large* delta is strong
  evidence of breakage, but the 0.43-nat gap between axis 2's poles is not a
  difference, and is reported as a tie rather than a ranking.
- Only x2. No x4, no x0.5 (a suppression sweep), no axes 1 positive, and no
  axes 3–4 at all.
- Only the negative pole of axis 1 was measured; its positive pole is untouched,
  so the axis-1 statement here is one-sided.
- No generation, no instruction prompts, no second corpus; nothing here says
  answers stay coherent.
- One machine, fp32, one checkpoint revision.

## Reproduction

```
cd harness
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_ppl.py --stage all   # 26 s, 84 rows
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_ppl.py --stage report                # tables
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_ppl2_check.py                         # Part 38
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_ppl_check.py                          # Part 37 still
```
