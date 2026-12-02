# Qwen3-0.6B connectome, part 7: gain knobs, and the negation autopsy

Two cheap experiments, each aimed at the weakest claim left by Part 6, plus two
controls that changed the answer. Nothing is trained. One checkpoint, one RTX
4060.

Tables: `switch_late`, `switch_late_ex`, `head_pos_ablate`, `layer_pos_ablate`,
`pos_norms`, `neg_attn`, `neg_relay`.

Reproduce:

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_switchlate.py                  # 90 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_switchlate.py \
    --heads L25H5,L26H0 --exclude-named --tag ex                                     # 30 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_negautopsy.py --families negation   # 90 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_negautopsy.py --families factual    # 60 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_negautopsy.py --families override   # 60 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_negautopsy.py --stage norm \
    --families negation,factual,override                                             # 10 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_negautopsy_report.py            # instant
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_negattn.py                    # 15 s
```

Guards: every family in `cx_negautopsy.py` re-runs the unmodified forward and a
zero-width mask before touching anything, both 0.0e+00. The gain sweep restores
each `W_O` slice after every measurement, so a ×4 never leaks into the next cell.

---

## 1. Two questions Part 6 could not answer

1. **Is `L25H5` a real knob, or just the biggest write?** Part 6 scaled the
   top-*DLA* head, and DLA picked L0 in all twelve families — the writer of the
   counterfactual token's own embedding. That probe measured the wrong head and
   was reported as a failure of *automatic* switchability. The intended question
   — do the late specialists behave like orthogonal knobs? — was never asked.
2. **Why does negation settle at L7?** It is the single largest outlier in the
   2-D map: 10 to 17 layers earlier than everything else, and it has the
   strongest neuron clamp of the twelve (−0.177 nats). Part 6 recorded the time
   and no mechanism.

---

## 2. The gain sweep, and a control that was doing nothing

Five late heads, chosen from Part 6's own tables rather than from a hunch:
`L25H5` (top |DLA| for `dup_suppress` +3.73, `prev_token`, `override`), `L24H1`
(`sv_agree` +4.44, most-specialised head at 0.84), `L26H0` (`factual` +4.85),
`L20H13` (`factual` +2.45, second-most-specialised), `L20H2` (`syntax` +0.77,
third). Each `W_O` head-slice is scaled ×0.5 / ×2 / ×4 across all twelve
families, and each scaled head is paired with a **norm-matched control**: the
head anywhere in the model whose mean |write| at the answer position is closest.

The first design had a defect that I did not see until the numbers came back:
`L25H5` (|write| 1.750) and `L26H0` (1.781) are each other's nearest neighbour,
so they became **each other's control**, and their "effect" was a single
difference with a sign, not two independent measurements. This is exactly why
`factual` showed `L25H5` at −4.33 nats: `L25H5` was flat and `L26H0` was the
effect. The second table (`switch_late_ex`) excludes every head in the scaled set
from control candidacy; both heads then take `L24H6` (|write| 1.712) as control —
a conservative choice, since `L24H6` is itself `induction`'s top-DLA head.

Net effect against the exclusive control, ×4 (base metric, then net Δ):

| family | base | `L25H5` ×4 | net | `L26H0` ×4 | net |
|---|---|---|---|---|---|
| dup_suppress | +11.81 | +13.95 | **+3.80** | +12.93 | **+2.78** |
| override | +7.34 | +8.00 | **+1.40** | +7.38 | +0.78 |
| prev_token | +1.96 | +2.95 | **+0.71** | +2.72 | +0.49 |
| factual | +11.98 | +11.93 | −0.01 | +16.26 | **+4.32** |
| induction | +6.69 | +5.70 | **−2.16** | +6.56 | −1.31 |
| ioi | +4.72 | +3.40 | −1.00 | +3.79 | −0.61 |
| antonym | +0.73 | +0.50 | −0.55 | +0.67 | −0.38 |
| syntax | +9.61 | +9.55 | +0.14 | +9.63 | +0.22 |
| sv_agree | +3.59 | +3.57 | +0.05 | +3.62 | +0.10 |
| negation / arithmetic / codevar | | | −0.01 / 0.00 / −0.01 | | −0.08 / +0.04 / −0.01 |

The control `L24H6` moves the other way where these two move one way (induction
+7.87 vs base +6.69), so the sign is not a generic consequence of scaling a large
late write.

How much the circular control mattered, at ×4 on `L25H5`:

| family | circular net (ctrl = `L26H0`) | exclusive net (ctrl = `L24H6`) |
|---|---|---|
| dup_suppress | +1.02 | +3.80 |
| override | +0.62 | +1.40 |
| prev_token | +0.22 | +0.71 |
| factual | −4.33 | −0.01 |
| induction | −0.86 | −2.16 |

The circular design understated every real effect and invented the largest one.
Part 6 §3's ×4 comparison is therefore superseded by this table.

## 3. Verdict per head

**`L25H5` — a genuine gain knob on the recency/duplication readout, not an
"override switch".** Positive, monotone (2× and 4× both up) on `dup_suppress`,
`override`, `prev_token`; flat on `factual`, `negation`, `arithmetic`, `codevar`,
`sv_agree`; and **negative** on `induction` (−2.16) and `ioi` (−1.00). Turning the
same gain up helps copy-the-previous-word and hurts copy-the-motif. That is the
signature of a readout locus rather than a task-specific switch: one write, read
by two circuits with opposite sign. It also explains why Part 5's manual probe
found it while DLA ranking never could.

**`L26H0` — the factual knob.** +4.32 on `factual`, which is where `L25H5` is
flat, and +2.78 on `dup_suppress`. The two heads share the recency families and
separate cleanly on factual. A single head moving a 12-nat margin by 4.3 nats at
×4 with accuracy unchanged at 1.00 is the cleanest gain result in the run.

**`L24H1` — a non-monotone `sv_agree` knob.** ×0.5 +2.30, ×2 +4.17, ×4 +0.90
(accuracy 1.00 → 0.82), against a control that stays at 3.55 / 3.66 / 3.76. The
family has an optimum near ×2 and breaks past it. This is the only head here
whose useful range is bounded on both sides.

**`L20H13` — weak, and opposite on two families.** `factual` ×0.5 −1.13,
×4 −2.08; `arithmetic` ×4 +0.38 with accuracy 0.575 → 0.725. Real but small, and
its factual effect is suppression, not gain.

**`L20H2` — no.** `syntax` ×4 −0.26, and every other family's movement is matched
or beaten by `L23H13`, its control. Being third-most-specialised by DLA did not
make it a knob.

**Found through the control, not through the ranking: `L25H14`.** It serves as
`L24H1`'s norm-matched control, and on `antonym` it is the only head in the run
that *reverses* a family by gain: +1.28 / −0.19 / −1.55 at ×0.5 / ×2 / ×4, with
accuracy 0.60 → 0.30, against the base +0.73. Its DLA on `antonym` is −1.56, so
this is a negative-DLA readout amplified past the opposing write. Single
measurement, not followed up here; it is the best candidate for the next probe.

---

## 4. The negation autopsy

### 4.1 Design

Part 6's `patch2d` patches every *prompt* position at every layer. This stage
patches **one position of one layer at a time**, which is the only way to separate
"the negator's own residual" from "the whole token column":

* every head's `W_O` write zeroed at the flipped token, one (layer, head) at a
  time — 448 cells; then again at the answer position — 448 cells;
* all 16 heads' writes, and the whole MLP write, zeroed at one position of one
  layer — 112 cells;
* mean |write| at both positions for every head and every MLP (`pos_norms`), so
  each Δ can be divided by the size of the thing removed (leverage).

`factual` and `override` are run identically as controls. 40 pairs per family.

### 4.2 No head carries the polarity at the negator

At the flipped token (`very` → `not`, position 3, answer position 11), the largest
single-head ablation in the whole model is **0.17 nats** — `L0H13`, 10 % of the
1.65-nat base. Zeroing all sixteen heads of L0 at that position gives 0.51 nats
(31 %), and the strongest MLP is 0.18 nats (L4). The same measurement on the
controls:

| family | base | best single head at anchor | all heads at L0, anchor | best MLP at anchor |
|---|---|---|---|---|
| negation | +1.65 | 0.17 (`L0H13`) | 0.51 (31 %) | 0.18 (L4) |
| factual | +11.98 | 0.77 (`L13H6`) | 11.96 (100 %) | 1.40 (L16) |
| override | +7.34 | 0.62 (`L0H13`) | 7.36 (100 %) | 1.24 (L16) |

For `factual` and `override` the anchor's head writes at L0 *are* the answer,
because the anchor is the answer's identity. For negation the anchor carries 31 %
and no single head carries more than 10 %: the polarity is not written by a head
looking at `not`. This is a negative result for the obvious hypothesis, and it
matches the L7 window from the other direction.

### 4.3 The decisive position moves: anchor → intermediate → answer

From `patch2d`, the best offset per layer (offset 0 = the negator, +8 = the answer):

| layer | best offset | metric there | offset 0 | offset +8 |
|---|---|---|---|---|
| 0 | 0 | +1.66 | +1.66 | −0.18 |
| 7 | 0 | +0.99 | +0.99 | −0.39 |
| 8 | +2 | +0.40 | +0.34 | −0.34 |
| 10 | 0 | +0.19 | +0.19 | −0.17 |
| 12 | +5 | +0.13 | 0.00 | −0.03 |
| 15 | +5 | +0.33 | +0.05 | +0.07 |
| 16 | +8 | +0.42 | +0.09 | **+0.42** |
| 20 | +8 | +1.09 | +0.05 | +1.09 |
| 26 | +8 | +1.72 | −0.20 | +1.72 |

The decision site is the negator through L10, an intermediate token at L11–L15,
and the answer position from L16. Part 6's "settles by L7" is therefore an
**anchor-release time** (the negator's residual stops being decisive), not the
time the answer is formed — the answer position only becomes decisive at L16 and
the full margin (+1.72 of 1.65) is reached at L26. Polarity is relayed, it is not
decided in one place.

### 4.4 At the answer position the margin is a contest, not a writer

Largest single-head ablations at the answer position, Δ = base − ablated (positive
= the head was pushing the correct answer):

| head | negation Δ | factual Δ | override Δ |
|---|---|---|---|
| `L8H14` | −1.85 | −1.00 | +0.08 |
| `L7H13` | −1.84 | −0.05 | +0.18 |
| `L11H9` | −1.50 | −0.17 | +0.23 |
| `L0H9` | −0.84 | +0.14 | −0.12 |
| `L3H7` | −0.85 | −0.43 | +0.12 |
| `L2H9` | −0.67 | −0.01 | +0.17 |
| `L4H4` | +0.86 | −0.10 | +0.18 |
| `L7H7` | +0.43 | +0.06 | +0.01 |

All eight move negation's margin by 0.4–1.85 nats; six of them stay within 0.25
nats of zero in both control families. The two exceptions are `L3H7` (−0.43 on
`factual`, which is 3.6 % of that family's 12.0-nat base against 52 % of
negation's 1.65) and `L8H14` (−1.00 on `factual`, 8 % of base against 112 % on
negation). In absolute nats these are the same heads; as a fraction of the margin
they matter only for negation.

Layer totals say the same thing. Zeroing *all* head writes at the answer position:

| family | L0 | best mid-stack layer |
|---|---|---|
| negation | +2.08 (leverage 50) | L10 **−2.08** (leverage 11) |
| factual | +9.53 (leverage 249) | L6 +2.91 (leverage 24) |
| override | +5.03 (leverage 128) | L14 −0.92 (leverage 4.6) |

Negation is the only one of the three where a mid-stack layer's head writes rival
L0's in absolute size — and L10 pushes the *opposite* way to L0. The clean
prompt's Yes margin is a balance of opposing writes at the answer position, with
the L0 identity term unusually weak (leverage 50 vs 249 and 128). MLPs at the
answer position are larger than heads in no family: negation's biggest is L1
(+1.38), factual's L10 (+5.09), override's L27 (+1.67).

### 4.5 Attention is blind to the polarity here

The natural follow-up — do the answer-position heads read the negator? — is
measurable, and it says no.

* Over all 448 heads, the **answer position never attends to the negator above
  0.08 share**, and the negator is never the most-attended position for any head.
  In `factual`, 24 heads rank the country token first at the answer position,
  with shares from 0.31 to 0.87. So there is no direct 8-position hop for
  polarity.
* The position that *does* read the negator is the adjacent one (position 4, the
  adjective): max-head share 0.17–0.72 at every layer.
* But that reading is **not polarity-specific**: attention from position 4 to
  position 3 is 0.11 (clean `very`) vs 0.10 (counterfactual `not`) at L0, 0.16 vs
  0.12 at L2, 0.10 vs 0.08 at L7, averaged over heads. Same weights, different
  values. Whatever carries the polarity is in the residual at position 3, not in
  which token is attended to.

So the relay in §4.3 is real but invisible in the attention pattern. The honest
statement: negation's polarity is *not* fetched by a head from the negator at the
answer position; it reaches the answer position through intermediate residuals
between L11 and L16, and no measurement here identifies the writer.

---

## 5. What this changes in the record

1. **Part 6 §3's switchability table is superseded** by §2–3 above: the controls
   were partly circular, which understated the real effects and produced one
   large fake one (`factual`, `L25H5`, −4.33).
2. **`L25H5` survives as the readout gain locus, with a caveat that Part 6 did not
   have**: its effect is positive on the three recency families and *negative* on
   `induction` and `ioi`. It is a knob on one write, not a per-task switch, and
   "orthogonal" is too strong a word for it.
3. **`L26H0` is a separate factual knob** and not redundant with `L25H5`, which
   the circular design made them look.
4. **Part 6 §2's "negation settles by L7" now has a mechanism-free but precise
   restatement**: L7 is when the negator's own residual stops being decisive.
   The answer-site decision is at L16, the full margin at L26, and the transfer
   between them is not visible in attention weights.

## 6. What was not checked, and what would settle it

* One checkpoint, one GPU, 40 pairs per family, mean metric only — not per-pair
  or per-token. Nothing here transfers to another model without re-running.
* "Leverage" divides Δ by mean |write| and assumes the write acts linearly on the
  metric. That is exact for a single linear readout, not for the whole stack, so
  leverage ranks heads; it does not calibrate them.
* `L20H2`'s null is a null **at ×0.5/×2/×4 only**. A ×8 or a directional
  (projection) ablation was not run, so "not a knob" means "not a gain knob in
  this range".
* The attention measurement rules out a direct answer→negator hop. It cannot see
  the value vectors, and it does not ablate attention patterns (only weights), so
  the transport mechanism is still unidentified. Comparing the clean and
  counterfactual residual *difference* at position 3, layer by layer, is the
  cheap next test: if a single direction carries the polarity, its projection
  through L0–L7 should account for the 0.51 / 1.65 at the anchor.
* `L25H14` on `antonym` is one row of one table. It is the only gain-induced
  answer reversal found so far and deserves its own pass before it is cited.
* Negation's 31 % anchor share and 112 %-of-base suppressor are properties of
  this 40-pair template (`The box is very/not X. Is it X? Answer:`). A second
  negation template was not built, so template dependence is untested.
