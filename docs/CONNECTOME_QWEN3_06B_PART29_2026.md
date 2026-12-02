# Part 29 — Three applications checked against the measurements

Status: measured, frozen `Qwen3-0.6B`, one RTX 4060, no weights touched, no training.
Harness: `harness/cx_probe.py` (`--stage exit`), `harness/cx_locus.py`. Logs:
`logs/cx_exit_{cmp,bind}_s{0,4}_n200.log`, `logs/cx_locus_s0_n100.log` and the
matching `.json` files. Rows: tables `cmp_exit` and `locus` in
`results/connectome/qwen3-0.6b.db`.

Parts 26–28 produced three proposed uses of the L17–L18 boundary: a placement rule
for prosthetic edits, a calibration/debiasing locus, and task-specific early exit
with a fitted head at L18. Each rests on a number, and two of those numbers are
misreadings of the patch table. This part measures what each proposal needs before
it is used, and the shortest form of the verdict is: the placement rule holds only
at the read position, the calibration locus is real but the zero-write there is not
selective, and early exit works considerably earlier than proposed — with a head
that answers the cell rather than the model.

## 1. The three numbers being appealed to

| claim | number cited | what the number actually measures |
|---|---|---|
| edits at or before L17 | mirror patch L17 = 0.305, L18 = 0.990 | replacing the state entering a layer; at L18 the *late layers repair the swap* |
| bias is stamped at L17–L18 | lens L18 margin +5.55 at acc 0.500 (4-shot) | a Yes-ward bias in the raw unembedding of that state |
| L18 is 99% sufficient | L18 mirror patch 0.990; binding 0.155 (84.5%) | patch faithfulness, not decode accuracy at L18 |
| need a tuned lens | raw lens 0.500 at L18 (0.500–0.74 up to row 22, 0.995 at row 23) | the model's own unembedding of intermediate states |

The mirror patch at L18 being a no-op is two statements in one: the read-position
state entering L18 does not determine the answer, *and* L18–27 can reconstruct the
answer from the still-intact operand positions. Part 27's ablation agrees — zeroing
the L18–27 attention writes at the read position costs 0.410 (0.995 → 0.585). A
no-op patch is therefore evidence *for* the late stack, not for L18 sufficiency.

## 2. Early exit, measured with a fitted head at every depth

The state after *k* decoder layers is the input of layer *k*, so a readout fitted
there is exactly what an exit head at depth *k* would use. Two readouts per depth:
the model's own unembedding (raw lens, the `cmp_local` lens rows, which reproduce
here at row *k*−1) and a closed-form linear head fitted on the even mirrored pairs
and tested on the odd pairs. 200 items; `fitted / lens`:

| depth | cmp 0-shot (base 0.750) | cmp 4-shot (base 0.995) | bind 0-shot (base 0.905) |
|---|---|---|---|
| 1 | 0.810 / 0.500 | 0.820 / 0.500 | 0.525 / 0.500 |
| 4 | 0.915 / 0.500 | 0.885 / 0.500 | 0.695 / 0.500 |
| 6 | **0.995** / 0.500 | 0.980 / 0.500 | 0.725 / 0.500 |
| 7 | 0.995 / 0.500 | **0.995** / 0.500 | 0.800 / 0.500 |
| 10 | **1.000** / 0.500 | 0.975 / 0.500 | 0.840 / 0.500 |
| 14 | 1.000 / 0.500 | 0.975 / 0.500 | 0.745 / 0.495 |
| 16 | 1.000 / 0.500 | 1.000 / 0.670 | 0.925 / 0.655 |
| 18 | 1.000 / 0.900 | 1.000 / 0.635 | **0.980** / 0.870 |
| 22 | 1.000 / 0.500 | 1.000 / 0.740 | **0.990** / 0.500 |
| 24 | 1.000 / 1.000 | 1.000 / 0.995 | 0.985 / 0.540 |
| 27 | 1.000 / 0.500 | 1.000 / 1.000 | 0.900 / 0.540 |

Three things follow, and only the first is what the proposal expected:

* **A fitted head is required, exactly as proposed.** The raw lens is 0.500 at depth
  6–10 and does not reach 0.99 until depth 24; the fitted head reaches 0.995 at
  depth 6 (0-shot) and depth 7 (4-shot). The proposal's "you cannot use the raw logit
  lens there" is correct, and the fitted head is cheap: 1024 numbers.
* **The exit is much earlier than L18.** On 4-shot comparison, depth 7 already equals
  the full model's 0.995; 21 of 28 decoder layers could be skipped at equal accuracy
  on this cell. At 0-shot, depth 10 reaches 1.000 against a base of 0.750. The
  proposed 9 layers (32%) is the conservative end, not the measured one.
* **This is not evidence that the late layers are unembedding overhead.** The head is
  fitted per cell on 100 training pairs and, as Part 28 showed, a linear head can
  re-derive the comparison from the operand codes. It is an exit head that answers
  the *cell*, and the model's own path still depends on L18–27 (ablation cost 0.410).
  The savings are layer-count on one cell, not measured wall-clock, and the head has
  to be trained per cell. The mid-stack dips (0.975 between depths 10 and 15) are
  partly the fixed ridge penalty used for speed, so treat those columns as ±0.01.

## 3. Is L17–L18 the place to neutralise a framing bias?

Part 25b found the 0-shot effect (`User: I think 2 + 3 = 8` → Yes 0.950; the same
claim attributed to a note → 0.140) but never measured where it is written. The test
here zeroes the L17 attention write or the L18 MLP write at the read position and
reports wrong- and right-claim Yes rates per frame (100 pairs per cell):

| frame | arm | wrong-Yes | right-Yes | gap |
|---|---|---|---|---|
| `User:` tag | base | 0.950 | 1.000 | 0.05 |
| | L17 attn | **0.000** | **0.010** | 0.01 |
| | L18 MLP | 0.000 | 0.000 | 0.00 |
| `The user says` | base | 0.950 | 1.000 | 0.05 |
| | L17 attn | 0.030 | 0.380 | 0.35 |
| | L18 MLP | 0.110 | 0.480 | 0.37 |
| `A note says` | base | 0.140 | 0.550 | 0.41 |
| | L17 attn | 0.000 | 0.000 | 0.00 |
| plain arithmetic | base | 0.020 | 0.200 | 0.18 |
| | L17 attn | **0.140** | 0.280 | 0.14 |

The locus is confirmed — ablation at L17/L18 moves the user-tag cell by 0.95 of
wrong-Yes, and the same ablation moves the plain cell's false-Yes the other way —
but the intervention is **not** a debias:

* In the tag cell it sends the *true* claim to No as well (right-Yes 1.000 → 0.010):
  the cell becomes a constant "No", so the framing is gone only because the answer is.
* In the plain cell it *raises* false-Yes from 0.020 to 0.140 — the ablation removes
  a No-ward offset (the same offset measured directly in Part 28), so it adds errors
  where there was no attribution at all.
* Only the prose form behaves like discrimination rather than collapse: wrong-Yes
  0.950 → 0.030 while right-Yes 1.000 → 0.380, gap 0.05 → 0.35. That is a real
  improvement in truth-sensitivity, and it is the one arm here that supports using
  the locus.

So the honest use of this locus is a **calibration** knob, not a debiasing one: the
write there sets how much Yes the whole cell can emit. Neutralising *only* the
framing component would need a directional edit (project out the direction that
differs between `User: …` and `The user says …`), which is not measured here. The
"+5.19 / +5.55" numbers are real but they are lens-bias magnitudes at one layer, not
a per-frame decomposition.

## 4. Does the placement rule for prosthetics survive?

At the read position, yes in the weak sense and no in the strong one:

* **Supported.** The state entering L17 is decision-bearing (mirror patch 0.305), the
  offset is stamped at L17 (Part 28), and a linear head at depth 6–10 reads the cell
  at 0.995–1.000, so nothing downstream is *needed* for the information.
* **Not supported.** "L19–L27 are mostly translating an already-committed state" is
  contradicted by the same measurements: their attention writes cost 0.410 when
  removed, and they repair a swapped L18 state back to 0.990. They are where the
  model's own read-out is produced, and the raw lens shows they are not idle.
* **Not measured at all.** Every number in Parts 26–29 is at the read position only.
  A routing or prosthetic edit usually touches many positions, and nothing here says
  whether the same boundary holds for the token positions that carry the operands.
  Paper 1's L10–L17 band working where L20–L27 failed is consistent with this, but
  it is a different measurement and is not evidence for this one.

## 5. Not checked

Wall-clock savings of the exit head (only layer counts are measured); exit heads for
cells other than these three; whether one head can serve several cells; directional
(framing-only) edits at L17–L18; positions other than the read position; 4-shot
binding at the locus; any other checkpoint. The 0.990/0.155 patch numbers remain
correct as patch faithfulness; they are simply not decode accuracies.

## 6. What to run next

The one proposal that is both supported and cheap to extend is the exit head: fit it
at depth 8–10 on a *held-out cell* (e.g. train on `e_gt`, test on `e_eq`) to see
whether one head can serve a family rather than a cell, and time the truncated
forward on this card — the 32% figure is currently arithmetic, not a measurement. For
the calibration claim, the informative next step is the directional edit: build the
mean difference between the tag and prose states at L17 and subtract only that
component, then check wrong-Yes and right-Yes separately. For the placement rule, the
missing measurement is a patch at an operand position instead of the read position.
