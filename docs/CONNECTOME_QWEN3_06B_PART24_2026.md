# Part 24 — The verification probe is null on Qwen3-0.6B (and why that blocks the consistency-head plan)

Status: measured, frozen `Qwen3-0.6B`, one RTX 4060, no weights touched.
Harness: `harness/cx_verify.py`. Logs: `logs/cx_verify_*.log`.

## 1. The hypothesis this was meant to test

Part 23 showed that a middle-band loop (L10–L17) cannot be made to help, and that
its best gate is fully explained by a no-loop diagonal residual gain (§11). One
attractive explanation for *why* is The Validation Gap (EMNLP 2025,
arXiv:2502.11771): in small LLMs the arithmetic is finished in the higher layers
while the error check is driven by consistency heads in the lower-to-middle
layers, so a loop that re-applies L10–L17 onto itself feeds the checker a state it
already had — and the authors' fix is the opposite direction of write, late-layer
activations injected back into the earlier residual stream.

That story has a **precondition that is testable without any training**: the model
must exhibit a check at all. This part tests the precondition, with a minimal-pair
probe (`a + b = c`, `c` exact or off by 1–9, then `Is this correct? Answer:`
reading ` Yes` / ` No` at the next token), a per-layer logit lens, and a backward
write of layer-`src` state into layer-`dst`, last position only, with a
norm-matched random control and a bit-exact `gamma = 0` identity.

## 2. The model is at chance, and its answer is a constant

n = 100 balanced pairs per cell. `true`/`false` are accuracy on the correct and
the corrupted statement separately — a real check raises both; a position bias
raises one at the other's expense.

| operands | format | acc | true | false | reading |
|---|---|---|---|---|---|
| 2-digit | zero-shot | 0.500 | 0.300 | 0.700 | always "No" (n=20) |
| 2-digit | 4-shot | 0.500 | **1.000** | **0.000** | always "Yes" |
| 1-digit | zero-shot | 0.560 | 0.260 | 0.860 | mostly "No" |
| 1-digit | 4-shot | 0.520 | **1.000** | **0.040** | always "Yes" |

Not one cell beats chance, and the failure mode is total: the model follows the
format (it emits ` Yes` / ` No` where asked) and then emits the *same* answer
regardless of the statement. The 4-shot demonstration does not teach it to check;
it only moves the constant from "No" to "Yes".

## 3. It can add the operands — so this is not an arithmetic failure

Free generation from `a + b =`, greedy, 3 tokens, same items:

| operands | compute acc |
|---|---|
| 1-digit | **0.940** |
| 2-digit | 0.210 |

On single digits the model computes the sum correctly 94 times in 100 and then
fails to notice that the printed result is wrong, at chance, when the error is
±1–3. The gap is in the *reportable check*, not in the arithmetic. (The 2-digit
0.210 is consistent with Part 19's GSM8K EM of 0.062 on multi-step problems.)

## 4. No layer decodes the answer; one layer writes the bias

Logit lens (norm + lm_head on the last position), 1-digit 4-shot, n=100. Margin =
logit(` Yes`) − logit(` No`):

| layer | acc | margin |
|---|---|---|
| L00–L09 | 0.500 | −1.1 … −4.0 |
| L10–L16 | 0.500 | −2.3 … −3.5 |
| L17 | 0.540 | −0.22 |
| **L18** | 0.500 | **+5.19** |
| L19–L22 | 0.500 | +4.5 … +4.8 |
| L23–L27 | 0.520–0.580 | +0.5 … +1.9 |

Two things are visible and only one of them is a check. Accuracy never exceeds
0.58 at any depth — the decision is never present to decode. But the *margin sign
flips sharply at L18* and stays positive: L18 is where "Yes" takes over the
readout, which is a real, localized, late-mid-stack event. It is the **response
bias**, not the verification, and it sits in the layer band that Part 23's loop
could not reach.

So the Validation Gap's structural premise is not reproduced here. What is
present is a bias written at L18; what is absent is anything upstream of it that
could be called a consistency head for this task.

## 5. The backward write only moves the threshold

2-digit, n=100, `dst` = the layer whose input is replaced at the last position,
`src` = the clean state it is replaced with, `gamma` = blend weight
(`1` = replace). All comparisons are McNemar against base 0.500.

| arm | acc | true | false | rel‖Δ‖ |
|---|---|---|---|---|
| L20→L10 @0.5 | 0.520 (+8 −6, p 0.79) | 0.880 | 0.160 | 3.65 |
| L20→L10 @1 | 0.510 (+18 −17, p 1.00) | 0.660 | 0.360 | 7.30 |
| L20→L14 @0.5 | 0.500 (+0 −0) | 1.000 | 0.000 | 1.76 |
| L20→L14 @1 | 0.500 (+0 −0) | 1.000 | 0.000 | 3.53 |
| L27→L10 @0.5 | 0.630 (+50 −37, p 0.20) | 0.260 | 1.000 | 12.97 |
| L27→L10 @1 | 0.500 (+50 −50, p 1.00) | 0.000 | 1.000 | 25.95 |
| L27→L14 @0.5 | 0.530 (+50 −47, p 0.84) | 0.060 | 1.000 | 6.69 |
| L27→L14 @1 | 0.500 (+50 −50, p 1.00) | 0.000 | 1.000 | 13.38 |
| rand→L10 / rand→L14 | 0.500 | 0.000 | 1.000 | matched |

Read the true/false columns, not the accuracy: in every nonzero cell the two move
in exact opposition, 0.88/0.16 and 0.26/1.00 — the write slides the Yes/No
threshold, and the 0.630 cell is just a flip from constant-Yes to constant-No. No
cell raises both. There is no accuracy to gain here, because there is no decision
to fix, and the p-value of a bias flip is meaningless as evidence of a check.

The magnitudes are also doing more work than the label suggests: a copy of the
L27 state into L10 is **13–26× the norm of the state it replaces**, because
residual norms grow with depth. "Injecting the answer back" at this amplitude is
not an injection, it is a replacement. `gamma = 0` is bit-exact
(`max|Δlogit| = 0.000e+00`), so the harness is not the confound.

## 6. What this means for the plan

- **Consistency heads cannot be located in 0.6B through this readout**, because
  there is no consistency behavior to localize. Any head- or band-level attribution
  run on this probe would be attributing a constant.
- **The L18 bias write is the only interpretable object found**, and it is a
  threshold, not a check. It is worth one cheap follow-up (which head writes it),
  and it is not evidence for or against the Validation Gap.
- **The CLT / circuit-tracing route needs a behavior first.** Attribution graphs
  for "correct vs flawed CoT step" require the model to produce a verifiable
  reasoning step; at 94 % single-digit addition but 52 % verification there is no
  step to trace. This is a task-selection problem, not a transcoder problem.
- **A backward adapter is still testable, but only norm-matched and learned**:
  a small projection producing a `gamma`-scaled write, trained on a task the model
  can do, with `alpha = 0` exactness. The raw-copy sweep above is not that arm and
  its numbers should not be quoted as a result about backward injection.

## 7. Not checked

Chat-templated prompts (the base checkpoint's template was not used); verification
of *generated* CoT rather than of a printed statement; models above 0.6B, where
the Validation Gap was reported; a teacher-forced surprise readout (which measures
computation, not checking, and would not answer this question); any training. The
4-shot prefix is 4 hand-written exemplars, not a tuned prompt.
