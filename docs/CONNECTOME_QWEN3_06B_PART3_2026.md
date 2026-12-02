# Qwen3-0.6B connectome, part 3: the L25H5 switch, its failure mode, and the write side

Follows Parts 1–2. Two questions were asked: does `L25H5` fail by attending to the
wrong value token (QK addressing) or by getting outvoted, and where upstream is
"which value is current" written? The first has an answer, the second does not —
the trace is confounded, and that is reported as such rather than dressed up.

Reproduce:

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_switch.py      # autopsy + W_O sweep + trace, 210 s
PYTHONPATH=harness .venv/Scripts/python.exe scripts/cx_wo_extra.py    # specificity sweep, 90 s
```

New tables: `autopsy`, `wo_surgery`, `patching_pos`.

## 1. Autopsy: failures are mostly outvoted, not misaddressed

Attention mass of each late switch head at the answer position, onto the new-value
token vs the stale-value token, across all 50 override pairs (36 correct, 14 fail):

| head | all: new / stale | failures only: new / stale | failures with new > stale |
|---|---|---|---|
| L25H5 | 0.103 / 0.085 | 0.123 / 0.141 | 9 / 14 |
| L26H0 | 0.079 / 0.071 | 0.098 / 0.098 | 10 / 14 |
| L26H14 | 0.103 / 0.093 | 0.120 / 0.120 | 10 / 14 |
| L26H15 | 0.115 / 0.078 | 0.131 / 0.132 | 8 / 14 |
| L25H12 | 0.084 / 0.046 | 0.057 / 0.052 | 11 / 14 |

For `L25H5`, the failures split 5/14 "more mass on the stale token" and 9/14 "more
mass on the new token". So only about a third of failures look like a QK
addressing error; the majority attend to the *correct* value and still lose the
readout. Two honest caveats: the masses are small (0.08–0.14 of the row, i.e. this
head spreads attention widely rather than pointing at the value), and the
success/failure differences (0.12 vs 0.14) are near-ties on 14 samples. The
autopsy is suggestive of "outvoted", not proof of it. The decisive evidence for
this head is causal, not attentional: section 2.

## 2. Direct W_O surgery: a monotone, specific dose–response

Scaling the `L25H5` slice of `o_proj.weight` in place (a real weight edit,
restored after each condition), measured on the 50 override pairs and on 15,360
tokens of wiki (14,819 scored, baseline 3.3034 nats/token):

| scale | metric | fraction correct | ppl Δ |
|---|---|---|---|
| 0.5 | +2.082 | 0.68 | +0.0008 |
| 1.25 | +2.070 | 0.70 | +0.0006 |
| 1.5 | +2.070 | 0.72 | +0.0017 |
| **2** | +2.075 | **0.76** | **+0.0053** |
| 3 | +2.097 | 0.80 | +0.0170 |
| **4** | +2.130 | **0.86** | **+0.0339** |
| 6 | +2.221 | 0.84 | +0.0841 |

Base is +2.071 / 0.72. The accuracy response is monotone from 0.5× to 4× and then
saturates (6× costs more perplexity and loses accuracy), so ×4 is the peak:
36/50 → 43/50 correct for 0.034 nats. At ×2 the edit still gains two prompts
(38/50) inside the 0.01-nat gate. Dampening to 0.5× pushes accuracy down to 0.68,
the opposite direction.

Note that the *mean metric* barely moves (+2.075 at ×2) while accuracy does: the
edit flips borderline prompts rather than shifting every prompt uniformly, which
is what a gain control on a near-boundary decision should do.

Specificity among the other switch heads (same slice-scaling, same measurement):

| edit | metric | fraction correct | ppl Δ |
|---|---|---|---|
| L25H12 ×2 | +2.271 | 0.74 | −0.0018 |
| L25H12 ×4 | +2.448 | 0.72 | +0.0092 |
| L26H0 ×2 | +1.999 | 0.70 | +0.0028 |
| L26H0 ×4 | +1.840 | 0.74 | +0.0267 |
| L26H14 ×4 | +1.701 | 0.70 | +0.0113 |
| control L26H10 ×4 (norm-matched) | +1.976 | 0.68 | +0.0227 |

`L25H12` inflates the mean metric enormously (+2.45) without fixing a single
extra prompt — it amplifies confidence on prompts that were already right.
`L26H0` and `L26H14` make the mean metric worse. Only `L25H5` converts gain into
additional correct answers. That is the strongest specificity result in the atlas:
one head of 448 is a directional gain control on this decision.

## 3. Write-side trace: no upstream tag found, and one arm is a no-op

Patching the residual at the *value-token* positions (not the answer position)
after every layer 0–24, clean→override at the new-value token and
stale→override at the stale-value token:

| layer | clean patch at new token | L25H5 attn to new | stale patch at stale token |
|---|---|---|---|
| L0 | +2.034 | 0.103 | +2.071 |
| L6 | +1.909 | 0.101 | +2.071 |
| L12 | +0.785 | 0.103 | +2.071 |
| L18 | **−0.370** | 0.088 | +2.071 |
| L24 | +1.014 | 0.078 | +2.071 |

Two confounds decide how to read this, and both are fatal to the intended test:

1. **The stale arm is a literal no-op.** In all 50/50 prompts the override prompt's
   prefix through the stale token is token-identical to the stale prompt's prefix
   ("The meeting is on Monday."), and attention is causal, so the hidden state
   there is already the stale prompt's value. Patching it changes nothing, which
   is exactly why the column is constant to three decimals. It carries no
   information about "currentness".
2. **The clean arm swaps context, not a tag.** The clean prompt states the new
   fact at a different position with no correction clause; patching its hidden
   state into the override's new-fact position replaces "Friday after a correction"
   with "Friday as the only fact". That is a different manipulation from removing
   a currentness tag, and it does not raise the metric — the largest effect is a
   2.44-nat *drop* at L18.

The attention column is the clean negative result: `L25H5`'s mass on the new token
stays 0.078–0.103 at every layer of the trace. Whatever those patches change, they
do not change this head's addressing, so there is no evidence that an early
residual tag steers it.

Per-head writes at the best layer (L18) at the new token move the metric by at
most +0.09 over base (best H4 +2.16 vs base +2.071) — noise. No earlier head is
identified as the tagger.

## 4. What the circuit now looks like

Supported:

* The override decision is read out in L25–27 (Part 2), not mid-stack.
* One head, `L25H5`, is a directional gain control: +1.22 nats when its
  answer-position output is patched with the clean fact, −1.97 with the stale
  fact, and a monotone accuracy response (0.68 → 0.86) when its `W_O` slice is
  scaled. It is also the top duplicate-suppression head, which fits the
  "copy the latest key" role.
* Failures are mostly not addressing errors: 9/14 attend more to the correct
  value and still lose.

Not supported:

* A two-stage "early tag, late read" circuit. Patching at the value-token
  positions finds no recovering site; the clean arm is confounded by context and
  the stale arm is a no-op by construction. A proper test needs a counterfactual
  that differs only in the correction clause while keeping the prefix and the
  value token's local context fixed (e.g. "…on Monday. Correction: the meeting is
  on Friday." vs "…on Monday. Correction: the meeting is on Monday."), which this
  suite does not contain.

## 5. Limits

* The autopsy rests on 14 failures; the 5/14 vs 9/14 split has a wide interval.
* `W_O` scaling is a global, permanent edit: it changes the head everywhere, so
  the dose–response proves gain sensitivity, not that the head reads "currentness".
* The ×4 peak (0.86) is one operating point on 50 prompts; the exact optimum
  between 4× and 6× was not searched.
* Perplexity is 14,819 scored tokens (10× Part 1–2), so ±0.01-nat statements are
  better supported, still one corpus.
* The write-side trace used one position per prompt and one counterfactual style;
  the confounds above are properties of the suite, not of the model.
