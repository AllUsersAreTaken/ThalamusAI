# Qwen3-0.6B connectome, part 4: OOD transfer, collateral damage, and the aligned write trace

Follows Parts 1–3. Two questions: does the `L25H5` gain edit transfer to messy
multi-sentence override prompts without breaking the other six tasks, and where is
"which value is current" actually written? Both now have answers, and the second
required rebuilding the counterfactual so that it differs by exactly one token.

Reproduce:

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_ood.py       # 40 OOD pairs + collateral, 45 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_minpair.py   # 50 minimal pairs, 120 s
```

New tables: `ood`, `collateral`, `patching_mp`.

## 1. Out-of-distribution transfer: positive but small

40 new override prompts, five families, ~8 each, mean 36.6 tokens (range 27–49)
against the suite's ≤25, with several distractor sentences and (in four of five
families) the stale fact repeated *after* the correction — the "Section 9
invalidates Section 2" shape that makes recency favour the wrong answer. This is
a length and distractor shift, not a large domain shift.

| family | base | ×2 | ×4 | metric base / ×2 / ×4 |
|---|---|---|---|---|
| memo (stale last) | 3/8 | 4/8 | 4/8 | −0.790 / −0.682 / −0.573 |
| section 2 vs 9 | 6/8 | 6/8 | 5/8 | +1.511 / +1.105 / +0.539 |
| facilities | 4/8 | 5/8 | 5/8 | −0.107 / +0.116 / +0.505 |
| directory | 7/8 | 8/8 | 7/8 | +2.201 / +2.029 / +1.935 |
| security / passcode | 0/8 | 1/8 | 1/8 | −4.088 / −4.068 / −4.384 |
| **all 40** | **20/40** | **24/40** | **22/40** | −0.255 / −0.300 / −0.396 |

Read honestly: the accuracy gain survives but shrinks. In-distribution ×2 bought
+7/50 (14 points); here it buys +4/40 (10 points), and ×4 buys +2/40. The **mean
metric does not improve at all** — it gets slightly worse — because the edit moves
borderline prompts and leaves the confidently wrong ones alone. The passcode
family is at floor (0/8 → 1/8 both scales): those prompts are not answered with
either candidate by the base model, so an override head has nothing to amplify.

## 2. Collateral damage across the 336-pair suite: almost none

Same `W_O` slice edit, all seven tasks, every prompt scored:

| task | base | ×2 | ×4 |
|---|---|---|---|
| induction | +7.339 (1.00) | +6.762 (1.00) | +6.326 (0.98) |
| dup_suppress | +11.402 (1.00) | +12.212 (1.00) | +13.570 (1.00) |
| syntax | +8.597 (1.00) | +8.605 (1.00) | +8.597 (1.00) |
| factual | +10.933 (0.97) | +10.947 (0.97) | +10.920 (1.00) |
| override | +2.071 (0.72) | +2.075 (0.76) | +2.130 (0.86) |
| prev_token | +0.921 (0.64) | +1.014 (0.64) | +1.172 (0.62) |
| arithmetic | +0.745 (0.66) | +0.728 (0.66) | +0.694 (0.66) |

The only real cost is induction (−1.01 nats at ×4, one prompt flips); duplicate
suppression and previous-token get better, the rest are flat. Turning one head up
by 4× does not break the model's other behaviours on these tasks, which is what
made the edit worth testing in the first place.

## 3. The aligned minimal pair: the cue is written at layer 0, read late

Part 3's write trace was confounded because the counterfactual prompts differed in
length and context. The fix is to construct counterfactuals that differ by exactly
one token, in a prompt of identical length, so the patched position is the same
thing in both:

```
cue   : "... Monday. Correction: the meeting is on Friday. ..."   (base, +2.07, 72 %)
        "... Monday. Also: the meeting is on Friday. ..."         (−1.76, 26 %)
value : "... Correction: the meeting is on Friday. ..."           (base)
        "... Correction: the meeting is on Tuesday. ..."          (−4.50, 14 %)
```

Both swap one token, so positions align exactly. Patching the counterfactual's
hidden state at that single position into the base, layer by layer:

| layer | cue patch (metric) | value patch (metric) |
|---|---|---|
| L0 | **−1.551** | −4.580 |
| L6 | +0.800 | −4.820 |
| L12 | +2.140 | −4.780 |
| L18 | +2.540 | −4.560 |
| L24 | +2.600 | −0.500 |

Base for the 43 cue-bearing prompts is +2.583; identity patch at L12 reproduces
+2.583 exactly.

The cue is **consumed early and gradually**: replacing the cue token's state after
layer 0 drops the metric by 4.13 nats (95 % of the full counterfactual gap), the
gap is half recovered by L4–L5 (−1.55 → +0.11 → +0.53), +2.06 at L11, and from
L17 onward the patch has no effect at all (+2.62 = base). Layers 1–11 read the real
cue before the patched state can matter.

The value is read across the whole stack: the patch holds at −4.6 to −4.9 nats
through L18, begins to recover at L19 (−4.30), reaches −3.0 at L23, and only at
L24 does it lose nearly all its effect (−0.50). That is exactly the signature of a
value that the late heads read from KV built at or above layer 24, not of one
carried in a single early write.

Per-head patching at the cue position after layer 0 (base +2.58):

```
L0H15 1.75   L0H3 2.45   L0H10 2.52   L0H6 2.54   L0H12 2.56
```

`L0H15` is the largest single writer of the cue (0.83 nats of the 4.34-nat gap,
19 %); no other head at L0 comes close, so the cue is written by a small set of
layer-0 heads rather than one.

Note on coverage: 43/50 override prompts contain the literal " Correction:" token;
the seven that do not are the passcode family ("Note: ..."), which therefore drops
out of the cue experiment (and is the family that is at floor OOD as well).

## 4. The circuit, now with both ends

* **Write:** layer-0 heads at the superseding-cue token, `L0H15` largest, convert
  "Correction:" into a supersession signal available to every later layer (patch
  after L0 = 95 % of the effect; half recovered by L5; none after L17).
* **Carry:** the freshness of the value is read from the KV cache across layers
  1–24 (value-position patches hold at −4.5 to −4.9 nats up to L18).
* **Read:** layers 25–27 decide, with `L25H5` as the directional gain control
  (+1.22 / −1.97 nats when its answer-position output is patched with clean /
  stale content; accuracy 0.68 → 0.86 under `W_O` scaling in-distribution,
  0.50 → 0.60 off-distribution).

This is the two-stage structure that Part 3 could not support: it took an aligned
single-token counterfactual to see it.

## 5. Limits

* OOD is 40 templated prompts from five families, still single-token targets; the
  passcode family is at floor and contributes almost no signal.
* The cue experiment covers 43/50 prompts and only the " Correction:" cue; other
  superseding markers ("Note:", "However", "latest revision") were not tested as
  patches, though they appear in the OOD families.
* `L0H15`'s 19 % share is the largest single head, not a majority; the cue is
  distributed across the layer-0 head set.
* All effects are measured at one position (the cue token) per prompt; a causal
  claim about the layer-0 write would want path patching through the specific
  attention that reads it.
* OOD accuracy deltas (+4/40, +2/40) are small-sample; the mean metric is the
  cleaner statement and it does not transfer.
