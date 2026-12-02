# Part 45 — A free-at-the-answer-position gain on the digit writers

Part 44 found eight late-layer heads that carry the emitted digit answer
(dominated by L25H9 and L27H15; ablating them costs 0.131 absolute accuracy).
This part uses them: multiply their `o_proj` input slice by 2.0 at inference,
either at every position or only at the answer position, and measure the emitted
accuracy on held-out items, against the frozen model, layer-matched random
heads, and the ablation of the same circuit.

The result is a small but consistent improvement that costs nothing where it is
applied: **0.254 → 0.333** emitted accuracy over 252 held-out items in three
folds, with **wiki perplexity unchanged at 34.2234 to four decimals** when the
gain is applied only at the answer position.

Harness: `harness/cx_digitcirc.py`. Tables: `digit_eval`, `digit_pos`,
`digit_ppl`, `digit_fam`. The base model is never trained; the intervention is a
forward hook on 8 of 448 heads.

## Method

- **Folds.** Three discovery/eval splits of the corrected battery (seeds {7,11},
  {7,12}, {11,12} for discovery; 12, 11, 7 for eval). The eight heads are
  re-derived by DLA inside each fold from discovery items only; the eval items
  never contribute to the ranking.
- **Intervention.** `o_proj` input slices of the eight heads multiplied by 2.0.
  `all positions` scales every token; `answer position` scales only the final
  token of the prompt, which is where the digit is emitted.
- **Controls.** Five random layer-matched draws of eight heads per fold (pole
  heads allowed; the comparison is "any eight heads" vs "these eight"), and
  ablation of the same eight heads as the causal anchor.
- **Metrics.** Emitted accuracy = argmax over the ten digit tokens at the answer
  position; ppl on 4096 held-out wiki tokens, 512-token chunks.

## Table 1 — emitted accuracy per fold

| fold | frozen | top-8 ×2 (all positions) | top-16 ×2 (all positions) | top-8 ablated | random-8 ×2 (mean of 5) |
|---|---|---|---|---|---|
| 0 | 0.226 | 0.345 | 0.321 | 0.071 | 0.229 |
| 1 | 0.321 | 0.333 | 0.250 | 0.190 | 0.229 |
| 2 | 0.214 | 0.298 | 0.393 | 0.107 | 0.252 |

Random-8 draws per fold (five each): fold 0 `0.226, 0.250, 0.179, 0.238, 0.250`;
fold 1 `0.262, 0.226, 0.286, 0.202, 0.167`; fold 2 `0.310, 0.202, 0.250, 0.286,
0.214`. Means 0.229 / 0.229 / 0.252, overall 0.236 — random amplification is a
little *worse* than the frozen model (0.254).

## Table 2 — answer-position-only gain

The same eight heads, ×2, applied only at the final token. This is the variant
that can be deployed without touching the rest of the sequence.

| fold | frozen | top-8 ×2, all positions | top-8 ×2, answer position |
|---|---|---|---|
| 0 | 0.226 | 0.345 | 0.333 |
| 1 | 0.321 | 0.333 | 0.369 |
| 2 | 0.214 | 0.298 | 0.298 |

Means: frozen 0.254, all-position 0.325, answer-position **0.333**. All three
folds improve on the frozen model (+0.107, +0.048, +0.084), and the answer-only
variant is at least as good as the all-position one in two of three folds.

## Table 3 — cost, on held-out wiki text

| condition | ppl |
|---|---|
| frozen model | 34.2234 |
| top-8 ×2, all positions | 36.1537 |
| top-8 ×2, answer position only | 34.2234 |

Applying the gain at every position costs +5.6 % perplexity. Applying it only at
the emitted position costs **nothing measurable** — and by construction it cannot
change the NLL of any earlier token: the hook touches one position, whose logits
are never scored in an autoregressive NLL. The gain is therefore free for
everything except the token emitted at that position.

## Table 4 — per family (mean of the three folds)

| family | frozen | top-8 ×2 |
|---|---|---|
| `max5` | 0.639 | 0.750 |
| `min5` | 0.444 | 0.472 |
| `odd` | 0.111 | 0.278 |
| `pos3` | 0.083 | 0.194 |
| `reverse` | 0.167 | 0.278 |
| `second` | 0.278 | 0.250 |
| `spread` | 0.056 | 0.056 |

The gain is broad rather than family-specific: +0.167 on odd-count, +0.111 on
five-way max, position and reversal, +0.028 on min — and a small regression on
second-largest (−0.028). Spread, the one family where the model must compute a
difference of two order statistics, is unchanged at 0.056.

## The claim, with its size

**Amplifying eight connectome-selected heads by ×2 at the answer position
raises the frozen model's emitted digit accuracy from 0.254 to 0.333 on 252
held-out items (+7.9 points, +31 % relative), with 3/3 folds positive, no
training, and exactly zero measured perplexity cost.**

Controls that bound it:

- **Random heads do not reproduce it.** Five layer-matched random draws per
  fold average 0.236, *below* the frozen model; the circuit's +0.079 over frozen
  and +0.097 over random draws is outside that spread in every fold.
- **The same heads are causal.** Zeroing them drops accuracy to 0.123 (Part 44),
  so the ranking is not a post-hoc coincidence.
- **Not a bigger-is-better artefact of k:** ×2 on the top 16 is *worse* on
  average (0.321) and mixed per fold (0.321/0.250/0.393). The effect is specific
  to the top 8.

## What is not established

- **Size.** +7.9 points on 84 items per fold; the per-fold gains are +0.107,
  +0.048, +0.084, and the fold-1 gain is within about one standard error of the
  fold's 84-item sampling noise. The three-fold sign consistency and the
  random-head spread are the evidence, not any single fold.
- **Only digit answers.** The battery is seven synthetic digit-answer families;
  nothing here tests prose, multi-digit numbers, arithmetic with carries, or
  free generation. The metric is argmax over digit tokens.
- **One factor.** Only ×2 was tested here (Parts 36–40 swept factors for the
  pole, not for this circuit); 1.5 or 3 could be better, and the optimum may
  differ per family.
- **One checkpoint, one machine, fp32.** No claim about other models, other
  layers, or quantised inference.
- **The ppl equality is a property of the hook, not of safety.** It shows the
  intervention cannot affect earlier tokens; it says nothing about whether the
  emitted token is *right* more often for reasons other than the digit channel —
  e.g. the same heads may be used for other token classes at other positions,
  which this test does not probe.

## Reproduction

```
cd harness
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_digitcirc.py --stage run
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_digitcirc.py --stage position
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_digitcirc_check.py
```
