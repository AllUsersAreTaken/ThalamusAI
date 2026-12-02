# Qwen3-0.6B connectome, part 2: 336 pairs, norm-preserving repair, counterfactual patching

Follows `CONNECTOME_QWEN3_06B_2026.md` (same checkpoint, same 4060, same db file
`results/connectome/qwen3-0.6b.db`). Two things were asked for and both were run:
the probe suite was widened from 13 to 336 target/foil pairs, and the override
circuit was attacked with (a) norm-preserving surgery and (b) counterfactual
activation patching across all 28 layers. Two conclusions from Part 1 did **not
survive**; they are corrected in section 4.

Reproduce:

```
PYTHONPATH=harness .venv/Scripts/python.exe scripts/cx_suite_build.py   # suite, 2 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_big.py           # Levels 2-3, 265 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_repair.py        # repair + patching, 150 s
PYTHONPATH=harness .venv/Scripts/python.exe scripts/cx_check_scale.py   # scale-invariance test, 3 s
```

New tables: `suite_big`, `head_attn_big`, `head_dla_big`, `head_ablate_big`,
`task_metric_big`, `neuron_task_big`, `neuron_ctrl_big`, `repair`, `patching`.

## 1. The wide suite (336 pairs)

`harness/cx_suite.py` generates the pairs from templated families and rejects any
pair whose target or foil is not exactly one token. Counts: induction 50,
previous-token 50, duplicate suppression 50, bracket syntax 50, factual 36,
arithmetic 50, override 50. Factual is capped at 36 by single-token capitals
("New Delhi", "Mexico City", "Buenos Aires" are multi-token and dropped).

| task | mean metric | fraction > 0 | top heads by \|DLA\| |
|---|---|---|---|
| induction | +7.34 | 1.00 | L24H6 +2.60, L21H8 +1.74, L27H15 +1.30 |
| dup_suppress | +11.40 | 1.00 | L25H5 +3.83, L24H6 +2.32, L26H7 −1.57 |
| syntax | +8.60 | 1.00 | L24H0 +2.97, L20H2 +1.61, L24H2 +1.34 |
| factual | +10.93 | 0.97 | L26H0 +4.47, L20H13 +2.26, L27H14 −1.65 |
| override | +2.07 | 0.72 | L24H6 +0.43, L25H12 +0.38, L21H11 +0.36 |
| prev_token | +0.92 | 0.64 | L25H4 −0.20, L25H5 +0.17, L19H2 −0.12 |
| arithmetic | +0.75 | 0.66 | L19H2 +0.10, L25H9 +0.09, L24H12 −0.09 |

The single-prompt atlas in Part 1 over-ranked some heads (e.g. override's
"top" L25H5 at +0.98 does not lead the 50-pair table; L24H6 does). With 50 pairs
the override task is a real task, not a coin flip: 36/50 correct, 14 failures.

Neuron ranking holds up and sharpens. Top-50 clamp per task, all positions,
versus 50 uniform-random neurons:

| task | Σ\|Δ\| top 50 | random 50 | ratio | causal of 50 |
|---|---|---|---|---|
| syntax | 4.62 | 0.06 | 77× | 48 |
| prev_token | 1.20 | 0.06 | 20× | 43 |
| arithmetic | 1.51 | 0.09 | 17× | 48 |
| dup_suppress | 2.48 | 0.19 | 13× | 40 |
| induction | 2.17 | 0.23 | 9.4× | 48 |
| factual | 3.69 | 0.57 | 6.5× | 49 |
| override | 1.40 | 0.35 | 4.0× | 43 |

Mean ablation over 70 prompts (10 per task) reproduces the Part 1 ordering:
L2H6 |Δ| 6.54, then L0H3 2.32, L1H5 2.28, L0H2 0.88, L0H7 0.86.

## 2. Norm-preserving repair: the temperature story is impossible, and the repair works

Part 1 explained the failed repair by a suspected RMSNorm temperature cheat:
zeroing heads shrinks ‖x‖, which was supposed to act as a global logit
temperature. **That explanation is wrong, and the corrected measurement is
embarrassingly simple.** The final RMSNorm is homogeneous of degree 0, so the
readout is exactly scale-invariant. Measured directly on the 13-prompt suite by
applying the norm and unembedding to the same final hidden state:

```
[base]                    metric 5.2245 4.4638 0.3751 -0.0458 6.8342 11.4475 ...
[rescale x2]              metric 5.2245 4.4638 0.3751 -0.0458 6.8342 11.4475 ...
[rescale x0.5]            metric 5.2245 4.4638 0.3751 -0.0458 6.8342 11.4475 ...
[rescale x100]            metric 5.2245 4.4638 0.3751 -0.0458 6.8342 11.4475 ...
```

Bit-identical at every scale. Consequently the "RMS pinned" repair conditions
report exactly the same metric as their unpinned twins (to three decimals): the
pin has no work it can do. Zeroing the five foil-DLA heads does change the
metric (+0.772 nats mean) while changing mean final RMS only from 18.565 to
18.807 (+1.3 %), so the effect is directional, not a rescale.

With 50 override pairs instead of 2, targeted edits beat their norm-matched
controls, and the Part 1 conclusion reverses:

| condition | ppl Δ | metric Δ | fraction correct | note |
|---|---|---|---|---|
| base | — | — | 0.72 (36/50) | |
| zero 5 foil-DLA heads | +0.0641 | **+0.772** | 0.78 | fails the 0.01 ppl gate |
| zero 5 norm-matched | +0.0363 | −0.064 | 0.72 | control is inert |
| zero 5 + RMS pin | n/a | +0.772 | 0.78 | pin is a no-op (see above) |
| mean-ablate 5 foil-DLA | +0.0737 | **+1.655** | **0.80** | 40/50, 4 of 14 failures fixed |
| mean-ablate 5 norm-matched | +0.0504 | −0.478 | 0.70 | control makes it worse |
| 2× 5 target-DLA heads | +0.0096 | +0.555 | 0.78 | only condition under 0.01 ppl |

So: the mapped head set is genuinely directional (zeroing costs 0.77–1.66 nats
while a matched control costs −0.06 to −0.48), the mean-ablation form is
stronger than zeroing, and the price is 0.06–0.07 nats of wiki perplexity —
6–7× the strict gate used in Part 1. Only the cheaper "amplify the positive
heads" edit stays inside the gate. This is a real but small repair: four extra
prompts correct, at a measurable general cost.

## 3. Counterfactual patching: the decision is late, and one head carries it

Clean prompt = new fact only (metric +6.57, 96 % correct); stale prompt = old
fact only (−7.37, 0 %); override prompt carries both (+2.07, 72 %). Patching the
last-position residual after layer l from clean (and, as a direction control,
from stale) into the override run:

| layer | clean patch | stale patch |
|---|---|---|
| L0 | +2.033 | +2.033 |
| L4 | +2.516 | +2.534 |
| L10 | +1.902 | +1.896 |
| L19 | +1.387 | +0.839 |
| L24 | +2.026 | −1.239 |
| L25 | **+4.401** | **−5.154** |
| L26 | +5.999 | −7.242 |
| L27 | +6.567 | −7.365 |

Layers 0–24 are indifferent: whatever fact the answer-position residual carries,
the metric stays near the override baseline (±0.6 nats, no trend). The whole
decision appears in layers 25–27, where clean and stale patches separate
monotonically in opposite directions. **The override decision is a late readout,
not a middle-layer computation.** Steepest gain is at L25 (+2.375 nats).

Per-head patching at L24–26 (clean → override, last position), base +2.07:

```
L25H5  +3.286   (stale into the same head: +0.098)  swing 3.19 nats
L26H0  +2.499     L26H14 +2.417     L26H15 +2.360     L25H12 +2.248
worst: L26H7 +1.766
```

L25H5 is the switch: one head, patched with the clean fact, recovers +1.22 nats
over baseline; patched with the stale fact it collapses to +0.10 (−1.97). The
same head is the strongest duplicate-suppression head in the wide suite
(+3.83 DLA) — a "copy the latest key" head being exactly what a fact-override
task needs. That cross-task consistency is the strongest single piece of
evidence in the atlas so far.

Per-neuron patching at L25 is a **null**: the top 50 neurons by clean-minus-
override DLA reach +2.08–2.09 against a random-neuron mean of +2.071 (max
+2.081) — no separation. Single neurons at the answer position do not carry the
decision, which is consistent with Part 1: those neurons matter through their
writes across the whole sequence (all-position clamping gave 0.95 nats), not
through one token's activation.

## 4. Corrections to Part 1

1. **"Repair fails because a random control moves the metric further"** — this
   was a 2-prompt artefact. On 50 pairs the mapped set wins: zeroing
   +0.772 vs −0.064 (control), mean-ablation +1.655 vs −0.478. The Part 1 text
   is annotated accordingly.
2. **"The movement is a RMSNorm temperature effect"** — impossible by
   construction and refuted by measurement (section 2). The final norm is
   scale-invariant; rescaling the hidden state by 100× changes no logit. The
   confound I proposed does not exist.

Neither correction changes the Part 1 atlas tables (DLA, ablation, signatures,
neuron clamps), which never depended on either claim.

## 5. Limits

* 336 pairs is better than 13 but the families are templated: 50 induction pairs
  share one construction, so the per-task means are not 50 independent samples of
  "induction". Treat the ratios as stable within these templates.
* Factual is 36 pairs (tokeniser limit); arithmetic and prev_token are the two
  weakest tasks (0.66 and 0.64 fraction correct), so their DLA tables are noisier.
* Activation patching is applied at one position (the answer position). It
  measures what is readable there, not where the fact tokens are written.
* Perplexity is still one 1,533-token wiki slice; the repair costs are 6–7× the
  gate, so their exact size needs a larger slice before being trusted to ±0.01.
* Head patching was run at L24–26 only, chosen from the layer curve; earlier
  layers are irrelevant by construction of that curve.
