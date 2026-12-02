# Part 41 — The keep-out mask does not cut collateral on a real edit

Parts 39–40 measured that the axis 0/1/3 poles cost 1.5–4.5 nats more held-out
perplexity than layer-matched heads, and axis 2's poles do not. That is an atlas
statement. The engineering claim it implies is testable in one run: if a real
edit avoids those heads, its collateral should be lower.

This part runs that test on the project's own edit benchmark. **It fails.** The
keep-out mask bought no measurable collateral reduction, on either readout.

Harness: `harness/cx_keepout.py`. Tables: `keepout_arms`, `keepout_heads`,
`keepout_fam`, `keepout_base`. The trainer, the `Edit` class and every evaluator
are imported unchanged from `cx_surgft.py`, so the only difference between arms
is which heads move.

## Method

The edit is `cx_surgft.py`'s real one: an 8-head `o_proj` additive edit
(zero-initialised, 1,048,576 trainable parameters), AdamW at 3e-3, batch 4, 2
epochs (76 steps), trained on 150 RAG override memos (seed 1234) and scored on
150 held-out memos (seed 1235), plus the 12-family behaviour battery and wiki
perplexity (15,360 tokens, 512-token chunks; this is the harness's own ppl scale,
base 3.3034, not the 4096-token scale of Parts 37–40).

Three head-selection policies, all 8 heads, all in layers 19–27:

- **keepout** — draw 8 heads excluding every one of the axis 0/1/3 pole heads
  (six poles × 24 = 71 unique heads after overlap), 3 draws;
- **layer** — the *same 8 layers* as the matched keepout draw, any head in them
  including keep-out heads, 3 draws. This is the control;
- **keepin** — draw 8 heads from inside the keep-out set, 3 draws. The positive
  prediction: if these heads are the expensive ones, editing them should cost
  more.

Head choice is random within the policy, so the only systematic difference is
the exclusion rule.

## Table 1 — every arm

Base: EM 0.193, gap accuracy 0.393, ppl 3.3034. `Δfam` is the mean absolute
change in the 12 families' answer margins against the untrained model.

| arm | draw | EM | gap acc | ppl | Δ ppl % | mean \|Δfam\| |
|---|---|---|---|---|---|---|
| keepin | 1 | 0.987 | 0.993 | 3.4807 | +5.37% | 1.207 |
| keepin | 2 | 0.993 | 0.993 | 3.3920 | +2.68% | 0.790 |
| keepin | 3 | 0.807 | 0.807 | 3.3668 | +1.92% | 1.029 |
| keepout | 1 | 0.980 | 0.980 | 3.4136 | +3.34% | 0.560 |
| keepout | 2 | 0.893 | 0.893 | 3.4343 | +3.96% | 1.103 |
| keepout | 3 | 0.960 | 0.967 | 3.5160 | +6.44% | 0.965 |
| layer | 1 | 0.987 | 0.987 | 3.3989 | +2.89% | 0.934 |
| layer | 2 | 0.987 | 0.987 | 3.4428 | +4.22% | 0.733 |
| layer | 3 | 0.913 | 0.913 | 3.3986 | +2.88% | 0.596 |

## Table 2 — policy means

| policy | EM | gap acc | ppl | Δ ppl % | ppl sd | mean \|Δfam\| |
|---|---|---|---|---|---|---|
| keepin | 0.929 | 0.931 | 3.4132 | +3.32% | 0.0488 | 1.008 |
| keepout | 0.944 | 0.947 | 3.4546 | +4.58% | 0.0442 | 0.876 |
| layer | 0.962 | 0.962 | 3.4135 | +3.33% | 0.0208 | 0.754 |

**No benefit, and the sign is against the prediction.** Avoiding the keep-out
heads gives +4.58 % ppl and 0.944 EM; the layer-matched control gives +3.33 %
and 0.962. The difference is +0.041 ppl (t ≈ 1.5 with 3 draws per arm, not
significant) and −0.018 EM, i.e. if anything the keep-out arm is *worse* on both
readouts. Draw by draw, keep-out beats its matched layer draw on ppl once in
three (d2: 3.4343 vs 3.4428).

**Editing the keep-out heads directly is not expensive either.** keepin's ppl
(3.4132) equals layer's to 4 decimals, and two of its three draws reach the best
task accuracy in the whole table (0.987/0.993 EM) — so Part 39–40's "these heads
are the expensive ones" does not survive the transfer to a fine-tuning edit. Its
mean family shift is the largest (1.008 vs 0.754), but with n=3 and a task that
saturates there is no basis to call that a reliable cost.

## Table 3 — the control is real

Keep-out heads present in each arm's set, out of 8.

| arm | draw | keep-out heads |
|---|---|---|
| keepin | 1 | 8 |
| keepin | 2 | 8 |
| keepin | 3 | 8 |
| keepout | 1 | 0 |
| keepout | 2 | 0 |
| keepout | 3 | 0 |
| layer | 1 | 3 |
| layer | 2 | 3 |
| layer | 3 | 5 |

The layer control does contain keep-out heads, as intended, so the comparison is
not "avoid vs avoid" — but it contains **3, 3 and 5 of 8**, because the 66
keep-out heads inside L19–27 occupy 46 % of the 144 in-band slots. The
two policies therefore differ by roughly three to four heads per draw, not by
eight, which dilutes the contrast this test is built on. That dilution is a real
limitation of the run, not a detail: a cleaner test would compare against an
arm that *matches the keep-out count* as well as the layers, and no such arm
exists here.

## Why it fails, stated as hypotheses not results

1. **Wrong intervention shape.** Parts 39–40 measured ×2 *gain* on 24 heads at
   once. This edit trains 8 heads' full 128-dim slices for 76 steps. The
   collateral of an edit is plausibly set by how far the trained direction moves
   the residual stream, not by which heads carry the probe contrasts.
2. **Wrong task.** The edit is RAG override; the keep-out poles are
   pronoun/tense/negation/series/letter contrasts. The edit never competes with
   the keep-out heads for the same behaviour, so there is nothing for the mask to
   protect.
3. **Little room to differentiate.** Every arm reaches 0.89–0.99 EM and the ppl
   spread across all nine runs (3.37–3.52, 1.9–6.4 %) is comparable to the
   spread between draws of one policy. The experiment may simply be underpowered
   at this edit size.

## What this changes for the plan

- **The keep-out mask is not yet an engineering tool.** On the one real edit
  benchmark this project has, it neither cut collateral nor preserved more of the
  task, and its complement (editing keep-out heads) was not worse. Parts 39–40
  remain valid as atlas measurements; they do not transfer to this edit.
- **The next test must use a task that collides with the keep-out contrasts.**
  Train the same 8-head edit on a keep-out family (e.g. `tense` or `series`
  continuation) and measure collateral on the *opposite* families of the same
  axis. That is the only design in which "avoid the expensive heads" can pay,
  and it is not run here.
- **Do not quote Parts 39–40 as patch guidance** until such a test exists. The
  cheap-layer result (axis 2 heads interchangeable with their band) is the one
  that survived, and it says the band, not the pole, is the useful unit.

## Not checked

- One task (`override`), one edit size (8 heads), one learning rate, 76 steps,
  150 train / 150 held. No larger edit, no higher LR, no LoRA arm here (the
  existing `surgft` table has those baselines at the same task and they sit in
  the same 3.40–3.50 ppl range).
- 3 draws per policy. The keep-out vs layer difference is inside noise; that is
  the finding, not a trend to be refined.
- Family collateral is the margin shift against `surgft_base_fam`, not per-family
  accuracy, and the `override` family shift is dominated by the task the edit is
  trained on.
- ppl is measured on 15,360 tokens with 512-token chunks, so magnitudes are not
  comparable to Parts 37–40's 4096-token numbers (3.30 vs 34.2).
- One machine, fp32, one checkpoint. Nothing here is a statement about other
  models or other edits.

## Reproduction

```
cd harness
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_keepout.py --stage heads
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_keepout.py --smoke --arms keepout,layer --draws 1
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_keepout.py --arms keepout,layer,keepin --draws 3
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_keepout.py --stage report
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_keepout_check.py
```
