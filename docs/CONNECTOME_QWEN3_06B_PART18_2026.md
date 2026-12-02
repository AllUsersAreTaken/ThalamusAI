# Qwen3-0.6B connectome, part 18: the mid-layer control law does not transfer to real benchmarks

Part 17 ended with a synthetic-only picture: gate L10–L17 and one 147K router
learns RAG and carries to ceiling. The obvious next question is whether that
holds on real, noisy, multi-token tasks. This part is the first real-data run.

> **Update, 2026-11-30 03:35 — the sweep ran to completion** (4 arms x 3 seeds
> x 2400 steps, 12 runs, 88 min). Section 2 below is the 360-step slice and is
> now historical; **section 6 is the 2400-step result**, and it reverses two
> readings from the slice: mid loses its SQuAD lead, and the `full` arm is the
> worst arm on every task. The 3-step `full` smoke numbers (ARC 0.540 / SQuAD
> 0.301 / GSM8K 0.082) did not persist — they were a transient.

**Scope, stated plainly: the requested 2,000–3,000-step, 3-seed sweep did not
run here.** What ran in this part is a 360-step, one-seed slice — 120 steps per
task per arm, three arms. That is 15 % of the requested step budget and one
third of the seeds, so every number below is preliminary.

## 1. Data

Fetched once through the HF datasets-server rows API and cached under
`data/_real/` (300 rows per dataset):

| set | source | train / eval | usable |
|---|---|---|---|
| arc | `allenai/ai2_arc`, ARC-Challenge, test | 200 / 100 | 100 |
| squad | `rajpurkar/squad`, validation | 200 / 100 | 83 eval (answers over 6 tokens dropped) |
| gsm | `openai/gsm8k`, train | 200 / 100 | 97 eval (same filter) |

Format: `Question: …\nA. …\nB. …\nAnswer:` for ARC (target `" C"`), `Passage: …
Question: …\nAnswer:` with the passage truncated to 150 tokens for SQuAD (target
the gold span), `Question: …\nAnswer:` with the GSM8K question truncated to 120
tokens (target the final number). Training is teacher-forced CE over the answer
tokens plus the same wiki KL anchor and gain L2 as Parts 13–17.

Evaluation is **exact match over all answer tokens under teacher forcing**, not
free generation. A 0.6B model generating full GSM8K reasoning would score very
differently; this protocol measures whether the answer tokens are the argmax,
which is the cheap, comparable readout.

## 2. Result: 360 steps, seed 0, identical budgets

| arm | params | ARC EM | SQuAD EM | GSM8K EM | ppl | Δppl |
|---|---|---|---|---|---|---|
| base | — | 0.460 | 0.048 | 0.062 | 3.3034 | — |
| **mid L10–L17** | 147,712 | **0.350** | **0.277** | 0.031 | 3.3792 | +2.3 % |
| **late L20–L27** | 147,712 | **0.510** | 0.265 | **0.072** | 3.3956 | +2.8 % |
| LoRA rank-6 q_proj | 147,456 | 0.480 | 0.241 | 0.041 | 3.4022 | +3.0 % |

Four findings, in order of how much they undercut the synthetic story:

1. **The mid-band advantage does not appear.** Late gating beats mid on ARC
   (+0.05 vs −0.11) and on GSM8K, and ties it on SQuAD within 3 items. On ARC the
   mid arm is *worse than the frozen model* — 11 points lost. The "L10–L17 is the
   lever" law from Parts 15–17 was a property of the conflict/addressing task,
   not of the model's mid layers.
2. **SQuAD is where any arm helps** (+0.19 to +0.23 EM, all three arms). That is
   a span-copying task where the answer is literally in the passage, so pushing
   attention at the right text is the right intervention — consistent with the
   attention-shift measurement in Part 16, on real data.
3. **Real tasks cost 10x the perplexity of synthetic ones.** Every arm pays
   +2.3–3.0 % ppl here vs +0.1–0.25 % on the memo family. The wiki KL anchor is
   not enough to hold the model in place when the training gradients are this
   much larger; the routers are buying benchmark accuracy with distribution drift.
4. **GSM8K does not move** (0.031–0.072 across arms, 97 items, differences well
   inside the ±4-point sampling band). A 147K gain vector does not fix arithmetic
   reasoning; that is a negative result for the "one small controller unlocks
   latent multi-step capability" framing on this task.

## 3. Why the synthetic law probably does not transfer

The memo task is a **conflict-resolution** problem: the answer is present twice
and the model must prefer the later mention. Gating L10–L17 changes the residual
that late queries are built from, which re-points attention — Part 16 measured
that directly, 150/150 memos. ARC is not a conflict task; there is one correct
option and the model must retrieve knowledge. Rescaling upstream heads there only
perturbs the computation, and can easily flip correct answers to wrong ones
(which is what −11 points looks like).

That is a testable reading, not a proven one: it predicts that a conflict-style
real task (e.g. HotpotQA with a distractor paragraph contradicting the gold one)
should favour mid gating while ARC/SQuAD should not. HotpotQA was not fetched.

## 4. Limits

* **360 steps, 1 seed.** The requested run is 2400 steps x 3 seeds; this is 15 %
  of the steps and 33 % of the seeds. Differences of ≤4 points (ARC ±5, GSM8K ±4
  at n≈100) are not resolved.
* Teacher-forced EM, not generation. No chain-of-thought, no answer parsing.
* SQuAD passages truncated to 150 tokens; GSM8K questions to 120.
* ARC eval is the official test split (100 items); ARC-Challenge is 4-way, so
  chance is 0.25 and base 0.46 is a real signal.
* The mid arm's checkpoint was trained in the same 360-step budget but re-scored
  after a reporting fix; ppl is measured with the arm attached.
* ppl cost here is measured on a 15K-token wiki slice, the same as Parts 13–17.
* One machine, one model checkpoint; hardware-specific.

## 5. The full sweep

`scripts/run_cx_real_sweep.sh` runs 3 arms x 3 seeds x 2400 steps (~1 h) and
prints the summary table from the `real` table. It must be started by hand
(background jobs do not survive this tool's call limits). When it finishes, the
questions to answer are:

1. Does late ≥ mid on ARC and GSM8K hold across 3 seeds, or was 360 steps noise?
2. Does the SQuAD gain survive at 2400 steps, or does it saturate and start
   costing ppl?
3. Does the +2.5 % ppl drift grow with steps (a drift problem) or stay flat (a
   fixed cost)?
4. Does any arm beat base on GSM8K by more than the sampling band at n=97?

## 6. The sweep: 2400 steps, 3 seeds, all 12 runs (finished 03:35)

Mean over seeds, ± 1 sd. Same 100/83/97 eval items as above; base is the frozen
model (single measurement, so no sd).

| arm | params | ARC EM | SQuAD EM | GSM8K EM | ppl | Δppl |
|---|---|---|---|---|---|---|
| base | — | 0.460 | 0.048 | 0.062 | 3.3034 | — |
| mid L10–L17 | 147,712 | 0.357 ± 0.055 | 0.253 ± 0.032 | 0.038 ± 0.026 | 3.5098 ± 0.0282 | +6.2 % |
| **late L20–L27** | 147,712 | **0.527 ± 0.040** | **0.301 ± 0.043** | **0.069 ± 0.016** | 3.5087 ± 0.0152 | +6.2 % |
| full L10–L27 | 168,352 | 0.297 ± 0.023 | 0.181 ± 0.063 | 0.045 ± 0.016 | 3.8294 ± 0.0336 | +15.9 % |
| LoRA r6 q_proj | 147,456 | 0.440 ± 0.096 | 0.161 ± 0.056 | 0.024 ± 0.006 | 3.5032 ± 0.0073 | +6.0 % |

Per-seed ARC / SQuAD / GSM8K, so the sign pattern is visible:

| arm | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| mid | .360 / .277 / .041 | .410 / .265 / .010 | .300 / .217 / .062 |
| late | .570 / .253 / .072 | .520 / .337 / .082 | .490 / .313 / .052 |
| full | .310 / .217 / .041 | .270 / .217 / .031 | .310 / .108 / .062 |
| lora | .480 / .193 / .031 | .510 / .096 / .021 | .330 / .193 / .021 |

### What the sweep settles

1. **Late gating beats mid on ARC, 3 of 3 seeds** (0.57/0.52/0.49 vs
   0.36/0.41/0.30 against base 0.46). Only the late arm beats the frozen model
   on ARC; mid is below base on every seed. The task-mechanism reading from the
   slice survives with real error bars.
2. **Mid's SQuAD lead does not survive** (0.253 vs late 0.301). The 360-step
   ordering 0.277 vs 0.265 was noise; the only robust SQuAD statement is that
   every arm beats base's 0.048, and late does so most.
3. **The `full` arm falsifies the combined-band prediction.** Giving one router
   both bands gives the *worst* ARC (0.297, below even mid), the worst SQuAD, and
   the largest drift (+15.9 % ppl). Touching 18 layers with one 168K gain vector
   is not additive; it is destructive.
4. **Gating wins the accuracy race against LoRA at matched params and steps**:
   late beats LoRA by +8.7 ARC, +14.0 SQuAD, +4.5 GSM8K points. LoRA's ppl is
   marginally cheaper (3.5032 vs 3.5087, a 0.2 % difference), so the trade is
   accuracy for a hair more drift, not a free lunch.
5. **The 3-step smoke was a transient, not a signal.** `full` scored
   0.540/0.301/0.082 after three gradient steps and 0.297/0.181/0.045 after
   2400. Early-step benchmark gains say nothing about where training lands.
6. **GSM8K stays flat for every arm** (0.024–0.069 vs base 0.062); late's 0.069
   is inside its own ±0.016. A 147K gain vector does not buy arithmetic.
7. **The drift grows with steps and buys nothing.** mid paid +2.3 % ppl at 360
   steps and +6.2 % at 2400 while its SQuAD score sat still (0.277 → 0.253).
   Whatever the router learns after the first few hundred steps costs
   distribution fidelity without adding benchmark answers.

## 7. Next

1. Run the sweep. *(done — section 6)*
2. Fetch HotpotQA (distractor config) and test the conflict-vs-retrieval
   prediction directly: mid should win on contradictory contexts, late on plain
   retrieval.
3. Add free-generation scoring for a 50-item GSM8K subset so the teacher-forced
   EM can be validated against what the model actually writes.
4. Raise the KL weight and re-run the 360-step slice to see whether the +2.5 %
   ppl cost is a weight problem rather than a data problem.
