# Qwen3-0.6B connectome, part 19: exclusivity is a selector, not a composition operator

Part 18 ended with two arms that each work and one that does not: `mid` (gate
L10–L17) and `late` (gate L20–L27) both reach 2400 steps at +6.2 % ppl, and
`full` — one router over both bands at once — pays **+15.9 %** ppl for the worst
accuracy of the four. The reading was that the two band edits compound
multiplicatively instead of composing.

This part tests the obvious repair, and then tests the other thing teacher-forced
scoring could never see. Two questions, both answered with real runs:

1. **Does a 2-way switch fix `full`?** Give each band its own 128 log-gains, add a
   single per-prompt scalar that picks exactly one band, and never run both. Same
   data, same steps, same seeds, same eval split.
2. **What does g(x) do while the model is writing?** Run the routers inside greedy
   decoding, token by token, and compare the text that comes out.

Both answers are negative in an informative way. The switch removes the ppl
damage by collapsing onto `late` for every prompt; live gating improves
first-token accuracy and simultaneously manufactures decoding loops.

## 1. The switch, exactly

`harness/cx_switch.py`, arm `switch` (164,353 parameters).

| piece | value |
|---|---|
| tap | mean of L6–L9, as in Parts 13–18 |
| mid router | `1024 → 128 → 128` log-gains, L10–L17 (8 layers × 16 heads) |
| late router | `1024 → 128 → 128` log-gains, L20–L27 |
| switch | `128 → 1` logit from the **causal running mean** of the tap features |
| routing | `beta = sigmoid(s)`; training samples `b ~ Bernoulli(beta)` with a straight-through gradient, eval thresholds `b = 1[beta > 0.5]` |
| gains | `exp(b * a_mid)` on the mid band, `exp((1 - b) * a_late)` on the late band |
| dead band | exactly `exp(0) = 1`, i.e. the frozen model |
| identity at step 0 | `max|Δlogit| = 0.000e+00` on ARC / SQuAD / GSM prompts |
| generation | `freeze_beta`: the decision taken at the last prompt token is pinned for the whole decode, so a prompt cannot flicker between bands |

The causal running mean matters: at position *t* the switch sees only tokens ≤ *t*,
so the same module can be used during decoding, where at the last prompt position
it equals the prompt mean. Everything else is the Part 18 protocol unchanged
(`harness/cx_real.py`: teacher-forced answer-token CE + KL to the frozen model on a
128-token wiki slice + L2, tasks alternating every step, 2400 steps, `--fresh`).

Run: `bash scripts/run_cx_switch_sweep.sh` — 3 seeds × 2400 steps, 10:23:10 →
10:47:52 (24.7 min, ~8.2 min per run), checkpoints
`results/connectome/thal2_real_switch_{0,1,2}.pt`.

## 2. Result A: the switch fixes ppl by giving up on composition

2400 steps, 3 seeds, same eval items as Part 18 (ARC 100, SQuAD 83, GSM8K 97),
teacher-forced exact match. Part 18 rows repeated for comparison.

| arm | params | ARC EM | SQuAD EM | GSM8K EM | ppl | Δppl |
|---|---|---|---|---|---|---|
| base | — | 0.460 | 0.048 | 0.062 | 3.3034 | — |
| mid L10–L17 | 147,712 | 0.357 ± .055 | 0.253 ± .032 | 0.038 ± .026 | 3.5098 | +6.2 % |
| **late L20–L27** | 147,712 | **0.527 ± .040** | **0.301 ± .043** | 0.069 ± .016 | 3.5087 | +6.2 % |
| full L10–L27 | 168,352 | 0.297 ± .023 | 0.181 ± .063 | 0.045 ± .016 | 3.8294 | +15.9 % |
| **switch (exclusive)** | **164,353** | **0.493 ± .046** | 0.145 ± .025 | **0.086 ± .016** | **3.4871 ± .0171** | **+5.6 %** |

Per seed, and where the switch actually sent each prompt (`frac_mid` = fraction of
eval items whose prompt-mean beta exceeded 0.5):

| seed | ARC | SQuAD | GSM8K | ppl | frac_mid ARC / SQuAD / GSM | mean beta ARC / SQuAD / GSM |
|---|---|---|---|---|---|---|
| 0 | 0.520 | 0.169 | 0.103 | 3.5006 | 0.00 / 0.00 / 0.00 | 0.108 / 0.410 / 0.158 |
| 1 | 0.440 | 0.120 | 0.082 | 3.4678 | 0.00 / 0.00 / 0.00 | 0.032 / 0.129 / 0.072 |
| 2 | 0.520 | 0.145 | 0.072 | 3.4930 | 0.01 / **0.771** / 0.00 | 0.287 / **0.601** / 0.245 |

Four findings:

1. **The ppl blow-up was caused by simultaneity, and exclusivity removes it.**
   `full` +15.9 % → `switch` +5.6 ± 1.7 %, i.e. the same drift band as `mid` and
   `late` (+6.2 %). Between the two mechanisms this is the cheap one to check and
   it is confirmed: it was the co-firing, not the parameter count (164K vs 168K).
2. **But it removes it by not composing at all.** In 8 of 9 seed × task cells at
   most 1 % of items route mid (mean beta 0.03–0.41). Only seed 2 on SQuAD routes
   mid, for 77 % of items. The arm is therefore best
   described as *late with a selection tax*, not as mid + late in one model.
3. **The tax is visible on SQuAD.** Switch 0.145 vs late 0.301 (−0.156, ≈ 13
   items), against a seed sd of 0.025. With Bernoulli routing the late band only
   receives gradient on the steps where it is sampled, so a 2400-step switch run is
   a late run with fewer effective steps on every prompt. This is a plausible
   mechanism, not a measured one — the per-band gradient count was not tracked.
4. **GSM8K moves the other way** (0.086 vs late 0.069) and ARC is within sd
   (0.493 vs 0.527). Given one SQuAD-sized deficit against two tiny surpluses and
   n ≈ 100, the honest summary is: the switch is at best tied with `late` and at
   worst 13 SQuAD items behind, with a clearly better ppl.

So the answer to question 1 is: **exclusivity works as a safety interlock and
fails as a composition operator.** The model never chooses mid when late is
available, which is exactly what Part 18's accuracy table predicts (late ≥ mid on
ARC 3/3 seeds) — the router learned the same thing the benchmark says, which is
why it looks like a selector rather than a controller.

## 3. Result B: live token-by-token gating during generation

`harness/cx_live.py` — greedy, no sampling, 16 new tokens from the same eval
prompts, router hooks active, seed-0 checkpoints for every arm. Per step it
records entropy, mean |log g| over gated heads, per-band means, the four named
loci (L24H1, L25H5, L26H0, L27H15) and beta. Answers are scored three ways:
`prefix` (the generated ids *begin* with the gold answer tokens), `contain` (the
gold string appears anywhere in the 16 tokens), and collapse statistics.

### 3.1 SQuAD, n = 83

| arm | prefix | contain | entropy | rep4 | loop | max run | EOS | mean gen |
|---|---|---|---|---|---|---|---|---|
| base | 0.048 (4/83) | **0.446** (37) | 1.44 | 0.011 | 0.133 | 1.1 | 0 | 16.0 |
| mid | **0.277** (23) | 0.301 (25) | 1.13 | 0.086 | 0.120 | 1.8 | 39 | 11.2 |
| late | 0.253 (21) | 0.361 (30) | **0.83** | 0.440 | **0.639** | 2.2 | 0 | 16.0 |
| full | 0.217 (18) | 0.241 (20) | 1.68 | 0.199 | 0.361 | 2.4 | 0 | 16.0 |
| switch | 0.181 (15) | 0.349 (29) | 1.52 | 0.135 | 0.145 | 1.4 | 0 | 16.0 |

Paired against base (McNemar exact, per item):

| arm | prefix | p | contain | p |
|---|---|---|---|---|
| mid | 4 → 23 (+22 −3) | 1.6e−4 | 37 → 25 (+6 −18) | 0.023 |
| late | 4 → 21 (+18 −1) | 7.6e−5 | 37 → 30 (+6 −13) | 0.17 |
| full | 4 → 18 (+18 −4) | 4.3e−3 | 37 → 20 (+5 −22) | 1.5e−3 |
| switch | 4 → 15 (+11 −0) | 9.8e−4 | 37 → 29 (+8 −16) | 0.15 |

### 3.2 GSM8K, n = 97

| arm | prefix | contain | entropy | rep4 | loop | max run |
|---|---|---|---|---|---|---|
| base | 0.062 (6/97) | 0.124 (12) | 1.50 | 0.030 | 0.021 | 1.4 |
| mid | 0.041 (4) | 0.062 (6) | 1.36 | 0.021 | 0.052 | 1.8 |
| late | 0.072 (7) | 0.082 (8) | 1.24 | 0.361 | 0.763 | 6.3 |
| full | 0.041 (4) | 0.082 (8) | **1.04** | **0.689** | **0.948** | **12.8** |
| switch | **0.103** (10) | 0.124 (12) | 1.30 | 0.382 | 0.361 | 3.4 |

No paired GSM8K difference reaches significance (best: switch 6 → 10, +8 −4,
p = 0.39; late 6 → 7, p = 1.0). The collapse column, however, separates cleanly.

### 3.3 What the live trace shows

* **The routers run near the clamp.** Mean |log g| over the prompt is 1.05 (mid),
  0.88 (late), 0.95 (full) against a hard bound of 1.2 — average gains of
  2.4–2.9× per head, not the 1.2–1.5× the synthetic runs learned. The switch reads
  0.48 only because half of its 256 gates are exactly zero; its live band is ≈0.96.
* **Gains inflate while decoding.** Prompt → decode mean |log g|: late 0.897 →
  1.020 on GSM8K (+14 %), 0.877 → 0.935 on SQuAD; full 0.949 → 1.001; mid
  1.039 → 1.053; switch 0.484 → 0.528. The produced tokens are further from the
  trained distribution, the router pushes harder, and the push is what the clamp
  is there to bound.
* **Collapse is a property of the band, not the gain magnitude.** `mid` has the
  *largest* gains and the *least* looping on GSM8K (0.052, max run 1.8) — but it
  also emits EOS on 47 % of SQuAD items, so its repetition statistics are computed
  over shorter strings (11.2 tokens vs 16.0) and the comparison is not free.
  `late` (0.763) and `full` (0.948) loop on most GSM8K prompts; `full` produced
  literal runs like `100000000000000` (max run 12.8 of 16 tokens). The frozen
  model never does this (0.021, max run 1.4).
* **"Contain" is the wrong target and it moves backwards.** Every arm improves
  answer-prefix enormously (SQuAD 4/83 → 15–23/83) while *reducing* how often the
  gold string appears somewhere in the 16 tokens (37 → 20–30). The base model
  rambles through passage text and hits the answer by accident; gated arms answer
  first and then stop or repeat. These are different behaviours, and the loose
  metric scores the accidental one higher.
* **No GSM8K gain survives generation.** Teacher forcing said switch 0.103 vs
  base 0.062 EM; greedy decoding over 16 tokens says 10/97 vs 6/97, p = 0.39.
  Whatever the routers learn about arithmetic is not enough to change what the
  model writes in one line.

### 3.4 Where the collapse comes from: gate once, then stop

`cx_live.py --gate-mode` (Part 19c, zero retraining, the same seed-0 `late`
checkpoint, the same 16-token greedy decodes) re-runs the decode under three gate
modes:

| mode | what g does |
|---|---|
| `live` | recomputed from every produced token (sections 3.1–3.2) |
| `first` | gated on the prompt and token 0, then g = 1.0 for tokens 1–15 |
| `off` | g = 1.0 everywhere (identity) |

`off` is the check that the manipulation is really identity: `late`/`off`
reproduces the frozen model **token for token** (83/83 SQuAD, 97/97 GSM8K), and
the frozen model re-decoded through this harness matches the Part 19 `base` rows
on all 180 items. Six decodes, 4.6 min total.

| task | mode | loop | rep4 | max run | prefix | contain | mean \|log g\| at token 0 |
|---|---|---|---|---|---|---|---|
| SQuAD | base / `off` | 11/83 | 0.011 | 1.1 | 4/83 | 37/83 | — |
| SQuAD | `late` `live` | 53/83 | 0.440 | 2.2 | 21/83 | 30/83 | 0.877 → 0.935 |
| SQuAD | `late` `first` | **5/83** | 0.024 | 1.1 | **22/83** | 28/83 | 1.186 |
| GSM8K | base / `off` | 2/97 | 0.030 | 1.4 | 6/97 | 12/97 | — |
| GSM8K | `late` `live` | 74/97 | 0.361 | 6.3 | 7/97 | 8/97 | 0.897 → 1.020 |
| GSM8K | `late` `first` | **1/97** | 0.039 | 1.6 | 6/97 | 10/97 | 1.196 |

* **The 76 % collapse is post-token-0 gain feedback, not the `late` weights.**
  Turning the gate off after token 0 removes 73 of 74 GSM8K loops (74/97 → 1/97,
  frozen model 2/97) and 48 of 53 on SQuAD (53/83 → 5/83, below base's 11/83,
  p = 0.18 n.s.). The gated weights still wrote every prompt representation; what
  they no longer do is re-read the model's own output.
* **The prefix gain does not need the feedback.** `late`/`first` keeps SQuAD
  answer-prefix at 22/83 (live 21/83, base 4/83; +19 −1, p = 4.0e−5) while never
  applying gain to a token it produced. Whatever buys SQuAD's first answer lives
  in the gated prompt readout and first token; the per-token recurrence adds only
  collapse.
* **It is not saturation of a large gain.** In `first` mode the prompt gain sits
  at the clamp (mean \|log g\| 1.186 and 1.196 against 1.2) and nothing loops. The
  loops appear when that same magnitude is re-applied to the model's own output.
* **The gate outlives its own switch-off through the cache.** The prompt's keys
  and values were written through the gated `o_proj`, so `first` is not "base with
  a different first token". On GSM8K the first token is base's in 96/97 items yet
  79/97 continuations diverge from base (18/97 sequences identical); on SQuAD the
  first token itself changes in 75/83. Prompt-side gain changes what is said, not
  whether the decode loops.

Caveat: `first` still gates every prompt position. It isolates *post-answer gain
feedback*, not "gating the prompt is free" — the SQuAD `contain` deficit survives
(28/83 vs base 37/83).

## 4. Result C: inside ` thinking`

`Qwen3-0.6B` is the **base** checkpoint, not Instruct, so it was never trained to
reason in a scratchpad. Wrapped in its own chat template it does anyway: greedy
decoding starts ` thinking\nOkay, let's see. Archibald eats apples over different
weeks…` and continues in coherent prose. That is an observation about this
checkpoint, not a reasoning capability.

Run with `--template --max-new 96`, n = 8 GSM8K prompts:

| arm | first tokens emitted | entropy | rep4 | max run | contain (8) |
|---|---|---|---|---|---|
| base | ` thinking\nOkay, let's see. Archibald eats…` | 0.19 | 0.026 | 1.2 | 1/8 |
| mid | ` thinking\nOkay, let's see. I need to figure…` | 0.24 | 0.075 | 1.1 | 1/8 |
| late | **`olo\n`**`Okay, let me try to figure…` | 3.15 | 0.488 | 12.8 | 1/8 |
| switch | **`ئ\nink\n`**`Okay, let me try to figure…` | 2.57 | 0.234 | 1.8 | 2/8 |

The measurable effect is at the *opening*: `late` and `switch` destroy the format
opener (the first one or two tokens are junk before the model recovers into
coherent prose), while base and mid keep ` thinking`. At 96 tokens no arm reaches a
final answer, so nothing here is an accuracy result; it is a demonstration that
the same readout that fixes SQuAD's first answer token can corrupt the first token
of a chat-formatted trace.

## 5. What this settles

* **`full`'s +15.9 % ppl was co-firing, not capacity.** Removing simultaneity
  restores +5.6 ± 1.7 % at 164K params. That is a clean causal attribution of a
  Part 18 number.
* **Exclusivity does not compose the specialists.** The router picks `late` and
  keeps picking it; the SQuAD deficit (−0.156 vs late) is the price of the
  selection machinery, and no cell shows mid being chosen where mid is better.
* **Live gating does not suppress decoding collapse; at these gains it causes it.**
  `full` loops on 95 % of GSM8K prompts and `late` on 76 %, while the frozen model
  loops on 2 %. The gain vector that raises first-answer-token accuracy is the
  same object that makes the decode degenerate afterwards.
* **Teacher-forced EM ranks arms but hides the failure mode entirely.** Part 18's
  table has no column for "writes the right number then repeats it forever"; that
  is what the arms actually do.
* **The collapse is decode-time feedback, and only that.** Gating the prompt and
  token 0 and then holding g = 1.0 takes GSM8K from 74/97 loops to 1/97 while the
  SQuAD prefix gain survives intact, so the Part 19 damage and the Part 19 benefit
  are separable interventions on the same checkpoint.
* **The deployment form is `--gate-mode first`, with a measured ledger.** Run the
  router over the prefill, then disable it: the gated keys and values persist, so
  the prompt-side steer survives without the router ever scoring a generated
  token, and the decode loop is the frozen model's. The ledger is SQuAD
  answer-prefix 22/83 (base 4/83, p = 4e−5) *and* SQuAD `contain` 28/83 against
  base's 37/83, GSM8K prefix 6/97 and contain 10/97 against base's 6/97 and 12/97,
  loops at 1/97 and 5/83. It removes the failure mode; it does not turn the router
  into a win on every metric, and the router still runs over the prompt.

## 6. Limits

* **Switch: 3 seeds; decode: seed 0 only.** The live table is one checkpoint per
  arm, so the arm ordering there is not a seed-averaged claim.
* **16-token cap.** Generations are truncated; base never emits EOS in 16 tokens
  on GSM8K or SQuAD, and `late`/`full` never emit it at all, so "mean gen tokens"
  is 16.0 by construction for four of five arms. Only `mid` terminates (39/83 on
  SQuAD), and that makes its repetition numbers incomparable in a strict sense.
* **`contain` is a loose metric** that rewards rambling; `prefix` requires the
  first decoded tokens to be the gold tokens and is strict in the other direction.
  Neither is an answer-extraction pipeline. No numeric parser was applied.
* **The 96-token thinking probe is 8 prompts** and measures the opening tokens
  only. The base model's ` thinking` behaviour is a curiosity of this checkpoint,
  not a reasoning measurement.
* **No generation-side training.** All routers were trained teacher-forced; the
  decode experiment measures deployment of those routers, not a router trained on
  its own rollouts.
* **`first` mode is not a clean ablation of prompt gating.** It gates all prompt
  positions and leaves their gated keys/values in the cache; it only removes gain
  from the produced tokens. "Gating the prompt costs nothing" is not established.
* **`first`, `off`, `live` are seed 0, one checkpoint, greedy, 16 tokens**, like
  the rest of section 3. Only the sign of the effect (loops vanish) is robust at
  this n; the exact 1/97 vs 2/97 difference is not.
* **Gradient accounting for the switch is inferred.** The claim that Bernoulli
  routing halves the late band's effective steps was not instrumented; only the
  accuracy deficit is measured.
* One machine (RTX 4060 8 GB), one checkpoint, one 15,360-token ppl slice. Nothing
  here extrapolates off this machine.

## 7. Next

1. Instrument per-band gradient norms for the switch to test (or kill) the
   "selection tax" explanation in §2.
2. Train a router on its own greedy rollouts (the decode loop already exists in
   `cx_live.py`) instead of teacher forcing — the collapse numbers suggest the
   teacher-forced objective is what is being deployed badly.
3. Freeze g at its step-0 value instead of 1.0 (`late`/`first` pins the gate off;
   a constant prompt gain keeps it on). That separates "any static gain" from
   "feedback", the one cell section 3.4 does not fill.
4. Cap the gain bound at 0.3–0.5 (`BOUND`) and re-run decode. Section 3.4 already
   weakens the saturation story — a prompt gain sitting at the 1.2 clamp does not
   loop — so this now tests the prompt-side edit, not the collapse.
5. Extend the thinking probe to full traces with answer extraction, on a model
   that was actually trained for it.
