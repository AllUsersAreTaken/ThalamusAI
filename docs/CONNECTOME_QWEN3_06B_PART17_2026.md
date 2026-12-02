# Qwen3-0.6B connectome, part 17: no OOD advantage over LoRA, but one router can hold two skills

Two follow-ups from Part 16, both run on raw prompts and the same held-out splits.

1. **Out-of-distribution:** does the L10–L17 thalamus (147,712 params, 400 steps)
   beat the Part 11 q_proj LoRA (73,728 params, 1600 steps) on update formats
   neither has seen?
2. **Multi-skill:** can one L6–L9 → L10–L17 router learn two different failure
   modes at once without interference?

Short version: **LoRA wins or ties every OOD format, so the "native-heads-only
router generalizes better" hypothesis is falsified.** The multi-skill result is
positive: one router reaches 150/150 RAG and 18/18 carry, at *lower* perplexity
cost than either single-skill arm.

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_ood.py
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_multi.py --arm multi --steps 600
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_multi.py --arm carry --steps 400
```

## 1. OOD: four unseen update formats

All four keep the task and the single-token answer; only the surface form is new
(none appears in training, which is 150 memo-format items):

* `chat` — speaker turns, the update arrives as a later message
* `diff` — unified-diff lines, `- launch day: Monday` / `+ launch day: Friday`
* `revise` — a draft sentence and a final-revision sentence
* `long` — memo format plus nine unrelated facility notes (max 348 tokens vs
  143 in training)

120 items each, topics/values from the same pools.

| format | base acc | ladder3 acc | LoRA acc | base gap | ladder3 gap | LoRA gap |
|---|---|---|---|---|---|---|
| chat | 0.692 | 1.000 | **1.000** | +1.45 | +9.74 | +20.64 |
| diff | 0.483 | 0.842 | **1.000** | +0.18 | +2.72 | +14.62 |
| revise | 0.775 | 0.958 | **1.000** | +2.15 | +7.99 | +17.56 |
| long | 0.542 | 0.958 | **0.958** | +0.68 | +10.42 | +18.03 |
| held-out memos | 0.393 (0.193 top-1) | 1.000 | 0.980 | −0.50 | +14.02 | +15.90 |

**The LoRA is never worse and is strictly better on `diff` and `revise`.** It
also carries 2–3x larger logit margins on every format. The router trained only
on `[doc N] Project memo, DATE. The X is Y.` cannot handle the diff form, where
the value never appears in that sentence frame (0.842, and only +2.72 margin);
the LoRA's query-side edit transfers.

So the practical claim in the request — "the thalamus cannot memorize template
syntax into W_Q, therefore it should win OOD" — does not hold. What the LoRA
appears to learn is not template syntax but a frame-invariant shift of the query
toward the later mention, which is exactly what transfers. And the comparison is
conservative in the thalamus's favour on parameters (73,728 vs 147,712) and in
the LoRA's favour on steps (1600 vs 400); the step gap is a real confound and
the honest reading is "no evidence of an OOD edge", not "LoRA is proven better
per step".

Note the metric change: `base` on held-out memos is 0.393 under the binary
target-vs-foil gap (the Part 11–16 metric) and 0.193 under top-1 over the full
vocabulary used in this table. All arm comparisons in the table are top-1, so
they are internally consistent, but 0.193 must not be compared to 0.393.

## 2. Multi-skill: two failure modes, one controller

Skills included: `rag` (150 train / 150 held out, 1 token) and `carry`
(a + b ≥ 10, 27 train / 18 held out, 2-token answer). Excluded, with reason:

* `codevar` — the 12-family version is a minimal-pair logit gap after
  `print(x)`; the target digit is not the model's next token, so training it as
  next-token CE would be a different, invented task.
* source-monitored conflict (Part 10) — no builder exists in this harness.

| arm | params | steps | RAG acc | carry acc | ppl | Δppl |
|---|---|---|---|---|---|---|
| base | — | — | 0.193 | 0.000 | 3.3034 | — |
| ladder3 (RAG only) | 147,712 | 400 | **1.000** | 0.000 | 3.3117 | +0.25 % |
| carry only | 147,712 | 400 | 0.220 | **1.000** | 3.3295 | +0.79 % |
| **joint, 300 steps** | 147,712 | 300 (150+150) | 0.933 | 0.889 | 3.3437 | +1.22 % |
| **joint, 600 steps** | 147,712 | 600 (300+300) | **1.000** | **1.000** | **3.3069** | **+0.11 %** |

Three observations:

* **Both skills at ceiling with one gain vector.** 150/150 RAG and 18/18 carry
  from 147,712 parameters that never touch the base weights.
* **The joint arm costs less perplexity than either single-skill arm** (+0.11 %
  vs +0.25 % / +0.79 %). Training longer on two tasks regularizes the gain
  vector: the RAG-only arm at 400 steps is the least-trained of the three.
* **Interference exists only at short budget.** At 150 steps per skill RAG falls
  to 0.933 and ppl rises to +1.22 %; by 300 per skill both are gone. So this is
  an optimization transient, not a capacity conflict — but it does mean the
  "no interference" claim is budget-conditional.

Carry-only does not transfer to RAG (0.220 ≈ base 0.193) and RAG-only does not
transfer to carry (0.000), so the joint arm's success is genuinely two skills
sharing one controller, not one skill plus a lucky side effect.

## 3. Limits

* OOD formats are hand-built here, 120 items each, one template per format. They
  are unseen by both arms but they are still synthetic and template-shaped; a
  real-world chat log or diff would add noise these do not.
* LoRA has 4x the training steps; no 400-step LoRA was trained for this table.
  Per-step efficiency is unresolved.
* 18 held-out carry pairs is a very small set; 18/18 has a Wilson 95 % lower
  bound near 0.82. The carry result is "not saturated before training, saturated
  after", not a precise rate.
* `long` is 348 tokens, not 512+; it tests 2.4x training length, not long-context
  retrieval at 1k+.
* Accuracy is at ceiling for both skills, so the joint arm cannot show a margin
  advantage — only that nothing was lost.
* Task identity is never given to the router; it must infer skill from the
  prompt. It evidently can, but no task-switch or mixed-prompt probe was run.
* One seed per arm, one model, one machine.

## 4. Next

1. Train a 400-step LoRA (rank 6, same param count as the router) so the OOD
   comparison is step-matched as well as parameter-matched.
2. A third skill that *is* a next-token task (negation Yes/No, or a 2-token
   date-format task) to test whether three skills still fit one 147K vector.
3. Mixed-prompt probe: a single memo containing both a conflict and a carry
   problem — does one gain vector serve both halves of the same forward pass?
4. Push `long` to 1024+ tokens with the distractor placed far from the answer.
