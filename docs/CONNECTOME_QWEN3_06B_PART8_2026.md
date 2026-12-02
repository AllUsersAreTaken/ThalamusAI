# Qwen3-0.6B connectome, part 8: circuit-targeted fine-tuning against matched controls

A pilot, not a paper. The question was whether unfreezing the *mapped* circuit and
nothing else beats spending the same number of trainable parameters on random
heads, and whether it matches a parameter-matched LoRA with less collateral
damage. The short answer: **the second yes, the first no — random norm-matched
heads did at least as well in every pairing, including when the circuit was
re-mapped on the fine-tuning distribution itself.**

> **Correction (part 9).** The LoRA collateral result in §3 is a learning-rate
> artifact. At lr 1e-4 the same rank-12 q-only LoRA reaches held-out EM 1.000 at
> **+0.8 %** perplexity (3.3290), which beats every `o_proj` arm here; the +87 %
> row is what lr 3e-3 does to LoRA, not what LoRA does. The sentence "every
> `o_proj` arm is 20-30x cheaper on perplexity" is withdrawn. Everything else in
> this part stands. See `CONNECTOME_QWEN3_06B_PART9_2026.md` §1.

Tables: `surgft`, `surgft_fam`, `surgft_base_fam`, `surgft_heads`.

Reproduce (each fits in one foreground call; the whole sweep is ~10 minutes now
that the GPU is not contended):

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surgft.py --tasks override,arithmetic --arms none
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surgft.py --tasks override --arms circuit_wo,rand_wo
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surgft.py --tasks override --arms lora,rand_wo2
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surgft.py --tasks override --arms circuit_qkvo,qkvo_quarter --skip-base
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surgft.py --tasks override_rag --arms circuit_wo,rand_wo --skip-base
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surgft_report.py
```

---

## 1. Three corrections the database forced before any GPU time was spent

1. **"L0 cue-writers like L0H15/H3/H10" cannot be nominated from `head_profile12`.**
   That table is direct logit attribution *at the answer position*, and override's
   L0–L2 heads have |DLA| ≤ 0.007 there. Whatever the L0 cue write is, it happens at
   the cue token's own position, which DLA-at-the-answer does not measure. Using
   those heads would have been an arbitrary choice dressed as a mapping. The circuit
   set used here is the measured top-8 |DLA| for the `override` family:
   `L25H5 L25H12 L27H15 L26H7 L22H9 L24H6 L24H14 L22H7`.
2. **The `override` map was measured on a five-token prompt, not on the task being
   trained.** A 143-token memo is a different distribution, so a second circuit set
   was measured *on the memos themselves* (§4). Three of the five late heads named in
   the request (`L25H5`, `L26H14`, `L26H15`) appear in that set, so the negative
   result below is not a consequence of picking the wrong heads.
3. **Arithmetic targets are bare digits.** This tokenizer splits `" 7"` into two
   tokens and the 12-family suite is defined on the bare-digit token, so an
   arithmetic builder written with a leading space silently produces zero examples.

## 2. Design

Every arm has the same trainable-parameter count, learning rate (3e-3), batch size
(4), optimiser (AdamW, wd 0) and number of steps (76). Only *which* weights move
differs. Edits are forward hooks on an all-zero `nn.Parameter`, never writes into the
base weights, so no arm can inherit another's edit and a crashed run leaves the
checkpoint untouched.

* `circuit_wo` — 8 heads' `o_proj` slices, 131,072 params each = **1,048,576**.
* `rand_wo`, `rand_wo2`, `rand_wo3` — 8 heads drawn at random from the band whose
  mean |write| at the answer position is nearest the circuit set's, same count.
* `lora` — rank-12 LoRA on `q_proj` in all 28 layers = **1,032,192** (98.4 % of the
  circuit arm). Rank 9 on q+v overshot to 1,290,240, giving the baseline *more*
  capacity than the treatment, so it was replaced.
* `circuit_qkvo` / `qkvo_quarter` — the same 8 heads' q, k, v and o = **4,194,304**
  (4× the others). Not parameter matched; diagnostic only, because an `o_proj` edit
  cannot touch addressing and this is the arm that can.
* Task: RAG kill-gate arm A (unsorted, no cue). 150 training memos, 150 held-out
  memos from a different seed. Metric: greedy 4-token exact match, plus stale-value
  emission, plus the logit gap, plus wiki perplexity on 15,360 tokens, plus all 12
  connectome families.

Baselines for the untrained model: held-out EM **0.193**, stale **0.307**, ppl
**3.3034**.

## 3. The result

| arm | params | held EM | stale | ppl | Δppl | max collateral | mean collateral |
|---|---|---|---|---|---|---|---|
| base | 0 | 0.193 | 0.307 | 3.3034 | — | — | — |
| `circuit_wo` (pairs12 map) | 1,048,576 | 0.787 | — | 3.4267 | +3.7 % | 3.66 | 0.92 |
| `circuit_wo` (memo DLA map) | 1,048,576 | **0.520** | **0.433** | 3.3619 | +1.8 % | 2.60 | 0.63 |
| `rand_wo` | 1,048,576 | **0.993** | 0.007 | 3.4031 | +3.0 % | 1.09 | 0.38 |
| `rand_wo2` | 1,048,576 | 0.953 | 0.047 | 3.4270 | +3.7 % | 1.49 | 0.67 |
| `rand_wo3` | 1,048,576 | 0.980 | 0.020 | 3.4824 | +5.4 % | 1.60 | 0.57 |
| `rand_wo` (memo-task draw) | 1,048,576 | 0.840 | 0.160 | 3.4264 | +3.7 % | 1.14 | 0.45 |
| `lora` | 1,032,192 | 0.980 | 0.000 | 6.1768 | **+87.0 %** | **14.42** | **4.87** |
| `circuit_qkvo` (lr 3e-3) | 4,194,304 | 0.107 | 0.067 | 12.4723 | +277.6 % | 11.79 | 4.90 |
| `qkvo_quarter` (lr 7.5e-4) | 4,194,304 | 0.993 | 0.000 | 3.5688 | +8.0 % | 3.03 | 0.92 |

Collateral is |Δ| of the 12-family logit gap, excluding the trained family;
perplexity is the functional measure.

**The target.** Every arm fixes arm A, from 0.193 to 0.52–0.993. Eight additive
`W_O` slices are enough; nothing about this failure required "new QK addressing".

**The comparison.** Random norm-matched draws beat both circuit sets on both axes:
0.953 / 0.980 / 0.993 / 0.840 held-out EM with max collateral 1.09–1.60, against
0.787 / 0.520 with 3.66 / 2.60. This is four random draws and two circuit sets, on
one checkpoint and one task, so the honest claim is **"no evidence that targeting
helps, and in every pairing the targeted arm was behind"**, not "random is
provably better". It does falsify the operational claim that the mapped circuit is
the right 8 heads to unfreeze.

**The LoRA baseline.** It matches the task (0.980) and then does what the
circuit-targeting literature says LoRA does: ppl +87 %, `ioi` from +4.72 to −9.70,
`antonym` from +0.73 to −6.15, `factual` from +11.98 to +3.06. Every `o_proj` arm is
20–30× cheaper on perplexity. **That part of the premise holds cleanly**: the
difference between a 1M-parameter direct edit and a 1M-parameter LoRA is not target
fit but damage.

## 4. Why the map did not help, and what it did instead

The memo-DLA circuit is the interesting failure: training the heads that *currently
produce the answer* made the model emit the **stale value 43 % of the time**, up
from 30.7 % untrained. DLA ranks heads by their contribution to the answer under the
current, wrong policy. Gradient descent then reinforces exactly that policy. The
mapping is a description of the defect, so unfreezing it is closer to training the
bug than to fixing it. Random heads have no such prior to amplify.

Mechanically, an `o_proj` edit of 128 input channels is a rank-128 additive write
into the residual stream at every position. Any 8 late heads with similar write
magnitude provide nearly the same capacity, which is why the identity of the heads
barely moves the result and why the *structure* of the edit — direct, low-rank,
additive, 1M parameters — is what preserves the rest of the model.

## 5. The QK-addressing hypothesis, tested directly

The premise was that a scalar `W_O` gain cannot fix arm A because it cannot teach new
QK addressing, and that weight fine-tuning could. The `qkvo` arms test that:

* At the shared learning rate, 4× the parameters with q/k edits **destroys** the
  model (ppl 12.47, EM 0.107). Update magnitude scales with parameter count, so this
  arm is uninterpretable at 3e-3 and a quarter-lr variant was run.
* At lr/4 it reaches **0.993** — the best held-out EM in the run — but at +8.0 % ppl
  and 2.8× the family collateral of a random `o_proj` draw, with **no EM advantage
  over it** (0.993 vs 0.993).

So giving the edit access to `W_Q`, `W_K` and `W_V` did not unlock anything the pure
readout edit lacked. The premise is falsified in its strong form: arm A's failure was
a readout-parameterisation failure (one global scalar gain on one head), not an
addressing failure that needed rewiring. The successful "surgery" here is not
rewiring; it is a constrained readout correction, and the one arm that could rewire
either breaks the model or pays 2–3× for the same answer.

## 6. The distributed-circuit contrast could not be tested

The request's second prediction — localized (`override`) separates from random,
distributed (`arithmetic`) does not — is **untested**, not confirmed. The arithmetic
held-out split is **saturated at base: EM 1.000 on 12 pairs**, so every arm could
only lose (circuit 0.583, LoRA 0.417, qkvo 0.167), and with 24 training examples the
arms ran 12 optimizer steps, not 76. A saturated evaluation and an undertrained arm
cannot distinguish "distributed" from "learnable by anyone". Building a
carry-requiring arithmetic split (sums > 9) is the obvious fix and was not done.

## 7. What went wrong on the way

* Two runs were contaminated by an orphaned process still holding the GPU after a
  background launch was reaped. Contended steps ran 5.9 s instead of 0.20 s, and the
  contended LoRA row (152 steps, ppl 9.84, EM 0.487) was deleted and re-run. Every
  number in §3 is from a clean, uncontended run at 76 steps.
* The first LoRA parameterisation (rank 9 on q+v) gave the baseline 23 % more
  trainable parameters than the treatment. Replaced.
* The base-family collateral table was first written with `DROP TABLE`, so the
  arithmetic pass erased override's baseline rows and the report silently produced
  zeros. Fixed to delete per task; §3 was regenerated from the corrected table.
* Exact match is stored per arm, not per memo, so arm comparisons are unpaired
  (Wilson intervals). The same 150 memos are used by every arm, which makes the
  real test paired and this conservative.

## 8. Limits

* One checkpoint, one task, one learning rate, 76 steps, batch 4. No lr sweep: 3e-3
  was chosen once and applies to all arms, and LoRA may prefer a different one.
* Four random draws and two circuit sets is enough to say "no advantage", not enough
  to estimate the random set's distribution.
* Held-out memos come from the same generator as the training memos (same templates,
  same pools, different seed): this measures template generalisation, not transfer to
  new memo formats.
* Train-set exact match was not measured for the arms, so overfitting is visible only
  through held-out EM and perplexity.
* The `qkvo` arm is not parameter matched by construction; the lr/4 choice is a
  magnitude-matching heuristic, not a tuned value.
* The arithmetic contrast is unrun in any meaningful sense (§6).
* Nothing here transfers to another model without re-running, and the whole result is
  0.6B parameters on one 8 GB card.
