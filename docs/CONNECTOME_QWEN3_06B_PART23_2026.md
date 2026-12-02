# Part 23 — A zero-training latent loop: the band map predicts which block explodes, not which block helps

*`harness/cx_loop.py`. Nothing is trained. The frozen Qwen3-0.6B weights are run
through an extra pass of one block, the extra write is damped by a scalar, and the
result is scored on Part 19's eval split. One RTX 4060.*

## 1. The question

Parts 18–19 edited the residual stream by multiplying head outputs with learned
gains. This asks a different question that the connectome's band map makes cheap:
if a block is *applied twice*, does the model do more computation — and does the
band map (L4–L9 readout, L10–L17 routing, L20–L27 late readout with its 9.3× norm
jump) predict which block survives being looped?

The prior expectation, from both this atlas and the looped-LM literature, was that
naive looping breaks because repeated passes push residual norms off the
distribution the downstream layers expect, so norm control should be the fix.

## 2. The manipulation, and its exactness control

For block `B` = layers `[a0, a1)`, with `H0` its input, `H1 = B(H0)` the frozen
output and `H2 = B(H1)` a second pass:

    d     = H2 - H1
    h_out = H1 + alpha * d

`alpha = 0` writes nothing, `alpha = 1` is the honest "run the block twice".
Implemented with three forwards and two forward pre-hooks; no weights change. The
result is written by replacing the input hidden state of the layer after the block,
so layers `[a1, 28)` run on `h_out`.

The control that makes the arm meaningful: with `alpha = 0` the injected state *is*
`H1`, so the third pass must reproduce the frozen forward bit for bit. Measured
`max|dlogit| = 0.000e+00` over all 591 (item, band) pairs; base reproduces Part 19
exactly (ARC 0.460, GSM8K 0.062, NLL 1.583 / 4.437). A loop harness that is not the
identity at `alpha = 0` is measuring its own bug, and this one is.

## 3. Result A: the band map is a blow-up map

`--bands 4:10,10:18,20:28`, one extra pass, `alpha` 0.25 and 1. `g1` is the ledger
that matters: `||second-pass update|| / ||first-pass update||` at the same item.

| band | task | `g1` | `alpha` | EM | NLL | ‖h‖ block out | ‖h‖ pre-norm |
|---|---|---|---|---|---|---|---|
| — | ARC | — | base | 0.460 | 1.583 | 203.07 | 528.96 |
| L4–L9 | ARC | 0.829 | 0.25 | 0.470 | **1.438** | 144.51 | 539.62 |
| L4–L9 | ARC | 0.829 | 1.00 | 0.440 | **1.210** | 155.49 | 571.57 |
| L10–L17 | ARC | 0.860 | 0.25 | 0.440 | 1.572 | 215.87 | 532.89 |
| L10–L17 | ARC | 0.860 | 1.00 | **0.310** | 1.925 | 257.66 | 542.67 |
| L20–L27 | ARC | **14.835** | 0.25 | 0.040 | 10.152 | 2278.34 | (see note) |
| L20–L27 | ARC | **14.835** | 1.00 | **0.000** | 12.927 | **8207.04** | (see note) |
| — | GSM8K | — | base | 0.062 | 4.437 | 191.85 | 541.92 |
| L4–L9 | GSM8K | 0.828 | 1.00 | 0.041 | 5.145 | 144.42 | 594.19 |
| L10–L17 | GSM8K | 0.857 | 1.00 | 0.031 | 5.106 | 243.87 | 570.04 |
| L20–L27 | GSM8K | **25.528** | 0.25 | 0.000 | 52.017 | 3809.24 | (see note) |
| L20–L27 | GSM8K | **25.528** | 1.00 | **0.000** | 63.074 | **14356.53** | (see note) |

Note: for the L20–L27 band the loop writes at the final RMSNorm's input, so the
pre-norm column still reports the frozen tap (unchanged); the loop state is the
`529 → 8207` / `542 → 14356` column. Token accuracy on GSM8K for both
L20–L27 cells is 0.000–0.006: the model becomes arithmetically dead, not merely
less accurate.

Three readings:

1. **The late band's expansion is real, and enormous.** `g1 = 14.8` (ARC) and
   `25.5` (GSM8K) is one extra pass multiplying the block's own update magnitude by
   more than an order of magnitude, on the band that sits exactly at the 9.3× norm
   jump from 20.44 to 190.09. Two iterations compound it: the state reaches 8207
   and 14356 against a base of 529/542. The connectome's "do not loop into the late
   readout" prediction is confirmed at the level of an executed loop, not inferred
   from per-layer statistics.
2. **The mid band is contractive, and that does not save it.** `g1 = 0.857–0.860`
   — the second pass's update is *smaller* than the first, the opposite of the
   from-scratch Kashin block's 1.02–1.03. So at L10–L17 there is no norm blow-up to
   damp, and yet ARC EM falls 0.460 → 0.310 (`+10 −25`, McNemar p = 0.02) and GSM8K
   NLL rises 4.437 → 5.106. The failure mode the norm-control fix targets is not
   the one this band exhibits.
3. **The early band is also contractive (`g1 = 0.828–0.829`) and is the only one
   that does not lose accuracy** at moderate damping — see §6.

## 4. Result B: inside the clean band, damping does not rescue the loop

The full grid on L10–L17, ARC (n = 100) and GSM8K (n = 97), paired against base.
`nm` is the norm-matched step (`||alpha·d|| = alpha·||H1 − H0||`), `+ren` rescales
the loop exit back to `||H1||`.

| arm | ARC EM | ARC NLL | ARC paired | GSM8K EM | GSM8K NLL |
|---|---|---|---|---|---|
| base | 0.460 | 1.583 | — | 0.062 | 4.437 |
| loop 0.25 ×1 | 0.440 | 1.572 | +5 −7, p 0.77 | 0.052 | 4.465 |
| loop 0.50 ×1 | 0.410 | 1.663 | +8 −13, p 0.38 | 0.052 | 4.577 |
| loop 0.75 ×1 | 0.350 | 1.785 | +10 −21, p 0.07 | 0.041 | 4.780 |
| loop 1.00 ×1 | 0.310 | 1.925 | +10 −25, p 0.02 | 0.031 | 5.106 |
| loop 0.25 ×2 | 0.410 | 1.627 | +8 −13, p 0.38 | 0.062 | 4.554 |
| loop 0.50 ×2 | 0.310 | 1.791 | +10 −25, p 0.02 | 0.021 | 4.978 |
| loop 1.00 ×2 | 0.190 | 2.059 | +12 −39, p < 0.001 | 0.031 | 6.120 |
| nm 1.00 ×1 | 0.290 | 1.983 | +12 −29, p 0.01 | 0.021 | 5.414 |
| loop 1.00 ×1 + ren | 0.320 | 1.874 | +5 −19, p 0.01 | 0.031 | 4.950 |
| nm 1.00 ×1 + ren | 0.320 | 1.896 | +7 −21, p 0.01 | 0.021 | 5.188 |

- **Monotone in both knobs.** Accuracy and NLL degrade smoothly with `alpha` and
  with the iteration count; there is no interior optimum, so "damp it more" only
  walks the damage back toward the frozen model.
- **Iterating converges to a fixed point that is not the pretrained function.** The
  second iteration's step is 0.962–0.985 of the first (ARC) and 0.968–0.985 (GSM8K)
  — the loop is settling, not diverging, and it settles somewhere the downstream
  layers were never fitted to.
- **Norm control buys 1–2 items of the 15-item deficit.** `nm` at `alpha = 1`
  scores 0.290 vs the loop's 0.310 (worse), and renormalising the exit to `||H1||`
  scores 0.320 — a real but small recovery, still 14 items below base. The 9.3×
  norm-jump story explains L20–L27 perfectly and L10–L17 not at all.

## 5. Result C: the damage is directional, not magnitude

Two controls at L10–L17, both with the loop's own per-row update norm, scored the
same way:

| control (ARC) | what it writes | EM | NLL |
|---|---|---|---|
| loop α = 1 | `H2 − H1` (the block's second pass) | 0.310 | 1.925 |
| rand α = 1 | random unit direction, same per-row norm | **0.180** | **2.586** |
| extrap α = 1 | `H1 − H0` (the block's *first* pass direction) | 0.410 | 1.582 |
| rand α = 0.25 | same, quarter size | 0.440 | 1.608 |
| extrap α = 0.25 | same, quarter size | 0.430 | **1.515** |

- A random edit of identical size is much worse than the loop (0.180 vs 0.310,
  NLL 2.586 vs 1.925), so this is not generic brittleness to a 54-unit shift.
- Repeating the block's **first**-pass direction at *larger* norm (‖h‖ 274 vs the
  loop's 258) scores 0.410 and NLL 1.582 — indistinguishable from base. So the
  downstream layers accept the direction the block moves in on pass one, and
  reject the direction it moves in on pass two.
- Therefore `B` is not a fixed-point iteration whose second step continues its
  first. It is a one-shot map, and the second application computes a different
  function, not more of the same one. That is the mechanism, and it is why scalar
  damping (and `ren`, and norm matching) cannot fix it: they scale a direction that
  is already wrong.

## 6. Result D: the one positive cell is L4–L9, on ARC only

Paired per-item deltas at L4–L9 (`+` means the loop's answer NLL is lower):

| task | α | NLL | Δ mean | Δ median | better/worse | sign p | EM |
|---|---|---|---|---|---|---|---|
| ARC | 0.25 | 1.438 | +0.145 | +0.030 | 59/41 | 0.089 | 0.470 |
| ARC | 0.50 | **1.330** | +0.253 | +0.113 | 64/36 | **0.007** | **0.510** |
| ARC | 0.75 | 1.255 | +0.328 | +0.139 | 63/37 | 0.012 | 0.490 |
| ARC | 1.00 | 1.210 | **+0.373** | +0.177 | 64/36 | 0.007 | 0.440 |
| GSM8K | 0.25 | 4.420 | +0.017 | −0.002 | 48/49 | 1.000 | 0.062 |
| GSM8K | 0.50 | 4.521 | −0.084 | −0.094 | 38/59 | 0.042 | 0.052 |
| GSM8K | 1.00 | 5.145 | −0.708 | −0.634 | 18/79 | <0.001 | 0.041 |

- **Looping the early band moves ARC's answer distribution toward the gold token
  at every damping level**, monotonically, and   the paired sign test is significant from α = 0.5. This is a probability shift,
  not new correct answers: EM at the best cell (α = 0.5, 51/100 against 46/100) is
  +12 −7 discordant, McNemar p = 0.36, and α = 0.5 is also a post-hoc pick from a
  four-point grid.
- **The same edit hurts GSM8K monotonically.** At α = 1 the answer NLL is 0.71 nats
  worse with 18/79 items improved. So even the band that "survives" looping trades
  one task for another: whatever it adds is not task-general computation, it is a
  direction that happens to help a 4-way multiple-choice readout and hurt a
  multi-token arithmetic one.

## 7. What this settles

- **The band map is predictive for blow-up.** `g1` measured on the executed loop is
  0.83 / 0.86 / 14.8 (ARC) across L4–L9 / L10–L17 / L20–L27, and the block that
  sits at the late norm jump is the one that destroys the model (EM → 0.000, ‖h‖ →
  8–14k). Any future loop proposal should be screened on this ledger before it is
  trained.
- **It is not predictive for usefulness.** The two contractive bands behave
  completely differently — one is neutral-to-positive on ARC, the other costs 15
  items — so "contractive" is necessary for a loop to be survivable and not
  sufficient for it to be useful.
- **Zero-training damped looping does not move GSM8K.** No cell in this run beats
  0.062, and the ones that tie are at α = 0.25 with NLL slightly worse. This is
  consistent with Parts 18–19: every edit in this series moves GSM8K by ±1–2 items,
  and a frozen model that was never trained to iterate does not acquire iteration
  from a scalar damping factor.
- **The fix the norm story suggests does not work, for a measured reason.** At
  L10–L17 the update is already shrinking (0.86 per pass); norm matching and exit
  renormalisation recover ~2 of the 15 items. The damage is in the direction the
  second pass takes, which is a per-channel object — 1024 numbers, not 1.

## 8. Limits

- **Teacher-forced scoring only.** Exact match over gold answer tokens and their
  NLL, the `cx_real.py` protocol, on rows 200–299. No greedy decoding, so nothing
  here says whether a looped model *writes* differently; Part 19 is the evidence
  that teacher-forced EM can hide a decode collapse, and that is not tested here.
- **Two tasks, one checkpoint, one machine.** ARC 100 and GSM8K 97; no seed
  variation is possible because nothing is trained, but the eval sets are the same
  single split used by Parts 18–19.
- **`g1` is a mean over items and positions**, not a Jacobian radius. It measures
  the size of the block's second update, not its spectral norm; the L20–L27 value
  of 14.8 is a consequence of an expansive map, not a direct estimate of it.
- **The L20–L27 "pre-norm" column is the frozen tap** (the loop writes at the norm
  input), so that band's ledger is the block-out column only.
- **`rand` is one seed per item** (1234 + item index), matched in per-row norm; it
  is a magnitude control, not a distribution of directions.
- **The α grid is four points and the bands are three.** "L4–L9 is the good band"
  is three cells on one task, and the one metric that improves (ARC NLL) is not the
  metric the series reports as capability.
- Nothing here touches the from-scratch looped model of
  `PREREGISTRATION_LOOPED.md`; that line's contractive arm failed on its own gates
  and is not re-opened by this.

## 9. Next

1. **A per-channel zero-init gate, not a scalar.** Learn a 1024-vector `alpha`
   (init 0, so step 0 is exact identity) to minimise answer CE at L4–L9 and
   L10–L17 separately. §5 says the useful object is a direction; this is the
   cheapest test of that reading, and it is one linear layer on a frozen model.
2. **Freeze the gate at test time** (`alpha` computed on the prompt, 1.0 after),
   because Part 19c showed per-token gain feedback manufactures loops.
3. **Score the gate on both tasks before believing any single-task gain.** §6's
   ARC/GSM8K disagreement is the expected shape of the answer, and a gate trained
   only on ARC will find it.

---

## 10. Addendum (2026-12-01): the per-channel gate, run

§9 item 1 is done. `harness/cx_loop_gate.py` trains one thing: a 1,024-vector
`alpha`, init **exactly 0**, applied as `h_out = H1 + alpha (*) (B(H1) - H1)`.
Step 0 is therefore the frozen model bit for bit — measured `max|dlogit| =
0.000e+00` before the first update — and every model weight stays frozen.

Protocol: fit rows 0–159 of the train split, val rows 160–199 for early stopping,
eval rows 200–299 (the Part 19 split, never used). 300 steps, batch 4, AdamW
lr 1e-3, L2 toward identity 1e-3, gradient clip 1.0. Two training tasks and two
seeds, band L10–L17. Final `|alpha|` is 0.060–0.067 mean, 0.16–0.20 max: the gate
writes about 6 % of the block's second-pass update, per channel.

| trained on | evaluated on | seed | EM base → gate | NLL base → gate | tok acc |
|---|---|---|---|---|---|
| GSM8K | GSM8K | 0 | 6/97 → **6/97** (+1 −1, p 1.00) | **4.437 → 4.146** | 0.543 → 0.547 |
| GSM8K | GSM8K | 1 | 6/97 → **6/97** (+1 −1, p 1.00) | 4.437 → **4.147** | 0.543 → 0.547 |
| GSM8K | ARC | 0 | 46/100 → 43/100 (+0 −3, p 0.25) | 1.583 → 1.548 | 0.460 → 0.430 |
| ARC | ARC | 0 | 46/100 → **53/100** (+15 −8, p 0.21) | **1.583 → 1.151** | 0.460 → 0.530 |
| ARC | ARC | 1 | 46/100 → **53/100** (+15 −8, p 0.21) | 1.583 → **1.154** | 0.460 → 0.530 |
| ARC | GSM8K | 0 | 6/97 → 7/97 (+1 −0, p 1.00) | 4.437 → 4.409 | 0.543 → 0.543 |

Validation, both seeds: GSM val NLL 4.884 → 4.565 with val EM 3/40 → 2/40; ARC val
NLL 1.488 → 1.144 with val EM 18/40 → 17/40. The objective the gate was given
improves on prompts it never saw; exact match does not, and loses one val item.

### The controls that make this a per-channel result

Same trained `alpha`, evaluated with the channel assignment destroyed three ways
(L10–L17, seed 0):

| variant | ARC EM | ARC NLL | Δ vs base | GSM EM | GSM NLL | Δ vs base |
|---|---|---|---|---|---|---|
| zero (base) | 46/100 | 1.5829 | — | 6/97 | 4.4369 | — |
| **trained** | **53/100** | **1.1514** | **+0.4315** (61/39, p 0.035) | 6/97 | **4.1459** | **+0.2910** (77/20, p < 0.001) |
| channel-permuted | 44/100 | 1.4812 | +0.1017 (p 0.271) | 5/97 | 4.4387 | −0.0018 (p 0.839) |
| sign-flipped | 29/100 | 2.7513 | −1.1684 (p < 0.001) | 7/97 | 5.2274 | −0.7905 (p < 0.001) |
| random-matched | 43/100 | 1.5720 | +0.0109 (p 0.133) | 8/97 | 4.5072 | −0.0703 (p < 0.001) |

Trained against channel-permuted, on the same items: ARC +0.3298 (63/37,
p = 0.012), GSM8K +0.2928 (73/24, p < 0.001).

- **The gain is the channel assignment.** Permuting the same 1,024 numbers across
  channels removes 77 % of the ARC gain and all of the GSM8K gain; a random vector
  of matched magnitude is worse than doing nothing. So this is not "any small
  residual edit sharpens the readout" — it is a particular direction in 1,024
  dimensions, which is exactly what §5's magnitude controls implied and what a
  scalar `alpha` cannot express.
- **Flipping the sign flips the effect**, symmetrically (−1.17 / −0.79 nats), so
  the gate is a signed correction rather than a norm adjustment.
- **It is task-specific.** The ARC-trained gate moves ARC and leaves GSM8K at 4.41;
  the GSM8K-trained gate moves GSM8K and *costs* ARC three EM items. One vector
  cannot hold both.
- **It replicates across seeds to 0.003 nats.** 1024 parameters fitting a frozen
  model from a zero init land in the same place under a different batch order,
  which is why the seed table is nearly two copies of one row.

### What it answers

The question was whether a zero-init per-channel gate can make looping help GSM8K.
**It makes the loop reproducibly helpful in probability, and does not make it
helpful in answers.** −0.29 nats on 97 held-out items with 77/20 items improved is a
real, controlled, seed-stable effect; EM stays 6/97 in both seeds, and token
accuracy moves by 0.4 points. On ARC the direction is worth +7 EM net, which at
n = 100 is p = 0.21 — not a capability claim.

The reading I would defend: at this scale the loop is being used to *re-weight the
readout* (a ~6 % per-channel correction to the block's own second-pass update),
not to compute an extra step. The gate finds that direction quickly and reliably
because it is a 1,024-parameter linear map on a frozen model with a smooth
objective — and it finds it for whichever task it is trained on, which is why the
notion that this is "extra reasoning" does not survive the transfer column.

### Limits of this addendum

- **160 training prompts, 300 steps.** The gate is small and the L2 keeps it small;
  nothing here says what happens at 1,000 prompts or 3,000 steps, or if `|alpha|`
  is allowed to grow past 0.2.
- **The reported gain is the training objective** (answer-token CE). Generalising
  CE to 40 unseen prompts is a weaker statement than generalising exact match, and
  EM is the column that does not move.
- **Two seeds, one band (L10–L17), teacher-forced**, one checkpoint, one machine.
  L4–L9 was trained seed 0 only (GSM NLL 4.437 → 4.130, EM 6/97 → 4/97); it is in
  `logs/cx_loop_gate_4-10_gsm.log` and is not quoted as a result.
- **No greedy decoding.** Part 19 showed teacher-forced EM can hide a decode
  collapse; a gate that lowers answer NLL is exactly the kind of edit that could
  look harmless here and loop in generation. Untested.
- The val slice is 40 items, so early stopping is noisy — in both runs the best
  step was the last one, i.e. it never actually stopped early.

---

## 11. Addendum 2 (2026-12-01): the no-loop control, which dominates the loop

§10 attributed the gate's effect to a per-channel correction of the block's
**second-pass update**. That attribution is wrong, and this section withdraws it.

`--mode resid` trains the identical object under the identical protocol, with the
second pass removed: `h_out = H1 + alpha (*) H1`, i.e. a per-channel diagonal gain
on the residual stream at the loop exit. Same 1,024 parameters, same zero init,
same 300 steps, same 160/40/97 split, same L2 — and one forward instead of two.

| trained on | arm | GSM EM | GSM NLL | ARC EM | ARC NLL |
|---|---|---|---|---|---|
| — | base | 6/97 | 4.437 | 46/100 | 1.583 |
| GSM8K | loop (`delta`) | 6/97 | 4.146 | 43/100 | 1.548 |
| GSM8K | **no loop (`resid`)** | 5/97 | **4.105** | 41/100 | 1.615 |
| ARC | loop (`delta`) | 7/97 | 4.409 | 53/100 | 1.151 |
| ARC | **no loop (`resid`)** | 7/97 | 4.444 | **55/100** | **1.130** |

- **The second pass contributes nothing measurable.** On its own training task the
  no-loop gain is better on every metric: GSM8K −0.332 nats against the loop's
  −0.291, ARC −0.453 against −0.432, and ARC EM 55/100 (+17 −8, p 0.11) against
  53/100 (+15 −8, p 0.21). There is no cell where `B(H1)` earns its forward pass.
- **So the effect was never about the loop.** A 1,024-parameter per-channel gain on
  one residual position reproduces it, cheaper. §10's permutation and sign-flip
  controls stand unchanged — the *channel assignment* is still what carries the
  effect — but they were measuring a diagonal residual edit, not pass 2.
- **The task-specificity survives too, and sharpens.** The GSM8K-trained no-loop
  gain costs ARC 5 EM items (46 → 41, p 0.06) and the ARC-trained one leaves GSM8K
  at 4.444. One static vector cannot serve both tasks; this is an adapter result,
  not a computation result.
- Note the amplitude semantics differ: `alpha (*) H1` is a ~6 % gain on the
  residual, `alpha (*) (B(H1) − H1)` a ~6 % gain on the update. The comparison is
  which arm achieves more from the same parameter count, not which intervention is
  larger — and the cheaper arm wins.

### Greedy decode: no collapse at this amplitude

20 GSM8K eval prompts, 16 greedy tokens, the whole prefix replayed each step (the
loop needs no cache). `cx_live.collapse` statistics, matching Part 19:

| arm | prefix | contain | loop | rep4 | max run | mean len |
|---|---|---|---|---|---|---|
| base | 0/20 | 1/20 | 0/20 | 0.042 | 3.0 | 16.0 |
| loop gate (`delta`) | 0/20 | 1/20 | 0/20 | 0.035 | 3.0 | 16.0 |
| no-loop gate (`resid`) | 0/20 | 1/20 | 0/20 | 0.023 | 3.0 | 16.0 |

At `|alpha| ~ 0.06` neither arm manufactures decoding loops, unlike the Part 19
log-gain routers (74/97 on GSM8K at mean `|log g|` ≈ 0.9–1.2). This is a weak test:
base answers 0/20 by prefix, so it is a collapse check, not a capability check, and
nothing here says the gate is deployment-safe at larger amplitude.

### What Pillar 3 is left with

1. **Zero-training damped looping is dominated, not merely weak.** Scalar damping
   fails (Part 23 §4–§6) and the per-channel trained gate's gain is fully explained
   by a no-loop diagonal edit (§11). At this model and scale, the second pass has no
   measured function to unlock.
2. **A 1,024-parameter diagonal residual gain at one position is a real, cheap,
   task-specific adapter** — −0.33 nats GSM8K, +9 EM net on ARC (p 0.11), seed-stable
   to 0.003 nats — and it is not a loop.
3. **The next cell must make the gate input-dependent**, `alpha = f(H1)` per token
   (a small MLP), which is the difference between this control and the LoopRes/UpLoop
   family: a static vector is one direction for every prompt, so it cannot compute,
   and no amount of training steps changes that. That is the test of whether the
   pillar has anything left at 0.6B, and it is not run here.
