# Part 28 — Is there a verdict in the state that the logit margin does not carry?

Status: measured, frozen `Qwen3-0.6B`, one RTX 4060, no weights touched, no training.
Harness: `harness/cx_probe.py`. Logs: `logs/cx_probe_read_{cmp,hard}_s{0,4}_n200.log`,
`logs/cx_probe_ablated_cmp_s{0,4}_n200.log`, `logs/cx_probe_patch_s0_n200.log` and
the matching `.json` files. Rows: tables `cmp_probe`, `cmp_xfer`, `cmp_patch` in
`results/connectome/qwen3-0.6b.db`.

Parts 26–27 localized the numerical-comparison cell to the read-position write of
L17. This part tests the next claim in that chain, the one the localization had to
assume:

> the verdict exists as a *latent state* at L17–L18, and the Yes/No logit margin is
> only a noisy scalar read-out of it.

That claim makes two predictions this part can falsify cheaply: a linear probe on
the read-position state should beat the best threshold any read of the margin can
reach, and the probe should stop working when the write that carries the verdict is
removed. Neither prediction survives. What the measurements do show is that the
0.620 headline from Part 26 is mostly a threshold shift, not a lost verdict.

## 1. Method

**Probe.** One forward per 200-item pool captures the state entering L16–L19 at each
item's read position, plus the Yes/No margin. A closed-form ridge probe (penalty
chosen by inner CV inside the training fold) and a hyperparameter-free class-mean
difference are fitted on the **even-numbered mirrored pairs and tested on the
odd-numbered pairs**, and the reverse; every reported figure is the mean over both
folds. The two members of a pair have the same operands and opposite gold, so
**within-pair accuracy** is the sharp statistic: a probe that reads *which numbers
are present* without their order scores exactly 0.500 there.

**Ceilings on the same test items.** `base` is the model's own rule (margin > 0).
`honest` fits one threshold on the *train* fold's margins and applies it to the test
fold. `oracle` picks the best threshold on the test fold itself and is therefore
optimistic; it is reported because 0.780 in Part 25b was an oracle cut. `null` is the
same ridge probe on permuted training labels.

**Leak control.** The same probe trained on the state at **position 0**, which cannot
attend to the operands, must read 0.500.

**Ablated probe.** The same capture with the entire attention write of all 16 L17
heads zeroed at the read position — Part 26's 0.620 condition — and the probe refitted
on the state entering L17 and L18 under that ablation.

**Cross-task.** The comparison probe applied *without refitting* to the 0-shot
equality cell (`e_eq`) and the 0-shot binding cell (`b_true`/`b_false`), with the
prediction's Yes-fraction reported so a constant classifier is visible as such.

**Mirror patch.** `b_true` and `b_false` for the same table and query symbol share a
pair and differ only in the claimed value, so replacing item *i*'s read-position
state with its partner's is Part 26's mirror patch applied to binding. Also applied
head-wise (17.01, 17.13 and two random heads) to comparison at 0-shot.

## 2. The probe reads 1.000, and so does a single threshold on the margin

0-shot comparison pool, 200 mirrored items, base accuracy 0.750:

| layer state | base | honest cut | oracle | ridge | lda | null | within-pair |
|---|---|---|---|---|---|---|---|
| entering L16 | 0.750 | **0.995** | 1.000 | **1.000** | 1.000 | 0.600 | **1.000** |
| entering L17 | 0.750 | 0.995 | 1.000 | 1.000 | 1.000 | 0.560 | 1.000 |
| entering L18 | 0.750 | 0.995 | 1.000 | 1.000 | 1.000 | 0.515 | 1.000 |
| entering L19 | 0.750 | 0.995 | 1.000 | 1.000 | 1.000 | 0.485 | 1.000 |

The Leak control reads 0.500, and the permutation null stays inside 0.485–0.600, so
the 1.000 is not an artefact of the fitting. The fitted threshold is **−2.83 /
−2.96** with a 0.50 Yes-fraction, and at threshold 0 the pool is **TP 50, FP 0,
TN 100, FN 50**: every 0-shot error is a gold-Yes item read as No. The margins are
almost perfectly ordered and sit below zero — the 0.750 is a No-ward threshold, not
missing information. On the 4-shot pool (TP 100, FP 1, TN 99, FN 0, base 0.995) the
ridge probe also reads 1.000; the hyperparameter-free class-mean probe is a little
weaker there, 0.965–0.980.

**This is not evidence for the latent-verdict claim, because there is nothing to
beat.** The probe (1.000) equals the oracle re-threshold of the model's own margin
(1.000) at every layer, and the honest split-fold threshold alone already reaches
0.995 at 0-shot. A probe can add information only where the margin's ordering is
imperfect; on this cell the ordering is perfect and the 0.750 is a calibration
failure of the read-out, not an information failure. An attempt to create headroom
with a harder pool (operand gaps of 1–2) failed in the opposite direction: that pool
is *easier* for the model (0-shot base 1.000, 4-shot 0.995), so it is more saturated,
not less. No measurement in this part shows the state carrying anything the margin
does not.

## 3. The probe does not measure a verdict

If the probe read a committed verdict, removing the write that carries the verdict
should break it. It does not.

| condition | model acc (thr 0) | honest cut | oracle | probe on state entering L17 | probe on L18 |
|---|---|---|---|---|---|
| 4-shot, intact | 0.995 | 0.995 | 1.000 | 1.000 | 1.000 |
| **4-shot, all 16 L17 heads ablated** | **0.620** | **0.925** | 0.950 | **1.000** | **1.000** |
| 0-shot, intact | 0.750 | 0.995 | 1.000 | 1.000 | 1.000 |
| 0-shot, all 16 L17 heads ablated | 1.000 | 0.995 | 1.000 | 1.000 | 1.000 |

Under the ablation that costs the model 0.375 accuracy, the probe still separates
every mirrored pair, and at 0-shot the ablation *raises* model accuracy to 1.000
while the probe is unchanged at 1.000. The reading is the one Part 27 forces: the
operands are
linearly present at the read position (L17 alone puts 3–6× chance mass on them), so
a linear decoder can reconstruct both numbers and compare them itself. Probe
accuracy therefore measures **operand availability**, not the presence of a decision.
The same argument applies to the 1.000 in §2: it cannot distinguish "the model has
computed the answer" from "the probe can compute it from what is there". The probe
directions are not a stable axis either — cosine between adjacent layers' fitted
directions is 0.12–0.67 (4-shot) and 0.29–0.64 (0-shot) — which is what a decoder
that exploits whatever operand code each layer exposes looks like, not a fixed
truth axis.

The lead this part was asked to test — a latent truth readout that beats the
logit-margin ceiling by bypassing the L18 bias write — is **not supported, and not
falsified either**: on this cell the two are numerically identical at the ceiling,
and the ablation that separates them also shows the probe is not reading a verdict.
What can be said is weaker and clean: the read-position state and the logit margin
carry the same comparison information from L16 onwards, and the model's 0-shot errors
are a threshold placed about 2.9 No-ward of where its own ordering would put it.

## 4. What the 0.620 really is

The ablated rows above decompose Part 26's headline. At 4-shot the ablation moves
the fitted threshold from ≈ 0.0 to **−0.83** — a roughly one-unit No-ward shift of
the whole margin — while the *ordering* of the remaining margins still supports
0.925 with a split-fold threshold (0.950 oracle). So of the 0.375 accuracy lost at
the model's own threshold, about **0.07 is lost ordering** and about **0.30 is the
offset**.

At 0-shot the same ablation moves the fitted threshold from −2.83 to **−1.31**, i.e.
*raises* the margin by about 1.5, and accuracy at threshold 0 goes 0.750 → 1.000 with
no ordering change (honest 0.995 both ways). So L17's attention write at the read
position contributes a signed offset whose sign depends on the shot count: Yes-ward
at 4-shot, No-ward at 0-shot.

This corrects Part 26's and Part 27's phrasing without touching their measurements:

* "removing all 16 L17 attention heads costs 0.375 accuracy" is true at the model's
  own threshold and misleading as a statement about the verdict. The write supplies
  ~0.07 of ordering and ~1.0 of margin offset at 4-shot; most of the accuracy drop is
  the offset crossing the Yes/No cut.
* The mirror-patch result is untouched: replacing the state entering L18 transplants
  the answer (0.305 at L17, below chance), which is a statement about the state, not
  about the ablation sum.
* Part 27's non-additivity result is consistent with this: if the L17 attention and
  MLP writes are offsets of opposite sign, removing one lets the other dominate, and
  the ablation sum is not a component decomposition.

## 5. Does the L17→L18 boundary generalize to value binding?

0-shot binding pool (`b_true`/`b_false`, same table, one symbol, claimed value
differs), 200 items, base **0.905**, mirror patch of the state entering each layer:

| state entering | acc | Δ |
|---|---|---|
| L16 | 0.565 | −0.340 |
| L17 | 0.415 | −0.490 |
| **L18** | **0.155** | **−0.750** |

At L18 the model answers with the partner item's gold 84.5% of the time, so the
binding verdict too is carried by the state entering L18. That is the cross-task
generalization the localization asked for: **the same layer boundary carries the
answer for a second, unrelated yes/no task.** What does *not* generalize is
recomputability. Part 26 measured the comparison mirror patch at L18 as a no-op
(0.990): after L18 the comparison can be recomputed from the still-intact operand
tokens at earlier positions, while binding cannot be recomputed from anything —
its answer exists only in the read-position state. The shared fact is the locus, not
the mechanism.

Head level, comparison at 0-shot (base 0.750, mirror-patching one head's `o_proj`
input slice at the read position):

| head | acc | Δ | note |
|---|---|---|---|
| 17.01 | **0.595** | −0.155 | the order-statistic head (Part 27: 0.675) |
| 17.13 | 0.810 | +0.060 | inverted head (Part 27: 0.315) |
| 17.02 | 0.775 | +0.025 | control |
| 17.07 | 0.765 | +0.015 | control |

17.01 is the carrier at 0-shot as well as at 4-shot, and mirroring its write drops
the cell to near chance (binomial p 8.7e-3 vs 0.5). 17.13's *increase* is consistent
with its inverted sign but is 1.9 standard errors (SE ≈ 0.031 at n = 200), so it is
suggestive, not established. The two controls are within sampling noise of the base.

## 6. The cross-task transfer test is degenerate, and is reported as untested

Applying the comparison probe to binding states without refitting gives 0.500 at
L16 and L17 (p 1.0) — but the Yes-fraction of those predictions is **1.000**, i.e.
the probe answers "Yes" to every binding item and scores 0.500 because the pool is
balanced. In reverse the binding probe answers "No" to every comparison item
(Yes-fraction 0.000). A constant classifier's 0.500 says nothing about whether a
shared truth direction exists; it says the two tasks' read states sit in different
affine regimes. **So "no shared truth direction" is not established by this test.**

The one non-degenerate transfer at 0-shot is comparison → equality: at L16/L17 the
probe reads `e_eq` at 1.000 with Yes-fraction 0.50, dropping to 0.950 at L18 and
0.860 at L19. Both cells are at ceiling themselves (base 1.000), so this is weak
evidence of a comparison-family direction shared by "larger than" and "equal to",
not evidence of a task-general truth axis.

At 4-shot, where the binding base is 0.685, the predictions are no longer constant:
the comparison probe reads binding at 0.630 (Yes-fraction 0.82) and the reverse —
binding probe on comparison — reads **0.210** (Yes-fraction 0.36), i.e. substantially
*worse* than chance. If anything that is anti-alignment between the two tasks'
truth directions, but a reversal at this sample size is one measurement, not a
result.

## 7. Not checked

A pool with real headroom (both attempts saturate, so the probe-vs-ceiling question
is unanswerable here); non-linear probes; probe transfer at 4-shot binding (base
0.685), where the answer geometry may differ; MLP-neuron-level attribution at L17;
any other behaviour family; whether the L17 offset's sign flip is a shot-count effect
or a property of the specific demonstration prefix; any other checkpoint or
quantisation. The oracle thresholds are optimistic by construction; only the honest
split-fold columns are out-of-sample.

## 8. What to run next

The probe question needs a cell where the model's margin ordering is *not* at ceiling,
and this cell cannot provide one at either shot count. The cheapest candidate is a
comparison pool built to defeat the digit-level shortcut (three-digit operands, or
operands sharing a leading digit), which is where the margin should start to err and
a probe could show headroom — or fail to. The second measurement this part makes
available is the binding mirror patch at 4-shot, where the base is 0.685 and the L18
state may or may not still carry the answer. Third, every Part 26 ablation arm can be
re-read with a split-fold threshold; the 0.620 floor is the first case where that
changes the story, and the L00–16 arm (0.500) should be re-checked the same way.
