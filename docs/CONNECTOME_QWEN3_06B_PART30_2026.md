# Part 30 — The applications, with their price measured

Status: measured, frozen `Qwen3-0.6B`, one RTX 4060, no weights touched, no training.
Harness: `harness/cx_apply.py` (`--stage calib`, `--stage exit`). Logs:
`logs/cx_apply_calib_s0_n100.log`, `logs/cx_apply_exit_s0_n100.log` and the
matching `.json` files. Rows: tables `cmp_calib`, `cmp_thresh`, `cmp_exitapp`,
`cmp_clock`, `cmp_vocab` in `results/connectome/qwen3-0.6b.db`.

Parts 26–29 localized the circuit and each part proposed a use for it. Part 29
closed by naming the price a use has to pay: a head fitted per cell, and a
wall-clock measurement rather than a layer count. This part pays both:

> the two applications are real, cheap, and **per cell**. One scalar fitted on
> 10–100 labelled pairs recovers the 0-shot comparison cell to 0.995 and the
> 0-shot binding cell to its entire 0.960 oracle. A closed-form exit head at
> depth 10 holds the comparison cell at 1.000 and removes **68.1%** of the
> forward's wall clock on this card. Neither transfers: a comparison head applied
> to binding is a coin (0.500), a threshold fitted at 0-shot is 0.605 at 4-shot,
> and a 4-shot scalar applied to 0-shot costs 11 pp. So the model can be made
> more accurate and ~3× faster with closed-form per-cell heads and no training —
> as n cells, each with its own 1,024 numbers and one scalar.

## 1. Method

**Pools.** Two cells, two shot counts: comparison 0-shot (base 0.750) and 4-shot
(0.995), binding 0-shot (0.905) and 4-shot (0.685), 200 mirrored items each
(100 pairs). `cmp0/cmp4/bind0/bind4` below name `(cell, shots)`.

**Folds, for every held-out number.** Even pairs fit, odd pairs test, and the
reverse; the reported figure is the mean of both folds. The two members of a
mirrored pair share operands and differ in gold, so the test set never shares a
pair with the fit set.

**Calibration patch.** One scalar: the threshold that maximises accuracy on the
fit fold's Yes-No margins, applied to the test fold. The curve offers that fit
*k* balanced pairs (2k margins) taken evenly across the fit fold; `all` is every
fit-fold pair, i.e. Part 28's honest cut. The transfer matrix fits the scalar on
**all** margins of the source pool and applies it unchanged to the destination
(so the source side is in-sample, the destination side is not).

**Exit head.** A closed-form ridge on the read-position state entering depth *d*
(fixed relative penalty, as in Part 29), fitted on the even pairs of a cell and
tested on its odd pairs (the `own` columns), then fitted on all items of one cell
and applied to the other cell (**no refit**, the `→` columns). Depth *d* means the
state after *d*−1 decoder layers, i.e. the input of layer *d*.

**Clock.** A truncated forward that raises at layer *d*'s input, so it executes
embedding, mask/rotary and layers 0…*d*−1 for real and nothing else. It is
verified against the state captured in a full forward at the same position:
**max relative difference 6.99e-07**, so the timed truncated forward is the full
forward minus exactly the layers it skips, not a reimplementation. Timing is the
median of 10 CUDA events after 3 warm-ups, B = 8 measured prompts, T = 14
tokens: a **full, uncached forward**, not a KV-cached single decode step.

## 2. The calibration patch: cheap, and only per cell

Held-out accuracy of one threshold fitted on *k* pairs from the fit fold
(`base`: the model's own read-out on the same test fold; `oracle`: the best cut on
the test fold itself, optimistic by construction):

| pool | base | oracle | 2 | 4 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|---|
| cmp0 | 0.750 | 1.000 | 0.760 | 0.845 | 0.880 | 0.930 | **0.980** | **0.995** |
| cmp4 | 0.995 | 1.000 | 0.795 | 0.820 | 0.970 | 0.985 | 0.985 | 0.995 |
| bind0 | 0.905 | 0.960 | 0.890 | 0.920 | **0.960** | 0.945 | 0.960 | 0.955 |
| bind4 | 0.685 | 0.795 | 0.585 | 0.665 | 0.690 | 0.760 | **0.775** | 0.760 |

Three things follow, and one of them is a warning rather than a win:

* **The 0-shot comparison cell is recovered in full.** A single number buys
  **+23 pp at 50 pairs** (0.750 → 0.980) and +24.5 pp at 100 (0.995), i.e. the
  whole Part 28 correction, without any training. This is a deployment-grade
  patch for that cell: one scalar, 50–100 labelled pairs, no weights changed.
* **The 0-shot binding cell reaches its whole headroom for free.** Its oracle is
  only +5.5 pp above base, and **10 pairs already reach 0.960** — the patch saturates
  at its ceiling with a tenth of the comparison cell's labels.
* **Do not fit the scalar on 2–4 pairs.** On every 4-shot pool those fits are
  *worse than no patch* (comparison 0.795/0.820 against 0.995; binding
  0.585/0.665 against 0.685). A handful of examples fit the offset to noise, so
  the patch has a floor of about 10 pairs, not 2.

Threshold transfer, fitted on the whole source pool and applied unchanged
(`dst at thr 0` = the destination's own uncorrected accuracy):

| fit → apply | threshold | accuracy | dst at thr 0 |
|---|---|---|---|
| cmp0 → cmp4 | −2.83 | **0.605** | 0.995 |
| cmp4 → cmp0 | +0.01 | 0.750 | 0.750 |
| bind0 → bind4 | +0.16 | 0.720 | 0.685 |
| bind4 → bind0 | +0.52 | 0.795 | 0.905 |
| cmp0 → bind0 | −2.83 | **0.500** | 0.905 |
| bind0 → cmp0 | +0.16 | 0.700 | 0.750 |
| cmp4 → bind4 | +0.01 | 0.685 | 0.685 |
| bind4 → cmp4 | +0.52 | **1.000** | 0.995 |

The transfer is null or destructive everywhere:

* **Across cells it is degenerate**: comparison's −2.83 threshold sends every
  binding item to Yes (0.500, a constant classifier) exactly as Part 28's
  cross-task probe did, and binding's +0.16 costs comparison 5 pp.
* **Across shot counts it is worse than null**: the 0-shot threshold costs the
  4-shot comparison cell **39 pp** (0.995 → 0.605), and the 4-shot binding
  threshold costs the 0-shot cell 11 pp (0.905 → 0.795). The offset's sign is a
  property of the *shot count* (Part 28: −2.83 at 0-shot, ≈ 0 at 4-shot), so a
  scalar fitted under one prompt prefix is not the other's.
* The one non-negative cross cell, bind4 → cmp4 at 1.000, is a no-op: +0.5 pp over
  0.995 is within one standard error (SE ≈ 0.005 at n = 200).

So the calibration patch is a **per-cell, per-shot recalibration**, not a universal
offset. Its price is one scalar and ~10–100 labels, and the model needs one fit
per cell it is deployed on.

## 3. The early exit: per cell, and most of the saving is the read

Held-out accuracy of a closed-form head at each depth (`own`: fitted and tested
on that cell's own pairs; `→`: fitted on one cell, applied to the other with no
refit):

| depth | cmp own | cmp → bind | bind own | bind → cmp | layers skipped |
|---|---|---|---|---|---|
| 6 | 0.995 | 0.500 | 0.725 | 0.500 | 22 / 28 |
| 8 | 0.995 | 0.500 | **0.905** | 0.500 | 20 / 28 |
| 10 | **1.000** | 0.500 | 0.840 | 0.500 | 18 / 28 |
| 12 | 1.000 | 0.500 | 0.845 | 0.500 | 16 / 28 |
| 16 | **1.000** | 0.535 | **0.925** | 0.500 | 12 / 28 |

* **The comparison cell exits at depth 6.** 0.995 at depth 6 and 1.000 at
  depth 10, against the 0-shot cell's own 0.750: on this cell an exit head is
  free in accuracy from depth 6 on, as Part 29 measured. (The 0.995 at depth 6
  numerically matches the *4-shot* full-model figure on this cell; that is a
  coincidence of values across shot counts, not evidence that the exit
  reproduces the 4-shot model.)
* **The head serves one cell, not a family.** Applied to the other cell it is
  0.500 at every depth (a constant classifier, Yes-fraction 1.0 or 0.0): the
  comparison direction is not the binding direction. This is Part 29's "the head
  answers the *cell*" with a second cell as the test, and the test is null.
* **Binding cannot exit early for free.** Its own head only reaches base 0.905 at
  depth 8 (equal, not better), and beats it by +2 pp at depth 16 — within one
  standard error (SE ≈ 0.031 at n = 200). An exit there saves 12 layers but not
  the accuracy.

Wall clock, B = 8, T = 14, full forward 29.22 ms, medians of 10 events:

| depth | truncated | saving | layer fraction | saving − fraction |
|---|---|---|---|---|
| 6 | 5.75 ms | **0.803** | 0.214 | +0.589 |
| 8 | 7.37 ms | 0.748 | 0.286 | +0.462 |
| 10 | 9.31 ms | **0.681** | 0.357 | +0.324 |
| 12 | 10.66 ms | 0.635 | 0.429 | +0.206 |
| 16 | 14.16 ms | 0.515 | 0.571 | −0.056 |

The saving is *larger* than the fraction of layers skipped, and the excess is the
vocabulary read: the model's own unembedding is a 151,936-way read, and a forward
pays for it once over the whole sequence. Measured directly on the same (B, T)
shape, final norm + `lm_head` costs **4.42 ms = 15.1% of the forward**. With the
truncation fixed at depth *d*, the per-layer cost from the five points is
**0.84 ms/layer** and the pre-layer fixed cost **0.70 ms**, so depth 10 is
0.70 + 8.4 (layers 0–9) + 15.1 (18 skipped layers) + 4.42 (read) ≈ 28.6 ms of
29.2 ms, closing to ~2%. The exit wrapper pays **16.5 µs** per step for its head
read (including launch), i.e. **0.06%** of the forward.

Two honest qualifications:

* The saving is measured on a **full, uncached forward over 8 prompts**, not on a
  single KV-cached decode step. In a decode step the vocabulary read is amortised
  over one token and the late layers are still executed unless skipped, so the
  relative saving will differ; nothing here measures it.
* The 4-shot columns were not timed. This is a 0-shot measurement of a 0-shot
  head.

## 4. What this makes the model able to do

Only the composition of the two measured pieces, each per cell, each fitted on a
few hundred closed-form numbers, no training:

| cell | accuracy before | after | price |
|---|---|---|---|
| comparison, 0-shot | 0.750 | **0.995** (one scalar, 100 pairs) | 100 labelled pairs, 1 number |
| binding, 0-shot | 0.905 | **0.960** (its oracle; 10 pairs) | 10 labelled pairs, 1 number |
| comparison, 0-shot, exit at depth 10 | 0.750 | **1.000** at 31.9% of the forward | 100 pairs, 1,024 numbers, 16.5 µs/step |
| binding, 4-shot, one scalar | 0.685 | 0.775 (50 pairs) | 50 labelled pairs, 1 number |

So the small model can be *made* more accurate at 0-shot — the comparison cell
gains +24.5 pp and the binding cell closes its whole oracle gap — and the
comparison cell can be run at ~3.1× the throughput (1 / 0.319) at the same
accuracy, with no weight edit and no SGD. It cannot be shipped as one patch: the
price is per cell and per prompt prefix, and the exit head is per cell too.
That is the honest form of "more powerful": two fitted directions and two
scalars per behaviour family, not one universal fix.

## 5. Not checked

KV-cached decode timing for the exit wrapper (the 68.1% is a prefill-shaped
forward); 4-shot timing and 4-shot exit heads; cells other than comparison and
binding (equality, fact, deduction, copy suppression — each would need its own
fit); whether one head can serve several cells (both directions tested here are
null); whether the calibration scalar and the exit head compose without
interaction (each was measured alone); a per-depth inner CV for the exit ridge
(the relative penalty is fixed, as in Part 29); depths between 16 and 27 and the
raw lens at the exit depths; anything outside this checkpoint, this prompt
template, this card. Transfer thresholds are fitted on the whole source pool, so
the four-shot transfer rows are in-sample on the source side; only the destination
side is out-of-sample there.

## 6. What to run next

1. **Time the exit wrapper on a KV-cached decode step**, where the 151,936-way
   read is amortised over one token. The application's real speedup is there, and
   the prefill number bounds it from above.
2. **The 4-shot binding cell is the one clear win left unmeasured**: base 0.685,
   oracle 0.795 and 50 pairs reach 0.775. A 100-pair fit and a 4-shot exit head
   would say whether that cell can be fixed as cheaply as the 0-shot ones.
3. **One head over several cells**: fit on comparison plus binding pooled and
   test on equality, to see whether any pair of cells shares a direction
   (Part 28's comparison → equality transfer, 0.950 at L18, is the only
   non-degenerate transfer in the record, and it is untested at 4-shot).
4. **Compose the two pieces** on one held-out pool (scalar then exit head, and
   the reverse) to price the wrapper as a whole rather than as two parts.
