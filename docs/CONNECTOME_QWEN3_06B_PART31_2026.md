# Part 31 — The 4-shot binding cell, measured where it would be used

Status: measured, frozen `Qwen3-0.6B`, one RTX 4060, no weights touched, no training.
Harness: `harness/cx_bind4.py` (`--stage calib`, `exit`, `reps`, `decode`). Logs:
`logs/cx_bind4_{calib,exit,reps,decode}_n200.log` and the matching `.json`.
Rows: `bind4_curve`, `bind4_exit`, `bind4_reps`, `bind4_decode`, `bind4_layerfit`
in `results/connectome/qwen3-0.6b.db`.

Part 30 left the 4-shot binding cell as "the one clear win left unmeasured"
(base 0.685, oracle 0.795, 50 pairs 0.775) and it priced the exit wrapper on a
prefill-shaped forward at B = 8, T = 14. This part measures that cell alone, in
its own prompt prefix, and times the wrapper on a KV-cached decode step at
batch 1. Two results:

> The 4-shot binding cell's failure is a **read-out** failure, not a computation
> failure. One scalar recovers 6.1 of its 8.4 pp oracle gap (0.698 → 0.759
> ± 0.020, 100 pairs). A closed-form head on the state entering layer 8 reads
> the answer at **0.974 ± 0.009**, i.e. +27.6 pp over the model and +19.2 pp over
> the margin's own oracle, and that head runs the cell at **6.60 ms/token
> instead of 24.49 ms — 3.71×, at depth 8 of 28**. The direction is per cell
> *and per prompt prefix*: fitted at 4-shot it is a coin on the 0-shot pool
> (0.500) and the reverse is a coin too (0.500).
>
> The wrapper's decode speedup (67.1% at depth 10) numerically matches Part 30's
> prefill figure (68.1%) but decomposes differently: at B = 1 the layer weights
> are read at only 73 GB/s, so the saving is per-layer overhead, and the
> 151,936-way vocabulary read is 9.9% of the step rather than 15.1%.

## 1. Method, including one protocol correction

**Pool.** Binding, 4-shot, 200 mirrored pairs (400 items), same `T.build`
construction as every earlier part. A second pool of 100 pairs is kept because
Part 30's quoted numbers are that pool. Base and oracle are partition-free
(the model's own margin at 0, and the best threshold on the same margins).

**The even/odd fold is a symbol split here, and that matters.** Pair index sets
the query symbol: `q = syms[i % 4]`, so even pairs ask only about `p`/`r` and odd
pairs only about `q`/`s`. The two folds are perfectly gold-balanced (100/100
each) and equally hard for the model (0.695 / 0.700), yet a head fitted on one
and tested on the other loses 20–30 pp against a fit whose halves span all four
symbols. So every fitted number below is reported over **10 random pair-halves
(20 fitted/tested directions)**, and the even/odd figure is kept beside it as the
size of that confound. Part 30's model-level numbers are unaffected (base and
oracle do not use a fold), but its *fitted* binding numbers are symbol-split
estimates, as noted below.

**Scalar.** One threshold on the Yes-No margin. `k` pairs means 2k margins;
`100 pairs` is half of the 200-pair pool, tested on the other half.

**Head.** A closed-form ridge on the **final-normed** read-position state
entering depth *d*. The state is normed because that is exactly what a truncated
forward returns, so the wrapper's input and the fitted input are the same
quantity. Fixed relative penalty (`lam = n`), no inner CV, as in Part 30's exit.

**Decode.** Prefill one 4-shot binding prompt (T = 118), then one token per step
against a real `DynamicCache`, B = 1. The wrapper is the model's own modules
with `layers[:d]`, run through the real `Qwen3Model.forward` (rotary, mask,
cache update, final norm) followed by a 1024→2 head; it skips `lm_head`
entirely. Median of 24 CUDA events per shape, with each depth measured once per
round so clock drift is common-mode. Correctness, not reimplementation: the
wrapper's state equals the norm of the state the **full** forward reaches at
layer *d*, with the same cache — **max relative difference 0.00e+00** at depth
12 (and 0.00e+00 at all five depths in the uncached check).

## 2. The scalar: one number buys 72% of the gap, and no more

200-pair pool: base **0.698**, oracle **0.782** (`thr +0.40`). 100-pair pool:
base 0.685, oracle 0.795 (`thr +0.52`), i.e. Part 30's row exactly. Held-out
accuracy over 20 random half-splits:

| fit | mean | sd | range | vs base |
|---|---|---|---|---|
| 1 pair (2 labels) | 0.678 | 0.096 | 0.505–0.780 | −2.0 pp |
| 2 pairs (4) | 0.693 | 0.067 | 0.565–0.785 | −0.5 pp |
| 5 pairs (10) | 0.749 | 0.044 | 0.645–0.810 | +5.1 pp |
| 10 pairs (20) | 0.764 | 0.035 | 0.660–0.825 | +6.6 pp |
| 25 pairs (50) | 0.747 | 0.038 | 0.655–0.815 | +4.9 pp |
| 50 pairs (100) | 0.763 | 0.020 | 0.715–0.795 | +6.5 pp |
| **100 pairs** | **0.759** | **0.020** | 0.710–0.785 | **+6.1 pp** |

* **The 100-pair fit is the plateau, not a step.** It reaches 0.759 ± 0.020 and
  its best split touches the oracle (0.785 vs 0.782); 5 pairs already reach
  0.749. More than ~10 pairs buys nothing measurable.
* **The 2–4-label floor is confirmed under an unbiased protocol.** Two labels
  score 0.678, *below* the model's own 0.698, and 4 labels 0.693: a handful of
  pairs fit the offset to noise. The patch needs ≈5–10 pairs before it pays.
* **The scalar cannot exceed the margin's oracle** (0.782 here), by
  construction: it is a threshold on the same scalar the model already reads.
  Part 30's `0.775 at 50 pairs` reproduces as a symbol-split estimate; the
  random-split value is 0.763 ± 0.020, and the two agree inside one sd.

## 3. The exit head: the answer is already linear at depth 8

Held-out over 20 random half-splits, with the even/odd symbol split beside it:

| depth | random halves | sd | range | parity split | 4-shot → 0-shot | 0-shot → 4-shot |
|---|---|---|---|---|---|---|
| 8 | **0.974** | 0.009 | 0.960–0.990 | 0.772 | 0.500 | 0.500 |
| 10 | **0.984** | 0.007 | 0.970–0.995 | 0.840 | 0.500 | 0.500 |
| 12 | 0.977 | 0.011 | 0.955–0.995 | 0.785 | 0.500 | 0.500 |
| 14 | 0.975 | 0.008 | 0.955–0.990 | 0.685 | 0.500 | 0.535 |
| 16 | **0.988** | 0.008 | 0.970–1.000 | 0.698 | 0.510 | 0.500 |

* **The cell is readable at depth 8** (20 of 28 layers still unrun) at
  0.974 ± 0.009 — 27.6 pp over the model's 0.698 and 19.2 pp over the margin's
  own 0.782 oracle. Deeper buys ~1 pp for 1.5–4 ms. This is Part 28's
  comparison-cell result reproduced on a second cell at a second shot count: the
  verdict is in the state, the logit margin is the lossy part.
* **The head is worth +19.2 pp over the best possible scalar** (0.974 vs the
  0.782 oracle; +21.5 pp over the 0.759 fitted scalar). A threshold cannot fix
  a read-out that has 8.4 pp of headroom; a 1,024-number linear read has
  27.6 pp.
* **The parity column is a 20–30 pp underestimate** and is kept as the warning:
  a fit whose examples do not cover the deployment's symbols loses that much.
  Any statement of the form "this cell is at 0.77" for binding 4-shot is a
  statement about a symbol split, not about the cell.
* **The direction is prefix-specific, not a shared truth direction.** Both
  shot-count transfers are 0.500 (a constant classifier) at every depth except
  two +1–3.5 pp cells inside one standard error. The head fitted on the same
  cell under the other prefix reads nothing, which is the per-cell, per-prefix
  claim with a second axis of evidence.

## 4. The wrapper on a decode step at batch 1

Full decode step **24.49 ms** (28 layers + final norm + `lm_head`), T = 118,
medians of 24 events, depths interleaved:

| depth | wrapper | saving | speedup | layers skipped |
|---|---|---|---|---|
| 8 | **6.60 ms** | 0.730 | **3.71×** | 20 / 28 |
| 10 | 8.06 ms | 0.671 | 3.04× | 18 / 28 |
| 12 | 9.54 ms | 0.610 | 2.57× | 16 / 28 |
| 14 | 11.14 ms | 0.545 | 2.20× | 14 / 28 |
| 16 | 12.55 ms | 0.487 | 1.95× | 12 / 28 |

The wrapper is `0.66 ms + 0.747 ms/layer` (rms 0.07 ms over seven depths). That
is **73 GB/s** for one layer's 54.5 MB, against **256 GB/s** for the 622 MB
`lm_head` read (2.43 ms, 9.9% of the step). So at B = 1 the per-layer cost is
launch/overhead-bound, not bandwidth-bound, and the wrapper's saving is almost
exactly the layer fraction. The head read costs **13.0 µs** (0.05% of the step);
with zero layers executed the step could not go below 3.09 ms (≈7.9×).

Part 30's prefill-shaped figures are therefore not wrong, but they are not the
deployment number either:

| | full | depth 10 | saving | why the saving exists |
|---|---|---|---|---|
| prefill, B = 8, T = 14 | 29.22 ms | 9.31 ms | 0.681 | layers **and** the 15.1% vocabulary read |
| **decode, B = 1, T = 118** | **24.49 ms** | **8.06 ms** | **0.671** | per-layer overhead; vocabulary read is 9.9% |

The two percentages agree within a point; the composition does not. The honest
deployment sentence is the measured one: *at depth 10 the wrapper is 3.04× at
batch-1 decode, and at depth 8 — where this cell's accuracy is already
0.974 — it is 3.71×.*

## 5. What this makes the cell able to do

All per cell and per prefix, each fitted on labelled pairs, nothing trained:

| configuration | accuracy | price |
|---|---|---|
| model's own read-out, binding 4-shot | 0.698 | — |
| + one scalar, 100 pairs | 0.759 ± 0.020 | 200 labels, 1 number |
| + head at depth 8 | **0.974 ± 0.009** | 200 labels, 2,048 numbers, 13.0 µs/step |
| + head at depth 8, decode step | same 0.974 at **6.60 ms/token (3.71×)** | the same head |
| margin oracle (single threshold, test fold) | 0.782 | optimistic bound on any scalar |

So the 4-shot binding cell is not a cell that "cannot be fixed": it is a cell
whose verdict is present at layer 8 and whose Yes/No margin is a poor reader of
it. A deployment that owns this template can trade 100 labelled pairs for +27.6
pp and 3.7× on this card. It cannot carry that head to another cell, another
shot count, or a symbol set the fit did not cover — and the scalar, at its
ceiling, buys only 72% of the gap the head closes completely.

## 6. Not checked

Decode timing at other cache lengths and other prompts (one prompt, T = 118,
B = 1; attention cost grows with context but the layer/launch part dominates at
this length); decode at B > 1; whether the exit decision composes with the
scalar, or with generation quality (only the per-step read and its timing were
measured, not text produced under the wrapper); the 0-shot binding exit numbers
from Part 30 under the random-half protocol — they use the same pair-index
construction, so they are probably symbol-split *underestimates* too, and the
0.905 at depth 8 should be re-priced; other depths than 8–16 and depths between
16 and 27; a per-depth inner CV for the ridge (fixed relative penalty); other
cells (comparison, equality, fact, deduction — comparison's pair index does not
set the operand roles, so its even/odd folds are ordinary item splits, but that
is an argument, not a measurement); symbol hold-outs other than the parity
split; anything outside this checkpoint, prompt template and card.

## 7. What to run next

1. **Re-price Part 30's 0-shot exit table under random pair-halves.** The
   symbol confound is a property of `T.build`, not of this part: every fitted
   binding number in Parts 25–30 shares it, and the direction of the bias is
   known (downward).
2. **Symbol coverage curve**: fit on 1, 2, 3 of the four query symbols and test
   on the rest, to turn "cover the deployment's symbols" into a number.
3. **Decode-shaped price for the comparison cell** (its depth-6 exit was
   measured only in prefill), and B > 1, where the layer read returns toward
   the bandwidth-bound regime of Part 30.
4. **Compose the scalar and the head** on one held-out pool, in both orders, to
   price the wrapper as one piece.
