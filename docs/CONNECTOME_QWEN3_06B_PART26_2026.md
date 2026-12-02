# Part 26 — Localizing numerical comparison: a layer writes the verdict, no head does

Status: measured, frozen `Qwen3-0.6B`, one RTX 4060, no weights touched, no training.
Harness: `harness/cx_cmp.py`. Logs: `logs/cx_cmp_read_s4.log`,
`logs/cx_cmp_patch_e_gt_s4_L{0-13,14-20,21-27}.json`, `logs/cx_cmp_patch_e_gt_s0_L15-19.json`,
`logs/cx_cmp_layers_*`, `logs/cx_cmp_ablate_e_gt_s4_L17-17.json`,
`logs/cx_cmp_joint_e_gt_s4_k*.json`. Rows: table `cmp_local` in
`results/connectome/qwen3-0.6b.db`.

## 1. What this part asks

Part 25 ranked numerical comparison first for localization: it is the strongest
behaviour in the triage battery, its readout is one token, its pool is mirrored so
every ordering has its opposite gold, and — unlike the speaker battery — its trigger
is not a lexical role marker.

    Question: Is 83 larger than 47?
    Answer:

Readout `logit(" Yes") − logit(" No")` at the next token, the Part 24/25 readout.
Pool: 200 items at 4-shot (100 mirrored pairs), 0.995 accuracy (199/200), mean margin
−0.366; and the same items at 0-shot, 0.750 (150/200).

The question is not "which heads fire" but "which component writes the answer the
readout reads". Four probes, cheapest first: a logit lens, exact direct logit
attribution per head, causal ablation at the read position, and a mirror patch that
transplants the read-position state between the two orderings of the same numbers.

## 2. Method

**Read.** One batched pass over the pool capturing each layer's output at the item's
last real token, each `o_proj` input and each `down_proj` input there. The final
RMSNorm is homogeneous, so `logit_yes − logit_no = u · x` with `x` the residual before
the norm and `u = (w_yes − w_no) · gain / rms`. Every head's write `c = W_O[:, head] a`
contributes exactly `u · c`, so attribution is additive and falsifiable: embedding +
all 448 heads + all 3072×28 MLP neurons must reproduce the margin. It does, to
**max |gap| 5.5e-5**.

**Rank statistic.** Mean DLA cancels over a mirrored pool, because a head carrying the
truth writes + for gold-Yes items and − for gold-No. Heads are ranked by
`align = mean(DLA · s)` with `s = ±1` by gold, and `|dla|` is reported separately so a
large constant write is not confused with a truth-carrying one.

**Ablate.** Zero a head's `o_proj` input slice at the read position only, one forward
per head or per set. Because the intervention is at the last token, nothing the prompt
encoding depends on changes; only the readout's inputs do.

**Patch.** Replace the state *entering* layer `l` at the read position with the state
from a donor item, in three conditions: the **mirror** partner (same two numbers,
opposite gold), a **same-gold** item from a different pair, and an **opp-gold** item
from a different pair. If the patched state determines the answer, the margin follows
the donor's gold; if it does not, the target keeps its own.

At a 0.995 ceiling accuracy is a blunt instrument, so causal runs also report
**truth-drop**: `mean(s · (m_ablated − m_base))`, the loss of gold-aligned margin. A
constant shift contributes 0 because the pool is balanced, so this measures the
differential, truth-correlated change.

## 3. The lens: the answer is readable at L23

| layer | lens acc | lens margin | | layer | lens acc | lens margin |
|---|---|---|---|---|---|---|
| L14 | 0.500 | −0.930 | | L21 | 0.740 | +3.541 |
| L15 | 0.670 | −0.351 | | L22 | 0.895 | +2.303 |
| L16 | 0.500 | −1.333 | | **L23** | **0.995** | −0.450 |
| L17 | 0.635 | +1.414 | | L24 | 1.000 | −0.772 |
| L18 | 0.500 | **+5.553** | | L25 | 0.880 | −2.375 |
| L19 | 0.680 | +3.369 | | L26 | 1.000 | −1.063 |
| L20 | 0.635 | +3.513 | | L27 | 0.995 | −0.366 |

Two things stand out. The answer becomes linearly decodable at **L23** and nowhere
before — 0.895 at L22 is the last partial step. And L18 carries a large *positive*
margin (+5.55) while decoding 0.500: the L18 residual is not the answer, it is a
Yes-leaning bias, which is the same structure Part 24 found on arithmetic verification
(a +5.19 jump at L18 with no decoded answer). Two different tasks, same layer, same
signature.

## 4. Direct attribution: the write is late and small

Top heads by `align` (DLA to the Yes−No logit at the read position, in nats):

| head | align | mean \|DLA\| |
|---|---|---|
| 23.6 | +0.256 | 0.272 |
| 23.11 | +0.173 | 0.601 |
| 23.7 | −0.129 | 0.138 |
| 24.9 | +0.126 | 0.157 |
| 25.11 | +0.111 | **2.060** |
| 25.0 | +0.087 | 0.363 |
| 23.3 | +0.073 | 0.080 |
| 21.12 | +0.071 | 0.077 |

The direct write is concentrated at L23–L25, consistent with the lens appearing at
L23. Note 25.11: the largest absolute write in the model at this position (2.06 nats)
but only +0.111 aligned — it is a big constant push, not a verifier. Note also how
small the aligned values are: no single head writes more than a quarter nat in the
direction of the truth.

## 5. Causal test 1: no head is necessary

Single-head ablation at the read position, L17 and L23 (the causal layer and the
largest-DLA layer), all 16 heads each:

* L17: no head moves accuracy by more than 0.005; largest mean |Δmargin| 0.332 (17.13).
* L23: no head moves accuracy at all; largest mean |Δmargin| 0.209 (23.11).

Joint ablation, against five random 8-head sets drawn from all 448:

| set | acc | Δacc | truth-drop |
|---|---|---|---|
| top-8 by \|align\| (23.6, 23.11, 23.7, 24.9, 25.11, 25.0, 23.3, 21.12) | 0.980 | −0.015 | +0.193 |
| random 8, five draws | 0.995–1.000 | −0.005…+0.005 | −0.547…+0.339 |
| all 16 heads of L23 | 0.960 | −0.035 | −0.183 |
| all 16 heads of L17 | **0.620** | **−0.375** | **−1.199** |

The DLA shortlist is indistinguishable from random ablation: its truth-drop (+0.193)
sits inside the control range (−0.547 to +0.339), and two random draws score higher.
Whatever L23–L25's direct write is doing, removing it does not remove the behaviour.
Direct logit attribution and causal necessity come apart here, and the ablation is the
tiebreaker.

The layer-level test is where the signal is, but layer-level ablation is a **capacity**
test, not a specificity test: zeroing all 16 heads at the read position of L0 also
destroys the behaviour (acc 0.495), because that removes the token's entire attention
input. The informative comparison is against other layers, not against chance:

| layer | all-heads acc | | layer | all-heads acc |
|---|---|---|---|---|
| L00 | 0.495 | | L16 | 0.960 |
| L06 | 0.970 | | **L17** | **0.620** |
| L09 | 0.980 | | L23 | 0.960 |
| L11 | 0.650 | | L25 | 0.965 |
| L14 | 0.975 | | others (0–27) | 0.990–1.000 |

L17 is the only mid-to-late layer whose removal costs more than three points; L11's
0.650 shows an early break too, which is why §7 adds a second task.

## 6. Causal test 2: the verdict becomes sufficient at L17–L18

Patching the state entering layer `l` at the read position, 200 directed transfers per
layer, three donor conditions:

| layer | mirror | same-gold | opp-gold |
|---|---|---|---|
| L14 | 0.000 | 0.995 | 0.000 |
| L15 | 0.000 | 0.995 | 0.005 |
| L16 | 0.015 | 1.000 | 0.010 |
| **L17** | **0.305** | 1.000 | **0.365** |
| **L18** | **0.990** | 1.000 | **0.990** |
| L19 | 0.995 | 1.000 | 1.000 |
| L20–L27 | 0.995 | 0.995–1.000 | 0.995–1.000 |

Read the mirror and opp-gold columns against the *no-transfer* baseline of
`1 − 0.995 = 0.005`: below L17 the donor's answer does not travel at all, at L17 it
travels one time in three, and from L18 it travels essentially always. The same-gold
column is the control that must stay at 1.000 — the target's own answer is unchanged
when the donor has the same answer — and it does.

So the comparison verdict is **causally sufficient at L17 and complete at L18**, while
being **linearly readable only at L23**. Causal availability precedes decodability by
five layers: the model can use a verdict at L18 that no linear read of the residual
recovers until L23. A lens-only localization would have missed the boundary by five
layers and named the wrong component.

Within L17 the work is distributed. All 16 heads removed: 0.620. Heads 0–7 removed:
0.945. Heads 8–15 removed: 0.995. No single head: ≤0.005 accuracy change. There is no
sparse head circuit to name at this readout; the unit that is necessary is the layer's
aggregate attention write.

## 7. Controls

**Second task, same layer.** Equality ("Is 76 equal to 67?") has no mirror pool, so
the patch test does not apply, but the ablation does: all 16 heads of L17 take it from
**1.000 to 0.810** against random 16-head controls at 0.980–1.000. L17 is not a
fact-verification artifact; it is the layer where this family's verdict is written.

**0-shot.** The same patch on the same items at 0-shot (base 0.750) transfers only
partially: mirror 0.285 at L15 (no-transfer baseline 0.25), 0.500 at L16–L17, 0.630 at
L18, 0.640 at L19. The read-position state is not sufficient there. That is consistent
with what the patch does mechanically — later layers can still attend to the target's
own number tokens — and it means the L17/L18 boundary as measured is a property of the
**4-shot** computation, not of comparison in general. The 0-shot answer resists a
last-position-only intervention, so it is produced from more than one position.

**What the patch cannot separate.** A transplanted state carries the donor's verdict
*and* its content. The design shows the state is sufficient to determine the answer;
it does not show the state is a pure verdict, because a downstream layer could
recompute from transplanted evidence. Separating those needs a patch at the number
positions, which this part did not run.

## 8. What the numbers say

1. **The comparison decision is written at L17 and is complete by L18**, in the
   attention write at the read position. L17's aggregate write is the largest single
   increment in the read-position state (0.995 → 0.620) and its state is sufficient to
   carry the answer into the remaining layers. Part 27 adds two corrections: the
   *necessary* part is the whole early stack (zeroing L00–L16 attention gives exactly
   0.500), and the 0.620 floor is that stack with L17's MLP write still in place —
   zero-write ablations at one position are not additive (L17 attn + L17 MLP = 0.955).
2. **The heads are redundant.** 16 separate ablations at L17 do nothing; halves do
   little; only the whole set matters. A per-head circuit claim is not supported by
   this readout, and the honest unit is the layer.
3. **Direct attribution misled.** The heads that write most directly to the Yes−No
   logit (L23–L25) are causally inert, and the layer that is causally decisive (L17)
   has almost no direct DLA. DLA measures the last hop, not the decision.
4. **Decodability is late, sufficiency is early.** Lens 0.500 until L22, 0.995 at L23;
   patch complete at L18. Any localization that ranks components by linear
   decodability would place this circuit five layers too late.
5. **L18 is a bias layer in both tasks measured so far.** Part 24 found a +5.19
   Yes-margin jump at L18 on arithmetic verification; here the L18 lens margin is
   +5.55 with accuracy 0.500. Same layer, same sign, two tasks — a reusable motif, not
   a comparison-specific component.

This is a narrower result than a head-level circuit and a more durable one: it is a
two-number claim (layer, sufficiency) with a falsifier that was run (the mirror patch)
and a control that would have failed if the effect were generic (same-gold, 1.000).

## 9. What this means for the plan

* Comparison is localized at the **band** level, so the next step is not more heads but
  a narrower question: what does L17 read? Attention from the read position to the two
  number tokens is the obvious next measurement, and it is one capture pass.
* The speaker battery (Part 25/25b) should not be localized per-head for the same
  reason: the DLA-visible heads there would likely be equally inert.
* Value binding at 0-shot (Part 25: 1.000 vs 0.190, presence 0.79) is the next cell,
  and it has a natural minimal pair — the same table with the queried symbol swapped —
  so the patch design transfers directly.

## 10. Not checked

Per-neuron (MLP) attribution: the DLA identity includes MLP writes and closes to 5.5e-5,
but neurons were not ranked or ablated. The MLP half is now measured at *whole-write*
level in Part 27 (L17 MLP 0.980, L18 MLP 1.000, and non-additive when combined with
the attention ablation), and what L17 attends to is measured there too: the operand
tokens, at 3–6× chance, with two heads carrying order information (0.675 and an
inverted 0.315). Part 27 also qualifies §8 item 1: the *necessary* part is the whole
early stack (L00–L16 attention → 0.500), and the 0.620 floor is that stack with
L17's MLP write still in place. Full single-head sweeps
beyond L17 and L23; the "no head is necessary" claim rests on those two layers plus the
top-8 DLA set. A patch test on equality (no mirrored pool, so the design does not
apply). A 0-shot layer profile and 0-shot DLA. Whether the transplanted state is a
verdict or evidence (§7). Any other checkpoint, quantisation or hardware.
