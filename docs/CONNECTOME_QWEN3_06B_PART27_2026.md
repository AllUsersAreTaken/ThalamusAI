# Part 27 — What L17 reads, and why ablating its heads leaves 0.620

Status: measured, frozen `Qwen3-0.6B`, one RTX 4060, no weights touched, no training.
Harness: `harness/cx_operand.py`. Logs: `logs/cx_operand_attn_s4.log`,
`logs/cx_operand_attn_s4_n200.json`, `logs/cx_operand_cut_s4_n200.json`. Rows:
tables `cmp_operand` and `cmp_cut` in `results/connectome/qwen3-0.6b.db`.

Part 26 left two questions open:

1. does L17's attention read the two operands, or only commit a verdict computed
   earlier? — because a head that reads numbers is a comparison head, and the mirror
   patch alone could not say which;
2. why does zeroing all 16 of L17's head writes at the read position stop at
   **0.620** for a balanced pool, when chance is 0.500 and L17 is the layer the
   patch test singled out?

Both are answered here in one script, on the same 200 mirrored items, 4-shot.

## 1. Method

**Operand spans.** The two numbers occupy only digit-bearing tokens, and the prompt
carries the demonstration prefix, so the prefix plus the text is asserted to
reproduce each item's ids before any index is used. Whitespace tokens overlap both
operands and are excluded. Chance mass per head is the operand token count over the
attended token count, **0.051**.

**Attention readout.** Mass from the item's read position (`Answer:`) to each operand
span, per layer and head at L15–L19, plus the **order statistic**: does
`mass(first) − mass(second)` predict the answer (first number larger ⟺ "Yes") over
the mirrored pool, at a balanced 0.500 baseline?

**Cuts.** Zero the attention write (all 16 heads' `o_proj` input slice) and the MLP
write (`down_proj` input) at the read position only, singly and in combination. The
read position is the item's last real token, so the prompt encoding is untouched.

## 2. L17 reads the operands

Mass from the read position to the two numbers, 4-shot, chance 0.051:

| head | mass first | mass second | both | × chance | order acc (p) |
|---|---|---|---|---|---|
| 17.11 | 0.029 | 0.260 | 0.289 | **5.6×** | 0.500 (1) |
| 17.14 | 0.028 | 0.214 | 0.242 | 4.7× | 0.500 (1) |
| 17.01 | 0.094 | 0.084 | 0.179 | 3.5× | **0.675 (8.3e-7)** |
| 17.10 | 0.029 | 0.142 | 0.171 | 3.3× | 0.500 (1) |
| 17.09 | 0.059 | 0.087 | 0.145 | 2.8× | 0.560 (0.10) |
| 17.03 | 0.043 | 0.096 | 0.139 | 2.7× | 0.525 (0.52) |
| 17.07 | 0.011 | 0.013 | 0.024 | 0.5× | 0.590 (0.013) |
| 17.13 | 0.019 | 0.019 | 0.037 | 0.7× | **0.315 (1.8e-7)** |

Two facts, and they are different facts:

* **L17 gathers the numbers.** Six of its sixteen heads put 2.7–5.6× the chance mass
  on the operand spans, and L15–L19 are the same shape: attention at the read
  position is not spread evenly over the prompt. So L17 is not merely committing an
  upstream verdict; the operands are physically present in what it reads.
* **At least one head is order-sensitive.** 17.01's first-minus-second asymmetry
  predicts the gold answer 0.675 of the time (135/200, p 8.3e-7) while its total
  operand mass is not the largest. And 17.13 predicts it *inverted*, 0.315
  (p 1.8e-7). A pair of heads sorting the same two numbers in opposite directions
  is what a comparison feature looks like, and it is not something a mass-only
  account would produce.

The caveat is real: attention mass on the operand tokens can be salience — they are
rare tokens in a repetitive prompt — and mass alone cannot separate reading from
looking. The order statistic is what does the separating, and it is carried by two
heads out of sixteen, at 0.675 and 0.315 rather than at 1.0 and 0.0.

## 3. Where 0.620 comes from

Same items, baseline accuracy 0.995. Arms are zero-writes at the read position.

| arm | acc | Δ | truth-drop |
|---|---|---|---|
| L17 attn (all 16 heads) | 0.620 | −0.375 | −1.199 |
| L17 MLP | 0.980 | −0.015 | −0.228 |
| L18 MLP | 1.000 | +0.005 | +0.012 |
| L18 attn | 0.995 | 0.000 | +0.044 |
| L16 + L19 attn | 0.970 | −0.025 | −0.804 |
| **L00–16 attn** | **0.500** | **−0.495** | −1.788 |
| L00–16 attn + L17 attn | 0.500 | −0.495 | −1.797 |
| **L18–27 attn** | 0.585 | −0.410 | −0.849 |
| **L17 attn + L18–27 attn** | **0.620** | −0.375 | −1.621 |
| L17 attn + L17 MLP | **0.955** | −0.040 | −1.160 |
| L17 attn + L18 attn | 0.915 | −0.080 | −1.214 |
| L17 attn + L18 MLP | 0.895 | −0.100 | −1.189 |
| L17 attn + L18 attn + L18 MLP | 0.925 | −0.070 | −1.009 |
| L17 attn + L17 MLP + L18 attn + L18 MLP | 0.560 | −0.435 | −0.934 |

**The floor is the early stack, not a residual circuit.** Removing the attention
writes of L00–L16 at the read position gives exactly chance, 0.500, and adding L17
does not move it. Everything the read position has gathered about the two numbers
arrived through L00–L16; L17's write is an increment on top of that accumulation,
the largest single one (−0.375), not the whole computation.

**It is not later recomputation.** Zeroing L17's write *and* L18–27's writes leaves
0.620, exactly where L17 alone left it. L18–27 cannot rebuild what L17's increment
removed; on their own they are worth 0.585, so they are necessary too but not
substitutes. Part 26's L18-only ablation (0.995) was a single-layer redundancy, not
evidence that the late stack is irrelevant.

**The ablation is not additive, and that is the real methodological result.** Adding
the L17 MLP ablation to the L17 attention ablation *raises* accuracy from 0.620 to
0.955; all four ablations give 0.560, worse than L17 attention alone. At the read
position the L17 MLP write leans "No" and the attention write leans "Yes", so
removing one lets the other dominate. A zero-ablation at a single position therefore
does not identify a circuit unit here — it moves a sum with opposing terms — and any
per-component effect read from these arms is an increment in a sum, not a component
of a factorised circuit. Part 26's mirror patch remains the valid causal design
because it *replaces* the read-position state rather than subtracting a term from it,
and it is monotone (0.00 / 0.305 / 0.990 across L16 / L17 / L18).

## 4. What this corrects in Part 26

* "L17 is necessary" is too strong as stated. L17's attention write is the largest
  single increment in the read-position state, and removing it costs 0.375; the whole
  early stack is what is necessary (0.500 at chance).
* The 0.620 residual is not a candidate circuit and not later rerouting. It is the
  early stack's accumulation with L17's MLP write still in place.
* The band claim survives, and the single-head claim survives: 16 separate ablations
  at L17 change ≤0.005 accuracy, while the layer's aggregate changes 0.375, so the
  readout is distributed across the layer. The heads do gather the operands (3–6×
  chance), but only 2 of 16 carry order information, and one of them carries it
  inverted.

So the honest description of this readout is a **stack of read-position increments**:
the operands are gathered over L00–L17, L17 contributes the largest single
increment and is sufficient to transplant the verdict (Part 26 patch test), and no
single head or layer is a factorised circuit. A "L17 comparison circuit" is not
supported; a "read-position accumulation through L17" is.

## 5. Not checked

Which positions L00–L16 attend (only the read row at L15–L19 was captured, so the
early stack's accumulation is inferred from its ablation, not observed); MLP
neuron-level attribution (the L17/L18 MLP ablations here are whole-write, not
per-neuron); whether operand mass reflects comparison or merely salience — the order
statistic is the only evidence for comparison and it is 0.675, not 1.0; the same
cells at 0-shot; other behaviour families; any other checkpoint or quantisation.

## 6. Correction (2026-12-01, Part 28)

The 0.620 in §3 and in Part 26 §10 is an accuracy at the model's own threshold, and
Part 28 shows most of it is a margin offset rather than a lost verdict. With all 16
L17 heads ablated at the read position, a threshold fitted on half the items and
applied to the other half reads the same margins at **0.925** (0.950 oracle): L17's
attention write supplies about 0.07 of the ordering and about 1.0 of the offset.
Every zero-ablation number in §3 should be read as "accuracy at threshold 0", not as
a component of the circuit. The mirror-patch and operand-attention results are
unaffected.

## 7. What to run next

The order-sensitive heads are the only comparison-shaped thing found so far. The
cheap next measurement is 17.01 and 17.13's attention *pattern* (which positions
they read besides the operands, and whether their asymmetry survives the mirror), and
then a patch on just those two heads' writes rather than the whole layer — a
two-head intervention that is additive by construction and can be validated against
the 0.675 / 0.315 baselines.
