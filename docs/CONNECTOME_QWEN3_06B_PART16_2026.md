# Qwen3-0.6B connectome, part 16: gating 128 upstream heads is enough, and it works by moving late attention

Part 15 could not separate "gating layers L10–L19" from "gating 160 more heads",
because L20–L27 only contains 128 heads and the upstream-gated arm had 288. This
part closes that with a single run that matches everything except *which* 128
heads are gated:

* **ladder 3: tap L6–L9, gate L10–L17 only, 128 heads, width 128, 147,712
  parameters, 400 steps, raw prompts.** Zero overlap with L20–L27.
* Compare with **ladder 2** (identical in every respect except the gate is
  L20–L27), and with Stage 2 (L10–L27, 288 heads).

Short version: **gating 128 heads in L10–L17 alone reaches 150/150 at +0.25 %
ppl, without touching a single head in L20–L27.** Head count is ruled out. And
the mechanism is directly visible: at the answer position, the router moves
late-layer attention off the stale value onto the updated one in 150/150 memos.

## 1. The control

| arm | gate | heads | params | ppl | Δppl | RAG acc | gained/lost | p |
|---|---|---|---|---|---|---|---|---|
| ladder 2 | L20–L27 | 128 | 147,712 | 3.3135 | +0.31 % | 0.513 (77) | 40/22 | 3.0e-2 |
| **ladder 3** | **L10–L17** | **128** | **147,712** | **3.3117** | **+0.25 %** | **1.000 (150)** | **91/0** | **8.1e-28** |
| Stage 2 | L10–L27 | 288 | 168,352 | 3.3107 | +0.22 % | 1.000 (150) | 91/0 | 8.1e-28 |

Same tap, same width, same head count, same parameter count, same steps, same
data, same split. The only difference between the 0.513 row and the 1.000 row is
that the gated heads sit at L10–L17 instead of L20–L27.

Training CE confirms this is not a budget effect: ladder 3 reaches CE ≈ 1e-4 by
step 380, the same regime as Stage 2, while every late-gated arm stalls near 0.38.

So the ladder is complete:

* width 64 → 128: **+6 items**
* tap L18–L20 → L6–L9 (late gate): **−15 items**
* moving the 128 gated heads from L20–L27 to L10–L17: **+73 items**

## 2. The map is entirely upstream

Ladder 3's gain vector has 128 entries, all in L10–L17. The ten most
task-dependent heads are `L17H0`, `L10H11`, `L17H9`, `L15H15`, `L13H2`, `L17H7`,
`L15H2`, `L16H12`, `L13H15`, `L13H11` (all η² ≥ 0.99). `L25H5`, `L26H0` and
`L27H15` are not gated at all and therefore cannot be part of this solution.

Gain structure: mean `|log g|` 0.333, PC1/PC2/PC3 = 63/16/11 %, participation
ratio 2.3, family R² 0.996, content-length R² 0.493, log-prompt-length R² 0.565.
The length confound is unchanged (~0.5), as in every other arm.

This is the strongest form of the Part 13/15 correction: the Part 7/10 late
"override knob" is not needed by a router that can act upstream. The gain map is
a function of the gate band, and with L10–L17 the entire solution lives there.

## 3. The measurement: late attention moves off the stale claim

Attention mass at the final (answer) position, averaged over the 16 heads of
each layer and summed over every token position holding the updated value and
the stale value, on the 150 held-out unsorted memos. `d(up−st)` is the paired
per-memo change from base to ladder 3; sign test over memos.

| layer | base up | base st | arm up | arm st | d(up−st) | sign +/− | p |
|---|---|---|---|---|---|---|---|
| L18 | 0.006 | 0.008 | 0.017 | 0.015 | +0.0043 | 116/34 | 1.1e-11 |
| L19 | 0.017 | 0.023 | 0.124 | 0.045 | +0.0849 | 144/6 | 2.1e-35 |
| L20 | 0.015 | 0.020 | 0.124 | 0.015 | +0.1131 | 150/0 | 1.4e-45 |
| L21 | 0.031 | 0.036 | 0.091 | 0.016 | +0.0805 | 150/0 | 1.4e-45 |
| L22 | 0.027 | 0.036 | 0.112 | 0.027 | +0.0933 | 150/0 | 1.4e-45 |
| L23 | 0.019 | 0.022 | 0.096 | 0.014 | +0.0851 | 150/0 | 1.4e-45 |
| **L24** | 0.056 | 0.063 | **0.203** | 0.025 | **+0.1861** | 150/0 | 1.4e-45 |
| L25 | 0.039 | 0.044 | 0.105 | 0.024 | +0.0871 | 150/0 | 1.4e-45 |
| L26 | 0.050 | 0.063 | 0.124 | 0.030 | +0.1063 | 150/0 | 1.4e-45 |
| L27 | 0.001 | 0.001 | 0.001 | 0.001 | +0.0002 | 96/54 | 7.6e-4 |

Three things are worth stating plainly.

* **The base model does not prefer the correct claim.** At every late layer its
  attention to the updated and the stale mention is nearly equal (e.g. L24:
  0.056 vs 0.063). It is not "almost right"; the task is a genuine conflict, and
  its answer position reads both claims about equally.
* **The router inverts that.** After gating only L10–L17, late layers put
  0.09–0.20 of their answer-position attention on the updated mention and
  0.014–0.030 on the stale one, in 150/150 memos at L20–L26. The peak is L24,
  where updated attention nearly quadruples.
* **L27 is not the locus.** Attention there is ~0.001 for both and does not
  shift meaningfully. The change is installed by L19–L26.

That is the addressing story from Part 15 turned into a measurement: heads in
L10–L17 write the residual that late layers use to form their queries, so
scaling them re-points late attention at the updated document, and the answer
head then copies the right value without any late head needing to be gated.

## 4. Limits

* Attention mass is averaged over heads; the per-head structure (which head does
  the pointing) is not resolved. Nor is the shift shown to be *sufficient* —
  that would need an intervention on the attention pattern itself.
* "Stale mass" sums every occurrence of the stale value, including trap-document
  repetitions where present. That makes the base/arm comparison conservative
  (more stale positions available to attend to) but it is not a single-position
  measurement.
* `d(up−st)` is a counterfactual over the router's gain vector, not over the
  attention weights alone: the router also changes the values being read. The
  attention weights are measured directly; the claim that they *cause* the
  accuracy is an inference from the correlation across all 150 memos plus the
  base model's near-tie.
* One seed, 400 steps, 150 template-generalization memos, one model, one machine.
  Perturbation families other than RAG are at ceiling (1.000) and carry no signal.
* Attention readout ran on raw prompts only.

## 5. What is now settled

1. Head count is not the driver: 128 heads beat 128 heads by 73 items when they
   are upstream.
2. Late-head gating is not necessary: a router that cannot touch L18–L27 solves
   the task to ceiling.
3. The mechanism is measurable attention re-addressing: gate L10–L17, and late
   layers stop reading the stale claim.
4. The learned gain map is a function of the gate band. Three bands, three
   different solutions, one task — and only the late-gated ones rediscover
   `L25H5`.

## 6. Next

1. **Per-head attention shift**: which L10–L17 heads produce the L24 jump, and
   do they map onto the gain vector's top η² heads?
2. **Sufficiency test**: add a fixed attention bias toward the updated value at
   L24 with the base weights, and see whether accuracy moves without any gating.
3. **Necessity test**: keep the trained gain vector but freeze L10–L17's effect
   on attention (e.g. gate the same heads' value path only) — does accuracy fall?
4. A harder RAG split so 150/150 stops being the ceiling.
