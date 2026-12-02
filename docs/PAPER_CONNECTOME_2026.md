# Where the answer is read: a causal atlas of Qwen3-0.6B, and what it does and does not buy

**Preprint — draft v1, 30 November 2026.**

**Author:** Max Shotbolt  
**Affiliation:** University of Miami  
**Contact:** mxs7805@miami.edu  
**Artifacts:** https://github.com/AllUsersAreTaken/ThalamusAI — the paper's LaTeX
and figures, the `harness/` scripts and the SQLite atlas
`results/connectome/qwen3-0.6b.db`.

*All measurements were made on one RTX 4060 (8 GB) with a single frozen checkpoint
of Qwen3-0.6B. Nothing here extrapolates off that machine.*

---

## Abstract

A 0.6B transformer is small enough to characterise completely and still fails
in ways that look like cognition: it prefers a stale fact to a corrected one,
and it cannot follow a retrieved update it has just read. We build an exact
causal atlas of Qwen3-0.6B — all 448 attention heads and all 86,016 SwiGLU
neurons — with an additive decomposition that reproduces measured logit
differences to 1.7e-5 nats and needs no backward pass.

The map describes a readout far better than it locates a control surface. It
recovers a two-stage override circuit read out in L25–27, where `L25H5` is a
monotone gain (0.68 → 0.86 under weight scaling); yet head-level attribution
predicts neither fine-tuning headroom nor spare capacity, "spare" heads are the
worst place to train, and a rank-1 task-mean direction carries none of the
function.

What works is a 147,712-parameter per-token gain router gating the upstream
band L10–L17 and nothing after it: held-out retrieval-with-conflict rises from
59/150 to 150/150 at +0.25 % perplexity, because late layers stop reading the
stale claim in 150/150 memos.

The limits are measured. A parameter-matched LoRA beats the router on four
unseen prompt formats; moving the gate late loses 15 items; on ARC, SQuAD and
GSM8K late gating gains 6.7 points over 3 seeds while mid gating costs 11.
Live decoding turns 4/83 SQuAD first-answer matches into 15–23/83 but loops on
76–95 % of GSM8K prompts, which a prefill-only trace abolishes (74/97 → 1/97)
without losing the gain. A query-only router leaves a document's cached K/V
bit-identical and repairs 119/150 conflicts from a 295 KB cartridge; sharing it
with SQuAD v2 keeps that repair (146/150) but yields a "Not" token bias
instead of abstention.

---

## 1. Introduction

Interpretability work on small models tends to stop at description: a circuit is
found, visualised, and left there. This paper is organised around the opposite
question. If we map a whole 0.6B model exhaustively, does the map tell us where to
intervene — and when it says yes, is the intervention better than a parameter-matched
weight edit that knows nothing about the map?

We chose Qwen3-0.6B (Qwen Team, 2025) because it is small enough that
exhaustive enumeration is
cheap (448 heads, 86,016 neurons, 28 layers) and capable enough to exhibit the
failure modes we care about: recency-biased fact override, and retrieval-augmented
answering where the model reads an update and then answers with the stale value.
Both are measurable with single-token logit differences, which makes every claim
in this paper a number rather than a story.

Three results anchor the paper.

First, an **exact atlas**. The obvious direct logit attribution is identically
zero on this architecture, because the final RMSNorm (Zhang & Sennrich, 2019) is
homogeneous of degree zero. Replacing it with the additive form makes the decomposition exact: the
token embedding, 448 head writes and 86,016 neuron writes sum to the measured
logit difference to 1.7e-5 nats, with no gradients. That buys exhaustive rankings
in 31–61 s per level.

Second, a **two-stage circuit with a measurable control knob**. The override
decision is not computed in the middle of the stack. Layers 0–24 are indifferent
to which fact the answer-position residual carries; the decision appears in
L25–27. One head, `L25H5`, is a directional gain on that readout: patching its
answer-position output with the clean fact adds 1.22 nats, with the stale fact
subtracts 1.97, and scaling its `W_O` slice moves accuracy monotonically from
0.68 to 0.86. It is also the strongest duplicate-suppression head, which is what
a "copy the latest key" head should be.

Third, a **working dynamic controller and its limits**. Attaching a per-token
gain router to the frozen model, 147,712 parameters, identity at initialisation,
solves the RAG conflict task to ceiling — but only when it gates the upstream band
L10–L17. Gating the same number of heads in L20–L27 stalls at 0.513. The
difference is 73 items and it is visible in attention: gating upstream makes late
layers put 0.09–0.20 of their answer-position attention on the updated mention
instead of a near-tie with the stale one, in 150/150 memos.

The rest of the paper is the negative space around those three results, which we
consider equally load-bearing. The atlas ranks what a head contributes to the
current readout, and that quantity does not predict fine-tuning headroom, does not
identify spare capacity, and does not survive as a single direction. A router that
gates upstream still loses to a parameter-matched LoRA on unseen prompt formats.
And on real benchmarks, the mid-band control law we inferred from synthetic memos
does not transfer: mid gating costs 11 ARC points across 3 seeds while late gating
gains 6.7.

We corrected several of our own earlier claims, and each correction appears
where it changes a measurement, because those corrections are the most
transferable part of the method.

### 1.1 Related work

**Circuit localisation.** Mechanistic interpretability usually finds circuits by
search — ablation and activation patching on one behaviour at a time (Elhage et
al., 2021; Olsson et al., 2022; Wang et al., 2023), progressively automated
(Conmy et al., 2023), and increasingly at scales where a feature dictionary, not a
head, is the unit (Templeton et al., 2024; Lieberum et al., 2024). This paper takes
the opposite trade. Because the model is 0.6B and the readout is a single-token
logit difference, one forward pass attributes *every* head and *every* neuron
exactly, so the atlas is exhaustive rather than searched. §6, §7 and §12 are the
price of that choice: an exhaustive attribution of the current readout is not a
ranking of where to intervene, and we report that negative as a result.

**Attribution method.** The standard direct-logit-attribution estimator is
`grad(residual)·contribution`, which is identically zero under a homogeneous
final norm; §2.1 replaces it with the additive form that this architecture makes
exact. The payoff is a decomposition that closes to 1.7e-5 nats with no backward
pass, which is what makes exhaustive enumeration affordable here at all.

**Knowledge editing and the MLP half.** ROME (Meng et al., 2022) and MEMIT (Meng
et al., 2023) localise factual recall to mid-layer MLP `down_proj` writes and edit
those weights directly; the view of a feed-forward layer as a key-value memory is
Geva et al. (2021). The companion paper (forthcoming) works that half of this
model. What this paper
contributes to it is negative and specific: per-neuron clamps at the answer
position are a weak lever (§3.3, §5) and the top-200 neuron set is task-shared, so
a carrier has to be a set of neurons or a low-rank direction rather than a single
unit — which is the shape the companion paper (forthcoming) then tests.

**Adapters and directions.** LoRA (Hu et al., 2022) is the parameter-matched
control in §8.2, §10.1 and §11. Building an edit axis out of a task's mean
activation is the shape of function vectors (Todd et al., 2024), task vectors
(Hendel et al., 2023) and linear relational embeddings (Hernandez et al., 2024).
§6 is a negative result about that shape at this scale: the task mean turns out to
be the component of the write the network suppresses, so a direction fitted from
mean activations picks the part that is not doing the work.

**Key substitution.** §9 tests *Plato's Key* (Hazy Research, 2026), a technical
report that transfers a factual representation between models by swapping the
hidden state at the last subject token after a closed-form rotation.

## 2. Apparatus

### 2.1 An exact decomposition

Let `w = E[target] − E[foil]`, `g` the final-norm gain, `rms` the final residual
norm at the measured position. Since `logit = (w·g)·x / rms` is linear in `x`
once `rms` is fixed, every write `c_k` contributes exactly
`DLA_k = (w·g)·c_k / rms`. Summing the embedding term, all 448 head writes and all
86,016 neuron writes reproduces the measured logit difference to
**1.7e-5 nats** in float32. The familiar `grad(residual)·contribution` formulation
is identically zero here: the norm is degree-0 homogeneous, so `J_norm x = 0` and
the projection annihilates every write. The gradient formulation is used nowhere
in Levels 2–3.

The same homogeneity has a second consequence used throughout: rescaling the
hidden state by 2×, 0.5× or 100× leaves every logit **bit-identical**. Any
explanation of an edit's effect as a "temperature" change is therefore impossible
by construction, and one of our own early explanations — that the effect was an RMSNorm
temperature cheat — died on this.

### 2.2 Suites

| suite | size | used for |
|---|---|---|
| 13-prompt / 7-task | 13 | first atlas, Level 2–4 |
| `pairs12` (wide) | 336 pairs, 7 families | head/neuron ranking, repair |
| 12-family | 40 pairs × 12 | windows, switchability, gain knobs, pruning |
| RAG memos | 150 train / 150 held out | dynamic gating, kill-gate |
| OOD formats | 120 × 4 | chat, diff, revise, long |
| real benchmarks | 300 rows × 3 sets | ARC-Challenge (Clark et al., 2018), SQuAD (Rajpurkar et al., 2016; 2018), GSM8K (Cobbe et al., 2021) |

Every pair is length-aligned with a single controlled flip and a single-token
target and foil. Four guards run before any measurement: tokenisation (both sides
one token), conservation (parts sum to the measured logit), identity (a no-op
patch reproduces base exactly), and floor (base accuracy above 60 %, else the
family is labelled weak). The conservation guard failed on all twelve families in
its first run because the sum omitted the embedding term — the guard caught a bug
in our runner, which is the point of having it.

### 2.3 Perplexity

Later experiments (§14) measure perplexity on a fixed 15,360-token Wikipedia
slice (baseline **3.3034** nats/token); the first pilot used a 1,533-token slice
(3.5668). Numbers are compared within a round's local baseline.

### 2.4 Provenance and notation

Every number in this paper is one run of one script in `harness/` against one saved
checkpoint. §14 lists the scripts in the order the paper reads and keys the run records.

Notation: `L25H5` is head 5 of layer 25 and `L21N437` is neuron 437 of layer 21;
L10–L17 is an inclusive layer band; `W_O`, `W_V`, `W_Q` are the attention output,
value and query projections of a block and `down_proj` the SwiGLU output
projection. Logit differences are natural-log units (nats) throughout. `max|Δ|` is
reported in the units of the tensors it compares, and `0.000e+00` means
bit-identical in float32 under an elementwise `==`, not "within tolerance". "ppl"
is always a relative change against the frozen model on the fixed slice of §2.3.

## 3. The atlas

### 3.1 Static wiring

`E W_O[:,h] W_V[kvh]` over 256 random token identities ranks 448 heads as copy
circuits: 32 copy on more than half of random tokens, 13 on more than 80 %, and
the 448-head mean is 0.075. The early heads are the anti-copy pole (L0H2–H5 rank
the source token near the bottom of the vocabulary). Head-to-head composition
`‖W_Q^(l2,h2) W_OV^(l1,h1)‖` normalised by its factors peaks at only **0.135**
in the entire 448×448 matrix, so this model is not strongly composed at the
weight level.

### 3.2 Heads, causally

On the 336-pair suite, per-family top heads by DLA are stable and interpretable:
`L24H6` induction (+2.60), `L25H5` duplicate suppression (+3.83), `L26H0` factual
(+4.47), `L24H0` syntax (+2.97). Mean ablation is dominated by early heads
(L2H6 |Δ| 6.54 on 70 prompts); early activations are the largest and least
Gaussian, so that table measures breakage, not computation, and we say so.

### 3.3 Neurons

One forward pass gives exact DLA for all 86,016 neurons; each of the top 200 per
task is then zeroed individually (1,400 clamp forwards plus random controls). The
top 200 (0.23 %) carry **7–21×** the causal weight of 200 random neurons on every
task, with 165–189 of 200 causal. Ten factual neurons remove 0.952 nats of the
factual metric at **+0.0053** nats perplexity, while ten random neurons do
+0.016 — the one edit that satisfies a strict 0.01-nat gate while damaging a
mapped circuit. Dead capacity is negligible: 1 neuron of 86,016 is below 1e-6
mean |activation| on 1,536 wiki tokens.

A caution that recurs: `L21N437` promotes " French"/" France" in weight space yet
*raises* the Paris−London metric when zeroed, because its gate/up factor is
negative at that prompt. Weight-space labels are directions; only clamps are
trusted.

### 3.4 The surgery gate

| edit | ppl Δ | task Δ |
|---|---|---|
| zero 10 top factual neurons | +0.0053 | −0.952 |
| zero 8 sink heads | −0.0044 | −0.132 |
| zero 8 previous-token heads | +1.6123 | +0.178 |
| zero 8 copy heads | +0.1263 | +1.237 |
| norm-matched random 8 | +0.026 to +0.094 | ±0.65 |

Sinks are removable, previous-token heads are load-bearing, copy heads are real
but entangled with next-token prediction (3× the control's cost, still failing the
gate). The first version of the override repair failed here and was later
withdrawn — with two prompts the mapped set lost to a random control; on 50 pairs
it wins.

## 4. Two circuits

### 4.1 Override: write early, carry distributed, read late

Counterfactual patching locates the decision: layers 0–24 are indifferent
(±0.6 nats, no trend), and clean vs stale patches separate monotonically only at
L25–27 (+4.40 vs −5.15 at L25, +6.57 vs −7.37 at L27). Per-head patching at L25
finds one switch: `L25H5` +3.286 with the clean fact, +0.098 with the stale one.

The write side required a single-token counterfactual ("Correction:" → "Also:") to
unconfound. Replacing the cue token's state after L0 drops the metric by 4.13 of
the 4.34-nat gap (95 %); recovery is half by L4–L5 and complete from L17, so
layers 1–11 read the cue before the patched state can matter. `L0H15` is the
largest single writer (19 % of the gap). Path-patching the cue into the value
token recovers ≤11 % — there is no small value-token channel; the tag is a
distributed state change, and per-position L2 distances confirm the whole suffix
diverges from L8 on.

So: **write** at L0 heads on the cue token; **carry** as KV freshness read across
L1–24; **read** at L25–27 with `L25H5` as a gain control. Failures are mostly not
addressing errors — 9 of 14 attend *more* to the correct value and still lose.

### 4.2 Arithmetic: no switch

On 39 operand-swap pairs the operand stays live through L18, is consumed at
L19–20, and the answer becomes readable at L19–21. Patching single heads at the
operand position moves the metric by at most 0.07 nats while the 16-head slice
moves it 0.8 — the write is distributed. The one labelled neuron (`L27N572`,
" seven") contributes 0.10; the top neuron is an unlabelled suppressor worth 1.03.

This contrast is the paper's cleanest structural claim: **override is
cue-gated and head-localised at both ends; arithmetic is content-computed and
head-distributed.** It also predicts where a static gain edit will work, and it
correctly predicted where it would not (§6: amplifying `L25H5` does nothing to
arithmetic, 0.745 → 0.694 at ×4).

### 4.3 The RAG kill-gate

Before building a controller we tested the cheapest version: does the knob help on
realistic retrieval-with-conflict memos?

| arm | logit-gap acc | decoded EM |
|---|---|---|
| A unsorted, no cue | 0.42 | 0.18 |
| B sorted | 0.68 | 0.38 |
| C cue header | 0.61 | 0.42 |
| D sorted + cue | **0.84** | **0.69** |
| E = D + `L25H5` ×2 | 0.83 | — |
| F = D + `L25H5` ×4 | 0.77 | — |
| G/H = D + control head ×2/×4 | 0.85 / 0.86 | — |

Sorting and cueing are large and unambiguous (+1.19 and +1.30 nats, p < 1e−4); the
head edit adds nothing and at ×4 costs 15 memos. The nominal best arm is the
*control* head. Prompt engineering dominates head surgery here by an order of
magnitude, and the decoded replication (0.18 → 0.69 EM, 39 → 12 stale emissions)
confirms the effect is not a logit-proxy artifact.

## 5. Twelve behaviours

The 12-family run fixed the protocol: length-aligned pairs, one flip, four guards.
Twelve families pass tokenisation and identity; arithmetic (0.57) and codevar
(0.53) sit below the 60 % floor and are kept and labelled weak rather than
dropped.

Readout windows, measured as the last layer at which an L0 patch still carries half
the effect: negation settles by **L7**, syntax L15, ioi/arithmetic/antonym L17,
dup_suppress L18, factual L20, prev_token L21, sv_agree/override L24. Negation is
the outlier, and its autopsy shows the L7 number is an *anchor-release* time, not a
decision time: at the answer position the margin is a contest between opposing
mid-stack writes, no head carries the polarity at the negator (largest single-head
ablation 0.17 of 1.65 nats), and the answer position never attends to the negator
above 0.08. Polarity is relayed, invisibly, through intermediate residuals.

Two structural negatives follow. **DLA cannot find a switch**: the top-DLA head is
layer 0 in all twelve families, because offset 0 is the flipped token, and scaling
it is a no-op in ten of twelve. DLA ranks the *writer*; the switch is a gain on the
*readout*, which barely appears in DLA at all. **Neuron levers are weak** on
40-pair families: every top-20 beats its random control, but by 0.003–0.18 nats,
against 4–77× ratios on the 13-prompt suite. Single-neuron intervention is not a
viable lever at this evidence scale.

## 6. Gain knobs

Scaling a late head's `W_O` slice across all twelve families, with norm-matched
controls, gives two real knobs and one important correction.

**`L26H0` is the factual knob.** Suppressing it (×0) costs `factual` **2.85 nats**
and almost nothing else (override −0.20, induction −0.08, +0.20 % ppl); at ×4 it
buys +4.32. The largest control movement is 0.12 nats, so the effect is ≥22× the
control spread.

**`L25H5` is a recency/duplication readout, not an override switch.** ×4 nets
+3.80 `dup_suppress`, +1.40 override, +0.71 prev_token, and *costs* induction
−2.16 and ioi −1.00. One write, read by two circuits with opposite sign. At ×2
against norm-matched late heads its override effect (+0.30) is inside the control
spread (−0.24 to +0.43), so the honest claim is "+0.3, not clearly separable from
an arbitrary late head" — our earlier ×4 sweep overstated it.

**The control design mattered more than the effect.** Our first gain sweep let
`L25H5` and `L26H0` be each other's nearest norm-matched control, which understated
every real effect and invented the largest one (`factual` −4.33). With the
controls made exclusive, that row is −0.01. Every gain number in this paper is
from the exclusive design.

The knobs do not compose into the dial they were proposed to be. On a
reliability-cued probe where memory *can* lose (base −1.498, 3/12 items positive),
down-knob +0.52 and up-knob −0.56 both exceed their controls, but the joint
setting is −1.709 against an additive prediction of −0.039: the pair is a
context knob with a memory trim, dominated by `L25H5`, not a balance between
competitors. And the competition barely exists — at base, this checkpoint follows
the last coherent statement on 12/12 plain conflicts.

Finally, the rank-1 direction is the wrong axis. `L25H5`'s mean override write is
nearly orthogonal to its mean induction write (cos 0.133), so a split is
geometrically possible; but scaling the override mean *down* to zero slightly
helps, scaling it up costs 1.31 nats, and scaling everything **except** that
direction reproduces the entire full-head effect (+0.89 override, −0.98 induction,
+2.15 dup_suppress against the full head's +0.66 / −0.99 / +2.14). The task mean
is the component the network suppresses. Any recipe that builds an edit axis from
per-task mean activations will pick the part of the write that is not doing the
work.

## 7. Static edits are not levers

Three attempts to turn the map into a training or pruning decision, all with
matched controls.

**Targeted fine-tuning loses to random.** Eight `o_proj` slices,
1,048,576 parameters, 76 steps: the mapped circuit reaches 0.787 held-out EM; four
random norm-matched draws reach 0.953, 0.980, 0.993 and 0.840, with less collateral.
Re-mapping the circuit on the training distribution itself made it *worse* (0.520)
and pushed stale-value emission from 0.307 to 0.433: DLA ranks the heads that
produce the current, wrong policy, so training them trains the bug. A `q/k/v/o`
arm with 4× the parameters does not unlock anything either (0.993 at lr/4, no EM
advantage over a random draw, 2–3× the collateral), which falsifies the
"addressing needs rewiring" premise: the failure was a readout-parameterisation
failure.

**"Spare" heads are the worst place to train.** Three independent
definitions of low-impact heads — outside every circuit and below median write
norm; the same restricted to L ≥ 20; and the lowest worst-case single-head
ablation — all lose to random: 0.700, 0.953, 0.867 against 0.993. The most
provably redundant set (ablation costs 1.45 % ppl, 3–5× less family damage than
any random draw) is the second-worst teacher and trains at 4.1× its own ablation
cost. Removability is not spare capacity: a head the network does not use has no
existing computation for gradient descent to ride.

**The LoRA correction.** Our initial pilot reported +87 % perplexity for a rank-12 LoRA and
concluded direct edits were 20–30× cheaper. Both were learning-rate artifacts: at
1e-4 the same LoRA reaches 1.000 EM at **+0.8 %** ppl, the best arm in the pilot.
The correction is the measurement above, and it changes the paper's thesis: the direct
edit is not cheaper, it is only different.

**Pruning pays only at scale.** Deleting the cheapest-ablation heads:
at 32 heads the map is inside the random band (+5.62 % vs a random mean of
+6.83 %); at 64 and 96 it is the best of five sets (+21.7 % and +40.0 % vs random
means of +85.6 % and +162.8 %), which is a consistent direction under a p = 0.2
permutation floor, not significance. Magnitude pruning is a demolition at every
size (+48 % to +74 % ppl) because this model's small-`‖W_O‖` heads are
load-bearing. That comparison — atlas ranking beats weight magnitude — is the one
unambiguous compression result in the programme.

## 8. Dynamic gating

### 8.1 The router

Read the mean residual at the inputs of a small set of tap layers, run
`1024 → hid → n_heads` with tanh, and emit a log-gain per gated head per token,
`g = exp(clamp(a, −1.2, 1.2)) ∈ [0.30, 3.32]`, applied as a forward hook that
scales the head's `o_proj` write. The output layer is zero-initialised, so the
model is **bit-identical** at step 0 (`max|Δlogit| = 0.000e+00`, ppl unchanged to
six decimals). The base weights never move.

Objective: one task batch per step, cycling over RAG memos and three atlas
families, plus a KL anchor to the frozen model on a 128-token wiki slice and an L2
penalty on the gains.

### 8.2 First result, and the LoRA that beat it

Tap L18–L20, gate L20–L27, width 64 (73,920 parameters), 400 steps: RAG 0.573 at
+0.33 % ppl. 1600 steps: 0.853 at +0.52 %. The 128-scalar static control is a
null (0.413, p = 0.66). The parameter-matched rank-3 LoRA reaches **0.980 at
+0.13 %**, dominating on both axes — and drives `L25H5` nowhere, because a
`q_proj` edit changes attention logits while a `o_proj` gain can only rescale
writes after attention has chosen where to look.

The router's unsolicited rediscovery was the interesting part: it drove `L25H5` to
the clamp ceiling (3.32) on RAG, override and negation while pushing `L26H0` down
to 0.88, and did the reverse on factual — the two static knobs of §6 used as two
independent, task-conditioned axes. Its gain state is low-dimensional (two
components carry 83 % of variance, participation ratio ≈2) and family-clustered
(η² = 0.955), with a length component (PC1 R² 0.63 on log prompt length) that we
later showed was a content-length confound, not prompt length.

### 8.3 The ladder

§8.2's conclusion "gating loses to LoRA" turned out to be a property of one
configuration. Moving the tap to the key-formation band and gating upstream
changes the result completely. Four arms, raw prompts, 400 steps unless noted,
same data and split:

| arm | tap | gate | heads | params | ppl Δ | RAG acc |
|---|---|---|---|---|---|---|
| §8.2 config | L18–L20 | L20–L27 | 128 | 73,920 | +0.33 % | 0.573 |
| ladder 1 | L18–L20 | L20–L27 | 128 | 147,712 | +0.51 % | 0.613 |
| ladder 2 | L6–L9 | L20–L27 | 128 | 147,712 | +0.31 % | 0.513 |
| ladder 2, 800 steps | L6–L9 | L20–L27 | 128 | 147,712 | +0.32 % | 0.580 |
| **ladder 3** | L6–L9 | **L10–L17** | **128** | **147,712** | **+0.25 %** | **1.000** |
| Stage 2 | L6–L9 | L10–L27 | 288 | 168,352 | +0.22 % | 1.000 |

Reading the ladder: **width buys 6 items** (86 → 92) and costs perplexity;
**moving the tap upstream with the late gate held costs 15** (92 → 77, recovering
to 87 at 800 steps); **moving the 128 gated heads from L20–L27 to L10–L17 buys
73** (77 → 150) at *lower* perplexity than either late-gate arm. Training CE
separates the regimes qualitatively: upstream-gated arms reach 1e−4 by step 380;
late-gated arms stall near 0.38.

Ladder 3 is the count-matched control: 128 heads versus 128 heads, same
parameters, same steps, zero overlap with L20–L27. Head count is ruled out; the
band is the cause.

### 8.4 Why: late attention moves off the stale claim

Attention mass at the answer position, averaged over the 16 heads per layer and
summed over updated and stale value positions, on 150 held-out memos:

| layer | base up | base stale | arm up | arm stale | Δ(up−st) | sign +/− |
|---|---|---|---|---|---|---|
| L19 | 0.017 | 0.023 | 0.124 | 0.045 | +0.085 | 144/6 |
| L20 | 0.015 | 0.020 | 0.124 | 0.015 | +0.113 | 150/0 |
| L24 | 0.056 | 0.063 | **0.203** | 0.025 | **+0.186** | 150/0 |
| L26 | 0.050 | 0.063 | 0.124 | 0.030 | +0.106 | 150/0 |
| L27 | 0.001 | 0.001 | 0.001 | 0.001 | +0.0002 | 96/54 |

The base model does not "almost" prefer the correct claim: at L24 it reads both
mentions almost equally (0.056 vs 0.063). After gating only L10–L17 — which never
touches an attention weight in L18–L27 — late layers put 0.09–0.20 on the update
and 0.014–0.030 on the stale value, in 150/150 memos, p = 1.4e−45. The change is
installed by L19–L26; L27 is not the locus. This is the addressing interpretation
of the ladder turned into a measurement, and it is the paper's clearest causal
chain: upstream gains → different residual → different late queries → correct
value read.

### 8.5 The map is a function of the band, not the tap

Three bands solve the same task with three different gain vectors. Every arm
whose gate starts at L20 — both widths, both taps — drives `L25H5` to the clamp
(3.32) on RAG/override/negation, reproducing §8.2's rediscovery. The one upstream-gated
arm leaves it near 1.0 (1.24 mean, 1.48 on RAG) and halves the mean gain
magnitude (0.268 vs 0.525), solving the task with a flatter, more distributed
profile. Ladder 3 cannot touch `L25H5` at all, and its ten most task-dependent
heads are all in L10–L17.

So the "dynamic fMRI" claim needs its sharpest form: the learned gain vector is a
function of *which layers the router may touch*, not of where it reads. §8.2's
`L25H5` rediscovery was real for that configuration and does not replicate.

## 9. Plato's Key inside one model

The single-model premise of Plato's Key (Hazy Research, 2026) is the self-swap:
replace a subject's key
with its own key for another subject. On nine minimal-pair families we patch the
residual at the flipped token, restricted to the top-k principal components of the
pooled 353-key distribution:

| patch | k=8 | 16 | 32 | 64 | 128 | 256 | full |
|---|---|---|---|---|---|---|---|
| delta | −0.00 | 0.07 | 0.31 | 0.53 | 0.59 | 0.63 | 0.68 |
| compressed | — | — | — | — | **0.68** | — | 0.68 |
| random k-subspace | — | — | — | −0.01 | −0.00 | — | — |
| off-subspace | — | — | — | 0.16 | — | — | — |

Recovery is normalised so 1.0 is the full patch. **Rank-128 compression is
causally equivalent to the full key (0.68 = 0.68); rank 16 recovers 0.07; random
subspaces recover nothing and the complement recovers 0.16.** The direction
matters, not the dimension count alone.

Depth: best full-patch layers are L6 (prev_token 0.98, factual 1.00), L7
(arithmetic 0.77), L9 (override 1.01) — 21–32 % of depth, inside the paper's
22–38 % band — but ioi (0.98) and negation (0.90) peak at L4 (14 %). The band is
reproduced for factual-style keys, not for relational ones.

The key *distribution* is another matter: effective rank 6–17 across L4–L14, top-16
PCs carry 77 % of variance at L8. So the key set is ~10-dimensional while causal
sufficiency needs ~128 — not contradictory, since the small residual components
outside the top-16 still decide the answer while random directions in the same
space carry nothing. The basis is fit in-sample; a held-out refit drops k=64 from
0.53 to 0.43, so rank-128 sufficiency is an upper bound until repeated.

Dark memories: applying the paper's rescue criteria to the 91 held-out RAG misses,
55 (60 %) are dark (paraphrase 15/91, three solved examples 51/91), matching the
paper's 56 %. But neither controller is selective about them: the router repairs
47/55 dark and 26/36 non-dark (not distinguishable at these counts), and the LoRA
repairs 54/55 and 36/36. **There is no evidence that gain gating unlocks dark
memories specifically.**

## 10. Generalisation

### 10.1 Out of distribution: LoRA wins

Four unseen formats, same task and answer, 120 items each:

| format | base | ladder 3 | LoRA r3 | router gap | LoRA gap |
|---|---|---|---|---|---|
| chat | 0.692 | 1.000 | 1.000 | +9.74 | +20.64 |
| diff | 0.483 | 0.842 | **1.000** | +2.72 | +14.62 |
| revise | 0.775 | 0.958 | **1.000** | +7.99 | +17.56 |
| long | 0.542 | 0.958 | 0.958 | +10.42 | +18.03 |

The hypothesis under test was that a router restricted to native pretrained heads
cannot memorise template syntax into `W_Q` and should therefore generalise better.
It is falsified: the LoRA is never worse, is strictly better on diff and revise,
and carries 2–3× larger margins. What the LoRA learns appears to be a
frame-invariant shift of the query toward the later mention, which is exactly what
transfers. Caveat: LoRA had 1600 steps against the router's 400, so this is "no
OOD edge", not "LoRA better per step".

### 10.2 Two skills in one vector

| arm | steps | RAG | carry | ppl Δ |
|---|---|---|---|---|
| base | — | 0.193 | 0.000 | — |
| RAG only | 400 | 1.000 | 0.000 | +0.25 % |
| carry only | 400 | 0.220 | 1.000 | +0.79 % |
| joint | 300 (150+150) | 0.933 | 0.889 | +1.22 % |
| **joint** | **600 (300+300)** | **1.000** | **1.000** | **+0.11 %** |

One 147,712-parameter gain vector holds both skills at ceiling, at *lower*
perplexity cost than either single-skill arm. Interference exists only at the short
budget (0.933/0.889, +1.22 % ppl) and disappears by 300 steps per skill, so it is
an optimisation transient, not a capacity conflict — budget-conditional, and we
say so. Neither single-skill arm transfers to the other (0.220 and 0.000), so this
is two skills sharing a controller rather than one skill plus a side effect.
Carry is 18 held-out items; 18/18 has a Wilson lower bound near 0.82.

## 11. Real benchmarks

The synthetic memos are ours. To test whether any of this survives real task text
we trained the same objective on ARC-Challenge (100 eval), SQuAD (83 eval after
dropping answers over 6 tokens) and GSM8K (97 eval), scored as exact match over
all answer tokens under teacher forcing, 2400 steps, 3 seeds, 800 steps per task,
same step budget for every arm (parameters in the table).

| arm | params | ARC | SQuAD | GSM8K | ppl | Δppl |
|---|---|---|---|---|---|---|
| base | — | 0.460 | 0.048 | 0.062 | 3.3034 | — |
| mid L10–L17 | 147,712 | 0.357 ± .055 | 0.253 ± .032 | 0.038 ± .026 | 3.5098 | +6.2 % |
| **late L20–L27** | 147,712 | **0.527 ± .040** | **0.301 ± .043** | **0.069 ± .016** | 3.5087 | +6.2 % |
| full L10–L27 | 168,352 | 0.297 ± .023 | 0.181 ± .063 | 0.045 ± .016 | 3.8294 | +15.9 % |
| switch L10–17 / L20–27, exclusive | 164,353 | 0.493 ± .046 | 0.145 ± .025 | 0.086 ± .016 | 3.4871 | +5.6 % |
| LoRA r6 q_proj | 147,456 | 0.440 ± .096 | 0.161 ± .056 | 0.024 ± .006 | 3.5032 | +6.0 % |

Five findings, in order of how much they cost us:

1. **The mid-band law does not transfer.** On ARC, late gating beats the frozen
   model on 3/3 seeds (0.57/0.52/0.49 vs 0.46) while mid gating is below it on 3/3
   (0.36/0.41/0.30). The band that solved synthetic conflict is the band that hurts
   retrieval.
2. **Combining the bands is destructive.** One router over L10–L27 gives the
   worst ARC, worst SQuAD and 2.5× the drift (+15.9 % ppl). The two bands are not
   additive.
3. **Gating beats a parameter-matched LoRA in accuracy** (+8.7 ARC, +14.0 SQuAD,
   +4.5 GSM8K) at 0.2 % more perplexity, and the LoRA's gains at 2400 steps are
   inside its own seed spread on ARC (0.440 ± .096).
4. **Nobody moves GSM8K** (0.024–0.069 against a 0.062 base), and the drift grows
   with steps while accuracy does not: mid paid +2.3 % ppl at 360 steps and
   +6.2 % at 2400 with its SQuAD score unchanged.
5. **Exclusivity fixes the perplexity, not the composition.** Two routers with a
   single per-prompt 2-way switch (`switch`, 164,353 parameters, the dead band
   exactly identity) bring the drift back to +5.6 ± 1.7 % — so `full`'s damage was
   co-firing, not capacity — but the switch sends ≤1 % of items to mid in 8 of 9
   seed × task cells (mean beta 0.03–0.41) and scores 0.145 on SQuAD against late's
   0.301. Only seed 2 on SQuAD picks mid (77 % of items). The model never chooses
   the band that the table above shows is worse, which makes the switch a selector that
   reproduces the benchmark's own verdict, not an operator that adds the two.

Two claims from the 360-step slice were withdrawn once the full sweep landed: that
mid led SQuAD (late leads, 0.301 vs 0.253), and that early-step gains predicted the
endpoint (a 3-step `full` arm scored 0.540/0.301/0.082 and finished at
0.297/0.181/0.045).

### 11.1 Decoding with the router live

Teacher-forced EM scores an answer that is already in the input. Running the same
routers inside a 16-token greedy decode (`cx_live.py`, seed-0 checkpoints) asks
what the model writes. *prefix* — the decode begins with the gold answer tokens;
*loop* — some 3-gram occurs three or more times; *max run* — longest repeated-token
run; *contain* — the gold string appears anywhere in the 16 tokens.

| arm | SQuAD prefix | SQuAD contain | SQuAD loop | SQuAD max run | GSM8K prefix | GSM8K loop | GSM8K max run |
|---|---|---|---|---|---|---|---|
| base | 4/83 | **37/83** | 0.13 | 1.1 | 6/97 | 0.02 | 1.4 |
| mid | **23/83** | 25/83 | 0.12 | 1.8 | 4/97 | 0.05 | 1.8 |
| late | 21/83 | 30/83 | **0.64** | 2.2 | 7/97 | **0.76** | 6.3 |
| full | 18/83 | 20/83 | 0.36 | 2.4 | 4/97 | **0.95** | **12.8** |
| switch | 15/83 | 29/83 | 0.15 | 1.4 | **10/97** | 0.36 | 3.4 |

Three things this shows that the table above cannot:

- **Gating buys the first answer token and loses the rest.** Every arm lifts SQuAD
  answer-prefix from 4/83 to 15–23/83 (paired McNemar p ≤ 5e−3 for all four)
  while *lowering* how often the gold string appears anywhere in the 16 tokens
  (37 → 20–30). The frozen model wanders through passage text and hits the answer
  by accident; the gated arms answer first and then stop or loop.
- **At these gains, live gating manufactures collapse.** `full` repeats a 3-gram on
  95 % of GSM8K prompts (runs like `100000000000000`, max run 12.8 of 16 tokens),
  `late` on 76 %, the frozen model on 2 %. The routers sit at 0.88–1.05 mean
  |log g| against a 1.2 clamp — 2.4–2.9× per head — and the magnitude *inflates*
  during decoding (late 0.897 → 1.020 prompt-to-decode on GSM8K) rather than
  settling, so the produced token is read out through a larger edit than the
  prompt was.
- **No GSM8K advantage survives decoding.** The switch's teacher-forced 0.103
  against base 0.062 becomes 10/97 against 6/97 under greedy decode (p = 0.39).
- **The collapse is gain feedback, not the gated weights.** Re-decoding the same
  `late` checkpoint with the gate active on the prompt and token 0 and then held
  at g = 1.0 takes GSM8K looping from 74/97 to 1/97 (base 2/97) and SQuAD from
  53/83 to 5/83 (base 11/83), while the SQuAD answer-prefix gain survives (22/83).
  With g = 1.0 throughout, the same checkpoint
  reproduces base token for token (83/83, 97/97), so the identity is exact rather
  than assumed. The prompt gain is already at the clamp when this happens (mean
  |log g| 1.19 of 1.2), so the loops are not saturation either: they require the
  router to re-read tokens the model produced. Damage and benefit are separable
  interventions on one checkpoint.

**A prefill-only rule, and what it is worth.** Because the gated prompt keys and
values stay in the cache, switching the router off after the prefill keeps the
prompt-side edit and never evaluates the router on a generated token: the decode
loop is the frozen model's, at no per-token router cost. Measured on the same 180
items, that variant keeps SQuAD answer-prefix at 22/83 (base 4/83, p = 4e−5),
removes the loops (GSM8K 1/97, SQuAD 5/83), and still diverges from base on 79/97
GSM8K continuations — steering without feedback. It is a trade, not a free win.
SQuAD `contain` stays below base (28/83 vs 37/83), GSM8K gains nothing (prefix
6/97, contain 10/97 against 12/97), and the router must still run over the prompt.
What the diagnostic removes is the failure mode, not the router's modest record:
one checkpoint, greedy, 16 tokens, no seed average.

Wrapped in its own chat template the base checkpoint emits `<think>` and reasons
in prose it was never trained for. At 96 tokens none of the arms reaches an
answer, so the only measured effect is on the opening: `late` and `switch` destroy
the format opener (the first one or two tokens are junk) while base and `mid` keep
it. The readout that fixes SQuAD's first answer token can also corrupt the first
token of a reasoning trace.

### 11.2 Query-only gating: a cache-safe adapter and its price

A router that must gate every document token cannot be dropped into a served
document: a gain applied to a document position changes that position's K/V, and a
cache written under one gain vector is invalid under another — the defect that makes
a LoRA adapter invalidate a prompt cache. Query-only gating (`cx_prefill.py`,
`--mask-last`) sets g = 1.0 on every document position and gates only the last N
prompt tokens (N is a count, so on a short question the window still covers the
document's tail — §11.3 measures the strict question-only case). At g = 1 the write hook adds exactly zero, so the
document's hidden states, K/V and logits are bit-identical to the frozen model rather
than approximately equal.

Measured on eight 150–180-token memos, gate spans of 16, 8 and 4 tokens: document
logits max|Δ| = 0.000e+00 with an elementwise `==` check true, and cached K/V
max|Δ| = 0.000e+00 across all 28 layers, while the gated tail moves (K/V max|Δ|
26–32, logits 12.8–13.9). The document cache is therefore reusable across every
question and every router; only the question span is recomputed. No LoRA can share a
document cache across adapters.

| gated span | RAG conflict (150) | SQuAD prefix (83) | SQuAD contain | SQuAD loop |
|---|---|---|---|---|
| none (frozen model) | 64/150 | 4/83 | 37/83 | 11/83 |
| last 1 | 99/150 | 19/83 | 33/83 | 0/83 |
| last 4 | 110/150 | **23/83** | 34/83 | **0/83** |
| last 16 (≈ the question) | 128/150 | **23/83** | 34/83 | **0/83** |
| all prompt tokens | **145/150** | 22/83 | 28/83 | 5/83 |

The gain does not transfer unmodified. On held-out retrieval-with-conflict, gating
the whole question costs 17/150 against gating the document too (128 vs 145), and
gating four tokens costs 35. Both are this probe's raw, unpadded memos, on which
the same checkpoint scores 145/150; the abstract's 150/150 is the length-matched
prompt set (§14, `PART16`), and both numbers are reported. The decay
is monotone in the number of ungated document tokens, so roughly a third of the
conflict repair is written into the document tokens themselves — which is what the attention
readout of §8.4 implies, since the late layers stop reading the stale doc.
On SQuAD the trade reverses: gating the last four prompt tokens keeps the entire
answer-prefix gain (23/83, base 4/83, p = 2e−5), recovers 6 of the 9 containment
items full-prompt gating loses (34 vs 28, base 37, p = 0.63), and removes the frozen
model's own accidental loops (11/83 → 0/83, p = 1e−3).

Retraining the same arm with the mask on settles the obvious objection — that the
gap is train/test mismatch — in favour of mismatch, mostly. Same 400 steps, data order,
seed and hyperparameters, with the last 16 tokens of every training prompt and of the
wiki KL anchor gated (`cx_ladderq.py`, 211 s): the deployment cell rises 128 → 139/150
and the price of restricting the router to the question falls from 17 items to 9 (139
against its own 148 when every token is gated), while full-gating accuracy does not
pay for the retrain (148 vs 145, single runs). It is not closed. At four tokens the
retrained router is 111/150 against its own 148, and at one token it is *worse* than
the untrained one (89 vs 99): given only the question span, it learns to spread the
repair across that span, so the single-token deployment sees a slice of a solution. Query-only training also pays in
perplexity terms — +0.05 % against +1.00 % for full gating on the same 128-token
windows of the held-out slice — and leaves the three probe families at ceiling under
masked eval.

§8.4's attention readout on the retrained router says where that residue lives. On
the 139 items query-only gating solves, late attention (L19–L26) already moves from the
stale to the updated value (up−st: ≈0 at base → +0.04…+0.13, largest at L24), and
gating the document too adds only +0.001…+0.013: query-side steering is the whole
mechanism there. The 10 items fixed only by full gating are its mirror image — under
query-only gating their late attention stays on the stale value (L24: −0.049) and
full gating flips it (+0.090), a paired full-minus-query shift positive in 10/10 items
at every layer (Mann-Whitney p ≤ 6e−6). Those items need the document's keys rewritten,
not a better question. All ten are non-trap memos, which a post-hoc split of ten items
on one seed cannot establish.

*Which* document tokens does not matter, and neither of the two obvious mechanisms is
the one at work. Gating the updated value's own position recovers 0 of the 10 residue
items (138/150 overall), the stale value's position recovers 2 (141/150, p = 0.5),
while 20 *random* document positions recover 5 and 60 recover all 10 (148/150, equal to
full gating; p = 0.012). Twenty random positions beat the two value tokens combined, so
the document-side requirement is "rewrite enough of the competing context" — not
stale-key suppression and not updated-key promotion. The full-prompt-trained router
reaches the same endpoint with 3 residue items, so the dose pattern is not a property
of the masked retrain.

The result is therefore two separate claims, one exact and one per-task. **Exact:** a
prefill-only, query-scoped router leaves the document's K/V and logits bit-identical,
so it is a cache-safe adapter of a kind a LoRA is not. **Per-task:** it keeps a
position-readout gain unchanged and recovers part of a document-repair gain, so
"zero-cost" is true of the cache and false of the accuracy.

### 11.3 Serving the adapter: a locked cache and three 295 KB cartridges

If the document's K/V is bit-identical under query-only gating, then a served
document can be prefilled once and reused across adapters. `cx_cartridge.py` builds
that ledger on one real memo: the document (132 tokens, 28.9 MiB of KV) is prefilled
with no router attached, and three cartridges are swapped onto a copy of that cache.
A cartridge is a `Thalamus2` router, 147,712 parameters — 591 KB at fp32, 295 KB at
fp16.

| cartridge | document K/V max\|Δ\| | cache vs full re-prefill | answer margin | generated |
|---|---|---|---|---|
| base | 0.000e+00 | 3.3e−05 | −3.45 | ` Thursday\nThe answer is Thursday` |
| mid, gates L10–L17 (`ladder3q`) | 0.000e+00 | 3.6e−05 | **+2.01** | ` Friday. So, the answer` |
| late, gates L20–L27 (`real_late_0`) | 0.000e+00 | 5.0e−05 | +0.08 | ` : 2026` |

Over all 150 held-out memos with the question span gated and no document token
touched, conflict accuracy is 59/150 for the frozen model, **119/150** for `mid` and
73/150 for `late`, with document K/V max|Δ| = 0.000e+00 in every case. That 119, not
the 139 of §11.2, is the zero-invalidation number: "last 16 tokens" is a count, and an
8-token question leaves eight document tokens inside it. Letting the cartridge rewrite
a document tail and recomputing only that tail recovers the rest — 8 tokens (6 % of
the document) give 139/150, 16 give 141/150. The cost curve of the adapter is
therefore explicit: 119 at zero invalidation, 139 at an 8-token tail recompute, 148
with the whole document gated.

The control is a LoRA on six late layers, run through the same protocol: document K/V
max|Δ| = **49.74**, changed on 20/20 memos. A weight edit rewrites the document cache;
a query-side cartridge writes zero there by construction. Swapping cartridges costs a
detach, an attach and a `(1,T)` mask build: p50 43–64 µs, p95 64–129 µs over 300
swaps on this machine. None of that survives CUDA-graph capture — the swap is a Python
hook change — so the honest claim is "sub-millisecond in eager PyTorch on one RTX
4060", not "sub-millisecond in a server".

On 40 SQuAD passages (mean 153 document tokens, ten greedy tokens) the same three
cartridges score answer-prefix 3/40 (base), 18/40 (`mid`) and 0/40 (`late`), with
containment 13/40, 18/40 and 11/40 and **zero** generation loops for any arm. The
`late` cartridge, trained for the SQuAD/GSM decode of §11, does not help under a
question-span mask, and the frozen model does not loop on this subset: two pieces of
the demo one would expect to show do not reproduce.

### 11.4 Can one cartridge extract, respect updates and abstain?

`cx_ground.py` trains the same 147,712-parameter router on RAG conflict memos plus
300 SQuAD v2 validation rows (159 unanswerable, passages cut to 96 tokens), with the
mask on the last 16 prompt tokens in the task loss and in the wiki KL anchor. The
ppl column is the §2.3 slice scored in 128-token windows, not whole (hence
3.8757 against §11's 3.3034). The
abstention target is ` Not in document.`; grading is six-token greedy decoding plus
the RAG logit margin.

| arm | answer prefix | contained | false "Not" | "Not" on unanswerable | full string | conflict | ppl |
|---|---|---|---|---|---|---|---|
| base | 1/44 | 10/44 | 0/44 | 0/53 | 0/53 | 59/150 | 3.8757 |
| `ground` (400 steps, rag 1-in-3) | 5/44 | **14/44** | 12/44 | **31/53** | 0/53 | **146/150** | +0.16 % |
| `ground2` (600 steps, rag 2-in-4) | 4/44 | 10/44 | 16/44 | 32/53 | 0/53 | 144/150 | +0.17 % |
| `ground3` (400 steps, 4-token CE) | 3/44 | 7/44 | 7/44 | 18/53 | 0/53 | 138/150 | +0.20 % |

**Updates survive the shared cartridge, and improve.** Conflict accuracy rises from
59/150 to 146/150 (mean margin +7.55 nats), above `ladder3q`'s 139 on the same
protocol: adding SQuAD prompts did not dilute the conflict rule. **Extraction does
not clearly improve** — containment 10/44 → 14/44 with one mix and 10/44 with the
other, so the +4 is inside mix-to-mix variation. **Abstention fails as specified.**
The first token becomes " Not" on 59 % of unanswerable items, but also on 27 % of
answerable ones, and the trained four-token string is produced 0/53 times; the
continuations are `not an answer options:` and `not specified options: a`. The
objective is one-token cross-entropy, so only " Not" was ever supervised: the plug-in
learned a Not-token bias, not grounded abstention. Re-graded on a fourth metric, none of
those 32 starts continues " in" (`not an answer options:`, `not specified options: a`),
so the 59 % never had a second target token at all.

**The stated fix was then run, and it fails.** `ground3` takes per-token CE over all
four tokens of the string, teacher-forced, with g = 1.0 on the target tokens so the loss
uses the prefill-only arithmetic — packed and prefill-then-decode logits agree to
2.8e−04 with the same argmax on all 16 checked positions. It reaches " not in" on 5/53
and the exact string on 0/53, and all five continuations read `not in the passage. so`:
the behaviour appears with the wrong lexical anchor, because every training passage is
a SQuAD passage. It is paid for elsewhere — containment 10/44 → 7/44, below base;
conflict 144/150 → 138/150 with the margin at +8.32. So one-token supervision was not
the binding constraint. A query-side KV shift can bias the first answer token; it does
not carry a four-token phrase, and four-position supervision pulls the router off the
position that already worked.

A protocol error is worth recording because it nearly became the finding. The first
grade of these checkpoints read 78/150 on conflict for both mixes, which looked like
clean interference from the SQuAD objective. The mask had been built as the last 16
*columns* of a padded batch, so a 140-token memo in a 150-column batch gated only six
real tokens. Masking each row's own last 16 tokens moved the same weights from
78/150 to 146/150 with no retraining.

## 12. Synthesis: what the atlas is, and what it is not

**It is** an exact, exhaustive description of what each head and neuron contributes
to a measured logit difference, and it finds real structure: copy heads, sink
heads, a factual knob, a recency/duplication readout, a two-stage override circuit,
and a distributed arithmetic circuit. It also predicts removability in bulk better
than weight magnitude at 64–96 heads.

**It is not** a predictor of where to intervene. DLA measures contribution to the
current readout; fine-tuning headroom, spare capacity and semantic direction are
different quantities, and in every direct test the map lost to a random or
structure-blind control. The one intervention that works — gating an upstream band
— was found by moving the gate band, not by reading a column of the atlas.

**The dynamic map is real but not canonical.** The router learns a ~2-D,
task-conditioned gain state and reaches ceiling on two tasks. But changing the gate
band changes the solution entirely, including whether the "override head" is used
at all. A learned gain vector is evidence about a configuration, not about the
model's one true circuit.

## 13. Limitations

Everything here is one checkpoint of one 0.6B model on one card. Nothing
transfers without re-running, and the real-benchmark numbers are 0.6B-scale on
100-item eval sets: ARC's interval is ±5 points and GSM8K's ±4 at n ≈ 100, and
the carry result rests on 18 items. The probe suites are templated as well — 40
pairs per family share one construction, so per-family means are not 40 independent
samples of a behaviour, and held-out memos come from the same generator, so this is
template generalisation rather than out-of-distribution generalisation.

Every decode-side number is a teacher-forced or greedy measurement, not
generation. The RAG kill-gate was re-scored under 4-token greedy decoding and
§11.1 now decodes the real-benchmark arms for 16 tokens, but neither is an
answer-extraction pipeline: no numeric parser was applied and `contain` rewards
rambling. The decode table is one checkpoint per arm, greedy, 16 tokens, with no
sampling and no seed average. `mid` emits EOS on 39/83 SQuAD items while the
other arms never do, so their repetition statistics are computed over different
string lengths. The gate-mode control behind the loop attribution is the same
single checkpoint and still gates every prompt position: it removes gain from the
produced tokens, not from the prompt. The `thinking` probe is 8 GSM8K prompts on
the base checkpoint at 96 tokens with no answer extraction, so it measures the
opening tokens of a trace and nothing about its correctness.

The adapter numbers are one checkpoint and one seed per condition. Both the
zero-shot router and the *masked* retrain are single runs, so 148 vs 145 and
139 vs 145 are not seed-averaged; only the 34-item gap at four tokens is
comfortably larger than seed noise. The 145/150 (not 150/150) is the raw-prompt
format this probe evaluates, and "the question span" is the last 13–16 tokens read
off one memo, not a syntactic boundary. The attention readout is head-averaged at
the answer position, and its A/B split is defined by the outcome it explains, so
the paired full-minus-query contrast is the evidence while the between-group
numbers are description: 10 residue items, one seed. The span ablation is a dose
control with one random draw per item, not a map of which positions matter.

The serving ledger is not a server. Batch size 1, one document, no continuous
batching, eviction policy, request scheduler or CUDA graph; the swap figure is a
Python detach/attach plus a `(1,T)` mask under `perf_counter`, and the loop and
containment statistics for the SQuAD passages come from 40 items and ten greedy
tokens. The omnibus cartridge is one seed and 97 eval items — 44 answerable and 53
unanswerable SQuAD v2 rows from the first 300 validation rows, passages at 96
tokens, with no EM/F1 comparison to the benchmark. Abstention is graded on the
first token and on the exact four-token string, the 5/53 " not in" is five items,
and the +4 containment items sit inside mix-to-mix variation and are not a
capability claim. Perplexity is one 15,360-token wiki slice, so ±0.01-nat claims
near that scale are one-slice estimates; attention readouts are head-averaged and
counterfactual over the router's gains, so the attention shift is measured but its
sufficiency is inferred.

Several tests that would have strengthened individual claims were designed and not
run: per-head attention attribution of the L24 jump, a generated-answer GSM8K
subset, HotpotQA as a conflict-versus-retrieval test, a third next-token skill,
and a step-matched 400-step LoRA for the OOD table. Each is named where it would
have mattered, and no result above depends on it.

## 14. Reproduction

Checkpoint `Qwen/Qwen3-0.6B` snapshot `c1899de2…`; atlas in
`results/connectome/qwen3-0.6b.db` (sqlite, 30+ tables), one table per claim.

Public artifacts — the paper's LaTeX and figures, the scripts and the SQLite
atlas: https://github.com/AllUsersAreTaken/ThalamusAI.

Run records are numbered P1–P22 in `docs/CONNECTOME_QWEN3_06B_PART*.md`; each
holds the command, step count, seed budget, measured wall time and the log line
behind the figures tabulated in §8.3, §8.4 and §11.3.

Scripts, in the order the paper reads: `cx_static.py`, `cx_heads.py`,
`cx_neurons.py`, `cx_surgery.py` (atlas); `cx_pathpatch.py`,
`cx_key.py` (circuits); `cx_switch.py` (the two-band switch, §8.5 and §11.3);
`cx_pairs12.py`, `cx_atlas12.py` (twelve families);
`cx_surg0.py`, `cx_surgft.py` (static edits); `cx_thal.py`, `cx_thal2.py`
(routers); `cx_ood.py`, `cx_multi.py` (generalisation); `cx_real.py` and `scripts/run_cx_{real,switch}_sweep.sh` (real benchmarks); `cx_live.py` and
`analyze_live.py` (live decoding and its paired stats), `analyze_gate1.py` (the
`--gate-mode first/off` control that attributes the loops, P19c), `cx_prefill.py`
(query-only gating, its RAG/SQuAD ledgers and the bit-exactness of the document
cache, P20), `cx_ladderq.py` (the same router retrained with the mask on) and
`cx_attnq.py` (the L19–L26 attention readout that locates the residue) and
`cx_spanq.py` (the span/dose ablation), `cx_cartridge.py` (the locked-cache serving
ledger, its swap timing and the LoRA invalidation control, P21) and `cx_ground.py`
(the SQuAD v2 omnibus cartridge, P22; its data is `data/_real/squad2_*.json`, 300
validation rows pulled from the HF datasets-server, 159 unanswerable);
`harness/cx_paper_figs.py` (the two figures, read from the atlas). Every run is a project file with
its step count, seed budget and measured wall time recorded in the part document
it belongs to (`docs/CONNECTOME_QWEN3_06B_PART*.md`).

## 15. References

- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., &
  Tafjord, O. (2018). *Think you have Solved Question Answering? Try ARC, the AI2
  Reasoning Challenge.* arXiv preprint arXiv:1803.05457.
- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert,
  M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., & Schulman, J. (2021).
  *Training Verifiers to Solve Math Word Problems.* arXiv preprint
  arXiv:2110.14168.
- Conmy, A., Mavor-Parker, A. N., Lynch, A., Heimersheim, S., & Garriga-Alonso, A.
  (2023). *Towards Automated Circuit Discovery for Mechanistic Interpretability.*
  NeurIPS 2023.
- Elhage, N., Nanda, N., Olsson, C., et al. (2021). *A Mathematical Framework for
  Transformer Circuits.* Transformer Circuits Thread.
- Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). *Transformer Feed-Forward
  Layers Are Key-Value Memories.* EMNLP 2021.
- Hazy Research (2026). *Plato's Key.* Technical report, 25 November 2026.
- Hendel, R., Geva, M., & Globerson, A. (2023). *In-Context Learning Creates Task
  Vectors.* arXiv preprint, 2023.
- Hernandez, E., Sharma, A. S., Haklay, T., Meng, K., Wattenberg, M., Andreas, J.,
  Belinkov, Y., & Bau, D. (2024). *Linearity of Relation Decoding in Transformer
  LMs.* ICLR 2024.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., &
  Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- Lieberum, T., Rajamanoharan, S., Conmy, A., et al. (2024). *Gemma Scope: Open
  Sparse Autoencoders Everywhere All At Once on Gemma 2.* 2024.
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). *Locating and Editing
  Factual Associations in GPT.* NeurIPS 2022.
- Meng, K., Sharma, A. S., Andonian, A., Belinkov, Y., & Bau, D. (2023).
  *Mass-Editing Memory in a Transformer.* ICLR 2023.
- Olsson, C., Elhage, N., Nanda, N., et al. (2022). *In-context Learning and
  Induction Heads.* Transformer Circuits Thread.
- Qwen Team, Alibaba Group (2025). *Qwen3 Technical Report.* Technical report.
- Rajpurkar, P., Zhang, J., Lopyrev, K., & Liang, P. (2016). *SQuAD: 100,000+
  Questions for Machine Comprehension of Text.* EMNLP 2016, arXiv:1606.05250.
- Rajpurkar, P., Jia, R., & Liang, P. (2018). *Know What You Don't Know:
  Unanswerable Questions for SQuAD.* ACL 2018.
- Templeton, A., Conerly, T., Marcus, J., et al. (2024). *Scaling Monosemanticity:
  Extracting Interpretable Features from Claude 3 Sonnet.* Transformer Circuits
  Thread.
- Todd, E., Li, M. L., Sharma, A. S., Mueller, A., Wallace, B. C., & Bau, D.
  (2024). *Function Vectors in Large Language Models.* ICLR 2024.
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2023).
  *Interpretability in the Wild: a Circuit for Indirect Object Identification in
  GPT-2 small.* ICLR 2023.
- Zhang, B., & Sennrich, R. (2019). *Root Mean Square Layer Normalization.*
  NeurIPS 2019.
