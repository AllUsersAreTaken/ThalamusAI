# Qwen3-0.6B connectome, part 5: the bridge that isn't, and a second circuit

Follows Parts 1–4. Two requests: close the L0→L11 bridge by path-patching the cue
into the value token's heads, and map a second full circuit (arithmetic). The
first comes back negative — there is no small value-token channel — and that
negative is itself the useful result. The second maps cleanly and looks
structurally different from the override circuit.

Reproduce:

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_pathpatch.py   # value-token path patch, 60 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_bridge3.py     # answer-position restore, 25 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_copysite.py    # per-position divergence, 8 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_arith.py       # arithmetic circuit, 40 s
```

New tables: `path_patch`, `path_patch2`, `path_patch3`, `copysite`, `arith_trace`.

## 1. The value token is not the bridge (falsified)

Setup: 43 override prompts with the literal cue. Base metric +2.58 (81 %
correct), cue replaced by "Also" after L0 → −1.55 (the 4.13-nat gap). Then, inside
that corrupted run, put back one head's output at the **value token** position from
the base run. A head that carries the tag should recover the metric.

| restore site | best single head | recovery |
|---|---|---|
| L1–L11, one head at a time (176 tests) | L11H2 | −1.41 (0.14 of 4.13 nats) |
| L1–L11, all 16 heads at the layer | L9 (ceiling) | −1.41 (0.14) |
| top 5 heads restored together | — | −1.11 (0.44 of 4.13 = 11 %) |

Every test recovers ≤11 %, and the "all 16 heads" ceiling equals the best single
head, so the failure is not about picking the wrong head: the value token's
attention output simply does not carry the supersession signal. Correlationally
the same: attention from the value token to the cue token is 0.00–0.05 for every
head in L1–L11 and does not collapse when the cue becomes "Also".

There is one structural caveat worth stating: a decoder block *adds* to the
residual (`x_{l+1} = x_l + attn + mlp`), so overwriting one block's heads cannot
undo information already in `x_l`. That is why section 2 restores the whole
residual instead.

## 2. Where the cue actually enters: L17–21 at the answer position

Full answer-position residual restored from the base run, inside the
cue-corrupted run (base +2.58, corrupt −1.55):

| layer | metric after restore |
|---|---|
| L0 | −1.55 |
| L8 | −1.70 |
| L16 | −1.52 |
| L17 | −1.10 |
| L19 | −0.62 |
| L20 | −0.53 |
| **L21** | **+0.72** |
| L22 | +0.14 |
| L24 | +0.87 |
| L25 | +2.13 |
| L26 | +2.64 |
| L27 | +2.58 |

Through L16 the corrupted run's answer-position residual is **indistinguishable**
from the base run's (restoring it changes nothing), so the cue is not yet in the
answer stream. It starts to appear at L17, half the gap is recovered at L21, and
full recovery only at L25–27. Combined with Part 4 (patching the cue token itself
is 95 % effective at L0 and worthless after L17), the picture is:

* the cue's meaning is distributed out of the cue token during L1–L16;
* it reaches the answer stream around L17–21;
* the decision is finalised in L25–27 by the late heads (L25H5 gain control).

Per-head restores at L21 do not isolate a channel (best H11: −0.64 vs corrupt
−1.55, still far from the +0.72 the full residual restore gives), so the answer
position's cue content is spread across heads too.

## 3. Copy site: the divergence is global, not a single token

Mean per-position L2 distance between the base and "Also" runs, same prompts and
lengths:

| layer | cue positions | next tokens (p8, p11) | answer (p24) |
|---|---|---|---|
| L4 | 12.6 | 6.4 | 3.1 |
| L8 | 23.4 | 15.7 | 11.4 |
| L12 | 44.6 | 39.5 | 30.3 |
| L16 | 56.8 | 39.5 (p11) | 43.9 |
| L20 | 123.9 | 86.8 (p11) | 86.1 |

The difference propagates to every later position from L8 onward. There is no
single "copy target" — by the time the cue is one token different, the whole suffix
has moved. That is consistent with sections 1–2 and with the absence of any small
bridge: the tag is a distributed state change, not a wire.

## 4. Second circuit: single-digit arithmetic is distributed and late

39 operand-swap minimal pairs ("3 + 4 =" vs "3 + 5 =", equal length, one token
differing). Metric = logit(answer of P1) − logit(answer of P2): P1 **+1.04**
(87 % correct), P2 −0.26 (36 %). Patching P2's hidden state at the operand token
into P1, and at the answer position:

| layer | operand patch | answer patch |
|---|---|---|
| L0 | −0.28 | +1.03 |
| L8 | −0.27 | +0.82 |
| L12 | −0.19 | +0.66 |
| L16 | −0.20 | +0.66 |
| L18 | −0.10 | +0.51 |
| L20 | **+0.77** | −0.02 |
| L21 | +0.87 | −0.12 |
| L24 | +0.96 | −0.19 |
| L27 | +1.04 | −0.26 |

The operand stays live through L18 and is consumed at L19–20; the answer becomes
readable at L19–21 and is fully formed by L27. Both ends are late, and the middle
is where arithmetic happens.

Unlike the override circuit, **no head is responsible**: patching individual heads
at the operand position at L14 or L19 moves the metric by at most 0.07 nats, while
patching the whole 16-head slice at that position moves it from −0.2 to −1.0. The
operand write is spread across the head set. The neuron side is likewise
distributed: the top arithmetic neuron (L21N1073) is a suppressor whose removal
raises the metric by 1.03 nats, with no interpretable digit label; the one labelled
neuron, L27N572 (" seven"/"7"), contributes only 0.10.

## 5. What the two circuits say together

| | override | arithmetic |
|---|---|---|
| write | L0 heads at the cue token (L0H15 largest, 19 % of the effect) | distributed, no single head (≤0.07 nats) |
| carry | leaves the cue token by L16; reaches the answer stream L17–21 | operand live through L18, consumed L19–20 |
| read | L25–27, `L25H5` gain control (0.68 → 0.86 under ×4) | L21–27, distributed; answer formed by L27 |
| structure | cue-gated, head-localised at both ends | content-computed, head-distributed |

Shared: both decisions are late (L21+). Different: only the override circuit has
an identifiable switch, and that difference is exactly why amplifying L25H5 moves
override accuracy and does nothing for arithmetic (+0.745 → +0.694 at ×4, all
within task noise).

This also explains the memo failure in Part 4's framing: the model has a crisp
surface-cue path and a late recency/suppression gain, and no deep contradiction
tracking. Where the surface cue is absent ("Note:" passcode family) or contradicted
by a later repeat of the stale fact, the gain amplifies the wrong signal.

## 6. Limits

* Path patching is one position per prompt; the block-addition caveat means
  single-head restores have a ceiling, and the "all heads" ceiling was measured to
  bound it.
* The cue experiment covers 43/50 prompts (seven passcode prompts have no
  "Correction" token).
* Arithmetic minimal pairs are 39 single-digit prompts of length 5; three-digit
  reasoning, carries and multi-step arithmetic are not covered.
* The L17–21 window is where the answer residual starts to differ *enough to
  change the metric*; earlier differences exist (section 3) but do not decide it.
* Both circuits were traced with one counterfactual family each; a different
  distractor shape could move the windows.

## 7. The RAG kill-gate: sorting and cueing do the work, the head edit does not

120 distractor-heavy update memos (3–5 retrieved chunks, 51 with a trap chunk that
repeats the stale value after the update), single-token answers, metric = logit(new)
− logit(stale). Arms, all on the same memos:

| arm | accuracy | mean metric |
|---|---|---|
| A unsorted, no cue | 0.42 | −0.42 |
| B sorted oldest→newest, no cue | 0.68 | +0.77 |
| C unsorted, cue header | 0.61 | +0.72 |
| **D sorted + cue** | **0.84** | **+2.07** |
| E = D + L25H5 ×2 | 0.83 | +1.95 |
| F = D + L25H5 ×4 | 0.77 | +1.98 |
| G = D + control L26H10 ×2 | 0.85 | +2.06 |
| H = D + control L26H10 ×4 | 0.86 | +2.05 |

Paired tests (McNemar on accuracy flips, paired t on the metric):

| contrast | Δmetric | flips +/− | McNemar p |
|---|---|---|---|
| A → B (sorting alone) | +1.19 | 42 / 10 | 9e−06 |
| A → C (cue alone) | +1.13 | 23 / 0 | 2e−07 |
| B → D (adding cue) | +1.30 | 21 / 2 | 7e−05 |
| C → D (adding sorting) | +1.35 | 32 / 4 | 2e−06 |
| **D → E (L25H5 ×2)** | **−0.12** | 4 / 6 | 0.75 |
| **D → F (L25H5 ×4)** | **−0.09** | 6 / 15 | 0.078 |
| D → G (control ×2) | −0.01 | 1 / 0 | 1.0 |
| D → H (control ×4) | −0.03 | 2 / 0 | 0.5 |

**Verdict: the kill-gate kills the steering arm.** Prompt ordering and cueing are
large and unambiguous (+1.19 and +1.30 nats, both p < 1e−4); the L25H5 edit adds
nothing on top and at ×4 costs accuracy (0.84 → 0.77, 15 memos lost, 6 gained).
The nominally best arm is the *control* head at ×4 (0.86), i.e. 2 memos gained out
of 120 — noise, and not evidence for the switch. Specificity fails here: at ×4 the
switch head is not better than a random head (Δmetric −0.09 vs −0.03).

The trap subset (51 memos where a cached copy repeats the stale value late) does
not rescue it: D 0.80, E 0.82, F 0.76, H 0.82; F vs D 4 up / 6 down, p = 0.75.
There is no conflict subpopulation where the gain helps.

Why this is coherent rather than contradictory: in Parts 2–4 the ×2–×4 gain was
measured where the *cue was the only evidence* and the readout was pulling toward
the stale token. Here sorting and cueing make the updated chunk last and labelled,
so the readout is already correct; boosting the same gain then amplifies a
decision that needs no help, and at ×4 it starts over-riding correct contexts. The
head is a gain knob, not an accuracy source.

Limits: one model, one checkpoint, 120 synthetic memos, single-token answers, one
gain head, single forward-pass scoring (no generation), and the edit is applied to
all queries because every memo is a conflict query. Real retrieved corpora,
multi-token answers and a generation metric could behave differently — so the
logit gap was re-checked against real decoding (section 8).

## 8. The sorting/cue swing survives real decoding

Same 120 memos, arms A–D, greedy generation (4 new tokens, no sampling), scored by
exact match of the emitted text against the updated value; "stale-hit" counts
memos where the model instead emitted the stale value.

| arm | exact match | 95 % Wilson CI | stale-hits | logit-gap accuracy |
|---|---|---|---|---|
| A unsorted, no cue | 0.18 | [0.12, 0.26] | 39 | 0.42 |
| B sorted, no cue | 0.38 | [0.29, 0.46] | 15 | 0.68 |
| C unsorted, cue | 0.42 | [0.34, 0.51] | 36 | 0.61 |
| **D sorted + cue** | **0.69** | [0.60, 0.77] | **12** | **0.84** |

Paired McNemar on exact match: A→B +30/−7 (p = 1.9e−4), A→C +29/−0 (p = 3.7e−9),
B→D +39/−1 (p = 7.5e−11), C→D +37/−5 (p = 4.4e−7), A→D +65/−4 (p = 3.1e−15).

Both main effects replicate under decoding, with the same ordering as the logit gap
(D > B > C > A becomes D > C ≈ B > A). The absolute level drops because exact
match on four generated tokens is stricter than the sign of a two-way logit gap;
the *swing* is +51 pp (0.18 → 0.69) and every contrast stays significant after the
stricter scorer. The stale-hit column is the mechanism in plain sight: unordered
prompts make the model *say* the outdated value 39 times out of 120; sorting and
cueing cut that to 12.

Limits: greedy 4-token decoding only (no sampling, no longer answers), single
checkpoint, synthetic memos, and exact match is unforgiving of formatting
("Friday." scores as a match; a reworded correct answer does not). This checks that
the effect is not an artifact of the logit proxy; it is not a generation-quality
benchmark.
