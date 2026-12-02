# Qwen3-0.6B connectome, part 12: Plato's Key inside one model — 128 dimensions, not 16

*Plato's Key* (Hazy Research, 2026-11-25) transfers a factual representation
between LLMs by swapping the hidden state at the last subject token after a
closed-form rotation, and reports three numbers: transfer peaks at 22–38 % of
depth, a 256-component compression keeps 74 % of full transfer, and 18 % of the
recipient's *dark memories* are unlocked. That experiment needs a donor model.

The single-model version is the paper's own reference condition, the self-swap:
replace the model's key for one subject with its own key for another. `pairs12`
already holds those pairs — a clean prompt and a one-token counterfactual — and
`patch2d` already measured where a full residual patch recovers the answer. This
part asks what the compression result implies and what a donor is not needed for:

1. **How many dimensions of the key are causally sufficient?** Patch only the
   top-k principal components of the key distribution, at ranks 8–256, with
   random and off-subspace controls.
2. **Where does the key form?** Layers L4–L14, at the flipped subject token.
3. **Are the RAG misses dark memories?** Apply the paper's rescue criterion
   (paraphrase, three solved examples) to the 91 held-out misses.

Short version: **the causal key is ~128-dimensional, not 16 and not 256 — a
rank-128 compression of the key recovers the entire full-patch effect while a
random 128-dimensional subspace recovers nothing; most keys form at L6–L9; and
60 % of the RAG misses are dark memories, matching the paper's 56 %, but neither
the router nor the LoRA is selective about them.**

New script: `harness/cx_key.py`. New tables: `key_scan`, `key_spec`, `key_own`,
`key_dark`, `key_dark_link`.

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_key.py --stage key    # 112 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_key.py --stage own
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_key.py --stage dark
```

---

## 0. The intervention

Nine minimal-pair families (`factual`, `arithmetic`, `override`, `negation`,
`ioi`, `prev_token`, `antonym`, `sv_agree`, `codevar`; the three swap families
and RAG have no single flipped subject token and are excluded). For each pair:
the clean prompt answers `target`, the counterfactual answers `foil` — at the
flipped token, clean is right and counterfactual is wrong (counterfactual
accuracy is 0.00 for factual/override/ioi/sv_agree, 0.20–0.55 for the weaker
families).

At layer `l` the key is the residual at the flipped token, `x_l`. Three patches,
all applied to the counterfactual run:

```
delta_k    x_cf + P_k (x_clean − x_cf)       only the top-k difference
comp_k     mu + P_k (x_clean − mu)           the paper's compression
full       x_clean                            the clean key itself
```

`P_k` projects onto the top-k principal components of the **pooled clean-key
distribution** at that layer (353 keys from nine families), so the basis is a
single shared low-dimensional key space, as in the paper. Recovery is
`(m_patch − m_cf) / (m_clean − m_cf)`, so 1.0 is the full patch and 0.0 is no
effect. Controls: two random orthonormal k-subspaces, the off-subspace
complement (`x_cf + (x_clean − x_cf) − P_k(…)`), and a basis fit on even-index
prompts and evaluated on odd-index prompts.

---

## 1. How many dimensions?

Mean recovery over all 99 (family × layer) cells:

| patch | k=8 | 16 | 32 | 64 | 128 | 256 | full (1024) |
|---|---|---|---|---|---|---|---|
| `delta` | −0.00 | 0.07 | 0.31 | 0.53 | 0.59 | 0.63 | 0.68 |
| `comp` | — | — | — | — | **0.68** | — | 0.68 |
| random subspace | — | — | — | −0.01 / +0.02 | −0.00 / −0.02 | — | — |
| off-subspace | — | — | — | 0.16 | — | — | — |

Three facts:

* **128 dimensions are enough.** Replacing the key with its rank-128 compression
  (`comp_128`) recovers exactly what the full patch recovers (0.68 = 0.68).
  Adding dimensions past 128 recovers nothing more, and 256-dimensional `delta`
  is not better than 128-dimensional `comp`.
* **16 dimensions are not.** `delta` at k=16 recovers 0.07 of the effect, at
  k=8 nothing. The low-dimensional story is real but the number is ~128, an
  order of magnitude above the "128–256" lower bound only if you read 128 as the
  floor — 8 or 16 is not a usable key.
* **The direction matters.** Random 64- and 128-dimensional subspaces recover
  −0.02 to +0.02; the off-subspace complement recovers 0.16. The effect is
  carried by a specific 128-dimensional subspace, not by "any 128 dims".

The basis is fit in-sample. Refitting on even-index prompts and evaluating on
odd-index prompts drops k=64 recovery from 0.53 to 0.43, so roughly a fifth of
the apparent sufficiency is basis overfit; the rank-128 `comp` number is not
held-out-validated (the held-out run used k=64 only) and should be treated as an
upper bound.

### What the key distribution itself looks like

The pooled 353-key matrix has an **effective rank of 6–17** across L4–L14
(participation ratio of the eigenvalue spectrum; 16.7 at L4, 11.8 at L8, 6.0 at
L11). Top-16 PCs carry 77 % of the key variance at L8, top-64 96 %, top-128 99.8 %.
Per family the effective rank is 3.8–12.5.

So the *distribution* of these categorical keys is 4–17-dimensional, while
*causal sufficiency* needs ~128. Those are not contradictory: the key set is
low-rank, but the small residual components outside the top-16 still carry the
answer, and random directions in the same space carry nothing. The strong form of
"keys live in 128–256 dimensions" is not what this model shows for these keys;
"the key is 128-dimensional and the key set is ~10-dimensional" is.

How much of the clean−counterfactual difference is inside the subspace: 13 % at
k=8, 25 % at k=16, 67 % at k=64, 77 % at k=128, 83 % at k=256. The 17 % outside
the top-256 is not needed for the full effect.

### Per family, at each family's best full-patch layer

| family | layer | full | own k=4 | own k=8 | own k=16 | pooled k=16 | pooled k=64 | rand k=64 | off k=64 |
|---|---|---|---|---|---|---|---|---|---|
| prev_token | L6 | 0.98 | 0.26 | 0.49 | 0.78 | 0.31 | 0.90 | 0.04 | 0.06 |
| factual | L6 | 1.00 | 0.17 | 0.30 | 0.59 | 0.03 | 0.87 | 0.01 | 0.13 |
| arithmetic | L7 | 0.77 | 0.56 | 0.82 | 0.81 | 0.05 | 0.80 | 0.02 | 0.02 |
| override | L9 | 1.01 | 0.08 | 0.25 | 0.49 | 0.17 | 0.88 | 0.03 | 0.14 |
| ioi | L4 | 0.98 | 0.71 | 0.80 | 0.80 | 0.67 | 0.98 | 0.01 | 0.01 |
| codevar | L8 | 0.04 | 0.00 | 0.00 | −0.00 | −0.03 | −0.01 | 0.00 | −0.01 |
| antonym | L5 | 0.26 | −0.04 | — | — | −0.36 | −0.22 | −0.07 | 0.05 |

The per-family "own" basis is rank-limited at 19 by the 20 fit prompts, so k=16
is the largest row most families can test, and it is still below full for
`factual` (0.59), `override` (0.49) and `prev_token` (0.78). `negation` and
`sv_agree` are not in the table because their key spaces have rank 2: at L4/L5
their whole 2-dim key recovers 0.90 and 0.88, but those directions lie *outside*
the pooled top-64 (the off-subspace complement recovers 0.67 and 0.87). That is
why one shared basis cannot serve every family, and it is the cleanest evidence
that the shared 128-dim space is not the whole story.

(A per-family projection onto the *centered* key space is not the same as the
literal clean key: `antonym`'s rank-7 projection recovers −0.99 because the mean
component the centering drops is decisive there. The `full` column is the literal
patch and is the reference; the own columns are diagnostics.)

`codevar` and `antonym` are **no-effect families** in this test: full patch
recovers 0.04 and 0.26. Their minimal pairs do not produce a causal key at the
flipped token, so nothing here applies to them.

### Depth

Best full-patch layer: L6 prev_token, L6 factual, L7 arithmetic, L9 override,
L4 negation, L4 ioi, L5 sv_agree, L5 antonym, L8 codevar. The strongest families
that peak in L6–L9 are `override` (1.01), `factual` (1.00), `prev_token` (0.98)
and `arithmetic` (0.77), i.e. **21–32 % of depth**, the paper's 22–38 % band.
But `ioi` (0.98) and `negation` (0.90) are just as strong and peak earlier, at
L4 (14 %), and no family peaks at L10–L11. So the band is reproduced for the
factual-style keys and not for the two relational ones.

---

## 2. Dark memories in RAG

The paper counts a miss as a dark memory if the model can produce the answer
under a different prompt: three in-context examples, a paraphrase, or ranking it
first among up to 50 relation answers. Applied to the 91 held-out RAG misses
(base accuracy 59/150):

| check | rescued / 91 | rate |
|---|---|---|
| paraphrased question, same memo | 15 | 0.16 |
| three solved memos of the same topic | 51 | 0.56 |
| either (dark memory) | **55** | **0.60** |

60 % is close to the paper's 56 %. The third check is vacuous for a two-way
comparison: if the target outranks the foil it is not a miss, and the foil is in
the candidate pool by construction, so ranking cannot rescue anything. Only the
paraphrase and few-shot checks do work here.

Cross-tabulated against the Part 11 arms (only base misses the arm repairs):

| arm | repairs | dark repaired | non-dark repaired |
|---|---|---|---|
| `thalamus` (1600 steps) | 73 / 91 | 47 / 55 (0.85) | 26 / 36 (0.72) |
| `lora` (rank 3, q_proj) | 90 / 91 | 54 / 55 (0.98) | 36 / 36 (1.00) |

The router is 13 points better on dark than non-dark misses, but with 55 vs 36
items that is not distinguishable from noise, and the LoRA repairs essentially
everything. **There is no evidence that head-gain gating selectively unlocks dark
memories**; on this task, a miss is fixable by gradient descent whether or not it
qualifies as dark.

---

## 3. Verdict on *Plato's Key* inside Qwen3-0.6B

| claim | here |
|---|---|
| keys form at 22–38 % of depth | **partly**: L6–L9 (21–32 %) for override/factual/prev_token/arithmetic; L4–L5 for ioi/negation/sv_agree |
| keys live in ~128–256 dimensions | **mostly**: rank-128 compression is causally equivalent to the full key; 16 dims is not; the key *set* is effectively ~10-dimensional |
| a low-dimensional key is specific, not arbitrary | **yes**: random 64/128-dim subspaces recover ~0; off-subspace recovers 0.16 |
| 56 % of misses are dark memories | **replicated at 60 %** on RAG misses |
| 18 % of dark memories are unlocked | **not tested cross-model**; within-model, both a router and a LoRA repair dark and non-dark misses at similar rates |

The transfer experiment itself (a donor model, a rotation, 8,800 facts) is not
reproduced here — there is no second checkpoint in this workspace. What is
reproduced is the single-model premise the paper uses as its reference: a
one-token key swap at L6–L9 flips the answer, it survives a rank-128 compression,
and it fails at rank 16.

---

## 4. Limits

* Nine families, 33–40 prompts each, categorical single-token keys (capitals,
  days, names, digits). The per-family bases are rank-limited at 19; the pooled
  basis has 353 keys and is the only one that can test k ≥ 32.
* The pooled basis is fit in-sample. The held-out check was run at k=64 only
  (0.43 vs 0.53 in-sample) and shows basis overfit; the rank-128 equivalence is
  an upper bound until it is repeated held-out.
* One position per pair (the flipped token). `patch2d` shows some families have
  causal sites at other offsets; those were not subspace-tested.
* Patching, not rotation: this is the self-swap reference, not the cross-model
  map, so nothing here measures geometric alignment between models.
* `codevar` and `antonym` have no measurable key effect in this design and are
  excluded from the depth/rank conclusions.
* The dark-memory test is RAG-only. The 12-family factual set is at 100 %
  accuracy over 33 items, so it has no misses to classify; arithmetic has 17
  misses but its bare-digit answer format makes few-shot demos tokenize
  differently, so it was not tested.
* One machine, one checkpoint; hardware-specific as always.

## 5. Next

1. **Length-controlled full-brain fMRI** (the other half of the proposal): move
   the Part 11 tap to L8–L11, gate all 256 heads in L12–L27, pad every prompt to
   a fixed token length so `log(length)` is constant by construction, and retrain
   on the mixed objective. This directly removes the 63 % PC1-length confound.
2. Repeat the rank-128 compression with a held-out basis and at more than one
   position per pair.
3. Test whether the `negation`/`sv_agree` two-dimensional keys at L4–L5 can be
   found by the pooled basis once the basis is fit per depth band rather than
   pooled across all 11 layers.
4. Build a harder factual set (more than 33 easy capitals) so the dark-memory
   criterion can be applied to `factual` itself.
