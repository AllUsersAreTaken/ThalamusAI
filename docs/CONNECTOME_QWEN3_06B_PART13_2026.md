# Qwen3-0.6B connectome, part 13: the dynamic map moves when the tap moves

Stage 2 of the dynamic fMRI, built to the three corrections from Part 12:

* **tap L6–L9** instead of L18–L20. Part 12 found every measured key peaks in
  L4–L9 (ioi/negation L4, factual/prev_token L6, arithmetic L7, override L9) and
  nothing peaks at L10–L11.
* **gate L10–L27**, 18 × 16 = **288 heads** instead of 128.
* **bottleneck 128**, not 64: Part 12 showed the key is rank-128 causally
  sufficient and k=64 already loses ~0.10 held out. `1024 → 128 → 288` =
  **168,352 parameters**.
* **length matching with neutral natural text**, not pad tokens: every prompt is
  exactly **160 tokens**, built by prepending unrelated administrative prose at
  the token-id level, so there are no pad tokens to count and `log(length)` is
  constant by construction.

> **Update (Part 14):** the separator was run. The unpadded Stage-2 router reaches
> 150/150 at +0.22 % ppl on two seeds, so the neutral prefix was not doing the
> work; and `L25H5` stays near 1.0 there too, so the configuration, not the prompt
> format, is responsible for its disappearance. Content length explains ~0.50 of
> PC1 in both designs. See `PART14_2026.md`.

Short version: **the task result improves dramatically and the map changes.**
Held-out RAG goes 64/150 → 148/150 at +0.39 % perplexity, and the 288-scalar
static control only reaches 79/150. But the router that does this **does not use
`L25H5`** — mean gain 1.02 — which is the head Part 11's router drove to the
clamp ceiling on the same task. The gain vector is a solution, not a unique
circuit readout.

New script: `harness/cx_thal2.py`. New tables: `thal2_run`, `thal2_fam`,
`thal2_step`, `thal2_state`.

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage smoke            # 40 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage train --arm thalamus --steps 400  # 220 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage train --arm static   --steps 400  # 220 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage eval  --arms thalamus
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage eval  --arms static --keep
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage paired --arm thalamus
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage gains
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage state
```

---

## 1. Length matching without pads

The prefix is built from a pool of 40 neutral phrases (administrative prose such
as "The archive holds shipping records from the coastal office.", plus one-token
words so any remainder is reachable). A min-phrase-count dynamic program picks a
subset whose **token** length equals `160 − len(content)` exactly, randomised
among ties; the ids are concatenated and the task content is placed at the end,
so the measured answer position is still the last prompt token.

* All 567 evaluation prompts and every training prompt are exactly 160 tokens;
  `C.Batch` has no padding at all (asserted: mask sum = B·T).
* Content length now varies with the task: 5 tokens for `factual`/`arithmetic`,
  9–16 for the other families, 97 on average for RAG.
* The framing does not break the tasks: base RAG accuracy is 0.427 under the
  neutral prefix versus 0.393 without it, and the three trained families stay at
  1.000. Absolute family margins do shift (e.g. `factual` 11.98 → 9.19), so
  Stage-2 numbers are comparable within Stage 2, not to Part 11.

This removes the Part 11 confound (`log(prompt length)` explained 63 % of PC1)
by construction. It does **not** remove a second one: content length is
task-determined, and the content's start position is `160 − content length`. That
residual is measured below.

## 2. Task result

| arm | params | ppl | Δppl | RAG acc | RAG metric | gained/lost | McNemar p |
|---|---|---|---|---|---|---|---|
| base | — | 3.3034 | — | 0.427 (64/150) | −0.37 | — | — |
| `static` (288 scalars) | 288 | 3.3673 | +1.94 % | 0.527 (79/150) | +0.17 | 25 / 10 | 1.7e-2 |
| `thalamus` (per-token) | 168,352 | 3.3161 | **+0.39 %** | **0.987 (148/150)** | **+10.61** | 85 / 1 | 2.2e-24 |

This is a much stronger result than Part 11 at the same 400 steps (there
0.573 at +0.33 %), and it reaches the Part 11 LoRA's accuracy (0.980) while
costing 3× the perplexity and 2.3× the parameters. The router trained to
CE ≈ 0.001 on its own batches by step 300, i.e. it fit the task rather than
nudging it.

Per-family, base → router (metric, accuracy):

| family | base | thalamus |
|---|---|---|
| rag | −0.37, 0.427 | **+10.61, 0.987** |
| factual | 9.19, 1.00 | 18.96, 1.00 |
| induction | 6.99, 1.00 | 18.03, 1.00 |
| ioi | 4.50, 1.00 | 16.70, 1.00 |
| override | 6.89, 1.00 | 11.38, 1.00 |
| dup_suppress | 14.66, 1.00 | 17.47, 1.00 |
| antonym | 4.14, 0.90 | 7.57, **1.00** |
| arithmetic | 0.57, 0.75 | 2.51, **0.95** |
| prev_token | 2.24, 0.825 | 1.85, 0.80 |
| sv_agree | 5.30, 1.00 | 4.76, 1.00 |
| syntax | 10.21, 1.00 | 10.17, 1.00 |
| negation | 2.51, 1.00 | 2.46, 1.00 |
| codevar | 0.08, 0.50 | 0.11, 0.50 |

Collateral is small: four families lose 0.04–0.54 nats, `prev_token` loses 1
item of accuracy, and `du_suppress`, `antonym` and `arithmetic` improve.
Perplexity +0.39 %.

The static control is no longer a null (unlike Part 11's 128-scalar arm): 288
input-independent gains buy +10 points for +1.94 % ppl. The dynamic arm buys
+56 points at a fifth of the perplexity cost. The static arm still has 288
parameters against 168,352, so this isolates dynamics but not capacity.

## 3. The map

Answer-position gains over 567 held-out prompts, 288 dimensions:

| measure | Stage 2 | Part 11 (400 steps, for contrast) |
|---|---|---|
| mean `|log g|` | 0.240 | 0.525 (1600 steps: 0.587) |
| fraction of (item, head) with `|log g| > 0.1` | 0.673 | 0.838 / 0.852 |
| PC1 / PC2 / PC3 variance | 52.4 / 27.5 / 13.3 % | 67.2 / 25.3 / 3.4 % |
| participation ratio | 2.7 | 1.9 |
| between-family variance share | 0.962 | 0.960 |
| k-means silhouette, k = 2 / 3 / 4 | 0.544 / 0.521 / 0.568 | 0.562 / 0.665 / 0.713 |
| PC1 R² on task family | **0.987** | 0.980 |
| PC1 R² on content length | 0.523 | 0.550 on *prompt* length |

Reading:

* **The gain state is still low-dimensional and task-clustered** (3 components
  carry 93 %, η² = 0.96), but less sharply than Part 11: the silhouette peaks at
  0.57 instead of 0.71, and the participation ratio is a little higher. Widening
  the bottleneck to 128 did not produce a richer map; it produced a *flatter,
  more distributed* one.
* **Total length is gone, content length is not.** With every prompt at 160
  tokens, PC1 still correlates 0.52 with how many tokens the task content
  occupies. Since content length is essentially a family label here (5 for
  factual, 97 for RAG), family and content length remain confounded and this
  design cannot separate them. The "pure task state" claim is therefore not
  established — only the weaker "not prompt length" claim.
* **Gains are much smaller.** The mean absolute log-gain is 0.24 versus 0.53–0.59
  in Part 11: this router solves the task by nudging many heads, not by driving a
  few to the clamp.

### The named heads are not rediscovered

| head | mean g | rag | override | induction | ioi | factual |
|---|---|---|---|---|---|---|
| `L25H5` | 1.025 | 1.14 | 1.11 | 0.80 | 1.19 | 1.02 |
| `L26H0` | 1.350 | 1.29 | 1.27 | 1.36 | 1.78 | 2.13 |
| `L24H1` | 0.911 | 0.90 | 0.90 | 0.82 | 0.83 | 0.97 |
| `L27H15` | 1.643 | 1.84 | 1.75 | 2.05 | 2.35 | 2.06 |

Part 11's router put `L25H5` at **3.32, the clamp ceiling**, on `rag`/`override`/
`negation`, and Part 7/10 had independently identified it as the override head.
Stage 2's router leaves it at ~1.0 while reaching 0.987 on the same held-out
memos. The most task-dependent heads here are `L22H15`, `L26H1`, `L23H12`,
`L20H5`, `L26H9`, `L27H10`, `L18H2`, `L20H11`, `L22H13`, `L10H5`. None of them is
`L25H5` or `L26H0`; `L27H15` is moved (mean 1.64, 2.35 on ioi) but is not among
the ten most task-dependent.

Two explanations are consistent with the data and this experiment does not
separate them:

1. **Tap/gate configuration.** Reading L6–L9 and gating 288 heads gives the
   optimizer a different feasible set, and it finds a distributed solution.
2. **Prompt format.** The 140-token neutral prefix changes what the model does;
   the override head may simply matter less when the memo is buried behind
   unrelated prose. Part 11's L25H5 result may be a property of short prompts.

The separating experiment is cheap and not run: train the Stage-2 router on
unpadded prompts, or the Part 11 router on padded ones.

What this does establish is a **negative result for the "causal dynamic fMRI"
framing**: the learned gain vector is not a unique readout of the model's
circuitry. Change the tap point or the prompt format and the same task is solved
by a different set of heads with a different gain profile. Part 11's rediscovery
of `L25H5` was real for Part 11's configuration, and it did not replicate.

## 4. What this does to Part 11's conclusion 3

Part 11 concluded that a parameter-matched LoRA beats head-gain gating on both
axes. Stage 2 falsifies the general form of that: **0.987 at +0.39 % ppl** is
better accuracy than the Part 11 LoRA (0.980 at +0.13 %) at higher ppl cost and
2.3× the parameters. Neither arm dominates, and the parameters are not matched.
The honest revision: head-gain gating *can* learn this task to near-ceiling;
Part 11's 0.573/0.853 was a limitation of a 64-wide router tapping L18–L20, not a
property of gating.

## 5. Limits

* One seed for each arm, 400 steps, one objective, one split. The 148/150 is a
  single run.
* `static` has 288 parameters against 168,352, so dynamic-vs-static is
  capacity-confounded; the capacity-controlled comparison is the Part 11 LoRA
  row, and it is not parameter-matched either (73,728 vs 168,352).
* **Content length still explains 52 % of PC1** and is task-determined. The
  design removed prompt length, not the content-position cue.
* The neutral prefix is 144–155 of the 160 tokens for the atlas families (5–16
  content tokens). That is a large change of input distribution; absolute
  margins are not comparable to Parts 7–11.
* Train and held-out RAG memos come from the same generator with different
  seeds, as in all previous parts — this measures template generalization, not
  OOD generalization.
* No ablation of the learned gains, no second tap configuration, no unpadded
  control. The L25H5 disappearance is measured but not explained.
* One machine, one checkpoint.

## 6. Next

1. **The separating control for §3**: Stage-2 router on unpadded prompts, or the
   Part 11 router on padded prompts. This decides tap-configuration versus
   prompt-format as the reason `L25H5` vanished.
2. **Content-length control**: pad the *content* (not the prefix) with neutral
   sentences inside the memo so content length is matched across families, then
   re-run the state analysis. This is the version that actually holds task
   constant while varying position.
3. **Ablate the learned gains**: zero the top-10 task-dependent heads' gains in
   the trained router and measure held-out RAG. A dynamic map should survive or
   fail its own removal test in a head-specific way.
4. Second seed at 400 steps, and 800 steps, to see whether 0.987 is stable and
   whether ppl cost grows.
