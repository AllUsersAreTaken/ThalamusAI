# Qwen3-0.6B connectome, part 14: the jump was the tap, not the prefix

Part 13 left one clean check: its Stage-2 router (tap L6–L9, gate L10–L27,
288 heads, bottleneck 128) reached 148/150 on held-out RAG, but it was trained
and evaluated on prompts wrapped in 144–155 tokens of neutral prose. Two things
changed at once relative to Part 11 — the tap/gate configuration and the prompt
format — so the result could have been the prefix doing real work.

This part runs the separator: the **same** router configuration, objective,
learning rate, batch schedule and 400 steps, with the neutral prefix removed
(`--raw`). Only prompt format changes. A second seed confirms the result.

Short version: **raw prompts reach 150/150 at +0.22 % ppl, slightly better than
the padded run. The prefix was not doing the work. And `L25H5` stays near 1.0 in
both, so prompt format does not explain its disappearance either — the tap/gate
configuration does.**

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage train --arm thalamus_raw --steps 400 --raw
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage train --arm thalamus_raw --seed 1 --steps 400 --raw
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage eval  --arms thalamus_raw --raw --keep
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage paired --arm thalamus_raw --raw
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage gains --arm thalamus_raw --raw
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage state --arm thalamus_raw --raw
```

## 1. Result

The raw eval prompts are byte-identical to Part 11's (same split seeds, same
builder), so the Part 11 rows are directly comparable.

| arm | tap / gate | prefix | steps | ppl | Δppl | RAG acc | gained/lost | p |
|---|---|---|---|---|---|---|---|---|
| base (Part 11) | — | none | — | 3.3034 | — | 0.393 (59/150) | — | — |
| Part 11 router | L18–L20 / 128 heads / hid 64 | none | 400 | 3.3142 | +0.33 % | 0.573 | 43/16 | 5.8e-4 |
| Part 11 router | same | none | 1600 | 3.3207 | +0.52 % | 0.853 | 73/4 | 1.9e-17 |
| Stage 2, padded | L6–L9 / 288 heads / hid 128 | 160 tok | 400 | 3.3161 | +0.39 % | 0.987 (148/150) | 85/1 | 2.2e-24 |
| **Stage 2, raw, seed 0** | same | none | 400 | **3.3107** | **+0.22 %** | **1.000 (150/150)** | 91/0 | 8.1e-28 |
| **Stage 2, raw, seed 1** | same | none | 400 | 3.3113 | +0.24 % | **1.000 (150/150)** | 91/0 | 8.1e-28 |

Two seeds, same split, same 400 steps: 150/150 both times, metric +13.64 and
+14.30 nats, and the paired test has zero losses. The prefix cost two items and
0.17 points of perplexity; it did not enable the gain.

So the Stage-2 improvement over Part 11 (0.573 at the same step count) is
**entirely attributable to the configuration change**, not to the input
distribution. This is the separator the previous part asked for.

## 2. `L25H5` disappears in both formats

| head (mean g) | Part 11, 400 | Part 11, 1600 | Stage 2 padded | Stage 2 raw |
|---|---|---|---|---|
| `L25H5` | 2.22 | 2.11 | 1.03 | 1.24 |
| `L25H5` on rag | 3.32 (clamp) | 3.32 (clamp) | 1.14 | 1.48 |
| `L27H15` on rag | 3.32 (clamp) | 3.32 (clamp) | 1.84 | **3.32 (clamp)** |
| `L26H0` on factual | 1.90 | 2.65 | 2.13 | 2.16 |

Part 11's router drove `L25H5` to the clamp ceiling on RAG/override/negation.
Stage 2 leaves it near 1.0 in both the padded and the raw format. `L27H15` is at
the clamp on rag in Part 11 and in raw Stage 2, but only 1.84 in the padded run,
so the two configurations overlap on that head while differing on `L25H5`.
Prompt format cannot explain the `L25H5` difference: the raw run sees exactly the
prompts Part 11 saw and still does not use it.

What remains bundled: the separator changed tap depth (L6–L9 vs L18–L20), gate
set (288 vs 128 heads), gate depth (L10–L27 vs L20–L27) and bottleneck (128 vs
64) together. It cleanly rules out the prefix; it does not apportion the
configuration change among its four components.

## 3. The length confound did not actually go away

| run | prompts | PC1 R² log prompt length | PC1 R² content length | PC1 R² family |
|---|---|---|---|---|
| Part 11 | raw | 0.63 | — | 0.98 |
| Stage 2 | padded, all 160 | constant (undefined) | 0.52 | 0.99 |
| Stage 2 | raw | 0.59 | 0.50 | 0.99 |

Content length explains ~0.50 of PC1 **in both designs**. Padding the prompt to a
constant total length never addressed the real confound — the amount of task
content, which is essentially a family label here. The neutral framing moved the
correlation from prompt length onto content length without reducing it. The fix
is padding *inside* the memo so content length is matched, not padding around it.

The rest of the raw gain structure: mean `|log g|` 0.268, PC1/PC2/PC3 =
74.6/12.9/7.5 %, participation ratio 1.7, between-family share 0.980, silhouette
0.63/0.60/0.58 at k=2/3/4. Slightly more concentrated and more clustered than
the padded run, and both are flatter than Part 11's 128-head map. The ten most
task-dependent heads are `L22H0`, `L22H3`, `L23H5`, `L10H13`, `L23H8`, `L17H11`,
`L18H3`, `L24H2`, `L16H3`, `L23H14` — again none is `L25H5` or `L26H0`.

## 4. What is now locked

1. **Head-gain gating can solve this RAG task to ceiling.** 150/150 on 150
   held-out memos with a frozen checkpoint, 168,352 trainable parameters and
   400 steps, twice, at +0.2 % perplexity. Part 11's conclusion that a
   parameter-matched weight edit dominates gating is dead as a general claim; it
   was true for a 64-wide router tapping L18–L20.
2. **The learned gain map is configuration-dependent, not a unique circuit
   readout.** The same task, same prompts, same objective, and a different
   tap/gate set produces a different solution that never touches the head Parts
   7/10 identified. Part 11's "rediscovery" of `L25H5` was real for Part 11's
   configuration and does not survive the move.
3. **Length matching with neutral framing does not remove the length confound**,
   because the confound is content length, not prompt length.

## 5. Limits

* Two seeds, one model, one split, 400 steps; the task is at ceiling, so accuracy
  can no longer discriminate between configurations — margins and perplexity can.
* The configuration change is bundled (tap depth, gate set, gate depth, width).
  The next separator would move one component at a time: L6–L9 tap with 128
  heads, or L18–L20 tap with 288 heads.
* 150/150 on memos from the same generator as training (different seed) is
  template generalization, not OOD generalization.
* The content-length confound is measured, not removed.
* One machine, one checkpoint; hardware-specific.

## 6. Next

1. Component-wise separators: tap L6–L9 with the Part 11 gate (128 heads), and
   tap L18–L20 with 288 heads, to see which change is responsible for the
   accuracy jump and which for `L25H5`.
2. Match content length inside the memo and repeat the state analysis.
3. Discover a harder RAG variant (more distractors, longer memos) so 150/150 is
   no longer the ceiling and configurations can be ranked by accuracy again.
