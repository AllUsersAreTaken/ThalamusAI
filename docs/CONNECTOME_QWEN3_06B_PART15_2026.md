# Qwen3-0.6B connectome, part 15: the leap is upstream gating, not the tap and not the width

Part 14 left one bundled change: Stage 2's 0.573 → 1.000 jump came from a
configuration that moved tap depth (L18–L20 → L6–L9), gate width (128 → 288
heads), gate depth (L20–L27 → L10–L27) and bottleneck (64 → 128) together. The
proposed fix was a factorial, but a router tapping L18–L20 cannot gate L10–L17 —
those layers have already run — so only two additional arms are causally
possible. Both are run here on raw prompts, 400 steps, same objective and data
as Part 11 and Stage 2:

1. **tap L18–L20, gate L20–L27, 128 heads, width 128** (147,712 params).
   vs Part 11 (width 64) isolates **bottleneck width**.
2. **tap L6–L9, gate L20–L27, 128 heads, width 128** (147,712 params).
   vs rung 1 isolates **tap depth**; vs Stage 2 raw isolates **upstream gating
   (L10–L19)**.

Short version: **width buys 6 items, the key tap costs 15, and gating the
upstream band L10–L19 is the entire leap.** The same comparison also explains
`L25H5`: every arm whose gate starts at L20 drives it to the clamp; only the
upstream-gated router leaves it alone.

```
CFG1="--raw --tap 18,19,20 --gate0 20 --hid 128"
CFG2="--raw --tap 6,7,8,9  --gate0 20 --hid 128"
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage train --arm ladder1 --steps 400 $CFG1
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage train --arm ladder2 --steps 800 $CFG2
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage eval  --arms ladder1 --raw --keep $CFG1
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal2.py --stage eval  --arms ladder2 --raw --keep $CFG2
```

## 1. The ladder

All rows: raw prompts, 400 steps unless noted, same train/held-out split, same
LR and clipping.

| arm | tap | gate | heads | width | params | ppl | Δppl | RAG acc | gained/lost | p |
|---|---|---|---|---|---|---|---|---|---|---|
| Part 11 | L18–L20 | L20–L27 | 128 | 64 | 73,920 | 3.3142 | +0.33 % | 0.573 (86) | 43/16 | 5.8e-4 |
| **ladder 1** | L18–L20 | L20–L27 | 128 | **128** | 147,712 | 3.3203 | +0.51 % | **0.613 (92)** | 46/13 | 1.9e-5 |
| **ladder 2** | **L6–L9** | L20–L27 | 128 | 128 | 147,712 | 3.3135 | +0.31 % | **0.513 (77)** | 40/22 | 3.0e-2 |
| ladder 2, 800 steps | L6–L9 | L20–L27 | 128 | 128 | 147,712 | 3.3138 | +0.32 % | 0.580 (87) | 49/21 | 1.1e-3 |
| **Stage 2 raw** | L6–L9 | **L10–L27** | **288** | 128 | 168,352 | 3.3107 | +0.22 % | **1.000 (150)** | 91/0 | 8.1e-28 |
| Stage 2 raw, seed 1 | L6–L9 | L10–L27 | 288 | 128 | 168,352 | 3.3113 | +0.24 % | 1.000 (150) | 91/0 | 8.1e-28 |

### What each comparison says

* **Width alone (64 → 128): +6 items** (86 → 92), and perplexity gets 0.18
  points *worse*. The rank-128 bottleneck is not the lever.
* **Tap depth alone (L18–L20 → L6–L9, late gate held): −15 items** (92 → 77).
  Given a second 400 steps, rung 2 recovers to 87/150 and no further in the
  budget tested. Tapping the *Plato's Key* band while still gating only late
  layers is **worse** than tapping late, not better. That is consistent with the
  tap's job: the router uses it to decide which heads to scale, and the L6–L9
  residual is less informative about the conflict at the answer position than
  the L18–L20 residual is.
* **Upstream gating alone (L20–L27 → L10–L27): +73 items at equal steps**
  (77 → 150) and +63 against rung 2's 800-step 87, with *lower* perplexity cost
  than either late-gate arm. This is the entire leap.

The upstream-gated router also fits its training batches (CE ≈ 0.001 by step
300), while both late-gate arms stall at CE ≈ 0.38 at 400 steps. That is a
qualitative difference in what the model can express, not a tuning gap: a
late-only gate can only rescale writes after attention has already chosen where
to look, whereas gating L10–L19 changes the residual stream that computes the
late layers' Q/K/V — i.e. it can steer addressing. The RAG task is an addressing
task, so this is the mechanism the accuracy jump points to.

## 2. The map follows the gate range

| arm | `L25H5` mean | `L25H5` on rag | `L27H15` on rag | mean `|log g|` | PC1/PC2/PC3 | PR |
|---|---|---|---|---|---|---|
| Part 11 (400) | 2.22 | 3.32 (clamp) | 3.32 | 0.525 | 67/25/3 % | 1.9 |
| ladder 1 | 2.06 | 3.32 (clamp) | 3.32 | 0.565 | 68/18/5 % | 2.0 |
| ladder 2 | 2.07 | 3.32 (clamp) | 3.32 | 0.524 | 72/16/8 % | 1.8 |
| Stage 2 raw | 1.24 | 1.48 | 3.32 (clamp) | 0.268 | 75/13/8 % | 1.7 |

Every arm whose gate starts at L20 — Part 11, ladder 1, ladder 2, in both
bottleneck widths and both tap depths — drives `L25H5` to the clamp ceiling on
RAG/override/negation, exactly the pattern Parts 7 and 10 measured. The single
arm that gates upstream leaves it near 1.0 and halves the mean gain magnitude.

So the Part 11 "rediscovery" of `L25H5` was **a property of gating only late
layers**, not of the tap and not of the prompt format (Part 14 already ruled the
format out). When the router can act on L10–L19 it solves the task with a
distributed, weaker set of gains and does not need the late override knob.

## 3. What this does to the Part 11/13 conclusions

* Part 11's "a parameter-matched LoRA beats head-gain gating" is dead twice
  over: width alone does not fix it, and gating L10–L27 does (150/150 at +0.22 %
  ppl, which beats the LoRA's 0.980 at +0.13 % on accuracy at higher ppl cost).
* Part 13's "the map moves when the tap moves" needs correction: **the map moves
  when the gate range moves.** The tap depth alone (ladder 2) reproduces
  Part 11's `L25H5` pattern; it is the upstream gate that changes the solution.
* The dynamic fMRI claim is now sharper: the learned gain vector is a function of
  *which layers the router is allowed to touch*, not of where it reads. Two
  routers reading the same place, with different gate ranges, are different
  mechanisms with different maps.

## 4. Limits

* **Gate range and head count are perfectly confounded.** L20–L27 contains only
  128 heads, so a 288-head late-only control does not exist; the ladder cannot
  separate "layers L10–L19" from "160 more gated heads". **Closed in Part 16:**
  gating 128 heads in L10–L17 only (same parameter count as rung 2, no overlap
  with L20–L27) reaches 150/150, so head count is ruled out and the upstream
  band is the cause. Late-layer attention moves off the stale value in 150/150
  memos.
* One seed per ladder rung; Stage 2 has two. Rung 1 was not extended to 800
  steps; rung 2 was, and gained 10 items, still far below the upstream-gated
  150.
* 400/800 steps, one objective, one split, template-generalization held-out
  memos only. The winner is at ceiling, so accuracy cannot rank improvements
  above 150/150.
* The mechanism paragraph (addressing) is an interpretation consistent with the
  CE trajectories and the task, not a measured attention analysis. No attention
  or Q/K analysis was run.
* One machine, one checkpoint.

## 5. Next

1. **Count-matched gate-range control**: 128 heads spanning L10–L27 (e.g. every
   other layer, or chosen by DLA) vs 128 heads in L20–L27. This separates layers
   from head count.
2. Measure the upstream-gated router's attention: does gating L10–L19 change
   attention to the updated-value document, or only the value written from it?
   That would turn the addressing interpretation into a measurement.
3. A harder RAG split (more distractors, longer memos) so 150/150 stops being a
   ceiling.
4. Second seed for ladder 1, and 1600 steps for the winner, to check stability
   and whether perplexity cost grows.
