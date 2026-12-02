# Qwen3-0.6B connectome, part 11: a 74K thalamus, a rediscovered head, and the LoRA that still wins

Parts 8–10 all edited a *static* structure and all had to compromise: one gain
setting cannot be right for a RAG memo and an induction prompt at the same time.
This part attaches a per-token gain router to the frozen checkpoint — 73,920
parameters, identity at initialisation — and asks the three questions the
proposal rests on:

1. can a dynamic router break the static trade-off;
2. does its learned `g(x)` recover a usable dynamic map;
3. does it beat a parameter-matched weight edit on the same mixed-task +
   perplexity frontier.

Short version: **the router is real and it rediscovers `L25H5` on its own, driving
it to the clamp ceiling exactly on the families Part 7 named; the gain state is
about two-dimensional and task-clustered; and the parameter-matched LoRA still
wins on both axes at every step budget measured.** The dynamic map is the part
that paid; the control claim is the part that did not.

New script: `harness/cx_thal.py`. New tables: `thal_run`, `thal_fam`,
`thal_step`, `thal_state`, plus `thal_run_400` / `thal_fam_400` (the archived
400-step snapshot, kept because the longer run overwrote its rows).

Reproduce (one foreground process per line, RTX 4060, base weights never written,
router trained in place and then discarded):

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal.py --stage smoke          # 20 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal.py --stage train --arm thalamus --steps 1600
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal.py --stage train --arm static --steps 400
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal.py --stage train --arm lora   --steps 400
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal.py --stage eval  --arms thalamus,static,lora
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal.py --stage paired --arms thalamus,static,lora
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal.py --stage gains --arms thalamus
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_thal.py --stage state --arm thalamus
```

400 steps ≈ 70 s per arm, 1600 ≈ 142 s (model load 2.3 s). Checkpoints resume
from `results/connectome/thal_*.pt`.

---

## 0. What the router is, and the identity check

It reads the mean of the residual stream at the inputs of **L18, L19 and L20**
(one 1024-d vector per token), runs `1024 → 64 → 128` (tanh), and emits a log-gain
for each of the **128 heads in L20–L27** at every token position:

```
g = exp(clamp(a, -1.2, 1.2))          g ∈ [0.30, 3.32]
```

The output layer is zero-initialised, so `g = 1` at step 0. Applied as a forward
hook on each `o_proj`: the head's write is multiplied by `g` and the delta is
added to the module output. The checkpoint is frozen and `requires_grad_(False)`
throughout; only the router's parameters move.

Identity is exact, not approximate: for all three arms the initial logits are
**bit-identical to the base model** (`max|Δlogit| = 0.000e+00` over a 16-memo
batch) and perplexity is unchanged to six decimals (3.303381). A failed arm
therefore cannot leak into the next one.

Controls:

| arm | trainable | what it is |
|---|---|---|
| `thalamus` | 73,920 | the per-token router above |
| `static` | 128 | the same 128 gain scalars, input-independent |
| `lora` | 73,728 | rank-3 LoRA on `q_proj` in L20–L27, zero-init B, same layers |

Objective, equal weight per task per step (one task batch per step, cycling):

* `rag` — 150 unsorted, uncued RAG memos (updated value is the target)
* `induction` / `ioi` / `factual` — half of each atlas family, the other half held out
* anchor — `KL(base ‖ routed)` on a 128-token wiki slice from tokens
  `[40000:52000]`, weight 0.5, disjoint from the perplexity slice `[0:15360]`,
  plus `0.05 · mean(log g²)` to keep gains near 1.

All arms get the same LR (1e-3, AdamW), the same data order, the same gradient
clip (1.0) and the same anchor. The LoRA arm initially had no disable switch, so
its KL term compared the model to itself and was identically zero; that run was
discarded and re-trained with the switch. Every number below is from the fixed
version.

---

## 1. Held-out result

RAG is the only trained task with accuracy headroom (base 59/150). The other
three atlas families are at 100 % accuracy at base, so their movement is only
visible in the log-prob margin.

| arm | params | steps | ppl | Δppl | rag acc | rag metric | gained/lost | McNemar p |
|---|---|---|---|---|---|---|---|---|
| base | — | — | 3.3034 | — | 0.393 | −0.50 | — | — |
| `L25H5 ×2` (Part 10 reference) | 0 | — | 3.3087 | +0.16 % | 0.400 | −0.55 | — | — |
| `static` | 128 | 400 | 3.3261 | +0.69 % | 0.413 | −0.64 | 12 / 9 | 0.66 |
| `thalamus` seed 0 | 73,920 | 400 | 3.3142 | +0.33 % | 0.573 | +0.44 | 43 / 16 | 5.8e-4 |
| `thalamus` seed 0 | 73,920 | 800 | 3.3150 | +0.35 % | 0.767 | +3.44 | 65 / 9 | 1.4e-11 |
| `thalamus` seed 0 | 73,920 | 1600 | 3.3207 | +0.52 % | **0.853** | **+5.75** | 73 / 4 | 1.9e-17 |
| `thalamus` seed 1 | 73,920 | 400 | 3.3175 | +0.43 % | 0.547 | +0.33 | 39 / 16 | 2.7e-3 |
| `lora` | 73,728 | 400 | 3.3075 | **+0.13 %** | **0.980** | **+15.9** | 90 / 2 | 1.7e-24 |

Three things are solid:

* **The static control is a null.** 128 input-independent gains move RAG by +2
  points, 12 gained / 9 lost, p = 0.66, while costing 2× the perplexity the
  router costs. A fixed gain table of this size does not do the job.
* **The dynamic router is a real effect and replicates.** +18 points at 400
  steps (p = 5.8e-4), +15 points on a second seed (p = 2.7e-3), and it keeps
  improving with training: 0.573 → 0.767 → 0.853 at 400 / 800 / 1600 steps for
  +0.33 / +0.35 / +0.52 % ppl.
* **The router was undertrained at the 400-step operating point** (training CE
  was still ~0.5). The 800 and 1600 rows exist because of that, not because the
  first answer was convenient.

And one thing is against the proposal:

* **The parameter-matched LoRA wins on both axes.** At equal steps (400) it is
  0.980 vs 0.573 and +0.13 % ppl vs +0.33 %. At 4× the steps the router is still
  behind (0.853) and pays 4× the perplexity. The accuracy gap narrows from 41
  points to 13, so "gating is weaker per parameter" is supported at every point
  measured but not proved to be a ceiling — the router had not plateaued when
  training stopped.

### The trade-off the router was supposed to break

The three saturated families moved in the same direction as RAG, not against it:

| | base | thalamus 400 | thalamus 1600 | static 400 | lora 400 |
|---|---|---|---|---|---|
| `induction` metric | 6.52 | 12.52 | 13.94 | 7.84 | 12.33 |
| `ioi` metric | 4.46 | 15.14 | 16.96 | 6.08 | 15.06 |
| `factual` metric | 11.98 | 15.50 | 15.91 | 13.09 | 15.74 |
| `rag` acc | 0.393 | 0.573 | 0.853 | 0.413 | 0.980 |

So the static knob's trade-off — `L25H5` up buys override and costs induction/IOI
(Part 10) — **did not appear for any of the learned arms on this objective.** All
four trained tasks improved together, and the router's gains are what let it do
that (section 2). This is the proposal's first claim, and it survives at the level
of the margins.

Collateral at 1600 steps is small: `prev_token` accuracy 0.800 → 0.775, `antonym`
0.60 → 0.60, `arithmetic` 0.575, `override` 0.975, `sv_agree`/`syntax` 1.00,
`codevar` 0.525 → 0.65; perplexity +0.52 %.

---

## 2. It rediscovers `L25H5` without being told

Mean gain at the answer position, by family, for the two heads Part 7/10 named
(seed 0; seed 1 in parentheses where it differs materially):

| family | `L25H5` | `L26H0` |
|---|---|---|
| rag | **3.32** (3.32) | 0.88 (1.88) |
| override | **3.32** (3.32) | 0.90 (1.88) |
| negation | **3.32** (3.32) | 0.87 (1.86) |
| dup_suppress | 1.34 (1.50) | 1.31 (1.56) |
| induction | 1.77 (1.62) | 1.64 (1.80) |
| ioi | 1.40 (1.70) | 1.56 (1.94) |
| factual | 1.30 (1.80) | **2.65** (2.07) |
| syntax | 1.20 (1.09) | 1.01 (1.18) |
| prev_token | 1.14 (0.98) | 1.06 (1.15) |
| sv_agree | 0.90 (1.01) | 1.27 (1.21) |
| antonym | 1.01 (1.31) | 1.39 (1.44) |
| arithmetic | 1.38 (1.69) | 0.90 (1.42) |
| codevar | 1.75 (1.59) | 0.99 (1.57) |

`L25H5` — the "override" head of Parts 7 and 10 — is driven to **3.32, exactly the
clamp ceiling, on `rag`, `override` and `negation`**, and held at ~1–1.8
everywhere else. `L27H15` (another Part 7 gain locus) is also at the ceiling on
`rag`/`override`/`negation`/`factual`/`ioi`. Nobody told the router which heads
mattered; it found the same head the static atlas did, and then made it
conditional.

The more interesting pattern is the **double dissociation between the two knobs**:
on `rag`/`override`/`negation` the router raises `L25H5` to 3.32 while pushing
`L26H0` *down* to ~0.88, and on `factual` it does the opposite (`L25H5` 1.3,
`L26H0` 2.65). Part 10's dial is exactly these two heads with a single static
setting; the router uses them as two independent, task-conditioned axes. That is
the dynamic structure the static map could only see as an average.

The clamp binds on `L25H5` and `L27H15` on three families, so those learned values
are **censored**: the router wanted more than 3.32 and could not have it. Raising
the bound is the first thing to try next.

---

## 3. Is it a dynamic map or a length detector?

Answer-position gains over 567 held-out prompts from all 12 families. Structure
measurements at the 1600-step checkpoint (400-step values in parentheses):

| measure | value |
|---|---|
| mean `|log g|` | 0.587 (0.525) |
| fraction of (item, head) with `|log g| > 0.1` | 0.852 (0.838) |
| PC1 / PC2 variance | 65.3 % / 18.1 % (67.2 / 25.3) |
| participation ratio of the 128-dim gain vector | 2.1 (1.9) |
| between-family variance share (mean η²) | 0.955 (0.960) |
| k-means silhouette, k = 2 / 3 / 4 | 0.606 / 0.582 / 0.593 |
| cos(answer-position `log g`, prompt-mean `log g`) | 0.742 (0.851) |
| within-prompt relative sd of g | 0.380 (0.283) |
| between-item sd of `log g` | 0.467 (0.362) |
| PC1 R² on log prompt length | 0.630 (0.550) |
| PC1 R² on task family (12 dummies) | **0.989** (0.980) |
| within-RAG corr(log length, mean `|log g|`) | +0.320 (+0.008) |

Reading:

* **It is a low-dimensional state, not 128 independent dials.** Two components
  carry 83 % of the variance and the participation ratio is ~2, so the router
  really is choosing among a small family of gain profiles.
* **The state is task-shaped, not length-shaped.** Task family explains 99 % of
  PC1, log length 63 %; the two are confounded because families have different
  lengths. Inside the 150 RAG memos, where the task is fixed, length explains
  10 % of the gain magnitude at 1600 steps (r = +0.32) and ~0 % at 400. So a
  length component is real and grows with training, but it is a secondary axis,
  not the mechanism.
* **"Per-token" is true but modest.** Gains at the answer position correlate 0.74
  with the prompt mean, and within-prompt variation (0.38) is comparable to
  between-item variation (0.47). The router is not emitting one gain per prompt;
  it is emitting a position-varying profile that is correlated across positions.
* **Discrete states are suggested, not established.** Silhouette 0.6 at k = 2 is
  moderate; it is not the clean separation that would justify the word "regime".
  "A small number of task-conditioned gain profiles" is what the data supports.

---

## 4. Verdict on the three claims

1. **"Adaptive control without prompt engineering, breaking the static
   trade-off."** Supported on this objective. All four trained tasks improved
   together (RAG +46 points, induction +7.4 nats, IOI +12.5, factual +3.9) and the
   two named knobs are driven in opposite directions per task. Only one of the
   four has accuracy headroom, so the arbitration claim rests on margins for the
   other three.
2. **"A causal dynamic fMRI, discrete brain states."** Half-supported. The router
   recovers `L25H5` and a two-head dissociation without supervision and its gain
   manifold is ~2-D and family-clustered. It is not proof of discrete regimes,
   and a length component is present.
3. **"Dynamic gating beats an equal-sized weight edit on the mixed frontier."**
   **Not supported.** At equal parameters and equal steps the LoRA reaches 0.980
   at +0.13 % ppl; the router reaches 0.573 at +0.33 %. At 4× the steps it reaches
   0.853 at +0.52 %. The weight edit dominates on both axes at every measured
   point. The router had not plateaued, so this is a statement about this budget,
   not a proof that gating cannot catch up.

The likely mechanism for (3) is architectural, not a proof: the RAG task is an
*addressing* problem — the answer is in doc 4 and the model must attend to it —
and a rank-3 `q_proj` edit changes attention logits, while the router can only
rescale `o_proj` writes after attention has already chosen where to look. Part 9's
`circuit_qkvo` diagnostic pointed the same way. The test is a router on `q_proj`
as well, which was not run.

---

## 5. Limits

* One machine, one checkpoint, one task split, one LoRA configuration (rank 3,
  `q_proj`, L20–L27), two router seeds at 400 steps and one at 1600.
* Only RAG has accuracy headroom; the other three trained families are at 1.000
  accuracy, so their "improvement" is a margin, and a margin can grow while the
  behaviour a user sees does not change.
* `static` has 128 parameters, so the dynamic-vs-static comparison is confounded
  with capacity. The capacity-controlled comparison is the LoRA row.
* The clamp at `exp(±1.2)` binds on `L25H5` and `L27H15` on three families.
* The 800-step row was overwritten in `thal_run` by the 1600-step rerun; its
  numbers above come from the run log and its checkpoint no longer exists. The
  400-step rows are archived in `thal_run_400` / `thal_fam_400`, and
  `thal_curve` holds the four measured curve points with provenance.
  `thal_state` has one row per key per checkpoint and no step column (three
  thalamus checkpoints are stacked); `thal_run` / `thal_curve` are authoritative
  and the per-checkpoint values quoted in section 3 come from the run logs.
* The LoRA arm's first training run had no way to disable its hooks, so its KL
  anchor was identically zero, which made it a weaker control on perplexity. It
  was discarded and re-trained with an `enabled` switch; only the re-trained
  numbers appear above.
* No length-matched prompt set was built, so the length/task decomposition is
  regression on observational prompts, not a controlled manipulation.
* Perplexity is the first 15,360 wiki tokens; the KL anchor used a disjoint slice,
  but neither is a broad capability evaluation.

## 6. Next

1. Raise `BOUND` (the two best heads are censored at 3.32) and re-run 1600 steps.
2. Gate `q_proj`/`k_proj` as well, to test the addressing explanation for the
   LoRA gap rather than assuming it.
3. Match the router and LoRA on perplexity (not steps) and compare accuracy at
   equal LM damage — the frontier the proposal actually names.
4. Length-matched RAG memos (pad to a fixed token count) to remove the residual
   length axis from the state analysis.
5. Freeze the trained router and ablate its own top gains, the way Part 10 ablated
   the static heads: a dynamic map should survive its own removal test.
