# Qwen3-0.6B connectome, part 9: the "do-not-cut" map does not exist

Two claims were on the table. First, that part 8's LoRA collateral damage was a
learning-rate artifact, so a fair-lr LoRA is the real forgetting baseline. Second,
that the connectome's surgical value is *avoidance*: pick the quietest,
lowest-impact `o_proj` heads and get random-draw performance with less damage.

**The first holds and part 8's headline is withdrawn. The second fails in three
different selections, and the failure is not noise: the set that is most provably
redundant under joint ablation is the worst one to fine-tune.**

Tables: `surgft`, `surgft_fam`, `surgft_base_fam`, `surgft_heads` (unchanged
schema; new arm names `spare_wo`, `spare_late_wo`, `spare_abl_wo`, `lora_1e4`,
`lora_3e4`, plus task `arith_carry`).

Reproduce (each fits in one foreground call; ~6 minutes total on an uncontended
4060):

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surgft.py --tasks override --skip-base --arms spare_wo,lora_1e4,lora_3e4
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surgft.py --tasks override --skip-base --arms spare_late_wo,spare_abl_wo
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surgft.py --tasks arith_carry --arms circuit_wo,rand_wo,spare_wo,spare_late_wo,spare_abl_wo
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surgft.py --tasks arith_carry --skip-base --arms lora_1e4,lora_3e4
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surgft_ablate.py
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_surgft_report.py
```

Each command is a fresh process and each selects its own heads, so there is no
ordering dependency in the database; `--skip-base` reuses the stored untrained row.

---

## 1. Withdrawn: "LoRA costs 87 % perplexity"

Part 8 trained LoRA at the same 3e-3 as the head arms and reported ppl +87 %, with
`ioi` falling from +4.72 to −9.70 and `antonym` from +0.73 to −6.15. Those numbers
are real but they are a property of the learning rate, not of LoRA. The same
rank-12 q-only LoRA, same 76 steps, same data:

| LoRA lr | held EM | ppl | Δppl | max collateral | mean collateral | worst family |
|---|---|---|---|---|---|---|
| 3e-3 (part 8) | 0.980 | 6.1768 | **+87.0 %** | **14.42** | **4.87** | `ioi` +4.72 → −9.70 |
| 3e-4 | **1.000** | 3.3597 | +1.7 % | 3.92 | 1.33 | `antonym` +0.73 → +4.65 |
| 1e-4 | **1.000** | 3.3290 | **+0.8 %** | 2.26 | 0.74 | `factual` +11.98 → +14.24 |

At 1e-4 LoRA is the best arm in the entire pilot on wiki perplexity and ties the
best exact match (150/150). Part 8's sentence "every `o_proj` arm is 20–30× cheaper
on perplexity" is false and is retracted: the direct 8-head edit is *not* cheaper
than a fairly tuned LoRA. What survives from part 8's LoRA comparison is narrower
and less flattering to the thesis — LoRA needs 30× lower lr to avoid wrecking the
model, and even at that lr its worst single family (`factual`, +2.26) moves more
than any random head draw (max 1.09–1.60). "Gentler on wiki text" and "gentler on
the worst family" are different claims and only the first is supported.

## 2. The avoidance hypothesis, three ways

Criterion fixed before each run:

* `spare_wo` — among heads outside the top-8 |DLA| of all 12 families, outside
  every stored circuit and outside the part 7 gain loci, keep those with
  answer-position mean |`o_proj` write| at or below the eligible median, then take
  the 8 with the smallest worst-family |DLA|.
* `spare_late_wo` — the same, restricted to L ≥ 20. The mapped circuits and the
  norm-matched random band sit in the last third of the model (L17–L27 on override),
  so without this floor head identity and depth were confounded: `spare_wo` landed
  in L0–L5 and could not test the hypothesis at all.
* `spare_abl_wo` — same idea scored with the column that actually means "impact":
  the worst-case single-head ablation delta over `head_ablate_big` (448 heads × 70
  prompts), excluding the top-8 ablation heads of every task. This is the strongest
  version of the user's proposal, since "lowest-impact heads" is literally an
  ablation quantity.

Override task, 150 held-out memos, all arms 1,048,576 trainable parameters, lr 3e-3,
76 steps:

| arm | held EM | hits | ppl | Δppl | max coll | mean coll | stale |
|---|---|---|---|---|---|---|---|
| base | 0.193 | 29/150 | 3.3034 | — | — | — | 0.307 |
| `circuit_wo` | 0.787 | 118 | 3.4267 | +3.7 % | 3.66 | 0.92 | 0.433¹ |
| `rand_wo` | **0.993** | 149 | 3.4031 | +3.0 % | **1.09** | 0.38 | 0.007 |
| `rand_wo2` | 0.953 | 143 | 3.4270 | +3.7 % | 1.49 | 0.67 | 0.047 |
| `rand_wo3` | 0.980 | 147 | 3.4824 | +5.4 % | 1.60 | 0.57 | 0.020 |
| `spare_wo` | 0.700 | 105 | 3.7337 | **+13.0 %** | 1.10 | **0.29** | 0.300 |
| `spare_late_wo` | 0.953 | 143 | 3.6062 | +9.2 % | 1.88 | 0.71 | 0.047 |
| `spare_abl_wo` | 0.867 | 130 | 3.5018 | +6.0 % | 2.14 | 0.75 | **0.127** |

¹ the 0.433 figure is the memo-DLA circuit from part 8; the pairs12 circuit's stale
rate was not recorded.

Fisher exact against `rand_wo`: `spare_wo` p < 1e-4, `spare_abl_wo` p < 1e-4,
`spare_late_wo` p = 0.067. **No avoidant selection beats a random draw, and two are
significantly behind it.** On perplexity every spare set is worse than every random
draw: the random draws span +3.0 to +5.4 %, the spare sets +6.0, +9.2 and +13.0 %.
The gap is 2–3× the spread across four random draws, so it is not draw noise.

Two measurement notes that matter more than they look:

* `spare_wo` has the *lowest* family collateral of any arm (mean 0.29, max 1.10)
  and the worst perplexity and exact match. The family logit-gap collateral column
  and perplexity rank these arms in opposite orders, so "max collateral" from part 8
  is not a usable ranking statistic once an arm has actually changed behavior.
* `spare_abl_wo` emits the stale value on 12.7 % of held-out memos, the highest of
  any `o_proj` arm. Training the least load-bearing heads produced the second-most
  stale policy.

## 3. Why: removability is not spare capacity

Training-free check (`cx_surgft_ablate.py`): zero all 8 heads' `o_proj` input
channels at every position, then measure. If a set is spare capacity, removing it
should cost nothing.

| set | ppl | Δppl | max coll | mean coll | training Δppl | ratio |
|---|---|---|---|---|---|---|
| `circuit` | 3.3415 | +1.15 % | 1.24 | 0.33 | +3.7 % | 3.2× |
| `rand` | 3.3363 | +1.00 % | 2.98 | 0.50 | +3.0 % | 3.0× |
| `rand2` | 3.3672 | +1.93 % | 1.15 | 0.29 | +3.7 % | 1.9× |
| `rand3` | 3.3867 | +2.52 % | 1.03 | 0.28 | +5.4 % | 2.1× |
| `spare` | 3.4540 | +4.56 % | 0.79 | 0.22 | +13.0 % | 2.9× |
| `spare_late` | 3.4397 | +4.13 % | 0.55 | 0.22 | +9.2 % | 2.2× |
| `spare_abl` | 3.3514 | **+1.45 %** | **0.27** | **0.09** | **+6.0 %** | **4.1×** |

`spare_abl_wo` is the most redundant set in the model by both ablation measures: it
costs 1.45 % perplexity and 3–5× less family damage than any random draw. It is also
the second-worst teacher in §2, and its training damage is 4.1× its own ablation
cost — the worst ratio in the table.

That is the mechanism, and it inverts the premise. A head whose removal is free is a
head whose output the rest of the network does not use. Gradient descent through such
a head has no existing computation to ride: it must build the copy/override function
from scratch inside an unconnected subspace, and 76 steps of AdamW then write a large
delta that leaks into everything the head does touch — hence +6 % perplexity and
12.7 % stale emission. Random late heads are not "spare"; they are *ordinary
participating* heads, and the update is cheap precisely because it lands on existing
structure. `circuit` ablation is also cheap (+1.15 %), but training it is expensive
and actively harmful (0.787 EM, stale up) because, as part 8 §4 showed, the heads
that produce the current answer reproduce the current wrong policy.

So the atlas as it stands contains no column that predicts fine-tuning headroom.
|DLA| and single-head ablation both measure "how much this head contributes to the
current readout". Headroom under gradient descent is a different quantity — roughly,
whether the head already participates in the computation being changed — and none of
the 5,376 `head_profile12` rows, 5,824 `head_ablate` rows or 448 `heads_static` rows
estimates it. The connectome's surgical value, on this evidence, is zero either way
round: it does not find the right heads to cut, and it does not find the right heads
to spare.

## 4. The carry split: three attempts, still no headroom

`arith_carry` (a+b ≥ 10, 27 train / 18 held out) needed new machinery, because this
tokenizer splits two-digit numbers: `"10"` → `[16, 15]`. The first attempt at the
split could not have worked, since single-token target/foil pairs do not exist for
sums ≥ 10. The script now trains with teacher-forced cross-entropy over **both**
answer tokens, scores the gap as the summed answer log-probability minus a wrong-sum
log-probability of the same token length, and keeps full-string greedy exact match
for EM.

Base is **0.944 (17/18)**. Every arm lands at 0.944 or 1.000, i.e. within one
held-out item:

| arm | held EM | ppl | Δppl | max coll | mean coll |
|---|---|---|---|---|---|
| base | 0.944 | 3.3034 | — | — | — |
| `circuit_wo` | 0.944 | 3.4776 | +5.3 % | 1.39 | 0.48 |
| `rand_wo` | 0.944 | 3.4329 | +3.9 % | 3.14 | 0.89 |
| `spare_wo` | 1.000 | 3.3424 | +1.2 % | 4.53 | 0.80 |
| `spare_late_wo` | 0.944 | 3.4511 | +4.5 % | 0.83 | 0.40 |
| `spare_abl_wo` | 0.944 | 3.6410 | +10.2 % | 1.12 | 0.38 |
| `lora_1e4` | 1.000 | 3.3045 | +0.03 % | 2.98 | 0.40 |
| `lora_3e4` | 1.000 | 3.3377 | +1.0 % | 8.40 | 1.21 |

**The localized-versus-distributed contrast is still untested.** A 0.6B model that
already does single-digit carry 17/18 gives the arms nothing to win; every "gain" in
that column is one memo. Adding a carry did not create headroom, and the arms ran 14
optimizer steps, not 76. Two things are shown: `circuit_wo` buys zero EM for +5.3 %
perplexity on this split, and on the *saturated* no-carry split it actively breaks
the task (1.000 → 0.583) while a random draw holds 1.000 — so the mapped heads are
load-bearing but not a lever, in both directions.

## 5. What went wrong

* The first `spare_late_wo` selected only **5** heads (655,360 parameters) because
  "below the global median write norm" plus L ≥ 20 left five candidates. The report's
  parameter column exposed it; the criterion now judges quiet relative to the
  eligible pool, and both runs were repeated. Any earlier conclusion drawn from that
  row would have compared 5 heads against 8.
* The two-token gap scorer had a broadcasting bug (`[6]` against `[6,2]` indices),
  caught by the smoke run before any real GPU time.
* Smoke rows for `arith_carry` were deleted from all four tables before the real
  runs, so no 16-item row is in §4.
* `spare_abl_wo` was added *after* seeing the two DLA-based sets fail. It is a
  follow-up arm, not a pre-registered prediction: the honest reading is three
  independent avoidance criteria all failed in the same direction, with the
  multiplicity caveat that the third was designed with knowledge of the first two.
* The two-token carry task was itself built after part 8 declared the contrast
  untested, so it is a second attempt at the same question, not a replication.

## 6. Limits

* One training seed per arm. The 0.8 % versus 3.0 % perplexity difference between
  `lora_1e4` and `rand_wo` is deterministic for those weights and data but its
  seed-to-seed spread is unmeasured; four random head draws spread 2.4 points, LoRA
  has one draw per lr.
* One spare set per criterion (n = 1), against four random draws. The `spare_abl`
  failure is 19 held-out memos from `rand_wo2` and 20 from `rand_wo`; a second
  ablation-guided draw would settle whether the direction is systematic.
* No learning-rate sweep for the head arms; 3e-3 was fixed in part 8 and reused.
  Since the LoRA result moved by 100 points of perplexity across lr, the head arms
  could in principle prefer something else.
* 18 held-out carry pairs: one item is 5.6 points of EM, so §4 cannot rank anything.
* The ablation diagnostic zeroes `o_proj` input channels. That is a clean removal of
  the head's write, but it is not the same as part 7's mean-ablation and the two are
  not directly comparable.
* The family collateral statistic is a logit-gap |Δ| whose baseline values differ by
  an order of magnitude across families (`codevar` +0.25, `dup_suppress` +11.81), so
  "max collateral" mixes families of very different scale. §2 shows it can even
  invert the ranking against perplexity.
* One checkpoint, one card, one task family. Nothing here transfers without rerunning.

## 7. What to run next

The selection search is exhausted: three criteria, three failures, with the
cleanest-specified one losing worst. The open question that survives is not "which
heads" but "does the fair-lr LoRA result replicate":

1. **Three seeds of `lora_1e4`** on the memo split. It is now the leader by every
   measure except worst-family collateral, on a single draw. If +0.8 % perplexity
   and 1.000 EM hold across seeds, the correct summary of this pilot is that a
   rank-12 q-only LoRA at 1e-4 dominates every targeted edit, and the connectome has
   no surgical use on this task.
2. **A participation measure, if the avoidance idea is to be kept.** The quantity
   that predicted headroom here was neither DLA nor ablation but "does this head sit
   inside the computation being changed". A cheap proxy is the *gradient* itself:
   rank heads by ‖∂L/∂(head write)‖ on the training task before training, and cut
   the low-gradient heads. That is measurable in a few dozen forward-backward passes
   and is the one atlas column this pilot never tried.
3. **Two-digit operands** if the localized-versus-distributed contrast is still
   wanted. Single-digit carry is at 17/18 and cannot host the comparison; a split
   whose base is well below ceiling is the only way to test it.
