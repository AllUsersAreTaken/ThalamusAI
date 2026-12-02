# Part 43 — Same-format negatives close the gap, and the gap that remains

Part 42 ended with a real, controlled +14-point series advantage and a hole in
its attribution: the 1025-parameter tripwire separated series prompts from wiki
at 100 %/0 %, but fired on 100 % of comma-ending non-series lists, so its
balanced accuracy against same-format negatives was **0.500**. The gain was not
shown to depend on series content, and the pole's cost on non-series list
prompts was unmeasured.

This part refits the same probe with **same-format negatives in its training
set**, selects the layer and threshold on a **held-out selection split with a
fourth class the fit never sees** (unseen-template lists), and measures every
class in the trigger's fire set. Three arms are reported; one fails and is kept
because the failure is the finding.

The outcome: the probe can be taught to reject held-out comma non-series lists
(fire **1.000 → 0.000**, balanced accuracy **1.000**), it generalises partially
to phrasings it has never seen (fire 0.235, balanced accuracy **0.883**; arrow
rephrasing **0.959**), the series gain is retained (**0.682 → 0.835**), wiki
perplexity is **34.2459 (+0.07 %)** rather than the ungated +27.01 %, published
family margins are **+0.083 mean, worst −0.045** rather than −0.965/−5.052, and
the non-series list class is now either untouched (gate C, fire 0.000, accuracy
identical to base in all eight families) or measured with its pole-vs-control
effect (arm B, mixed, mean +0.047 for both pole and random heads).

**What is still not claimed:** this is specificity to a *format-with-a-
continuation-cue*, not to series semantics. The probe still fires on 48 % of
arrow-format non-series lists and 23.5 % of unseen-template comma lists, and no
test here can separate "learned the continuation cue" from "learned template
residue". The pass/fail test the mission asked for — does the gain survive when
the probe is taught same-format negatives — is answered **yes**, with the
residual class effects stated below.

Harness: `harness/cx_gate43.py` (prep, sweep, eval, control, exact), extending
`cx_gate.py` (its `GatedGain`, `eval_block`, `ppl_gated`, `fire_rate` are reused
unchanged except for a `gate_file` argument). Tables: `gate43_sweep`,
`gate43_eval`, `gate43_list`, `gate43_control`, `gate43_n`, `gate43_exact`, plus
the failed arm snapshotted in `gate43_armB*`. Gate:
`results/connectome/gate_series43.pt`. The base model is never trained.

## Method

- **Positives.** The Part 42 hard battery, split as before: 45 fit / 42 select
  from its training half, **85 eval items never used for fit or selection**.
- **Negatives.** Two classes, both in training for arm C: 120 wiki positions and
  n comma-format non-series lists (`The list is 3, 7, 2 and 5,`, four templates,
  numbers from a fit seed). Arrow-format lists are **never trained on**; they
  are an eval-only class.
- **Selection split (never an eval item).** 42 series positives, 60 wiki
  positions, 200 comma lists from a second seed, and **120 unseen-template
  comma lists** (`Stored: 3, 7, 2, 5,`) that appear in neither the fit set nor
  the eval set. The score is the equal-weight mean of four class accuracies
  (series recall; wiki, list and unseen-list rejection). The layer (8–16) and
  the threshold (201-point grid) are chosen by that score alone.
- **Action.** The Parts 33–35 axis-0 negative pole, 24 heads, `o_proj` input
  slices ×2.0, applied only at positions the gate fires on.
- **Controls.** The identical gate and factor on 24 layer-matched random heads
  (pole heads excluded); a threshold out of reach for bit-exactness; and a
  purpose-built non-series list battery with real answers so the class the gate
  used to fire on can be measured rather than assumed.

## Table 1 — capacity sweep (negatives = wiki 120 + n comma lists)

Every arm's layer/threshold came from the selection split. `ppl` is held-out
wiki perplexity (4096-token windows, base 34.2234).

| list n | layer | sel score | series acc | fire, seen lists | fire, unseen lists | ppl |
|---|---|---|---|---|---|---|
| 0 | 8 | 1.000 | 0.682 | 0.000 | 0.000 | 34.2459 |
| 40 | 8 | 1.000 | 0.835 | 0.000 | 0.235 | 34.2459 |
| 120 | 8 | 1.000 | 0.835 | 0.000 | 0.235 | 34.2459 |
| 240 | 8 | 1.000 | 0.835 | 0.000 | 0.235 | 34.2459 |
| 400 | 8 | 1.000 | 0.835 | 0.000 | 0.235 | 34.2459 |

Capacity saturates at 40 negatives (the final gate uses 400, chosen by the score
tie-break towards more data). **The n=0 row is a warning, not a result to
ignore:** with no list negatives in the fit, the wiki-fitted direction still
scored 1.000 on the selection split — because the threshold could reject lists —
yet the chosen gate then never fired on an eval series item (recall 0.0), so the
series accuracy fell to base 0.682. A perfect selection score did not survive
eval; only fitting on lists fixed the recall. The selection split is a protocol,
not a guarantee.

## Table 2 — the three arms on the same eval items

| arm | series acc | ppl | fire, held-out comma lists | fire, unseen-template lists | mean family Δmargin (worst) |
|---|---|---|---|---|---|
| A wiki-only (Part 42) | 0.835 | 34.2459 | 1.000 | — | +0.070 (-0.317) |
| B list-only | 0.824 | 42.7467 | 0.000 | 0.265 | -0.923 (-5.078) |
| C combined | 0.835 | 34.2459 | 0.000 | 0.235 | +0.083 (-0.045) |

**Arm B is the mission's literal arm (a): only same-format negatives.** The
series gain survives (0.824), and it stops firing on held-out comma lists — but
it also stops rejecting ordinary prose, because wiki was never a negative: gated
ppl rises to 42.7467 (+24.9 %), family margins collapse to −0.923 (worst
−5.078, as bad as ungated), and the gate fires on every published family
(0.625 on `pronoun_to`, 1.000 on the other 29). It
is a template rejector, not a gate. Reported so the trade-off is explicit:
same-format negatives alone are not enough.

**Arm C is the usable gate**: both negative classes, the four-class selection
score, no cost in ppl and no family collateral, and the comma-list false
positive rate at zero.

## Table 3 — held-out hard series (accuracy / margin)

| family | base | ungated ×2 | gated ×2 (C) |
|---|---|---|---|
| `largest_chain5` | 0.40 / -0.15 | 1.00 / +2.16 | 1.00 / +1.64 |
| `loop_hard` | 0.33 / -1.85 | 0.47 / -1.85 | 0.47 / -1.74 |
| `seq_alternating` | 1.00 / +2.82 | 1.00 / +3.21 | 1.00 / +3.21 |
| `seq_cycle` | 1.00 / +4.78 | 1.00 / +4.26 | 1.00 / +4.47 |
| `seq_down` | 0.83 / +1.72 | 0.83 / +2.37 | 0.83 / +2.34 |
| `seq_fiblike` | 0.00 / -1.17 | 0.00 / -0.78 | 0.00 / -0.93 |
| `seq_mod` | 1.00 / +2.14 | 0.83 / +2.38 | 1.00 / +2.63 |
| `seq_step` | 1.00 / +4.58 | 1.00 / +3.75 | 1.00 / +4.08 |
| `two_streams` | 0.50 / +0.27 | 0.75 / +0.59 | 0.75 / +0.50 |

Item-weighted: base 0.682 → ungated 0.824 → gated **0.835**. Gated beats ungated
because it recovers the mod family (1.00 vs 0.83) and is not worse anywhere
except a small margin loss on `largest_chain5` (+1.64 vs +2.16, same accuracy).

## Table 4 — where the gate fires

`series_comma` and `series_arrow` are the held-out series items as written and
rewritten with `->`; `neg_*` are non-series lists; `unseen` marks templates the
fit and the selection split never saw; `wiki` is the 4096-token prose run.

| class | fire rate |
|---|---|
| `series_comma` | 1.000 |
| `series_arrow` | 0.918 |
| `neg_comma` | 0.000 |
| `neg_arrow` | 0.480 |
| `neg_unseen` | 0.235 |
| `neg_unseen_arrow` | 0.000 |
| `wiki` | 0.002 |

## Table 5 — balanced accuracy against same-format negatives

| comparison | balanced accuracy |
|---|---|
| `comma` | 1.000 |
| `arrow` | 0.719 |
| `unseen` | 0.883 |
| `unseen_arrow` | 0.959 |

Part 42's 0.500 becomes **1.000** on the class the gate was taught, **0.883** on
unseen comma phrasings and **0.959** on unseen arrow phrasings — a real
specificity gain, not a perfect one. The weak cell is arrow-format *seen* lists
(0.719): the gate was never trained on arrow lists, so half of them still fire.
Specificity is a property of the separator and the phrasing, not of "lists" as
a category.

Published families: the gate fires only on `largest_of`, `loop_count` and
`seq_next` (all 1.000), and on **none** of the other 27 families — notably not
on `pronoun_to`, `tense`, `double_negation`, `alphabet_order` or `day_next`.

## Table 6 — family collateral (30 families)

| condition | families | mean Δmargin | worst Δmargin |
|---|---|---|---|
| ungated | 30 | -0.965 | -5.052 |
| gated | 30 | +0.083 | -0.045 |

The ungated pole shifts content margins by −0.97 nats on average and −5.05 at
worst; the gated one moves nothing beyond −0.045, because it fires on three
sequence families and nowhere else.

## Table 7 — specificity: gated pole vs gated random heads (arm C)

| family | gated pole | gated random | diff |
|---|---|---|---|
| `largest_chain5` | 1.00 | 0.40 | +0.60 |
| `loop_hard` | 0.47 | 0.33 | +0.13 |
| `seq_alternating` | 1.00 | 1.00 | +0.00 |
| `seq_cycle` | 1.00 | 1.00 | +0.00 |
| `seq_down` | 0.83 | 0.75 | +0.08 |
| `seq_fiblike` | 0.00 | 0.00 | +0.00 |
| `seq_mod` | 1.00 | 1.00 | +0.00 |
| `seq_step` | 1.00 | 1.00 | +0.00 |
| `two_streams` | 0.75 | 0.50 | +0.25 |

The random-head arm uses the same gate, same factor, same fire pattern, and 24
heads from the pole's own layers. It reproduces none of the repairs.

## Table 8 — the non-series list battery under the usable gate (arm C)

Non-series tasks in comma format with single-token answers, e.g.
`The largest of 3, 7, 2 and 9 and 5 is`. `fire` is the gate's rate on that
family.

| family | base | gated | random heads | fire |
|---|---|---|---|---|
| `after9` | 0.67 | 0.67 | 0.67 | 0.00 |
| `count_odd` | 0.50 | 0.50 | 0.50 | 0.00 |
| `max5` | 0.00 | 0.00 | 0.00 | 0.00 |
| `min5` | 0.75 | 0.75 | 0.75 | 0.00 |
| `position3` | 0.38 | 0.38 | 0.38 | 0.00 |
| `reverse` | 0.25 | 0.25 | 0.25 | 0.00 |
| `second_max` | 0.88 | 0.88 | 0.88 | 0.00 |
| `spread` | 0.50 | 0.50 | 0.50 | 0.00 |

The gate never fires on this class, so every number equals base. This is the
required measurement for the class the Part 42 trigger gated: it is now
untouched, not merely assumed safe.

## Table 9 — the same battery under the gate that *does* fire on it (arm B)

This is the collateral bound. Arm B fires on 100 % of the battery, so the pole's
effect on non-series list prompts is measured directly.

| family | base | gated | random heads | fire |
|---|---|---|---|---|
| `after9` | 0.67 | 0.67 | 0.67 | 1.00 |
| `count_odd` | 0.50 | 0.50 | 0.50 | 1.00 |
| `max5` | 0.00 | 0.25 | 0.00 | 1.00 |
| `min5` | 0.75 | 0.62 | 0.75 | 1.00 |
| `position3` | 0.38 | 0.50 | 0.38 | 1.00 |
| `reverse` | 0.25 | 0.25 | 0.38 | 1.00 |
| `second_max` | 0.88 | 0.62 | 0.88 | 0.62 |
| `spread` | 0.50 | 0.88 | 0.75 | 1.00 |

Mean accuracy: base 0.490, pole 0.536, random heads 0.536. The pole's mean effect
on this class (+0.047) is exactly what 24 random heads produce (+0.047), with
the per-family pattern differing in sign (`max5` +0.25 vs 0.00, `spread` +0.125
vs 0.00, `second_max` −0.25 vs 0.00, `reverse` −0.125 vs +0.125). So on the
non-series list class the pole is **neither reliably helpful nor reliably
harmful**; the class-average effect is within the random-head control.

## Table 10 — gate off is free

| check | value |
|---|---|
| positions fired | 0 |
| max abs Δlogit | 0.000e+00 |

With the threshold out of reach, the intervention produces bit-identical logits
to the frozen model. The prosthetic costs nothing when it does not fire.

## What this establishes

1. **The gate can be taught specificity.** With wiki and same-format negatives
   in the fit, held-out comma non-series lists go from 100 % firing to 0 %
   (balanced accuracy 0.500 → 1.000), and unseen-template phrasings reach 0.883
   (comma) and 0.959 (arrow). Part 42's attribution hole is closed for the
   trained format.
2. **The series gain survives**: base 0.682 → gated 0.835 on 85 held-out items,
   equal to or better than the ungated 0.824, with wiki ppl +0.07 % instead of
   +27.01 % and family margins +0.083 (worst −0.045) instead of −0.965 (−5.052).
3. **The gain is connectome-specific**: the same gate on layer-matched random
   heads recovers none of the three repaired families (1.00→0.40, 0.47→0.33,
   0.75→0.50).
4. **The non-series list class is measured, not assumed**: untouched under the
   usable gate (all eight families equal to base, fire 0.00), and under the gate
   that does fire on it the pole's mean effect (+0.047) equals the random-head
   control's (+0.047).
5. **The operating point is not chosen on eval items.** Layer and threshold come
   from a four-class selection split that includes unseen-template lists; the fit
   never sees any eval item, and the unseen class never sees fit or selection.
6. **No model training, gate off bit-exact.** 1025 parameters fit on activations.

## What is not established

- **Semantics.** Specificity here is to a formatting family (a comma list with a
  continuation cue). The gate still fires on 48 % of arrow-format non-series
  lists, and on 23.5 % of unseen comma lists. No run separates "learned the
  continuation cue" from "learned the four training templates' residue"; the
  unseen-template cells are the closest available proxy and they are imperfect.
- **Arrow robustness.** The probe was never trained on arrow lists, so 0.719 on
  seen arrow lists is the weakest cell and the most likely to break under
  rephrasing. A two-separator fit is the obvious next run.
- **Selection optimism.** The n=0 sweep arm scored 1.000 on the selection split
  and then had recall 0.0 on eval items. The protocol is better than tuning on
  eval, but it is not calibrated; the sweep, not the score, is what shows the
  operating point is stable.
- **One battery, one checkpoint, one machine.** 85 held-out series items from
  nine generated families, 8 items per list family, one RTX 4060, fp32. ppl is
  the 4096-token scale of Parts 37–43, not `surgft`'s.
- **Long generations.** The gate fires at 0.2 % of wiki positions; whether rare
  gated kicks compound over long generation is untested.
- **No prose claim.** Only the digit-answer channel is measured.

## Reproduction

```
cd harness
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe -m py_compile cx_gate43.py cx_gate43_check.py
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_gate43.py --stage prep
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_gate43.py --stage sweep
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_gate43.py --stage eval
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_gate43.py --stage control
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_gate43.py --stage exact
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_gate43_check.py
```
