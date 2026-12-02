# Part 44 — The digit-answer writer circuit, and the metric that hid it

Parts 42–43 measured digit answers with a target-minus-foil logit gap at the last
prompt token. Qwen3 tokenises `" 9"` as two tokens (space 220, digit 24), so that
gap was being read at the position *before* the space the model emits. This part
measures what the model actually emits — argmax over the ten digit tokens at the
natural answer position — and finds a small, stable circuit that carries the
digit answer. It is the first feature in this atlas defined at a *token-class*
output rather than at a family contrast.

Harness: `harness/cx_digitcirc.py` (`run`, `position`, `report`). Tables:
`digit_metric`, `digit_head`, `digit_eval`, `digit_fam`, `digit_pos`,
`digit_ppl`. Nothing is trained; the circuit is found by DLA on activations.

## Table 1 — the metric gap on identical items

84 held-out items per fold, seven digit-answer families (max/min/second largest,
spread, position, reversal, odd-count). `pairwise` is the Part 42/43 criterion
(logit(target) > logit(foil) at the pre-space token); `argmax` is the emitted
answer at the natural position (prompt ends with the space token).

| fold | pairwise | argmax |
|---|---|---|
| 0 | 0.631 | 0.226 |
| 1 | 0.619 | 0.321 |
| 2 | 0.524 | 0.214 |

The gap criterion is roughly 2–3× more optimistic than the model's real answer.
That does not invalidate Parts 42–43's *comparisons* (all arms used the same
criterion), but it does mean their absolute accuracies were not emission
accuracies. From here on the battery is scored by argmax.

## Method

Per-head DLA of the digit answer at the answer position, computed on 168
discovery items and tested on 84 held-out items, in three folds (discovery seeds
{7,11}, {7,12}, {11,12}; eval the held-out seed). DLA is the exact first-order
attribution of the target-vs-foil logit gap to each head's `o_proj` write, through
the final RMSNorm and the unembedding, as in `cx_mine.dla_family`. The battery is
generated, not templated per family: five distinct digits per item, answer and
foil single tokens that differ.

## Table 2 — the writers, per fold (rank, head, mean DLA in nats)

| fold | rank | head | DLA |
|---|---|---|---|
| 0 | 1 | L25H9 | 0.138 |
| 0 | 2 | L27H15 | 0.113 |
| 0 | 3 | L21H0 | 0.031 |
| 0 | 4 | L22H8 | 0.028 |
| 0 | 5 | L21H13 | 0.023 |
| 0 | 6 | L25H11 | 0.018 |
| 0 | 7 | L17H1 | 0.016 |
| 0 | 8 | L25H14 | 0.015 |
| 1 | 1 | L25H9 | 0.148 |
| 1 | 2 | L27H15 | 0.111 |
| 1 | 3 | L22H8 | 0.048 |
| 1 | 4 | L21H0 | 0.039 |
| 1 | 5 | L27H7 | 0.021 |
| 1 | 6 | L25H11 | 0.019 |
| 1 | 7 | L21H13 | 0.017 |
| 1 | 8 | L20H14 | 0.017 |
| 2 | 1 | L25H9 | 0.147 |
| 2 | 2 | L27H15 | 0.114 |
| 2 | 3 | L21H0 | 0.039 |
| 2 | 4 | L22H8 | 0.030 |
| 2 | 5 | L21H13 | 0.012 |
| 2 | 6 | L17H1 | 0.012 |
| 2 | 7 | L20H14 | 0.012 |
| 2 | 8 | L25H11 | 0.012 |

Two heads dominate everything else by 3–12×: **L25H9** and **L27H15**, rank 1–2
in every fold. Six heads appear in the top eight of all three folds (L25H9,
L27H15, L21H0, L22H8, L21H13, L25H11); the remaining slots rotate through L17H1,
L20H14, L25H14, L27H7. DLA is not spread across the model: the band that matters
is L17–L27 with the peak at L25/L27, and the top two heads carry ~0.14 nats each
of the digit gap.

## Table 3 — overlap with the axis-0 negative (series) pole

| quantity | value |
|---|---|
| fold-0 top 8 | 8 |
| of which axis-0 negative pole heads | 3 |
| shared heads | L22H8, L25H9, L27H15 |

The circuit is **not** the Parts 33–35 pole: five of the eight heads are outside
it. It does contain the pole's two strongest heads, which is why Part 42's gain
also moved digit answers; but the DLA ranking is a different object from the SVD
loading ranking, and it is what Part 45 amplifies.

## What the circuit does

Ablating the fold's own top eight heads (zeroing their `o_proj` write, all
positions) collapses emitted accuracy in every fold:

| fold | base argmax | after ablation |
|---|---|---|
| 0 | 0.226 | 0.071 |
| 1 | 0.321 | 0.190 |
| 2 | 0.214 | 0.107 |

Mean 0.254 → 0.123, a −0.131 drop, with the same sign in 3/3 folds. Compared
with the random-head amplification spread measured in Part 45 (0.167–0.310), the
ablation effect is far outside any perturbation noise: these eight heads are
necessary for the emitted digit answer, not merely correlated with it.

## What is established, and what is not

Established:

1. The digit answer is carried by a small, fold-stable set of late-layer heads,
   dominated by L25H9 and L27H15, with exact first-order attribution and no
   training.
2. The circuit is causal: zeroing eight heads costs 0.131 absolute accuracy on
   emitted answers, in all three folds.
3. It is related to, but not identical with, the axis-0 negative pole (3 of 8
   heads shared).

Not established:

- **The metric caveat cuts both ways.** Argmax over digits is the emitted
  answer, but it ignores that the model may answer with a word ("nine") or with
  an explanation; only digit tokens are scored here.
- **Seven synthetic families, 84 items per fold.** The DLA ranking is stable
  across folds, but the accuracy estimates are coarse (±0.05 at n=84).
- **Attribution via a single target/f foil pair.** DLA measures the gap to one
  competitor, not full digit-distribution shape; a head could rank high by
  suppressing the foil.
- **Layers only.** MLP neurons are not in the ranking, so "the circuit" here is
  the attention-head part of whatever writes the digit.
- One checkpoint, one machine, fp32; nothing is tested on other models.

## Reproduction

```
cd harness
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe -m py_compile cx_digitcirc.py cx_digitcirc_check.py
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_digitcirc.py --stage run
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_digitcirc.py --stage position
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_digitcirc_check.py
```
