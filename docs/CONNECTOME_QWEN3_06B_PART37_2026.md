# Part 37 — The amplified model is not in ordinary language

Part 36 closed with an explicit gap: the behaviour margins moved, but no
perplexity or natural-text check had been run, so nothing said whether an
amplified model was still a language model. This part runs that check on the two
poles that mattered: axis 0's series pole (selective in Part 36) and axis 2's
irregular-retrieval pole (the cleanest lesion margin in Part 35).

Harness: `harness/cx_ppl.py`. Tables: `ppl_wiki`.
Checker: `harness/cx_ppl_check.py`.

## Method

Corpus `data/_corpus_wiki_eval.txt`, first 4096 tokens, cut into **7
non-overlapping 512-token chunks** with the same loop as
`cx_common.perplexity`, so a number here is comparable to any earlier
perplexity in the project computed on the same chunking and not to one computed
on a different token budget. Perplexity is pooled `exp(sum NLL / tokens)`;
per-chunk values are stored so the spread is visible instead of a single number
pretending to have no error bar.

Conditions: no hook (base); a hook with f = 1.0 (a required sanity gate — if a
pure multiply-by-one changes the text, every other row is suspect); x2 on the 24
heads of axis 0's negative pole; x2 on axis 2's negative pole; and three random
24-head x2 sets drawn uniformly, the same size as a pole, as the control that
says whether a pole's damage is specific or generic gain damage.

## Table 1 — perplexity under x2 gain

| condition | factor | ppl | delta | delta % |
|---|---|---|---|---|
| base | 1.0 | 34.2234 | +0.0000 | +0.00% |
| axis0_neg f1.0 | 1.0 | 34.2234 | +0.0000 | +0.00% |
| axis0_neg | 2.0 | 43.4676 | +9.2442 | +27.01% |
| axis2_neg | 2.0 | 38.2170 | +3.9936 | +11.67% |
| random 1 | 2.0 | 41.0254 | +6.8020 | +19.88% |
| random 2 | 2.0 | 42.8953 | +8.6719 | +25.34% |
| random 3 | 2.0 | 43.8653 | +9.6419 | +28.17% |

The f = 1.0 row is exact to 0.0000 nats and identical on all seven chunks, so
the clone-and-scale hook is the only thing that changed in the other rows.

**The prediction fails.** Neither pole stays in-distribution. The series pole
raises held-out perplexity by **+27.0%** (34.22 → 43.47) and the
irregular-retrieval pole by **+11.7%** (34.22 → 38.22). No reading of those
numbers calls the amplified model the same language model: an intervention that
costs 12–27% more bits per token on text it never saw is a different model on
this distribution, whatever its margins did on the probes.

## Table 2 — the pole's damage against generic gain damage

Random row is the mean and sd of the three pooled ppls (one per draw). z is
`(ppl - random mean) / random sd`, a descriptive ratio of three draws, not a
statistical test.

| condition | ppl | delta | delta % | z vs random |
|---|---|---|---|---|
| random 24 heads x2 (3 draws) | 42.5953 | +8.3719 | +24.46% | -- |
| axis0 negative pole | 43.4676 | +9.2442 | +27.01% | +0.74 |
| axis2 negative pole | 38.2170 | +3.9936 | +11.67% | -3.71 |

- **Axis 0's series pole is generic on text.** Its +9.24 nats is +0.74 random
  sd from random head gain (+8.37 ± 1.18), i.e. indistinguishable from
  doubling 24 arbitrary heads. Part 36's selectivity was a property of the probe
  battery, not of the language model: on text the series pole behaves like any
  other 24 heads of the same size.
- **Axis 2's irregular-retrieval pole is the gentlest intervention measured
  here** — and this is the one positive result in three parts. Doubling its 24
  heads costs +3.99 nats, **less than half** the generic damage (+8.37 ± 1.18),
  3.7 random sd below it, and below every one of the three random draws. The
  pole Part 35 found to have the cleanest lesion margin is also the cheapest to
  amplify on natural text, by a large margin.
  The 24 heads with the strongest loadings on `tense_irregular` (-0.57),
  `opposite_dir` (-0.46) and `tense` (-0.35) can be doubled while costing
  5.5 bits per token less than doubling 24 arbitrary heads. That is the first
  evidence in this series for a **safe-ish patch target**, and it is axis 2, not
  axis 0.

"Gentlest" is not "harmless": +11.7% perplexity is still damage, and nothing
here says generated answers stay sensible.

## Table 3 — where the perplexity lives (chunk spread)

The 7 chunk ppls per condition are the same text in the same order, so this
shows that the levels move together and that the spread is text, not model.

| condition | min | max | sd |
|---|---|---|---|
| base | 25.30 | 42.42 | 4.734 |
| axis0_neg f1.0 | 25.30 | 42.42 | 4.734 |
| axis0_neg | 35.48 | 49.86 | 4.144 |
| axis2_neg | 28.88 | 46.68 | 5.076 |
| random 1 | 31.17 | 50.03 | 5.399 |
| random 2 | 30.88 | 52.01 | 5.965 |
| random 3 | 32.36 | 49.74 | 6.123 |

Every condition has the same hardest `last` chunk (base 42.42), and gain raises
that chunk most (+7.4 to +9.2 ppl): the damage is not spread evenly across
text. A pooled ppl has a chunk sd of about 14%, so the pooling is what makes
the deltas readable; a single 512-token chunk would not separate axis 2's pole
from base within noise. Quote the delta, not one chunk.

## What this changes for the plan

- **Part 36's series pole cannot be used as a "behaviour-only" knob.** Its gain
  is selective on the probe battery and generic (z +0.74) on perplexity. Any
  claim about that pole has to say which readout it refers to.
- **Axis 2's irregular-retrieval pole is the cheapest intervention on text**
  (-3.7 random sd) and had the cleanest lesion margin in Part 35 (-0.57 loading,
  the strongest single loading anywhere). Two independent measurements now point
  at the same object, which is the first cross-part replication in favour of a
  patch target rather than against one.
- **ppl +11.7% is a floor, not a green light.** The safe-patch criterion
  should be a perplexity budget, not binary "in-distribution": if 12% is
  unacceptable, then no pole measured so far is safe.

## Not checked

- One corpus, 4096 tokens, 7 chunks; adjacent chunks are not independent, so
  the pooled ppl error is smaller than the chunk sd suggests and larger than a
  binomial estimate would claim. On the first 3 chunks (a 2048-token
  comparison) base is 35.40, so numbers here are not interchangeable with
  differently-sized runs.
- Three random draws only. The random sd (1.18 ppl, 2.8%) is itself a
  three-sample estimate; z values are descriptive and coarse.
- Perplexity is insensitive to functional damage in general (a well-known
  limitation): a small delta would be weak evidence of safety. Here the deltas
  are large, which is the strong direction — large ppl is good evidence of
  breakage.
- No generation sampling, no instruction prompts, no second corpus. Nothing here
  measures whether answers are coherent.
- Only x2, and only the negative poles of axes 0 and 2. No x4, no positive
  poles, no axes 1, 3, 4.
- One machine, fp32, one checkpoint revision. Not a statement about Qwen3 models
  in general.

## Reproduction

```
cd harness
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_ppl.py --stage all   # 17 s
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_ppl.py --stage report               # tables
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_ppl_check.py                          # doc vs db
```
