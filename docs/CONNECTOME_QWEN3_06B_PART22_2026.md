# Part 22 — One cartridge for three behaviours, and the padding bug that hid the answer

*`harness/cx_ground.py`. SQuAD v2 (300 validation rows, 159 unanswerable) plus the
RAG conflict memos, trained into the same 147,712-parameter query-only router. One
seed, one machine, greedy six-token decoding.*

## 1. The question

Part 21 shows three cartridges doing three jobs on one locked document cache. The
obvious product question is whether one cartridge can do all three: extract an answer
when the passage has it, prefer the updated fact when the document conflicts with
itself, and abstain when the passage does not contain the answer. The third is the
one that matters commercially — a 0.6B reader that invents an answer to an
unanswerable question is useless in RAG — and it is also the one nobody in this atlas
has trained for.

## 2. Data

`data/_real/squad2_{0,100,200}.json` — 300 rows of `rajpurkar/squad_v2` validation
pulled from the HF datasets-server, 159 of them unanswerable. Passages are cut to 96
tokens so the prompt fits the 160-token training width; the prompt is
`Passage: …\nQuestion: …\nAnswer:`. Answerable rows use the first token of the gold
answer (answers longer than six tokens are dropped, as everywhere in this project);
unanswerable rows use the target string ` Not in document.` (tokenised as
`Not | in | document | .`, 4 tokens). Splits are positional: 94/44 answerable and
106/53 unanswerable for train/eval.

Conflict memos are the Part 20 split: 150 training memos (seed 1234), 150 held out
(seed 1235).

## 3. Training

Identical architecture and hyperparameters to Part 20b — tap L6–L9, gate L10–L17,
width 128, LR 1e−3, KL 0.5 against the frozen model on a 128-token wiki window,
L2 0.05 — with the mask on the last 16 prompt tokens in both the task CE and the KL
anchor. Two mixes:

| arm | steps | mix (per 4 steps) | train time |
|---|---|---|---|
| `ground` | 400 | rag, sq_ans, sq_una, rag | 174 s |
| `ground2` | 600 | rag, sq_ans, rag, sq_una | 261 s |

## 4. Results

Mask: last 16 real tokens of each row (per-row end, not padded columns — see §6).

| arm | prefix | contained | false "Not" on answerable | "Not" on unanswerable | full string | conflict | ppl |
|---|---|---|---|---|---|---|---|
| base | 1/44 | 10/44 (23 %) | 0/44 | 0/53 | 0/53 | 59/150 | 3.8757 |
| `ground` | 5/44 | **14/44 (32 %)** | 12/44 (27 %) | **31/53 (59 %)** | 0/53 | **146/150** | +0.16 % |
| `ground2` | 4/44 | 10/44 (23 %) | 16/44 (36 %) | 32/53 (60 %) | 0/53 | 144/150 | +0.17 % |

- **Updates: yes, and better than the specialist.** The cartridge lifts conflict
  accuracy from 59/150 to 146/150 with a mean margin of +7.55 bits, against 139/150
  for `ladder3q` under the same protocol. Adding 267 SQuAD prompts did not dilute the
  conflict rule; if anything it regularised it. This is the one behaviour the
  omnibus cartridge does not have to trade away.
- **Extraction: marginal and unstable.** Contained answers rise 10 → 14 of 44
  (+9 points, prefix 1 → 5), but the rag-doubled mix falls back to 10/44, so the gain
  is inside the mix-to-mix variation and cannot be claimed as a capability. The base
  model already contains the gold string on 23 % of these items.
- **Abstention: no, not as specified.** The first token becomes " Not" on 31 of 53
  unanswerable items (59 %), but also on 12 of 44 answerable ones (27 %), and the
  trained four-token string is produced 0 times in 53. The continuations are the
  diagnosis:

  ```
  unanswerable: 'not an answer options:'   'not specified options: a'   'not specified. but the passage'
  answerable:   'not specified options: a' 'not specified so, the'
  ```

  Only the first token of the target was ever supervised: the objective is
  cross-entropy on one token, exactly as for every other router in this project. A
  four-token abstention string cannot be learned from a one-token loss, and the
  model's compromise is a cheap lexical prior — start with "Not" when the passage
  looks unhelpful — which fires on answerable items too. So the honest statement is
  that the plug-in learned a *Not-token bias*, not a grounded abstention behaviour,
  and the 59 % is a measure of that bias, not of abstention.

## 5. What the negative teaches

The three behaviours are not independent: (a) needs the question to read the document,
(c) needs it to stop reading the document. A single router with 128 hidden units can
hold both, since it is a per-position function, but the training signal for (c) was
one token wide. Three fixes, in increasing order of cost:

1. **Multi-token CE.** Append ` Not in document.` to the training prompt and take the
   loss over all four positions, with g = 1.0 on the generated span so training uses
   the deployment arithmetic. This is a two-line change to `cx_ground.py` and the only
   one that tests the actual claim. **Run in §9: it does not deliver the string.**
2. **A dedicated abstention cartridge**, selected by a cheap entailment probe on the
   document. Part 21 makes cartridges cheap enough that one does not need to share.
3. **Grade abstention by log-probability, not greedy text.** At 59 % first-token
   recall the current decoder will not produce a stable string regardless of the
   router; a constrained decoder would.

## 6. The bug that almost became a finding

The first run of this experiment reported conflict 78/150 for both mixes and looked
like a clean interference story: the SQuAD objective had destroyed the conflict rule.
It was a protocol error. `rag_acc` built its mask as "the last 16 columns of the
padded batch", and a 140-token memo inside a 150-column batch has only six real tokens
inside that window — the other ten are padding, where gating has no effect. Fixing the
mask to each row's own end (the convention `cx_ladderq.py` already used) moved the same
checkpoint from 78/150 to 146/150 with no retraining.

Two lessons worth keeping: a mask defined by column index silently under-gates short
rows in a padded batch, and a result that fits a tidy narrative about interference is
a reason to check the harness, not to write it up. The 78/150 number does not exist
any more; it is recorded here only as the reason the harness was re-read.

## 7. What was not checked

- 44 answerable and 53 unanswerable eval items, six-token greedy decode, one seed.
  The extraction difference (+4 items) is not significant at this n, and would need
  several hundred items to be.
- SQuAD v2 passages are cut at 96 tokens, so this is not the benchmark's EM/F1; no
  published number is comparable. The first 300 validation rows are not the whole
  validation split.
- Abstention is graded on the first token and on the first four tokens only; nothing
  here says how the model behaves with a constrained decoder.
- Conflict is graded by the logit margin at the answer position, not by generation;
  Part 21 grades the same router's conflict ability with generated text and gets a
  different (lower) number, as it must.
- The perplexity cost (+0.16 %) is three times the conflict-only cartridge's (+0.05 %),
  measured on the same 128-token windows — the omnibus cartridge is a bigger edit.
- One cartridge size. The width sweep of Part 17 suggests 128 hidden units is not the
  binding constraint, but no sweep is run here.

## 8. Next

1. ~~Multi-token CE over ` Not in document.`, then re-grade the full string.~~ Done in
   §9: (c) stays a token prior, now with a 5/53 wording drift, and extraction pays for it.
2. Same cartridge, 300-item eval from rows 300–600 of SQuAD v2, to see whether the
   extraction gain survives a larger sample.
3. Serve it in the Part 21 demo beside `mid`: one cache, two cartridges, one of which
   is allowed to say "not in document".

## 9. Addendum (2026-11-30): the multi-token-CE test

`cx_ground.py --multi` appends the gold target to the training prompt, teacher-forces
it and takes per-token CE over every target token (the SQuAD answers here average 3.24
and run to 6; ` Not in document.` is exactly 4). The router mask is 1 on the last 16
*prompt* tokens and 0 on the appended target tokens, so g = 1.0 exactly where a
prefill-only deployment is silent. That equality is measured, not assumed: the packed
forward and a real prefill-then-decode pass differ by max|Δlogit| 2.8e−04 with
identical argmax on all 16 target positions of 4 items — the same fp32 cached/full
path difference Part 21 measured at 132 tokens, now over 163.

Run: `ground3`, 400 steps, mix b, 177 s training, same seed and splits as `ground2`.

| arm | prefix | contained | false "Not" | "Not" | " not in" | full string | conflict | margin | ppl |
|---|---|---|---|---|---|---|---|---|---|
| base | 1/44 | 10/44 | 0/44 | 0/53 | 0/53 | 0/53 | 59/150 | −0.50 | — |
| `ground`, 1-token CE | 5/44 | 14/44 | 12/44 | 31/53 | 0/53 | 0/53 | 146/150 | +7.55 | +0.16 % |
| `ground2`, 1-token CE | 4/44 | 10/44 | 16/44 | 32/53 | 0/53 | 0/53 | 144/150 | +10.37 | +0.17 % |
| `ground3`, 4-token CE | 3/44 | 7/44 | 7/44 | 18/53 | 5/53 | 0/53 | 138/150 | +8.32 | +0.20 % |

Three readings. (i) The single-token arms' "Not" starts were never the target phrase:
0 of the 63 across `ground` (31) and `ground2` (32) continue ` in`, they read
`not an answer options:`, `not specified options: a`, `not all choices: a`. The extra
metric is what makes that visible, and it retires the 59 % as evidence of anything
except a first-token bias. (ii) Four-token supervision
does move the phrase: 5/53 reach ` not in`, and every one of the five continues
`not in the passage. so` — the right behaviour with the wrong lexical anchor, because
every training passage is a SQuAD passage and "document" is never the local word. That
is a five-item observation, offered as the diagnosis and not as a result. (iii) The
cost is on the other two behaviours: containment 10/44 → 7/44 (below base), conflict
144 → 138/150, margin +10.37 → +8.32. The single improvement is false abstention,
16/44 → 7/44.

So the one-token loss was not the binding constraint. A query-side KV shift of this
size can bias the first answer token; 400 steps of four-token supervision moves the
phrase rate from 0/53 to 5/53, does not produce the string, and pulls the router off
the position that was already working. The next test this suggests is not a wider
loss but a narrower target — one cartridge per behaviour (§5, item 2) or a
constrained decoder (§5, item 3). Neither is run here.

Note the mask choice: §5 item 1 originally said "extending the mask over the generated
span". That would put the router on positions it never sees at deployment (Part 21
serves a prefilled prompt, then decodes with the cartridge off). g = 1.0 on the
target tokens is the faithful version, and it is the one measured above.
