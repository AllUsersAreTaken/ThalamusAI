# Qwen3-0.6B connectome, part 20: query-only gating, a cache-safe adapter and its price

Part 19c showed that the router's damage comes from re-reading its own output, so the
natural deployment is "gate the prefill, then stop". This part asks the systems
question that makes that rule worth having: can the gain be applied to the
*question only*, so that a long document's KV cache stays valid and is shared across
every query, the way a LoRA adapter cannot be?

Sections 1–4 are zero retraining: the Part 16 `ladder3` router (tap L6–L9, gate
L10–L17, 128 heads, 147,712 parameters, the checkpoint that took
retrieval-with-conflict from 59/150 to 150/150 on the length-matched set) is reused
unchanged, with a position mask added to the router's forward. Section 3.1 then
retrains the identical arm with that mask on, which is what separates train/test
mismatch from mechanism. New code: `harness/cx_prefill.py`; `cx_thal2.py` gains `mask`;
`cx_live.py` gains `--mask-last N`.

## 1. The manipulation

`mask` is a (B, T) 0/1 tensor multiplied into the log-gains before the clamp:

```
a = a * mask            # mask = 0  ->  a = 0  ->  g = exp(0) = 1 exactly
```

At `g = 1` the write hook computes `out + (w·1 − w) @ Wᵀ`. `w·1` is `w` bit for bit,
the difference is an exact zero matrix, its product is exact zero, and `out + 0` is
`out`. So a document position is not "approximately ungated": its hidden state, its
K/V and its logits are the frozen model's, bit for bit. That is the whole claim, and
it is checkable rather than arguable.

Two ledgers, both measured:

- **exactness** — `max |base − query-only|` on document-position logits and on the
  cached K/V of all 28 layers, plus an elementwise `==` check.
- **gain** — held-out retrieval-with-conflict (150 memos) and the 16-token SQuAD
  decode (83 items), as a function of how many prompt tokens are gated.

## 2. Exactness: the document cache really is untouched

Eight memos, 150–180 tokens, gate spans of 16, 8 and 4 tokens:

| gated span | document positions compared | doc logits max\|Δ\| | bit-exact | doc K/V max\|Δ\| | tail K/V max\|Δ\| | tail logits max\|Δ\| |
|---|---|---|---|---|---|---|
| last 16 | 144 | **0.000e+00** | **True** | **0.000e+00** | 3.16e+01 | 1.37e+01 |
| last 8 | 152 | **0.000e+00** | **True** | **0.000e+00** | 2.87e+01 | 1.39e+01 |
| last 4 | 156 | **0.000e+00** | **True** | **0.000e+00** | 2.62e+01 | 1.28e+01 |

All 28 layers, keys and values. The document prefix of a long prompt can be
computed once by the frozen model, cached, and reused under any number of router
versions; only the gated span (≈4–16 of ~160 tokens) has to be recomputed per
question. A LoRA adapter that changes `W_Q/W_K/W_V` cannot do this at any rank: its
cache is only valid for the adapter that wrote it.

## 3. Price on retrieval-with-conflict

Raw (unpadded) held-out memos, `ladder3` seed 0. On this prompt format the same
checkpoint scores 145/150 with every prompt token gated and the frozen model 64/150;
the paper's 150/150 is the length-matched set of Part 16, a different prompt format.

| gated span | accuracy | metric (target − foil, nats) |
|---|---|---|
| none (base) | 64/150 (0.427) | −0.370 |
| last 1 | 99/150 (0.660) | +1.082 |
| last 4 | 110/150 (0.733) | +2.289 |
| last 8 | 113/150 (0.753) | +2.554 |
| last 16 (≈ the whole question) | 128/150 (0.853) | +4.929 |
| last 32 | 133/150 (0.887) | +5.781 |
| last 64 | 142/150 (0.947) | +8.140 |
| all prompt tokens | 145/150 (0.967) | +9.479 |

The tail of a memo reads `… The launch is Thursday. What day is the launch? Answer:`,
so the question occupies roughly the last 13–16 tokens; `last 16` is the honest
"gate the question" cell.

Two readings:

- **Query-only works, and is not a footnote.** Gating one token (the `Answer:` slot)
  moves 64 → 99/150. The conflict repair has a large question-side component.
- **It is not equivalent.** Gating the whole question loses 17/150 against gating the
  document too (128 vs 145), and gating four tokens loses 35. Roughly a third of the
  repair is written into the document tokens themselves — consistent with Part 13's
  attention result that late layers stop reading the stale doc, which requires the
  doc's own late-layer writes to move. A query-only deployment is a weaker adapter on
  this task, not a free re-parameterisation of the same one.

### 3.1 Retrained with the mask on: the cost halves (17 → 9), it does not vanish

`cx_ladderq.py`, 400 steps, same data order, same seed, same hyperparameters, same
KL anchor — the only change is that the mask is applied during training too (task CE
and the 128-token wiki anchor both see g = 1 outside the last 16 positions). 211 s on
the card; CE on the RAG batches falls 3.31 → ~0.001.

| gated span | `ladder3`, mask at test only | `ladder3q`, mask in training |
|---|---|---|
| all prompt tokens | 145/150 | 148/150 |
| last 64 | 142 | 148 |
| last 32 | 133 | 143 |
| last 16 (≈ the question) | 128 | **139** |
| last 8 | 113 | 122 |
| last 4 | 110 | 111 |
| last 1 | **99** | 89 |

The frozen model scores 64/150 on the same memos.

- **Most of the gap was train/test mismatch — about half of it.** The deployment cell
  rises 128 → 139, so the price of restricting this router to the question falls from
  17 items (145 vs 128) to 9 (148 vs 139, its own full gating), and full-gating accuracy
  does not pay for the retrain (148 vs 145, inside single-run noise).
- **It does not close.** 139 trails its own 148, and at four tokens the retrained router
  is 111/150 — a 37-item deficit that no amount of query-side training removed.
  Something in the conflict repair has to move a document token's late-layer write.
- **Training concentrates the repair, and that costs robustness.** At one gated token
  the retrained router is *worse* (89 vs 99). Given only the question span, it learns
  to spread the work across that span; a one-token deployment then sees a slice of a
  solution rather than a self-contained one.
- **Deployment ppl is where query-only pays.** On the perplexity slice, 128-token
  windows: base 3.8757, full gating +1.00 %, query-only +0.05 %. (Base differs from the
  3.3034 of the perplexity table because this is a windowed score, not `ppl_eval`;
  compare the percentages, not the levels. The first run of this table scored the KL
  anchor by mistake and was discarded — the anchor is training data, not a held-out
  slice.)
- **No collateral on the probes.** Induction, IOI and factual are 1.000 / 1.000 /
  1.000 under masked eval (n = 20/20/17). The untrained router was not measured under
  masked eval on these families, so this bounds the damage rather than pricing it.

### 3.2 Where the residue lives: L19–L26 attention under query-only gating

`cx_attnq.py` re-runs Part 13's readout on `ladder3q`, three forwards of the same 150
memos (base, query-only last-16, full gating), recording at the answer position the
head-mean attention summed over every position holding the updated value (`up`) and
the stale value (`st`). `up − st` is the stale-versus-updated readout: positive means
late attention prefers the correction.

Outcome partition on this router: 139/150 query-only, 148/150 full → 138 solved by
both, **10 solved only by full gating**, 1 only by query-only, 1 by neither. (The
residue is 10 items with a net gap of 9; §3.1's "9" is the net difference.)

| layer | A n=139 base | A query | A full | B n=10 base | B query | B full | B full−query | sign | MW p |
|---|---|---|---|---|---|---|---|---|---|
| L19 | −0.0053 | +0.0480 | +0.0450 | −0.0035 | +0.0004 | +0.0578 | +0.0573 | 10/10 | 6.3e−06 |
| L20 | −0.0053 | +0.0851 | +0.0843 | −0.0029 | −0.0330 | +0.0642 | +0.0973 | 10/10 | 5.6e−06 |
| L21 | −0.0056 | +0.0420 | +0.0461 | −0.0026 | −0.0257 | +0.0297 | +0.0554 | 10/10 | 1.4e−06 |
| L22 | −0.0097 | +0.0400 | +0.0496 | −0.0020 | −0.0176 | +0.0481 | +0.0657 | 10/10 | 3.4e−06 |
| L23 | −0.0028 | +0.0566 | +0.0645 | −0.0048 | −0.0325 | +0.0409 | +0.0734 | 10/10 | 5.4e−07 |
| L24 | −0.0081 | **+0.1277** | **+0.1410** | −0.0012 | **−0.0492** | +0.0899 | +0.1391 | 10/10 | 4.1e−07 |
| L25 | −0.0061 | +0.0489 | +0.0588 | −0.0053 | −0.0236 | +0.0413 | +0.0649 | 10/10 | 1.1e−06 |
| L26 | −0.0133 | +0.0578 | +0.0664 | −0.0153 | −0.0387 | +0.0291 | +0.0679 | 10/10 | 4.8e−07 |

- **Where query-only works, the mechanism is entirely query-side.** On the 139, late
  attention moves off the stale value under query-only gating (≈0 → +0.04…+0.13), and
  adding document gating moves it by only +0.001…+0.013. The gated question write at
  L10–L17 is enough to change the question's own later queries, and the late readout
  follows.
- **The residue is the mirror image, and it is document-key shaped.** On the 10, the
  same query-side gating leaves late attention slightly *negative* (L24 −0.049: it
  prefers the stale value more than base does), and full gating flips it to +0.090.
  The paired full-minus-query shift is positive in 10/10 items at every layer
  (Mann-Whitney p ≤ 6e−6). On these items a better query is not what is missing; the
  document's own K/V has to move — *which* document tokens is §3.3, and the answer is
  "almost any of them, enough of them", not the value tokens.
- **L24 carries the largest move in both groups** (+0.128 / +0.090), consistent with
  Part 13's L24 readout being the place where the override is decided.
- **The residue is not the trap memos.** All 10 have `trap=False` (0.6^10 ≈ 0.6 % if
  the partition were random) and their query-only logit gap is −1.2 to −4.7, *worse*
  than base. This is a post-hoc split of ten items on one seed and is reported as a
  pattern to test, not a claim.

### 3.3 Neither suppression nor promotion: the repair is distributed

`cx_spanq.py` adds document positions to the query mask one span at a time, on both
routers and the same 150 memos. `q+U` gates the positions holding the updated value
(target token), `q+S` the stale value (foil token), `q+D` every document position
except those two, and `q+Rk` *k* random document positions as a dose control (seeded
per memo).

| gated span | doc positions added | `ladder3q` acc | residue | vs q (McNemar) |
|---|---|---|---|---|
| q (last 16) | 0 | 139/150 | 0/10 | — |
| q+U | 1 | 138/150 | **0/10** | +0 −1, p = 1.0 |
| q+S | 1 | 141/150 | **2/10** | +2 −0, p = 0.50 |
| q+U+S | 2 | 139/150 | 1/10 | +1 −1, p = 1.0 |
| q+R20 | 20 random | 143/150 | 5/10 | +5 −1, p = 0.22 |
| q+R60 | 60 random | **148/150** | **10/10** | +10 −1, p = 0.012 |
| q+R140 | 140 random | 148/150 | 10/10 | +10 −1, p = 0.012 |
| q+D (all but values) | ≈148 | 148/150 | 10/10 | +10 −1, p = 0.012 |
| full | ≈158 | 148/150 | 10/10 | +10 −1, p = 0.012 |

`ladder3` (full-prompt trained, only 3 residue items) moves the same way: q 147/150,
q+U 149 (2/3), q+S 149 (3/3), q+U+S 150, q+D 150, full 150.

- **Updated-key promotion is not the mechanism.** Gating the updated value's own
  position recovers 0 of the 10 residue items and costs one item overall (138 vs 139).
  The token the answer *should* come from is not where the repair acts.
- **Stale-key suppression is not the mechanism either.** Gating the stale value
  recovers 2 of 10 (+2 −0, p = 0.5 — indistinguishable from noise at this n), and the
  same two memos are also fixed by q+D, so it is a partial coincidence of a distributed
  effect, not a separate route.
- **The repair is distributed over the document and dose-like.** 20 random document
  positions recover half the residue (5/10, 143/150); 60 recover all of it (10/10,
  148/150) — exactly what full gating gives. Twenty random positions do better than the
  two value tokens combined (143 vs 139), so no value token is privileged.
- **What the document side has to do is rewrite the competing context**, not suppress a
  key: once enough of the memo is rewritten, the late readout's preference for the
  updated value appears (§3.2's L24 shift) without either value token's K/V being
  touched.
- **Not an artefact of the retrain.** `ladder3` reaches the same endpoint (q+D = full =
  150) with the same ordering of the value-token cells, on its own 3-item residue.

## 4. SQuAD: the opposite trade

`late`, seed 0, `--gate-mode first` (gate the prompt and token 0, then g = 1.0) with
the gate restricted to the last N prompt tokens. 16 greedy tokens, n = 83.

| gated span | prefix | contain | loop | max run |
|---|---|---|---|---|
| none (base) | 4/83 | 37/83 | 11/83 | 1.1 |
| all prompt tokens | 22/83 | 28/83 | 5/83 | 1.1 |
| last 16 | **23/83** | 34/83 | **0/83** | 1.1 |
| last 4 | **23/83** | 34/83 | **0/83** | 1.1 |
| last 1 | 19/83 | 33/83 | **0/83** | 1.1 |

Paired against base: last 4 gives prefix +20 −1 (p = 2.1e−5), contain +7 −10
(p = 0.63), loop +0 −11 (p = 9.8e−4). Query-only is *better* than gating the whole
prompt on this task: it keeps the entire answer-prefix gain, recovers 6 of the 9
containment items that full-prompt gating lost (34 vs 28, still 3 short of base), and
removes the frozen model's own accidental loops (11/83 → 0/83).

So the two tasks disagree in the useful way. SQuAD's gain is a readout at the final
position, and gating that position suffices; retrieval-with-conflict needs the
document's own representation rewritten, and gating the question only gets two thirds
of it.

## 5. What this settles

- **"Zero-KV-invalidation adapter" is a real, exactly measured property.** Document
  logits and cached K/V are bit-identical to the frozen model; only the gated span
  changes. No LoRA adapter can share a document cache across adapters.
- **It is not free, and it is not uniform.** RAG: 145 → 128/150 (−17) if the whole
  question is gated, 110/150 (−35) at four tokens. SQuAD: 22 → 23/83 prefix, 28 → 34
  containment, 5 → 0 loops. The claim "preserves the 150/150 gain" is false as stated;
  the claim "preserves the SQuAD gain without touching the document cache" is true and
  is the stronger systems story.
- **Most of the RAG cost is train/test mismatch, and the rest is mechanism.** Training
  under the mask halves the restriction cost (17 → 9 items) at no cost in full-gating
  accuracy, so the zero-shot deficit overstated the deployment price. What survives
  retraining is the 4-token cell (111 vs 148) and a *loss* at one token (99 → 89): the
  part that cannot be recovered is the part that has to rewrite a document token.
- **The router's job is partly per-document, not per-question.** Three ledgers say
  so: the monotone decay with ungated document tokens in the zero-shot router (145 →
  142 → 133 → 128 → 113 → 110 → 99), the fact that 400 masked steps move the curve up
  but leave its shape (the 4-token cell does not move), and now the attention readout —
  the items that need document gating are exactly the items where query-side gating
  fails to move L19–L26 attention off the stale value.
- **The residue is distributed, not surgical.** On the 139 items query-only gating
  solves, late attention already prefers the correction (L24 up−st +0.128) and document
  gating adds +0.013. On the 10 it does not: query-only leaves late attention on the
  stale value (L24 −0.049), document gating flips it (+0.090), 10/10 items at every
  layer. Two different interventions on the same weights, separated by whether the
  document may be rewritten at all — not by *which* document token: the updated and
  stale value positions recover 0 and 2 of the 10, while 60 random document positions
  recover all 10.

## 6. Limits

- One checkpoint per condition, one seed each: `ladder3` (full-prompt training, mask
  applied at test only) and `ladder3q` (same protocol, mask in training). The retrain is
  one seed, so 148 vs 145 and 139 vs 148 are single-run differences, not seed-averaged
  effects; the 37-item gap at four tokens is large enough that it does not depend on
  that caveat.
- 150 memos for RAG, 83 SQuAD items, greedy, 16 tokens; no seed average and no
  sampling. No answer-extraction pipeline, as everywhere in this series.
- "The question span" is approximated by the last 13–16 tokens, read off one memo; the
  ledger is a function of the gated span, not of a syntactic boundary.
- The exactness test is 8 memos × 3 spans. It is an equality on measured tensors, not
  a proof, but an equality of bit patterns either holds or it does not.
- The attention readout is head-averaged at one position (the answer slot), and the
  A/B split is defined by the outcome it is used to explain: the between-group numbers
  are descriptive, and only the paired full-minus-query contrast on the same item is
  evidence. 10 residue items, one seed, one router.
- **The span ablation is a dose control, not a map.** It shows the value tokens are
  not privileged and that ~60 random document positions suffice; it does not identify
  *which* 60, and 10 residue items on one seed cannot separate the 2-item q+S effect
  from noise. The q+D cell gates nearly the whole prompt, so only q+U, q+S and q+R20
  carry information about specificity.
- The 145/150 (not 150/150) figure is this probe's raw-prompt evaluation
  (`LENGTH_MATCH = False`, the same set `cx_ood.py` scores); the paper's 150/150 is the
  length-matched set. Two prompt formats, two numbers, both reported.
- One machine (RTX 4060 8 GB). No inference server was built: the cache-sharing claim
  is measured on the tensors, not on an end-to-end serving stack with a real document
  store.

## 7. Next

1. **Is the dose threshold stable?** Re-draw the random document masks with different
   seeds and repeat q+R20/40/60. If the threshold sits near 60 positions under every
   draw, "rewrite enough context" is a property of the task rather than of one mask.
2. **Which heads deliver the L24 shift?** Per-head rather than head-mean attention on
   the 10 residue items, with the 138 solved-by-both items as the control.
3. Serve it: one frozen document cache, N questions against it, and check that the
   answer distribution matches the single-pass result exactly (it must, by §2).
4. The K = 8 structured prefill-gain best-of-K (gain-space vs temperature) is the
   next cheapest test-time-compute question and reuses the same mask machinery.
5. Two seeds of `ladder3q` before the 139/150 figure is quoted anywhere as seed-stable.
