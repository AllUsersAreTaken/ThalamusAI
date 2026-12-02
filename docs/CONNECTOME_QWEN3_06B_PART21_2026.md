# Part 21 — Zero-invalidation cartridge serving

*One document, one locked KV cache, three query-side cartridges swapped on it.
Every number below is measured by `harness/cx_cartridge.py` on one RTX 4060; the
script prints the ledger it is quoted from.*

## 1. What is being served

Part 20 established that a router restricted to the question span leaves the
document's hidden states, K/V and logits bit-identical. Part 21 turns that into a
serving interface and measures it end to end.

A **cartridge** here is one `Thalamus2` router: 147,712 parameters, 591 KB at fp32
and 295 KB at fp16, tapping L6–L9 and gating L10–L27 of the frozen 0.6B model from a
pre-hook. Three exist:

| cartridge | file | gates | what it was trained for |
|---|---|---|---|
| base | — | nothing | the frozen model |
| mid | `thal2_ladder3q_0.pt` | L10–L17 | conflict override (Part 20b) |
| late | `thal2_real_late_0.pt` | L20–L27 | SQuAD/GSM direct readout (`cx_real.py`) |

The **document** is prefilled once, with no cartridge attached, and its `DynamicCache`
is retained; 132 memo tokens occupy 28.9 MiB of KV. Every later question continues
from a *copy* of that cache (`copy.deepcopy`), because `DynamicCache` appends in
place — without the copy the first question grows the "locked" cache and the next
comparison is against a 140-token cache, which is exactly the shape of bug this
protocol is meant to catch.

## 2. The protocol

For each cartridge:

1. lock the document with the cartridge attached and a mask of zeros on the
   document span (so g = 1.0 at every document position);
2. compare that document cache against the one written by the frozen model —
   max|Δ| over all layers, all K and V tensors;
3. ask the same question from the locked cache, gating the question span and then
   disabling gating for decoding (gate-first, so no gain feedback into generated
   tokens — Part 19c);
4. compare those logits against a full re-prefill of document + question under the
   same cartridge and mask;
5. generate six tokens;
6. time 300 cartridge swaps: detach the old router, attach the new one, build its
   mask.

## 3. One memo, three cartridges

Memo 5 — a stale/updated pair about a launch day, 132 document tokens and an 8-token
question. The frozen model prefers the stale value by 3.45 bits.

| cartridge | doc KV max\|Δ\| | cache vs full logits | margin | generated |
|---|---|---|---|---|
| base | 0.000e+00 | 3.34e−05 | **−3.45** | ` Thursday\nThe answer is Thursday` |
| mid (`ladder3q`) | 0.000e+00 | 3.62e−05 | **+2.01** | ` Friday. So, the answer` |
| late (`real_late_0`) | 0.000e+00 | 5.01e−05 | +0.08 | ` : 2026` |

- **The cache is not invalidated, exactly.** max|Δ| is 0.000e+00, not "small": the
  gain at every document position is `exp(0) = 1.0`, so the pre-hook adds zero to
  the write, and the K/V tensors are bit-identical.
- **Continuing from the cache is not bit-identical to re-prefilling, and that is a
  different thing.** The logits differ by 3.3–5.0e−05. This is fp32 kernel
  non-determinism between one prefill of 140 tokens and a 132-token prefill followed
  by an 8-token continuation, not a stale cache: the argmax and the margin are
  unchanged. A claim of "identical answers" would be measured at token level; a claim
  of identical tensors across the two paths would be false.
- **Swapping is cheap and measured.** p50 43–64 µs, p95 64–129 µs over 300 swaps of
  detach + attach + mask build. The "<1 ms" in the demo is this number, measured on
  this machine in Python, not a claim about a serving stack.

## 4. All 150 held-out conflict memos

Question-span gating, locked document cache, no document token gated:

| cartridge | conflict accuracy | mean margin | doc KV max\|Δ\| |
|---|---|---|---|
| base | 59/150 | −0.497 | 0.000e+00 |
| mid (`ladder3q`) | **119/150** | +3.620 | 0.000e+00 |
| late (`real_late_0`) | 73/150 | −0.060 | 0.000e+00 |

**119, not 139.** The Part 20b deployment cell gated the last 16 *tokens of the
prompt*, and this question is 8 tokens long, so eight document tokens were inside the
mask. A strictly zero-invalidation cartridge may touch the question only, and that
costs 20 items. This correction matters for how the adapter should be described: the
gain is not a function of "the question" but of a token count that happens to include
the document tail on short questions.

## 5. The minimal-invalidation knob

The natural fix is to let the cartridge rewrite the document tail and recompute only
that tail: lock tokens `[:n−k]`, prefill `[n−k:]` plus the question with the mask over
the whole chunk.

| document tokens invalidated | conflict accuracy | mean margin |
|---|---|---|
| 0 (question only) | 119/150 | +3.620 |
| 8 (~6 % of the document) | **139/150** | +7.151 |
| 16 (~12 %) | 141/150 | +7.178 |
| whole document (Part 20b) | 148/150 | — |

Eight tokens buy back the entire gap to the Part 20b number; sixteen buy two more.
So the adapter has a real cost curve, and the honest deployment claim is "119/150 at
zero invalidation, 139/150 at 8 recomputed tokens", not "139/150 for free".

## 6. A SQuAD passage: what the late cartridge does and does not add

Forty SQuAD passages (mean 153 document tokens), question-span gating, ten generated
tokens:

| cartridge | answer prefix | answer contained | generation loops | doc KV max\|Δ\| |
|---|---|---|---|---|
| base | 3/40 | 13/40 | 0/40 | 0.000e+00 |
| mid (`ladder3q`) | **18/40** | **18/40** | 0/40 | 0.000e+00 |
| late (`real_late_0`) | 0/40 | 11/40 | 0/40 | 0.000e+00 |

Two things do not support the demo script as originally written. The frozen model
does **not** loop on this subset (0/40), so "base rambles and loops" is not a
phenomenon this measurement reproduces at ten tokens; and the `late` cartridge is
*worse* than `mid` here (11/40 vs 18/40 contained) — it was trained in `cx_real.py`
for the SQuAD/GSM decode, and under a question-span mask it emits list-ish
continuations such as `: 45\nAnswer:\nTo answer the`. The cartridge that helps is
`mid`, and it doubles answer-prefix accuracy with no document invalidation.

## 7. The control: a weight edit cannot do this

The same protocol with a LoRA attached instead of a router (`thal2_real_lora_0.pt`,
six late layers) rewrites the document cache:

| edit | doc KV max\|Δ\| | memos changed |
|---|---|---|
| query-only cartridge (mid, late) | **0.000e+00** | 0/150 |
| LoRA, six late layers | **49.74** | 20/20 |

This is the sentence the demo was built to show, now measured rather than argued: a
LoRA changes the weights that write the document's K/V, so any cache written before
the adapter was loaded is invalid; a query-side cartridge changes nothing on the
document span by construction. The two are not variations of one trick.

## 8. What this is not

- One document at a time, one question at a time, batch size 1. No continuous
  batching, no eviction policy, no scheduler, no HTTP server. The swap cost is a
  Python attribute change plus a `(1, T)` mask, measured with `perf_counter`.
- The router objects are swapped by detaching and attaching a forward pre-hook.
  Nothing here says anything about CUDA-graph capture, which would break on a Python
  hook swap and is the obvious next engineering question.
- "295 KB" is the fp16 payload of the router's parameters. The checkpoint on disk is
  1.78 MB because it carries optimizer-free fp32 weights plus module buffers.
- The 150-memo sweep uses one seed per router and one document cache per memo. The
  late cartridge's 73/150 is the same router `cx_real.py` saved; it is not retrained
  here.
- One machine, one checkpoint (`c1899de2`). The absolute margins are not portable;
  the bit-exactness is a property of the arithmetic and should be.

## 9. Next

1. **CUDA graphs vs hook swaps.** Padding the mask to a fixed shape and swapping the
   router weights instead of hooks would make the 43 µs swap capturable; that is the
   only step between this ledger and a real server.
2. **A per-question cartridge selector.** The demo hard-codes which cartridge to use.
   A router that reads the question and picks mid/late/none is the missing piece, and
   Part 22's omnibus attempt is evidence about how hard that is.
3. **Measure the 8-token tail policy end to end**: with `n−8` locked, a second
   document question reuses the head but must recompute the tail — the cache hit rate
   is 94 % of tokens, and the latency model should be stated in those terms.
