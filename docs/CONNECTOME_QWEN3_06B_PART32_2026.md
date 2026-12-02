# Part 32 — the atlas's error bar: the published fold is a symbol split at every depth

Status: measured, frozen `Qwen3-0.6B`, one RTX 4060, no weights touched, no training.
Harness: `harness/cx_cover.py` (`--stage map --pool bind|cmp`). Logs:
`logs/cx_cover_bind_s0_n100.log`, `logs/cx_cover_cmp_s0_n200.log` and the matching
`.json`. Rows: `cover_depth`, `cover_sym`, `cover_curve` in
`results/connectome/qwen3-0.6b.db` (54 / 108 / 84 rows).

Part 31 found that the even/odd pair fold is not an item split for binding: the
pair index sets the query symbol (`q = syms[i % 4]`), so even pairs ask only
about `p`/`r` and odd pairs only about `q`/`s`. It re-priced the 4-shot cell at
depths 8–16 and left two instructions: re-price the 0-shot table
(`cmp_exit`, the table Parts 25–30 quote) under random pair-halves, and turn
"cover the deployment's symbols" into a number. This part does both, at every
one of the 27 depths, with the comparison cell as the control.

> The 0-shot binding exit table is a symbol split at **every depth**. Re-fitted
> on random pair-halves it reads **0.963 ± 0.019 at depth 6** where the
> published column says 0.725, and **0.979 ± 0.013 at depth 8** where it says
> 0.905; 11 of the 27 depths are understated by more than 10 pp (mean bias
> −8.9 pp, worst −23.8 pp at depth 6). The parity column is a *strict
> reproduction* of the published probe (difference **0.000** at all 27 depths),
> so this is the same estimator read through the same fold, not a different
> measurement. The **comparison cell is the control**: parity and random folds
> agree to within 1.3 pp there (mean bias −0.000), and the whole 1.000 plateau
> sits at both, so the confound belongs to the binding template and not to the
> split itself.
>
> Coverage is nearly free once the state is late: a 0-shot binding head fitted
> on **3 of the 4 query symbols** reads the held-out one at **1.000 ± 0.000**
> from depth 18 and 0.990 ± 0.012 at depth 17, while at depth 6 it reads
> 0.795 ± 0.20 — the read is symbol-general only from L17–L18, the same layers
> Part 27 localised. The one-threshold scalar, fitted the same way, reads
> 0.907 ± 0.088 (1 symbol) → 0.943 ± 0.038 (2) → **0.945 ± 0.050** (3), so
> covering symbols costs the scalar 3.8 pp and the head 19.7 pp at depth 6.
>
> Consequence for a per-template patch: the earliest exit that reads better
> than the model's own final decision is **depth 6, not depth 16**. At depth 6
> all ten random halves read above the model's 0.905 (min 0.94), for +5.8 pp at
> 21% of the depth. The published table implied depth 16–18 because its fold
> was reading two symbols into two other symbols.

## 1. Method

**Pools.** Binding 0-shot, 200 mirrored pairs (400 items), `T.build`
construction as in every earlier part; the comparison cell (`e_gt`, 0-shot,
200 pairs) is the control. Part 31 already covers the 4-shot cell at depths
8–16, so 0-shot is the table re-priced here.

**The fold.** The pair index sets the query symbol: `q = syms[i % 4]`, so even
pairs ask about `p`/`r` (100 items) and odd pairs about `q`/`s` (100 items).
Each symbol carries 50 items. Both folds are gold-balanced and equally hard for
the model, which is why the bias does not show up in base or oracle.

**Estimator, unchanged.** Closed-form ridge on the final-normed read-position
state, relative penalty `1.0 × fitted items` — Part 30's own rule. That rule
matters: with the parity column computed exactly this way the reproduction is
`max |parity − published| = 0.000` over all 27 depths, so the correction below
is fold-only.

**Random halves.** 5 random permutations of the 100 pair indices, both
directions each (10 fitted/tested splits per depth, 100 pairs fitted and 100
tested). The per-depth sd across those 10 fits is quoted, so a bias smaller
than the noise is not claimed.

**Dual solve (a compute change, not a measurement change).** With 1,024
features and ~100–150 fitted pairs the primal ridge solve is a 1,024 × 1,024
system at 652 ms per fit on this machine — 27 depths × 10 fits × 2 pools does
not fit in one command. The sample-space form
`w = Zᵀ(ZZᵀ + lam I)⁻¹ s` gives identical predictions (max difference
1.6e-05 over the whole 400-item pool, logged at the first depth of each run).
The measurement is the same estimator; only the linear algebra changed.

**Coverage.** Fit on a `k`-symbol subset of `{p,q,r,s}`, test on its
complement, for every subset of that size: 4, 6, 4 splits for k = 1, 2, 3.
`k = 3` is "the deployment uses a symbol the fit never saw" (50 test items);
`k = 2` is the honest half (100 test items). The scalar is the one Yes-No
threshold fitted on the same train items.

**Fold-free anchors.** Base 0.905 (margin > 0) and oracle 0.960 (best threshold
on the item set, optimistic) do not use any fold and are unchanged by this part.

## 2. The corrected table, 0-shot binding

`published` is `cmp_exit.probe` (pool `bind`, shots 0); `parity` is this
harness re-fitting the same fold with the same rule; `random` is 10 random
pair-halves, mean ± sd. Bias = parity − random.

| depth | published | parity | random halves | bias |
|---|---|---|---|---|
| 1 | 0.525 | 0.525 | 0.510 ± 0.039 | +0.015 |
| 2 | 0.555 | 0.555 | 0.508 ± 0.034 | +0.047 |
| 3 | 0.490 | 0.490 | 0.506 ± 0.028 | −0.016 |
| 4 | 0.695 | 0.695 | **0.906 ± 0.026** | −0.211 |
| 5 | 0.780 | 0.780 | 0.946 ± 0.023 | −0.166 |
| 6 | 0.725 | 0.725 | **0.963 ± 0.019** | **−0.238** |
| 7 | 0.800 | 0.800 | 0.959 ± 0.020 | −0.159 |
| 8 | 0.905 | 0.905 | **0.979 ± 0.013** | −0.074 |
| 9 | 0.850 | 0.850 | 0.979 ± 0.012 | −0.129 |
| 10 | 0.840 | 0.840 | 0.981 ± 0.014 | −0.141 |
| 11 | 0.850 | 0.850 | 0.971 ± 0.015 | −0.121 |
| 12 | 0.845 | 0.845 | 0.966 ± 0.022 | −0.121 |
| 13 | 0.785 | 0.785 | 0.977 ± 0.018 | −0.192 |
| 14 | 0.745 | 0.745 | 0.976 ± 0.018 | −0.231 |
| 15 | 0.805 | 0.805 | 0.979 ± 0.014 | −0.174 |
| 16 | 0.925 | 0.925 | 0.996 ± 0.005 | −0.071 |
| 17 | 0.960 | 0.960 | 0.995 ± 0.007 | −0.035 |
| 18 | 0.980 | 0.980 | 0.997 ± 0.007 | −0.017 |
| 19 | 0.960 | 0.960 | 0.995 ± 0.007 | −0.035 |
| 20 | 0.970 | 0.970 | 0.995 ± 0.007 | −0.025 |
| 21 | 0.985 | 0.985 | 0.995 ± 0.007 | −0.010 |
| 22 | 0.990 | 0.990 | 0.996 ± 0.005 | −0.006 |
| 23 | 0.985 | 0.985 | 0.996 ± 0.005 | −0.011 |
| 24 | 0.985 | 0.985 | 0.996 ± 0.005 | −0.011 |
| 25 | 0.900 | 0.900 | 0.995 ± 0.005 | −0.095 |
| 26 | 0.915 | 0.915 | 0.994 ± 0.005 | −0.079 |
| 27 | 0.900 | 0.900 | 0.994 ± 0.005 | −0.094 |

Three regimes are visible, and only the middle one is a correction:

* **Depths 1–3.** The read of the state entering layers 1–3 is at chance on
  both protocols (0.49–0.56 either way); the ±1.5–4.7 pp "bias" there is noise
  at chance and means nothing.
* **Depths 4–15.** The bias is −7.4 to −23.8 pp. This is the region Part 30
  described as "no verdict yet": it is in fact a near-ceiling fitted read
  (0.906 at depth 4, 0.96–0.98 from depth 5) that the symbol split hides.
  Eleven of these twelve depths are understated by more than 10 pp.
* **Depths 16–27.** Bias is −0.6 to −7.1 pp: the read is near 0.99 on both
  protocols, so there is little room for a gap. The published plateau is real;
  it is just not where the verdict first appears.

**The same correction applies to `cmp_xfer.binding_own`** (Part 30's
within-binding 2-fold, quoted in Parts 28–29 as the upper bound). It uses the
same pair-index parity, so its 0-shot rows at depths 16–19 (0.925 / 0.960 /
0.980 / 0.960) re-price to **0.996 / 0.995 / 0.997 / 0.995**.

## 3. Per-symbol map (fit on the other three, test the held-out symbol)

50 items per held-out symbol, so each cell is ±7 pp at 95% confidence. Cells
are the held-out symbol's accuracy.

| depth | p | q | r | s |
|---|---|---|---|---|
| 2 | 0.52 | 0.46 | 0.62 | 0.58 |
| 4 | 0.60 | 0.50 | 0.96 | 0.58 |
| 6 | 0.50 | **0.94** | **0.90** | **0.84** |
| 8 | **1.00** | 0.98 | 0.94 | 0.72 |
| 10 | 0.70 | 0.62 | 0.94 | 0.84 |
| 12 | 0.94 | 0.54 | 0.84 | 0.68 |
| 14 | 1.00 | 0.86 | 0.88 | 0.66 |
| 16 | 1.00 | 0.98 | 0.98 | 1.00 |
| 18 | 1.00 | 1.00 | 1.00 | 1.00 |
| 21 | 1.00 | 0.98 | 0.96 | 1.00 |
| 24 | 1.00 | 0.98 | 0.92 | 1.00 |
| 27 | 1.00 | 0.98 | 0.50 | 1.00 |

Bold = p < 0.05 against chance on that cell (depth 6: q 3.7e-11, r 4.2e-09,
s 1.2e-06; depth 8: p 1e-15, q 1e-09). The full 4 × 27 grid is in `cover_sym`.

What the map shows is not "one symbol is special" but that **the read is
symbol-subspace-specific in the middle of the stack and symbol-general at the
end**. At depths 4–14 a direction fitted on three symbols routinely fails on
the fourth (0.50–0.62 on `q` at depths 4/10/12, on `p` at depth 6, on `s` at
depths 8/12/14), while at depths 16–27 it reads all four at 0.92–1.00. A
single direction that covers the whole symbol set exists only late — and that
is exactly what Part 27's L17/L18 localization found from the other side.

The model's own margin is *not* symbol-blind either: its accuracy on `s` items
is 1.000 at depths 6–12 while its accuracy on `q` items is 0.800, so the
per-symbol splits of Part 31 inherit a real per-symbol difficulty difference
as well as the fit's symbol gap. Both are reported here rather than merged.

## 4. Coverage curve

Fit on `k` of 4 query symbols, test on the rest (4 / 6 / 4 splits for k = 1, 2,
3); mean ± sd across splits.

| depth | head k=3 | head k=2 | head k=1 | scalar k=3 |
|---|---|---|---|---|
| 2 | 0.545 ± 0.07 | 0.535 ± 0.02 | 0.530 ± 0.03 | 0.945 ± 0.05 |
| 4 | 0.660 ± 0.20 | 0.688 ± 0.12 | 0.570 ± 0.06 | 0.945 |
| 6 | 0.795 ± 0.20 | 0.728 ± 0.09 | 0.598 ± 0.12 | 0.945 |
| 8 | 0.910 ± 0.13 | 0.772 ± 0.14 | 0.630 ± 0.14 | 0.945 |
| 10 | 0.775 ± 0.14 | 0.740 ± 0.13 | 0.648 ± 0.18 | 0.945 |
| 12 | 0.750 ± 0.18 | 0.723 ± 0.11 | 0.622 ± 0.17 | 0.945 |
| 14 | 0.850 ± 0.14 | 0.768 ± 0.14 | 0.493 ± 0.01 | 0.945 |
| 16 | 0.990 ± 0.01 | 0.945 ± 0.07 | 0.542 ± 0.07 | 0.945 |
| 17 | **0.990 ± 0.012** | 0.970 ± 0.04 | 0.505 ± 0.02 | 0.945 |
| 18 | **1.000 ± 0.000** | 0.975 ± 0.02 | 0.583 ± 0.14 | 0.945 |
| 21 | 0.985 ± 0.02 | 0.930 ± 0.10 | 0.610 ± 0.21 | 0.945 |
| 24 | 0.975 ± 0.04 | 0.928 ± 0.10 | 0.595 ± 0.19 | 0.945 |
| 27 | 0.870 ± 0.25 | 0.847 ± 0.16 | 0.613 ± 0.22 | 0.945 |

(The scalar row is depth-free — a threshold has no depth — so it is stored once,
at depth 0, and repeated here only for comparison.)

Reading it:

* **k = 3 at depth 18 is 1.000 with zero spread**: all four one-symbol hold-outs
  read perfectly. Above L17–L18 a deployment may use a symbol the fit never
  saw, at no cost. At depth 17 it is 0.990 ± 0.012, i.e. one of the four
  hold-outs slips.
* **k = 2 is the honest half of the symbol set and it is 0.975 ± 0.023 at
  depth 18**: fitting on two symbols and reading two others costs 2.5 pp from
  that point.
* **k = 1 is never usable**: 0.49–0.67 at every depth, i.e. a read fitted on a
  single symbol does not transfer to the other three at all. Do not quote a
  "one symbol is enough" number; the curve is flat-to-noise there.
* **The scalar is symbol-covering by construction**: 0.907 → 0.943 → 0.945 from
  k = 1 to 3. Its coverage is nearly free (3.8 pp from one to three symbols),
  and its ceiling of 0.945 is 4.0 pp *over* base 0.905 but 5.5 pp under the
  head's 1.000. So "cover the symbols with a threshold" is cheap and caps out
  at 0.945; "cover them with a head" is expensive below L16 and exact at L18.

## 5. What this changes for a patch

The Part 31 framing is a per-template deployment patch: pay 100 labelled pairs
once for a fixed prompt template, then read every item with the head instead of
`lm_head` + 28 layers. The corrected table moves the *earliest honest exit*:

| exit | published table | corrected (random halves) |
|---|---|---|
| depth 4 | 0.695 | 0.906 ± 0.026 (all 10 halves ≥ 0.88) |
| depth 6 | 0.725 | 0.963 ± 0.019 (all 10 halves ≥ 0.94, +5.8 pp over the model) |
| depth 8 | 0.905 | 0.979 ± 0.013 (3.71× decode speedup from Part 31) |
| depth 18 | 0.980 | 0.997, and symbol-general (k=3 coverage 1.000) |

So a deployment that must beat the model should cut at **depth 6–8**, not at
depth 16–18, and a deployment that must generalise to unseen symbols should cut
at **depth 18**. Those are different patches with different prices, and the
published table could not distinguish them because both of its columns were
symbol-split.

## 6. Not checked

The 4-shot table at the depths Part 31 did not run (it measured 8–16 only);
random halves on the other cells (equality, deduction, opinion) — its pair
index does not set the query symbol there, but that is an argument, and only
the comparison cell's control was measured here; per-symbol cells are 50 items
(±7 pp) and the `r`/`s` dip at depths 24–27 (r 0.50 at depth 27 while
p/q/s are 1.00, reproducible under both penalty rules) is **observed but
unexplained** — it is not evidence that `r` is special; a 27-point depth curve
with 5 random halves per point (sd of the mean ≈ 0.45 × sd, so 1–2 pp
differences at depths 16–27 are inside the noise, while the 10–24 pp mid-stack
biases are not); a per-depth inner CV for the ridge (fixed penalty, as in every
earlier part); the wrapper's decode timing (Part 31 measured depth 8 at 6.60
ms/token; nothing here re-times it); one prompt template, one checkpoint, one
card; and the coverage curve's k = 1 as anything but noise.

## 7. What to run next

1. **4-shot** binding exit at all 27 depths under random halves, so the same
   correction exists for the other shot count.
2. **Decode-shaped price for the comparison cell** and **B > 1** (Part 31's
   second open item): the comparison cell's depth-6 exit was measured only in
   prefill, and at B > 1 the layer read returns toward the bandwidth-bound
   regime of Part 30.
3. **Compose the scalar and the head on one held-out pool**, in both orders,
   to price the wrapper as one piece (Part 31's third open item).
4. **Explain the `r` dip** at depths 25–27: a per-symbol × per-position probe
   at those three depths would separate "the read rotated away from `r`" from
   "`r`'s items changed role in the late state".
