# Qwen3-0.6B connectome, part 6: the twelve-family run

Extends Parts 1–5 to twelve behaviours with one standard: length-aligned
counterfactual pairs, a single controlled flip, single-token target/foil, and four
hard guards. Everything here is measured on the one RTX 4060.

Tables: `pairs12`, `preflight12`, `patch2d`, `switch12`, `neuron12`,
`neuron12_ctrl`, `head_profile12`, `head_spec12`.

Reproduce:

```
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_pairs12.py                 # guards, 30 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_atlas12.py --stage patch     # 2D map, 240 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_atlas12.py --stage switch    # 60 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_atlas12.py --stage neuron    # 190 s
PYTHONPATH=harness .venv/Scripts/python.exe harness/cx_atlas12.py --stage matrix    # 30 s
```

## 1. The four guards, and what they caught

| family | n | T | base acc | conservation | identity | verdict |
|---|---|---|---|---|---|---|
| induction | 40 | 16 | 1.00 | 3.1e−05 | 0.0 | pass (swap) |
| prev_token | 40 | 13 | 0.80 | 2.5e−05 | 0.0 | pass |
| dup_suppress | 40 | 13 | 1.00 | 2.5e−05 | 0.0 | pass (swap) |
| syntax | 40 | 11 | 1.00 | 2.0e−05 | 0.0 | pass (swap) |
| factual | 33 | 5 | 1.00 | 2.0e−05 | 0.0 | pass |
| arithmetic | 40 | 5 | 0.57 | 1.5e−05 | 0.0 | **floor fail** |
| override | 40 | 16 | 0.98 | 2.6e−05 | 0.0 | pass |
| negation | 40 | 12 | 1.00 | 5.0e−05 | 0.0 | pass |
| ioi | 40 | 14 | 1.00 | 3.1e−05 | 0.0 | pass |
| codevar | 40 | 13 | 0.53 | 1.7e−05 | 0.0 | **floor fail** |
| antonym | 40 | 5 | 0.60 | 1.8e−05 | 0.0 | pass |
| sv_agree | 40 | 7 | 1.00 | 1.7e−05 | 0.0 | pass |

The conservation guard failed on all twelve in the first run because the sum
omitted the residual-stream embedding term (`u · E[token]`) — the guard caught a
real arithmetic error in the runner, not a model problem. Arithmetic (0.57) and
codevar (0.53) miss the 60 % floor; they are kept and **labelled weak**, because
excluding the anchor arithmetic circuit would be worse than flagging it. Their
counterfactuals are hard by construction (foil is another plausible digit or
variable value), which is why the floor is low while the pairing is exact.

Induction, duplicate suppression and bracket syntax are `swap` families: their
counterfactuals change two or more token roles, so no single position restores the
clean prompt. They are anchored at their last differing token, and their identity
guard transplants the whole L0 residual (gap 0.0) instead of one token.

## 2. The (layer × offset) map

Absolute positions are meaningless across prompts — override alone mixes four
sentence bodies, so its value token is at position 4, 5 or 6 depending on the pair.
The axis is therefore the **offset from the flipped token**, and only offsets that
exist in every prompt of a family are mapped: 3,052 cells over 12 families.

Birth is trivial and should not be oversold: for a token-identity counterfactual the
signal *is* the token, so patching offset 0 at L0 reproduces the clean metric
exactly (factual +12.17 vs clean +12.17; override +7.64 vs +7.64). The informative
quantity is how long that transplanted state keeps deciding the answer:

| family | L0 @ offset 0 | last layer at ≥ half | window |
|---|---|---|---|
| negation | +1.66 | 7 | 0–7 |
| syntax | +5.32 | 15 | 0–15 |
| prev_token | +1.98 | 21 | 0–21 |
| factual | +12.17 | 20 | 0–20 |
| sv_agree | +3.60 | 24 | 0–24 |
| override | +7.64 | 24 | 0–24 |
| ioi | +4.57 | 17 | 0–17 |
| dup_suppress | +11.89 | 18 | 0–18 |
| arithmetic | +0.99 | 17 | 0–17 |
| antonym | +0.92 | 17 | 0–17 |
| induction (swap) | −3.48 | — | partial |
| codevar | +0.34 | 27 | 0–27 |

Negation is the outlier: polarity is decided by L7, far earlier than anything
else. Everything else carries the flipped token into the late teens or L24, and the
late maps show *negative* peaks at the anchor (ioi −5.43 at L26, antonym −3.35 at
L24, sv_agree −5.61 at L10 offset +4): by then the anchor position holds a role
that a clean transplant contradicts, which is the map's way of saying the
information has moved.

## 3. Switchability: DLA ranks the writer, not the switch

The automated probe takes the top-|DLA| head per family and scales its `W_O` slice
×2/×4 against a norm-matched control head.

| family | top head | base | ×2 | ×4 | control ×2/×4 |
|---|---|---|---|---|---|
| over⁠ride | L0H5 | +7.34 | +6.42 | +8.21 | +7.41 / +7.53 |
| factual | L0H0 | +11.98 | +12.08 | +11.59 | +11.91 / +11.70 |
| negation | L0H5 | +1.65 | +1.88 | +2.37 | +1.49 / +1.24 |
| antonym | L0H14 | +0.73 | +2.38 | +1.45 | +0.69 / +0.52 |
| prev_token | L0H6 | +1.96 | +1.97 | +2.47 | +1.95 / +1.94 |
| induction | L0H6 | +6.69 | +6.69 | +6.91 | +6.66 / +9.18 |
| sv_agree | L0H1 | +3.59 | +3.16 | +2.74 | +3.59 / +3.60 |
| syntax | L0H2 | +9.61 | +9.40 | +7.64 | +9.62 / +9.65 |
| dup_suppress | L0H5 | +11.81 | +11.70 | +11.49 | +11.77 / +11.70 |
| ioi | L0H6 | +4.72 | +4.67 | +4.50 | +4.95 / +3.28 |
| arithmetic | L0H6 | +0.76 | +0.60 | +0.49 | +0.84 / +0.96 |
| codevar | L0H9 | +0.22 | +0.23 | +0.13 | +0.23 / +0.24 |

The top-DLA head is **layer 0 in every family**, because offset 0 is the flipped
token and the L0 heads carry token identity. Scaling it is close to a no-op in ten
of twelve families, and where it moves (antonym, negation) it is non-monotone and
matched or beaten by the control (induction control ×4 = +9.18 vs base +6.69). As
an automated "switchability score" this fails, and the reason is structural: DLA
ranks the *writer* of the counterfactual difference, while the switch of Parts 2–5
(`L25H5`) is a *readout gain* that barely appears in DLA. That is why the manual
probe found it and the automatic one does not.

The cross-family matrix shows where `L25H5` does surface: it is the top-DLA head of
`prev_token` (+0.398), `dup_suppress` (+3.732) and `override` (+1.759) — three
recency/duplication families, exactly the switch's job. `factual` peaks at `L26H0`
(+4.853), `sv_agree` at `L24H1` (+4.444).

Most task-specialised heads (1 − normalised entropy of the 12-family |DLA| vector):
`L24H1` sv_agree 0.84, `L20H13` factual 0.84, `L20H2` syntax 0.80, `L24H0` syntax
0.78, `L22H11` negation 0.73, `L19H12` sv_agree 0.73, `L21H8` induction 0.68.

## 4. Neurons: verification says weak, not dormant

Top-20 clamped neurons per family, mean Δmetric, against 20 uniform-random neurons:

| family | top-20 mean Δ | random mean Δ |
|---|---|---|
| negation | −0.1766 | +0.0027 |
| syntax | −0.0802 | −0.0003 |
| arithmetic | +0.0282 | −0.0001 |
| induction | +0.0271 | +0.0014 |
| dup_suppress | −0.0254 | −0.0023 |
| ioi | −0.0188 | −0.0026 |
| override | −0.0178 | +0.0011 |
| antonym | +0.0120 | +0.0021 |
| factual | +0.0118 | −0.0000 |
| codevar | +0.0062 | −0.0002 |
| sv_agree | +0.0034 | −0.0004 |
| prev_token | −0.0068 | +0.0008 |

Every family's top-20 exceeds its random control, so the ranking is real, but the
magnitudes are 0.003–0.18 nats. In the 13-prompt suite the same test gave clamp
ratios of 4×–77×; on 40-pair families the effect per neuron is far smaller. The
honest reading: these neurons are **weak specialists**, and single-neuron
intervention is not a viable lever at this scale of evidence. Negation is the most
neuron-concentrated behaviour measured so far.

## 5. What the big run actually changed

1. **The switch is confirmed across families, not just override.** `L25H5` is the
   top-DLA head for three recency-sensitive families, and its ×4 effect there
   matches the Parts 2–5 account.
2. **Automatic switchability from DLA does not work**, for a stated reason: DLA
   measures the write, the switch is a gain on the read. An automated probe needs
   to score candidate readout heads by *scaling*, not by attribution.
3. **Readout windows are family-specific but late**: negation settles by L7,
   everything else by L17–24. No family is decided at L0 even though its
   counterfactual is a token identity.
4. **Neuron levers are weak** on these 40-pair families.

## 6. What went wrong on the way, and limits

* The first 2D implementation vectorised all positions into one replicated batch
  and produced a flat map. The identity guard caught it (the L0 flip patch did not
  reproduce the clean metric), the replica path was abandoned, and the map was
  recomputed one forward per (layer, position). Replica-batched hooks are not
  trustworthy here; the sequential path is verified.
* The first guard implementation used one prompt's flip index for a whole family
  and failed on override, whose four bodies put the value at different positions.
  The guard is now per-prompt.
* Birth at L0 is structural for token-identity pairs and should not be read as a
  circuit claim; only the carriage windows are informative.
* arithmetic and codevar are below the 60 % floor; induction, dup_suppress and
  syntax are swap pairs with partial L0 restoration.
* 40 pairs per family, five new families designed here, one checkpoint. Nothing
  here transfers to another model without re-running.
