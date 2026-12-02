# ThalamusAI — artifacts for a causal atlas of Qwen3-0.6B

Paper and artifacts for **Where the answer is read: a causal atlas of Qwen3-0.6B,
and what it does and does not buy** (Max Shotbolt, University of Miami).

## What is here

| path | what it is |
|---|---|
| `docs/PAPER_CONNECTOME_2026.md` | the paper source of truth (markdown) |
| `docs/paper1/main.pdf` | the built paper, 17 pages |
| `docs/paper1/main.tex` | generated LaTeX (from the markdown, not hand-edited) |
| `docs/paper1/figs/` | the two figures and the manifest of the values they plot |
| `results/connectome/qwen3-0.6b.db` | the SQLite atlas, 214 tables, one per claim |
| `harness/cx_*.py` | the scripts that produce every number in the paper |
| `harness/analyze_live.py`, `harness/analyze_gate1.py` | the paired statistics and the gate-mode control |
| `docs/CONNECTOME_QWEN3_06B_PART*.md` | run records P1–P22: command, step count, seed budget, wall time, and the log line behind each figure |
| `data/_real/` | the 300-row benchmark slices (ARC-Challenge, SQuAD v2, GSM8K) |

## Rebuilding the paper

```
python harness/cx_paper_figs.py        # the two figures, read from the atlas
python harness/cx_paper_tex.py         # markdown -> docs/paper1/main.tex
cd docs/paper1 && tectonic main.tex    # -> main.pdf
```

`cx_paper_figs.py` verifies every plotted value against the body text and exits
non-zero if the atlas and the prose disagree; the one value the atlas does not
store (the 400-step rung-2 intermediate of the gain ladder) is reported as a gap
and left unplotted, as the figure caption says.

`cx_paper_tex.py` is a small markdown-to-LaTeX converter with hard checks: every
`§N.M` pointer must resolve to a section, every citation must have a bibliography
entry, and the table set must survive the round trip.

Requirements: Python 3 with `numpy`, `torch`, `matplotlib` and `scipy` for the
experiment scripts, and a TeX engine (the PDF here was built with Tectonic).

## Provenance

Every measurement was made on one machine — an RTX 4060 (8 GB, WDDM, 115 W) —
against a single frozen checkpoint of `Qwen/Qwen3-0.6B` (snapshot `c1899de2…`).
Nothing in the paper extrapolates off that machine.

## Licence

Code in `harness/` is MIT-licensed (`LICENSE`, `NOTICE`). The paper text and the
figures are the author's.
