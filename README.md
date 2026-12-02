# ThalamusAI — reproduction package

Atlas, scripts and data for **Where the answer is read: a causal atlas of
Qwen3-0.6B, and what it does and does not buy** (Max Shotbolt, University of
Miami).

The paper itself is not stored here. This repository holds only what is needed to
check its numbers: the SQLite atlas, one script per experiment, and the benchmark
slices those scripts read.

## What is here

| path | what it is |
|---|---|
| `results/connectome/qwen3-0.6b.db` | the atlas: 214 tables, one per claim, 87 MB |
| `harness/` | one script per experiment (map below) plus the two figure scripts |
| `data/_real/` | ARC-Challenge, SQuAD v2 and GSM8K slices, 300 rows each, from the HF datasets-server |
| `scripts/` | the two overnight sweep wrappers for the real-benchmark arms |

## Which script produces what

| result | script |
|---|---|
| static weight-space atlas (no forward passes) | `cx_static.py` |
| exhaustive 448-head causal atlas | `cx_heads.py` |
| the 86,016-neuron SwiGLU map | `cx_neurons.py` |
| knockout / gain / sink surgery on the mapped atlas | `cx_surgery.py` |
| the L0 -> value-token bridge, by path patching | `cx_pathpatch.py` |
| Plato's Key inside one model | `cx_key.py` |
| twelve length-aligned counterfactual families | `cx_pairs12.py` |
| the 12-family spatiotemporal connectome | `cx_atlas12.py` |
| the RAG kill-gate memos | `cx_rag.py` |
| three training-free surgeries on the late knobs | `cx_surg0.py` |
| circuit-targeted fine-tuning against matched controls | `cx_surgft.py` |
| the per-token head-gain router and its controls | `cx_thal.py` |
| Stage 2: key-tapped, length-controlled router | `cx_thal2.py` |
| two exclusive band routers with one per-prompt switch | `cx_switch.py` |
| late attention under query-only gating | `cx_attnq.py` |
| unseen prompt formats against the LoRA | `cx_ood.py` |
| one router, two skills | `cx_multi.py` |
| ARC / SQuAD / GSM8K multi-task arms | `cx_real.py`, `scripts/run_cx_real_sweep.sh` |
| live token-by-token gating during decode | `cx_live.py`, `scripts/run_cx_switch_sweep.sh` |
| paired statistics for the live decode | `analyze_live.py` |
| is the loop collapse gain feedback or the weights | `analyze_gate1.py` |
| query-only gating: mask, retrain, span/dose | `cx_prefill.py`, `cx_ladderq.py`, `cx_spanq.py` |
| locked-cache cartridge serving | `cx_cartridge.py` |
| one cartridge that extracts, respects updates, abstains | `cx_ground.py` |
| the two figures | `cx_paper_figs.py` |

Shared plumbing imported by the above: `cx_common.py`, `cx_suite.py`, `cx_rag.py`
(memo generator), and `cx_mlp_gate.py` / `cx_mlp_probe.py`, which `cx_ground.py`
imports for the MLP-side gate and its KV-layer list.

## Reproducing the figures

```
python harness/cx_paper_figs.py --out figures
```

Reads the atlas, writes the paper's two figures and `paper1_figs.json`, and exits
non-zero if any plotted value disagrees with the paper's text. The one value the
atlas does not store — the 400-step rung-2 intermediate of the gain ladder — is
reported as a gap and left unplotted.

## Requirements

Python 3 with `torch`, `transformers`, `numpy`, `scipy` and `matplotlib`, plus a
frozen checkpoint of `Qwen/Qwen3-0.6B` (snapshot `c1899de2...`) and, to re-run
training, an RTX 4060 (8 GB). The experiment scripts take positional arguments;
`scripts/*.sh` show the full invocations for the two sweeps.

## Provenance

Every number was measured on one machine — an RTX 4060 (8 GB, WDDM, 115 W) —
against that single frozen checkpoint. Nothing here extrapolates off it. Run
records (commands, seed budgets, wall times) are kept in the research repository,
not here.

## Licence

`harness/` and `scripts/` are MIT-licensed (`LICENSE`, `NOTICE`). The atlas and
the data slices are the author's.
