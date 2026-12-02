#!/usr/bin/env bash
# Full real-benchmark sweep for the multi-task thalamus (the overnight run).
#
#   4 arms  x  3 seeds  x  2400 steps, tasks alternating every step (800 each)
#   ~7 min per run on this 4060 -> about 80 min total.
#
# Run from the repo root:   bash scripts/run_cx_real_sweep.sh
# Progress:  tail -f logs/cx_real_sweep.log
# Summary:   sqlite3 results/connectome/qwen3-0.6b.db \
#              "select arm,seed,task,em,ppl from real where split='eval' order by arm,seed,task;"
#
# Everything is measured on this one machine. Do not compare these numbers to
# any other GPU.

set -u
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PY:-.venv/Scripts/python.exe}"
STEPS="${STEPS:-2400}"
LOG=logs/cx_real_sweep.log

echo "=== cx_real sweep $(date -Iseconds) steps=$STEPS ===" | tee -a "$LOG"

for seed in 0 1 2; do
  for arm in mid late full lora; do
    echo "--- $arm seed $seed $(date +%H:%M:%S)" | tee -a "$LOG"
    PYTHONIOENCODING=utf-8 PYTHONPATH=harness "$PY" -u harness/cx_real.py \
      --arm "$arm" --seed "$seed" --steps "$STEPS" --fresh 2>&1 \
      | grep -E "^\[real\]|^\[real/" | tee -a "$LOG"
  done
done

echo "=== done $(date -Iseconds) ===" | tee -a "$LOG"
if command -v sqlite3 >/dev/null 2>&1; then
  sqlite3 results/connectome/qwen3-0.6b.db \
    "select arm,seed,task,round(em,3),round(ppl,4) from real where split='eval' order by arm,seed,task;" \
    | tee -a "$LOG"
else
  echo "(sqlite3 not on PATH; results are in the 'real' table)" | tee -a "$LOG"
fi
