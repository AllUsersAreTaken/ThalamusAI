#!/usr/bin/env bash
# Part 19: the mutually exclusive two-band switch arm, same protocol as Part 18.
#
#   3 seeds x 2400 steps, tasks alternating every step, identical data order,
#   identical KL anchor, identical eval split.  ~8 min per seed on this 4060.
#
# Run from the repo root:   bash scripts/run_cx_switch_sweep.sh
# Progress:  tail -f logs/cx_switch_sweep.log
# Summary (sqlite3 is not on PATH here):
#   .venv/Scripts/python.exe -c "import sqlite3;c=sqlite3.connect('results/connectome/qwen3-0.6b.db');
#     print(c.execute(\"select arm,seed,task,em,ppl from real where arm='switch' order by seed,task\").fetchall())"
#
# One machine, one GPU.  Do not compare these numbers to any other hardware.

set -u
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PY:-.venv/Scripts/python.exe}"
STEPS="${STEPS:-2400}"
LOG=logs/cx_switch_sweep.log

echo "=== cx_switch sweep $(date -Iseconds) steps=$STEPS ===" | tee -a "$LOG"

for seed in 0 1 2; do
  echo "--- switch seed $seed $(date +%H:%M:%S)" | tee -a "$LOG"
  PYTHONIOENCODING=utf-8 PYTHONPATH=harness "$PY" -u harness/cx_real.py \
    --arm switch --seed "$seed" --steps "$STEPS" --fresh 2>&1 \
    | grep -E "^\[real\]|^\[real/" | tee -a "$LOG"
done

echo "=== done $(date -Iseconds) ===" | tee -a "$LOG"
