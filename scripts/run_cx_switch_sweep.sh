#!/usr/bin/env bash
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
