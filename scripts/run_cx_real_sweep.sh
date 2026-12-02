#!/usr/bin/env bash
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
