#!/bin/bash
# Sequential formal training driver for Exp16-AUX experiments (persistent tmux).
set -u
ROOT=/root/Qtt/MTRC-IPT-Results/exp16_aux/20261224T161242Z-0027e64
WS=/root/Qtt/MTRC-IPT-Exp16-AUX-0027e64
PY=/root/Qtt/MTRC-IPT-Experiments/.venv-ipt/bin/python
mkdir -p "$ROOT/logs"
for exp in "$@"; do
  run="$ROOT/runs/$exp"
  log="$ROOT/logs/train_${exp}.log"
  exit_file="$ROOT/logs/train_${exp}.exit"
  echo "START $exp $(date -u +%Y-%m-%dT%H:%M:%SZ) run=$run" >> "$ROOT/logs/pipeline.log"
  cd "$WS"
  "$PY" -u scripts/exp16_aux.py train --experiment "$exp" --run "$run" --gpu 0 > "$log" 2>&1
  code=$?
  echo "$code" > "$exit_file"
  echo "EXIT $exp code=$code $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$ROOT/logs/pipeline.log"
  if [ "$code" -ne 0 ]; then
    exit "$code"
  fi
done
echo "PIPELINE_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$ROOT/logs/pipeline.log"
