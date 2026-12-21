#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MTRC_IPT_PROFILE=server PYTHONDONTWRITEBYTECODE=1
source .venv-ipt/bin/activate
session="${IPT_SESSION:-mtrc-ipt-supplementary}"
logs="${MTRC_IPT_RESULTS_ROOT:-/root/Qtt/MTRC-IPT-Results}/logs"
mkdir -p "$logs"
log="$logs/scheduler-$(date +%Y%m%d-%H%M%S)-$$.log"
# Pass overrides explicitly even if the tmux server predates this shell.
overrides=()
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    overrides+=("CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
fi
for key in ${!MTRC_IPT_@}; do overrides+=("$key=${!key}"); done
printf -v command '%q ' env "${overrides[@]}" "$PWD/.venv-ipt/bin/python" -Bu -m ipt_experiments.cli launch "$@"
printf -v logfile '%q' "$log"
tmux new-session -d -s "$session" -c "$PWD" "$command >> $logfile 2>&1"
printf 'Scheduler session %s\nLog %s\n' "$session" "$log"
