#!/usr/bin/env bash
# Usage: bash scripts/launch_phase4.sh run RUN SMOKE INIT PHYSICAL_GPU
set -euo pipefail
umask 077
cd /root/Qtt/MTRC-IPT-Experiments
[[ $# == 5 ]] || { echo "Expected run|resume|evaluate RUN_ID SMOKE_ID INIT_ID GPU" >&2; exit 2; }
action=$1
run=$2
smoke=$3
init=$4
gpu=$5
[[ $action == run || $action == resume || $action == evaluate ]]
[[ $gpu =~ ^[0-9]+$ ]]
for id in "$run" "$smoke" "$init"; do
    [[ $id =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$ ]] || exit 2
done
results=/root/Qtt/MTRC-IPT-Results/phase4
[[ ! -L "$results" && ! -L "$results/logs" ]]
mkdir -p "$results/logs"
session="exp10-${run//./-}"
if tmux -L ipt-exp10 has-session -t "=$session" 2>/dev/null; then echo "Active session $session" >&2; exit 1; fi
if [[ $action == run && -e "$results/runs/$run" ]]; then echo "Run already exists" >&2; exit 1; fi
log=$(mktemp "$results/logs/$run-$action-XXXXXXXX")
python_bin=${EXP10_PYTHON:-"$PWD/.venv-ipt/bin/python"}
[[ -x "$python_bin" ]]
printf -v command '%q ' "$python_bin" -B -u scripts/phase4.py "$action" --run-id "$run" --smoke-id "$smoke" --init-id "$init" --gpu "$gpu"
tmux -L ipt-exp10 new-session -d -s "$session" -c "$PWD" bash -c "set -o pipefail; $command 2>&1 | tee '$log'; rc=\$?; echo \$rc > '$log.exit'; exit \$rc"
printf 'session=%s log=%s\n' "$session" "$log"
