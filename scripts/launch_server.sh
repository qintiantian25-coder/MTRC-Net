#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
export MTRC_IPT_PROFILE="${MTRC_IPT_PROFILE:-server}"
export MTRC_IPT_PROJECT_ROOT="${MTRC_IPT_PROJECT_ROOT:-${PROJECT_ROOT}}"

if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux is required; install it before launching long-running training." >&2
    exit 2
fi
if tmux has-session -t mtrc-ipt-supplementary 2>/dev/null; then
    echo "tmux session mtrc-ipt-supplementary already exists; inspect it before relaunching." >&2
    exit 2
fi

tmux new-session -d -s mtrc-ipt-supplementary \
    "cd '${PROJECT_ROOT}' && export MTRC_IPT_PROFILE='${MTRC_IPT_PROFILE}' MTRC_IPT_PROJECT_ROOT='${MTRC_IPT_PROJECT_ROOT}' && source .venv/bin/activate && python -m ipt_experiments.cli launch --strict"
echo "Training scheduler started in tmux session mtrc-ipt-supplementary."
echo "Attach with: tmux attach -t mtrc-ipt-supplementary"
