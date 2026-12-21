#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
export MTRC_IPT_PROFILE="${MTRC_IPT_PROFILE:-server}"
export MTRC_IPT_PROJECT_ROOT="${MTRC_IPT_PROJECT_ROOT:-${PROJECT_ROOT}}"
# shellcheck disable=SC1091
source "${PROJECT_ROOT}/.venv-ipt/bin/activate"
cd "${PROJECT_ROOT}"

while true; do
    date --iso-8601=seconds
    python -B -m ipt_experiments.cli monitor
    sleep "${MTRC_IPT_MONITOR_SECONDS:-60}"
done
