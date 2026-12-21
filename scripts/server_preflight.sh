#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
export MTRC_IPT_PROFILE="${MTRC_IPT_PROFILE:-server}"
export MTRC_IPT_PROJECT_ROOT="${MTRC_IPT_PROJECT_ROOT:-${PROJECT_ROOT}}"
# shellcheck disable=SC1091
source "${PROJECT_ROOT}/.venv/bin/activate"

cd "${PROJECT_ROOT}"
git status --short --branch
git rev-parse HEAD
nvidia-smi
df -h "${PROJECT_ROOT}"
python -m ipt_experiments.cli dry-run
python -m ipt_experiments.cli smoke --gpu cuda:0
python -m ipt_experiments.cli dry-run --strict
