#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
export MTRC_IPT_PROFILE="${MTRC_IPT_PROFILE:-server}"
export MTRC_IPT_PROJECT_ROOT="${MTRC_IPT_PROJECT_ROOT:-${PROJECT_ROOT}}"

if [[ "$(git -C "${PROJECT_ROOT}" branch --show-current)" != "ipt-supplementary-experiments" ]]; then
    echo "Expected branch ipt-supplementary-experiments in ${PROJECT_ROOT}" >&2
    exit 2
fi

git -C "${PROJECT_ROOT}" submodule update --init --recursive
python3 -m venv "${PROJECT_ROOT}/.venv"
# shellcheck disable=SC1091
source "${PROJECT_ROOT}/.venv/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r "${PROJECT_ROOT}/ipt_experiments/requirements-base.txt"
python -m pip install -r "${PROJECT_ROOT}/ipt_experiments/requirements-video.txt"

# MMEditing's pinned model imports mmcv-full 1.x operators; openmim selects the
# wheel matching the installed PyTorch/CUDA when one is available.
mim install "mmcv-full>=1.3.13,<2.0.0"

# EDVR's BasicSR implementation needs the repository's CUDA deformable-conv op.
BASICSR_EXT=True python -m pip install -e "${PROJECT_ROOT}/third_party/basicsr"
python -m pip install -e "${PROJECT_ROOT}/third_party/basicvsrpp" --no-deps

echo "Environment ready: ${PROJECT_ROOT}/.venv"
echo "Active profile: ${MTRC_IPT_PROFILE}"
