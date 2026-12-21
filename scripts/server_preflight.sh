#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv-ipt/bin/activate
export MTRC_IPT_PROFILE=server PYTHONDONTWRITEBYTECODE=1
git status --short --branch
git rev-parse HEAD
git submodule status --recursive
nvidia-smi
df -h .
python -m pip check
python -m ipt_experiments.cli dry-run
python -m ipt_experiments.cli smoke --gpu "${IPT_GPU:-cuda:0}"
python -m ipt_experiments.cli dry-run --strict
for target in general Q06 Q12 Q18 Q30; do
    python -m ipt_experiments.cli manifest --target "$target"
done
if [[ -n "${MTRC_IPT_REAL_IR_ROOT:-}" ]]; then
    python -m ipt_experiments.cli manifest --target real_ir
fi
