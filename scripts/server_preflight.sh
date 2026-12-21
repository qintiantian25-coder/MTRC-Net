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
python -B - <<'PYTHON'
from ipt_experiments.settings import load_experiment_config
from ipt_experiments.spynet import official_state, SHA256, URL

config = load_experiment_config()
for key in ("exp03_edvr", "exp04_basicvsrpp"):
    print(key, config["experiments"][key])
path = config["experiments"]["exp04_basicvsrpp"]["spynet_pretrained"]
if path:
    state = official_state(path)
    print("SPyNet", URL, SHA256, len(state), "tensors")
else:
    print("SPyNet explicitly configured for random initialization")
PYTHON
python -m ipt_experiments.cli smoke --gpu "${IPT_GPU:-cuda:0}"
python -m ipt_experiments.cli dry-run --strict
for target in general Q06 Q12 Q18 Q30; do
    python -m ipt_experiments.cli manifest --target "$target"
done
if [[ -n "${MTRC_IPT_REAL_IR_ROOT:-}" ]]; then
    python -m ipt_experiments.cli manifest --target real_ir
fi
