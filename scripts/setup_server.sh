#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(git branch --show-current)" == ipt-supplementary-experiments ]] || exit 2
git submodule update --init --recursive
git submodule status --recursive
if git submodule status --recursive | grep -E '^[-+U]'; then exit 2; fi
nvidia-smi
python_bin="${IPT_PYTHON:-python3.11}"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 11)'
if [[ ! -d .venv-ipt ]]; then "$python_bin" -m venv .venv-ipt; fi
source .venv-ipt/bin/activate
python -c 'import sys; assert sys.version_info[:2] == (3, 11) and sys.prefix != sys.base_prefix'
python -m pip install pip==25.2 setuptools==80.9.0 wheel==0.45.1
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r ipt_experiments/requirements-base.txt
python -m pip install --no-build-isolation -r ipt_experiments/requirements-video.txt
python -m pip check
python -B -c 'import torch, torchvision, mmcv; print(torch.__version__, torchvision.__version__, mmcv.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
