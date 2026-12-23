#!/usr/bin/env bash
# Run from the pinned experiment checkout, with the package extracted elsewhere.
set -euo pipefail
umask 077
package=$(cd -- "$(dirname -- "$0")" && pwd -P)
project=$PWD
results=/root/Qtt/MTRC-IPT-Results
python_bin=${A_PYTHON:-"$project/.venv-ipt/bin/python"}
[[ -x "$python_bin" ]] || { echo "Set A_PYTHON to the existing IPT interpreter" >&2; exit 2; }
[[ $(git branch --show-current) == ipt-supplementary-experiments ]]
[[ $(git rev-parse HEAD) == 12a4f64521d31a0ffcb909996c9848c2cb12b0c0 ]]
(cd "$package" && sha256sum --check SHA256SUMS)
gpu=0
only=0
options=()
while (($#)); do
    case "$1" in
        --gpu) gpu=$2; shift 2 ;;
        --preflight) only=1; shift ;;
        --data|--e5|--e5-proof) options+=("$1" "$2"); shift 2 ;;
        *) echo "Invalid experiment A flag $1" >&2; exit 2 ;;
    esac
done
[[ $gpu =~ ^[0-9]+$ && -d "$results/runs" && ! -L "$results/psnr_study" ]]
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_THREADING_LAYER=GNU
unset PYTHONPATH PYTHONHOME
mkdir -p "$results/psnr_study"
exec 9>>"$results/psnr_study/.experiment-a.lock"
flock -n 9 || { echo 'Another experiment A session holds the lock.' >&2; exit 1; }
logs=$(mktemp -d "$results/psnr_study/launch-XXXXXXXX")
echo "LOGS $logs"
args=(--results "$results" --gpu "$gpu" "${options[@]}")
CUDA_VISIBLE_DEVICES="" "$python_bin" -B "$package/test_a.py" 2>&1 | tee "$logs/software.log"
CUDA_VISIBLE_DEVICES="" "$python_bin" -B "$package/run.py" --preflight "${args[@]}" 2>&1 | tee "$logs/preflight.log"
check_dir=$(sed -n 's/^PREFLIGHT_OK //p' "$logs/preflight.log")
[[ -f "$check_dir/status.json" && ! -e "$check_dir/FAILED.json" ]]
(cd "$check_dir" && sha256sum --quiet -c SHA256SUMS)
if ((only)); then exit 0; fi
"$python_bin" -B "$package/run.py" "${args[@]}" --checked "$check_dir" 2>&1 | tee "$logs/evaluation.log"
audit=$(sed -n 's/^AUDIT_OK //p' "$logs/evaluation.log")
[[ -f "$audit/status.json" && ! -e "$audit/FAILED.json" ]]
CUDA_VISIBLE_DEVICES="" "$python_bin" -B "$package/verify.py" "$audit" 2>&1 | tee "$logs/verification.log"
archive="$logs/experiment_A_verified.tar.gz"
tar -czf "$archive" -C "$(dirname "$audit")" A -C "$logs" software.log preflight.log evaluation.log verification.log
sha256sum "$archive" | tee "$logs/archive.sha256"
echo "EXPERIMENT_A_VERIFIED $audit/EXPERIMENT_A_AUDIT.md"
echo "RETURN_ARCHIVE $archive"
