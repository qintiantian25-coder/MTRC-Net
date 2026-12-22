# 服务器 Claude 执行任务 · Exp07–09

仅在作者确认已经推送后执行。只操作独立实验分支与新结果目录。正式项目、原校准 TOML、既有权重和历史结果均只读。禁止合并 main、重启第一阶段、自动微调、修改算法、按测试结果调参或继续历史数值追溯。参考 [运行手册](15_SECOND_PHASE_SERVER_RUNBOOK.md)。

## 1　版本和外部配置

在持久 tmux 终端中运行 Bash。先从交付记录设置 `EXPECTED_HEAD`，从第一阶段校准记录设置 `BASE`（外部 TOML 绝对路径）、`STAGE1_SHA256`、`RUN05` 和 `RUN06`。保留现有服务器路径覆盖，包括 SPyNet 和 DCN 后端。不可把待测文件的实测哈希当作预期值。没有可信来源时记录阻塞，勿推测。

```bash
set -euo pipefail
cd /root/Qtt/MTRC-IPT-Experiments
test "$(git branch --show-current)" = ipt-supplementary-experiments
test -z "$(git status --porcelain)"
git remote get-url origin
test -n "$EXPECTED_HEAD"
test -f "$BASE"
test -n "$STAGE1_SHA256"
test -n "$RUN05"
test -n "$RUN06"
git fetch origin ipt-supplementary-experiments
test "$(git rev-parse FETCH_HEAD)" = "$EXPECTED_HEAD"
git merge --ff-only FETCH_HEAD
test "$(git rev-parse HEAD)" = "$EXPECTED_HEAD"
git submodule sync --recursive
git submodule update --init --recursive
git submodule status --recursive
test -z "$(git submodule status --recursive | grep -E '^[-+U]' || true)"
test -z "$(git status --porcelain)"

source .venv-ipt/bin/activate
export PYTHONDONTWRITEBYTECODE=1 MKL_THREADING_LAYER=GNU
export MTRC_IPT_PROFILE=server MTRC_IPT_PROJECT_ROOT="$PWD"
export MTRC_IPT_RESULTS_ROOT=/root/Qtt/MTRC-IPT-Results
export MTRC_IPT_CAPACITY=standard
export GPU_INDEX="${GPU_INDEX:-0}"
export GPU="cuda:$GPU_INDEX"
export R="$MTRC_IPT_RESULTS_ROOT"
export RUN="ipt-phase2-$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)"
export L="$R/logs/$RUN"
mkdir -p "$R/logs"
mkdir "$L"
export BASE STAGE1_SHA256 RUN05 RUN06 EXPECTED_HEAD
export MTRC_IPT_CONFIG="$L/experiments-phase2.toml"
python -B scripts/extend_phase2_config.py --base "$BASE" --output "$MTRC_IPT_CONFIG"
sha256sum "$BASE" "$MTRC_IPT_CONFIG" | tee "$L/config.sha256"
git rev-parse HEAD | tee "$L/head.txt"
git submodule status --recursive | tee "$L/submodules.txt"
ipt_cli() { python -Bu -m ipt_experiments.cli "$@"; }
run_phase2_experiment() {
    ipt_cli run --experiment "$1" --run-id "$RUN" --gpu "$GPU" --with-evaluation
}
{
    declare -p BASE STAGE1_SHA256 RUN05 RUN06 EXPECTED_HEAD R L RUN GPU GPU_INDEX
    for name in $(compgen -e | grep -E '^(MTRC_IPT_|CUDA_VISIBLE_DEVICES$|PYTHONDONTWRITEBYTECODE$|MKL_THREADING_LAYER$)'); do
        declare -p "$name"
    done
    declare -f ipt_cli run_phase2_experiment
} > "$L/environment.sh"
chmod 600 "$L/environment.sh"
printf 'RUN=%s\nL=%s\n' "$RUN" "$L"
```

确认 origin 属于 qintiantian25-coder/MTRC-Net。原校准文件不得是脚本将写入的路径。不得在正式会话设置 MTRC_IPT_TEST_INTERRUPT。使用原独立环境中与生产一致的解释器。

## 2　预检、真实配置短测和验收

```bash
python -m pip check
python -m pip freeze > "$L/packages.txt"
nvidia-smi | tee "$L/gpu.txt"
df -h "$R"
sha256sum -c "$L/config.sha256"
python -Bu scripts/phase2.py preflight --stage1-sha256 "$STAGE1_SHA256" | tee "$L/preflight.log"
ipt_cli dry-run --strict --run-id "$RUN" --experiments \
    exp07_trcm_full exp08_edvr_balanced exp09_basicvsrpp_balanced | tee "$L/plan.log"
env -u MTRC_IPT_CONFIG -u MTRC_IPT_RESULTS_ROOT -u MTRC_IPT_PROFILE \
    python -B -m pytest -q tests | tee "$L/tests.log"
python -Bu scripts/verify_pipeline.py --mode production-smoke --gpu "$GPU" \
    --experiments exp07_trcm_full 2>&1 | tee "$L/smoke07.log"
python -Bu scripts/verify_pipeline.py --mode production-smoke --gpu "$GPU" \
    --experiments exp08_edvr_balanced exp09_basicvsrpp_balanced 2>&1 | tee "$L/smoke89.log"
```

核对实际生效的 effective.json、model.json、gpu.json 和 config_snapshot.json。正式 Stage-3 初始化必须来自 Block-v1 recipe_E10，SHA256 为 `1aa7bae23c7577ee7699dad84f4b7b1f7b1054145b317781fdf7354fff870b28`。Stage-1 与校准值相符。官方 SPyNet 应匹配 60/60，缺失和意外键均为 0。确认新计划只含三个任务、4+5+5 个目标。任何 production-smoke 失败，先保留日志并解决该任务的具体阻塞。不要把 quick 当作正式规格验收。

## 3　Exp07 独占

确认物理卡无人占用、支持 BF16 且至少空闲 73728 MiB。完成训练与四档评价后执行审计。只有该节成功才启动下一节。

```bash
nvidia-smi -i "$GPU_INDEX"
sha256sum -c "$L/config.sha256"
run_phase2_experiment exp07_trcm_full 2>&1 | tee -a "$L/exp07.log"
python -Bu scripts/phase2.py spatial --run-id "$RUN" --gpu "$GPU" \
    --exp05-run-id "$RUN05" --exp06-run-id "$RUN06" | tee "$L/spatial.log"
```

确认固定 10 轮、2640 步、E1/E5/E10 取最低 val_L_TRC，平手取较早轮次。核对七组 TRCM 更新、训练前后与旧两组冻结摘要、最佳重载、四档相同 461 帧及每图 Spatial Res 独立复算误差。检查 `spatial_audit.json` 和每档的 `paired.json`。不得用旧预测替换。

## 4　Exp08 和 Exp09 同卡并行

比较两个模型在 smoke 中的峰值、校准阈值之和与当前空闲显存。两进程使用相同物理编号。若不足以同时容纳，等待资源，禁止自动降配。

```bash
nvidia-smi -i "$GPU_INDEX"
sha256sum -c "$L/config.sha256"
python -B - <<'PY'
import os
from ipt_experiments.scheduler import gpu_inventory, minimum_memory
from ipt_experiments.settings import load_experiment_config
cfg = load_experiment_config()
keys = ("exp08_edvr_balanced", "exp09_basicvsrpp_balanced")
need = sum(minimum_memory(cfg, cfg["experiments"][k]) for k in keys)
card = next(g for g in gpu_inventory() if g["index"] == int(os.environ["GPU_INDEX"]))
free = card["memory_total_mib"] - card["memory_used_mib"]
print("available MiB", free, "combined minimum MiB", need)
if free < need:
    raise SystemExit("Insufficient GPU memory")
PY
run_phase2_experiment exp08_edvr_balanced >> "$L/exp08.log" 2>&1 &
pid08=$!
run_phase2_experiment exp09_basicvsrpp_balanced >> "$L/exp09.log" 2>&1 &
pid09=$!
printf '%s\n' "$pid08" "$pid09" > "$L/video.pids"
rc08=0
rc09=0
wait "$pid08" || rc08=$?
wait "$pid09" || rc09=$?
printf 'Exp08=%s Exp09=%s\n' "$rc08" "$rc09" | tee "$L/video.exit"
test "$rc08" = 0 && test "$rc09" = 0
```

保留标准网络与各自初始协议，禁止复用 Exp03/04 训练产物。两项均仅训练 General，40–100 轮，patience=15，min_delta=0.01 dB。严格新高更新最佳权重。胜出权重直接评 General 和四档 Block-v1，各自五次 SHA256 必须一致。

## 5　监控、中断恢复与单独评价

另一终端先设置 `L` 为第 1 节打印的原日志目录。仅加载自己记录且核验过的环境文件。恢复时也从本节开始，不能重新生成 RUN。

```bash
set -euo pipefail
cd /root/Qtt/MTRC-IPT-Experiments
source .venv-ipt/bin/activate
source "$L/environment.sh"
test "$(git rev-parse HEAD)" = "$EXPECTED_HEAD"
git submodule status --recursive | diff - "$L/submodules.txt"
sha256sum -c "$L/config.sha256"
ipt_cli monitor --run-id "$RUN"
nvidia-smi -i "$GPU_INDEX"
find "$R/runs" -path "*/$RUN/status.json" -print
```

检查 training.log、epochs.csv、status.json、gpu.json，以及视频 diagnostics 目录。只有确认目标任务已经退出，且不存在重复子进程后，才用下方恢复命令。设置 `KEY` 为需要恢复的一项完整实验 ID。Exp07 恢复仍须独占，结束后重做第 3 节审计。恢复时不得跳过版本、数据、权重与有效配置检查。

```bash
case "$KEY" in
  exp07_trcm_full|exp08_edvr_balanced|exp09_basicvsrpp_balanced) ;;
  *) exit 1 ;;
esac
run_phase2_experiment "$KEY" 2>&1 | tee -a "$L/$KEY.resume.log"
```

正常 run 已自动评价。仅需补评时，设置 KEY 为已完成的目标实验，按需执行下列命令。Exp07 仅评四档，视频另评 General。score 只复核已保存预测。

```bash
ipt_cli evaluate-severities --experiment "$KEY" --run-id "$RUN" --gpu "$GPU"
if [[ "$KEY" == exp08_edvr_balanced || "$KEY" == exp09_basicvsrpp_balanced ]]; then
    ipt_cli evaluate --experiment "$KEY" --run-id "$RUN" --gpu "$GPU" --target general
fi
ipt_cli score --experiment "$KEY" --run-id "$RUN" --target Q30
```

## 6　最终表格与异常处理

```bash
ipt_cli monitor --run-id "$RUN"
python -Bu scripts/phase2.py tables --run-id "$RUN" | tee "$L/report.log"
```

逐项读取报告和 CSV。核对三项训练、14 个评价目标、22 份输出摘要、逐图和逐序列区域统计、SSE、像素数及增益。交付版本、配置、GPU 峰值、训练轮数、早停原因、最佳指标与权重 SHA256、各表和日志路径。若遇 OOM、非有限值、训练与评价版本混淆、来源不一致或文件缺失，停止受影响任务，保留日志、命令和现场。按手册恢复或交给本地开发端修复。严禁修改正式代码、清理旧 run、伪造指标或自动加训。
