# 服务器 Claude 任务书 · Exp11–14

你负责服务器拉取、预检、短测、调度、持续监控、评价和交付。请使用本次作者交付消息中的 **40 位提交哈希** 设置 `EXPECTED_HEAD`。只操作 `/root/Qtt/MTRC-IPT-Experiments` 的 `ipt-supplementary-experiments` 和新结果目录。不要改代码、重建环境、修改子模块、接管旧调度器、启动旧实验、运行 Exp10 或训练 MTRC-Net。保留所有已有结果。不要降规格、放宽校验、修改学习率、提前结束或追加训练。不要推送、合并 main 或创建 PR。

按顺序执行下列 Bash 命令。发现异常先保留证据，按[运行手册](PHASE3_SERVER_RUNBOOK.md)处理。不要根据测试结果决策。

## 1　快进实验分支，读取原校准记录

先从作者消息设置 `export EXPECTED_HEAD=完整哈希`。在同一 Bash 中执行。下面使用第二阶段实际 RUN 的交接目录。若记录在其他位置，请使用经核实的同一批次环境及校准文件，不能用仓库默认值替代。

```bash
set -euo pipefail
umask 077
cd /root/Qtt/MTRC-IPT-Experiments
test "${#EXPECTED_HEAD}" -eq 40
DELIVERY_HEAD="$EXPECTED_HEAD"
test "$(git branch --show-current)" = ipt-supplementary-experiments
test -z "$(git status --porcelain)"
git remote get-url origin | grep -E '^(https://github.com/|git@github.com:)qintiantian25-coder/MTRC-Net(\.git)?$'
git fetch origin ipt-supplementary-experiments
test "$(git rev-parse FETCH_HEAD)" = "$DELIVERY_HEAD"
git merge --ff-only FETCH_HEAD
test "$(git rev-parse HEAD)" = "$DELIVERY_HEAD"
test -z "$(git status --porcelain)"
git submodule status --recursive
test "$(git submodule status --recursive | grep -c '^ ')" = 4
test -z "$(git submodule status --recursive | grep -E '^[-+U]' || true)"
source .venv-ipt/bin/activate
P2=/root/Qtt/MTRC-IPT-Results/logs/ipt-phase2-20261222T041033Z-6cf760e
test -f "$P2/environment.sh"
source "$P2/environment.sh"
test "$MTRC_IPT_CONFIG" = "$P2/experiments-phase2.toml"
grep -F "  $MTRC_IPT_CONFIG" "$P2/config.sha256" | sha256sum -c -
unset MTRC_IPT_TEST_INTERRUPT MTRC_IPT_PHASE3
export EXPECTED_HEAD="$DELIVERY_HEAD" PYTHONDONTWRITEBYTECODE=1 MKL_THREADING_LAYER=GNU
export MTRC_IPT_PROFILE=server MTRC_IPT_PROJECT_ROOT="$PWD" MTRC_IPT_CAPACITY=standard
export MTRC_IPT_RESULTS_ROOT=/root/Qtt/MTRC-IPT-Results
export MTRC_IPT_GENERAL_ROOT=/root/Qtt/MTRC-Net_Research_Archive_20261217/data
export MTRC_IPT_BLOCK_V1_ROOT=/root/Qtt/MTRC-Net_Research_Archive_20261217/data_block_v1
export MTRC_IPT_SEVERITY_ROOT="$MTRC_IPT_BLOCK_V1_ROOT/test_severity"
export GPU=cuda:0 R="$MTRC_IPT_RESULTS_ROOT"
export RUN="ipt-phase3-$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)"
export L="$R/logs/$RUN"
mkdir -p "$R/logs"
mkdir "$L"
export SMOKE="$L/production-smoke"
printf 'RUN=%s\nL=%s\n' "$RUN" "$L"
git rev-parse HEAD > "$L/head.txt"
git submodule status --recursive > "$L/submodules.txt"
sha256sum "$MTRC_IPT_CONFIG" ipt_experiments/config/phase3.toml > "$L/config.sha256"
{
    declare -p EXPECTED_HEAD GPU R RUN L SMOKE
    for name in $(compgen -e | grep -E '^(MTRC_IPT_|CUDA_VISIBLE_DEVICES$|PYTHONDONTWRITEBYTECODE$|MKL_THREADING_LAYER$|OMP_NUM_THREADS$)'); do
        declare -p "$name"
    done
} > "$L/environment.sh"
chmod 600 "$L/environment.sh"
```

保管好新 RUN 和 L。不要公开环境文件或密钥。若服务器原第二阶段环境文件带有其他运行命令，只读取可验证的环境设置，勿运行旧命令。

## 2　真实资产预检，逐项短测与双进程资源测试

```bash
command -v tmux
python -m pip check
python -m pip freeze > "$L/packages.txt"
nvidia-smi | tee "$L/gpu.txt"
df -h "$R"
sha256sum -c "$L/config.sha256"
python -Bu scripts/phase3.py preflight --run-id "$RUN" --gpu "$GPU" 2>&1 | tee "$L/preflight.log"
python -Bu scripts/phase3.py smoke --folder "$SMOKE" --gpu "$GPU" 2>&1 | tee "$L/smoke.log"
python -Bu scripts/phase3.py probe --folder "$SMOKE" --gpu "$GPU" 2>&1 | tee "$L/probe.log"
```

- 核对物理 0 为 RTX PRO 6000 Blackwell，确认没有其他训练任务占用。核对实际 worker、标准容量、DCN、路径、五份真实 General 最佳权重、所有历史评价来源、静态坐标、1057 个训练窗口、316 个验证中心和四档各 461 个相同 ID。计划限四任务、80 轮、16 个评价目标。
- Exp11、12、13 分别取 Exp01、02、03，Exp14 只取 Exp09 第 96 轮。逐个核对 [phase3.toml](../config/phase3.toml) 的固定 SHA256，Exp12 需两个阶段。严禁 `--fixture-weights`。遇清单或协议差异记录原因并保留原始值，不计算相应增益。
- 检查 `$SMOKE/profile.json`、`$SMOKE/probe.json` 和 probe 运行的 `queue.json`。短测中 5 次有意中断随后都要恢复，四模型各做四档评分，确认 Exp12 冻结和 Exp14 SPyNet 哈希。probe 要看到 Exp14、13 两个独立进程及零退出码。检查显存、吞吐、物理 GPU、UUID 及是否出现 OOM。验收通过后继续。短测文件绝不进入正式表格。

## 3　仅启动第三阶段 tmux 调度

```bash
cat > "$L/launch.sh" <<'LAUNCH'
#!/usr/bin/env bash
set -euo pipefail
cd /root/Qtt/MTRC-IPT-Experiments
source .venv-ipt/bin/activate
source "$1/environment.sh"
test "$(git branch --show-current)" = ipt-supplementary-experiments
test "$(git rev-parse HEAD)" = "$EXPECTED_HEAD"
test -z "$(git status --porcelain)"
sha256sum -c "$L/config.sha256"
python -Bu scripts/phase3.py launch --run-id "$RUN" --folder "$SMOKE" --gpu "$GPU" --max-parallel 4 --poll-seconds 30
LAUNCH
tmux new-session -d -s "$RUN" "bash '$L/launch.sh' '$L' >> '$L/launch.log' 2>&1"
tmux list-sessions
tail -n 30 "$L/launch.log"
```

首批 Exp14、13，满足实时门槛后再加入 Exp11、12。保持运行并主动定期检查，持续到所有任务结束。若 tmux 已结束，以队列退出码、各实验 status 和表格完整性为准。单个模型失败时让其他任务继续，记下失败原因及日志。不要重复启动或发送暂停信号。

## 4　监控、复核与交付

在队列生成首条记录后执行第一条命令并定期重复。后两条仅在四项训练和全部评价完成后执行。

```bash
python -Bu scripts/phase3.py monitor --run-id "$RUN"
python -Bu scripts/phase3.py tables --run-id "$RUN" | tee -a "$L/tables.log"
cat "$R/tables/$RUN/phase3/"*/{Table_II,Table_IV,Before_After,Q30_Before_After}.md
```

报告完整 SHA、RUN、设备及资源峰值、实际并发、吞吐、每阶段实际轮数、优化器更新次数、耗时、学习率、最佳轮次与验证指标、权重 SHA256、停止原因、异常及诊断。确认 16 份正式评价全部完成且四档共用各自同一组最佳权重。输出 Table II、IV 的完整四行及两张对比表，列出来源、完整精度文件、排除增益原因和剩余问题。报告前不要删除临时证据，不修改旧表格。
