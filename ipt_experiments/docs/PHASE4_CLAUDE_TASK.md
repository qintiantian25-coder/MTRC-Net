# 交给服务器 Claude · 仅执行 Exp10

在收到作者提供的完整 EXPECTED_HEAD 后执行本单。只运行 Exp10 General-only MTRC-Net。不要启动其他矩阵、实验 A/B/C、Block-v1 训练或任何额外调参。不得修改代码、正式项目、服务器历史实验、旧权重、旧环境或子模块，不得清理工作区、强制重置、合并 main 或创建 PR。若接受任务时缺少提交号、资产不齐、版本不同、检查失败或 GPU 资源不足，报告具体情况。资源忙时等待空闲，切勿停止别人的进程。有关协议与故障处置详见 [服务器运行手册](PHASE4_SERVER_RUNBOOK.md)。

## 一、核对提交与环境

在持久 Bash 终端设置作者给出的 EXPECTED_HEAD。以下代码块依次执行，保留同一终端变量。若服务器已有其他 IPT 环境，请把 EXP10_PYTHON 设置为实际解释器绝对路径。不要重新安装依赖。

```bash
set -euo pipefail
umask 077
cd /root/Qtt/MTRC-IPT-Experiments
: "${EXPECTED_HEAD:?请设置作者确认的完整提交哈希}"
BR=ipt-supplementary-experiments
test "$(git branch --show-current)" = "$BR"
git remote get-url origin
git status --short
git diff --quiet HEAD
git fetch origin "$BR"
test "$(git rev-parse FETCH_HEAD)" = "$EXPECTED_HEAD"
git merge --ff-only FETCH_HEAD
test "$(git rev-parse HEAD)" = "$EXPECTED_HEAD"
git submodule status
test "$(git submodule status | grep -c '^ ')" = 4
for k in ${!MTRC_IPT_@}; do unset "$k"; done
export EXP10_PYTHON=${EXP10_PYTHON:-"$PWD/.venv-ipt/bin/python"}
P="$EXP10_PYTHON"
"$P" -V
GPU=0
R=/root/Qtt/MTRC-IPT-Results/phase4
W=/root/Qtt/MTRC-Net_Research_Archive_20261217/results
STAMP=$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)
INIT=general-$STAMP
SMOKE=smoke-$STAMP
RUN=exp10-$STAMP
mkdir -p "$R/logs"
LOG=$(mktemp -d "$R/logs/preflight-XXXXXXXX")
printf 'INIT=%s\nSMOKE=%s\nRUN=%s\nGPU=%s\n' "$INIT" "$SMOKE" "$RUN" "$GPU" | tee "$LOG/ids"
df -h "$R"
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.free --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
```

核对 origin 对应 qintiantian25-coder/MTRC-Net，发现本地冲突或子模块不一致立即停下。检查干净的独立工作区和磁盘余量。物理卡可换成另一张已获独占使用的合格卡，短测与正式训练要一致。清空上述变量只限当前任务进程。

## 二、初始化与真实资产核验

确认 W 是已经审计的三份文件所在目录。仅当存放位置有差异时改 W。SHA256 必须与 [来源审计](PHASE4_INITIALIZATION_AUDIT.md) 完全一致。不可重算期望值放行。

```bash
sha256sum "$W/stage1_model.pt" "$W/stage2_model.pt" "$W/stage3_init.pt" | tee "$LOG/weights"
"$P" -B -u scripts/phase4.py init --weights "$W" --init-id "$INIT" 2>&1 | tee "$LOG/init"
"$P" -B -u scripts/phase4.py preflight --init-id "$INIT" 2>&1 | tee "$LOG/preflight"
"$P" -B -u scripts/phase4.py dry-run --strict --init-id "$INIT" 2>&1 | tee "$LOG/strict"
```

核对 352 个 IMAN、468 个空间、12 个 detect_net、2 个 blind_res_conv1 和全部 476 个原生 TRCM 张量。确认训练 1,057 窗、验证 316 中心、264 步、完整 224² 监督。报告初始化与来源摘要及历史 E570 证据局限。不要预读 General test 或任何 Block-v1 数据。

## 三、真实权重正式规格短测与独占启动

```bash
"$P" -B -u scripts/phase4.py production-smoke --init-id "$INIT" --run-id "$SMOKE" --gpu "$GPU" 2>&1 | tee "$LOG/smoke"
cat "$R/smoke/$SMOKE/smoke_pass.json" "$R/smoke/$SMOKE/gpu.json"
```

须通过零残差、训练、冻结、整帧验证、两次更新、受控恢复及重载最佳复验。核对实际峰值和独占状态，禁止降 batch、裁剪、精度、容量或改用分块。短测通过后启动一次。

```bash
bash scripts/launch_phase4.sh run "$RUN" "$SMOKE" "$INIT" "$GPU"
tmux -L ipt-exp10 list-sessions
```

启动器先执行资产核验，运行目录可能稍后出现。保留终端输出给出的日志路径，确认会话持续运行。在目录出现后启动监控。

```bash
"$P" -B -u scripts/phase4.py monitor --run-id "$RUN" --watch | tee -a "$LOG/monitor"
```

持续检查日志、进程、退出码、显存和更新。首次完整验证后报告 10、30、50、100 轮 ETA。其后在 E5、E10、E20、E30、E50、E75、最终轮及重要异常时汇报。每次报告实际 LR、最佳 pooled Blind PSNR、val_L_TRC、耐心计数、冻结摘要、TRCM 更新及边缘和有效候选诊断。不得根据诊断调整方案。若中断，记录并核实原因，按手册用同一组 ID 恢复，禁止并发启动。已封存时仅恢复失败的评价。

## 四、自动评价与交付

早停或 E100 后程序只用最高 General 验证 Blind PSNR 的模型自动完成五个目标。监控结束后核验最终状态。

```bash
"$P" -B scripts/phase4.py verify-best --run-id "$RUN" --init-id "$INIT"
cat "$R/runs/$RUN/status.json" "$R/runs/$RUN/sealed.json"
sha256sum "$R/runs/$RUN/best_val_blind_psnr.pt"
```

仅在 state 为 completed 且 report.json、tables.json、三张论文表及所有逐图结果齐全时报告成功。核对每档 461 个中心和六条序列、输入与两路同前向输出、同一权重 SHA、全精度增益、空区及分区差集。返回完整提交、运行目录、训练与选优记录、峰值、表格、各序列增益和已知限制。不得按测试表现追加轮次、重选或只报告有利结果。完成后停止。
