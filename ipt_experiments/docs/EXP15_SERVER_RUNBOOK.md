# Exp15 服务器运行手册

本地开发不含服务器执行授权。以下供服务器操作人员在获准后使用。先读[源码审计](EXP15_SOURCE_AUDIT.md)和[实验矩阵](EXP15_EXPERIMENT_MATRIX.md)。全程使用独立实验仓库、现有 IPT Python 3.11 CUDA 环境和物理 GPU 序号。禁止写入 main、第三方目录、历史运行或权重目录。

## 核验环境与归档

在同一个 Bash 会话中运行。把 EXPECTED_HEAD 设置成已交付的完整 Git 提交号。以下假设工作区已经同步到该版本。不得重置有修改的工作区。

```bash
set -euo pipefail
cd /root/Qtt/MTRC-IPT-Experiments
test "$(git branch --show-current)" = ipt-supplementary-experiments
test "$(git rev-parse HEAD)" = "${EXPECTED_HEAD:?set the reviewed commit}"
test -z "$(git status --porcelain --ignore-submodules=none)"
git submodule status
if git submodule status | grep -Eq '^[-+U]'; then exit 1; fi
export PYTHONDONTWRITEBYTECODE=1 MKL_THREADING_LAYER=GNU
export GPU=0
R=/root/Qtt/MTRC-IPT-Results/exp15
ID="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)"
RUN="$R/runs/$ID"
SMOKE="$R/smoke/$ID"
mkdir -p "$R/logs"
printf '%s\n' "$RUN" "$SMOKE" | tee "$R/logs/$ID.paths"
nvidia-smi
df -h "$R"
python -Bu scripts/exp15.py preflight | tee "$R/logs/$ID.preflight"
```

默认归档为 `/root/Qtt/MTRC-IPT-Results/runs/exp07_trcm_full/trcm/block_v1/full/ipt-phase2-20261222T041033Z-6cf760e`。如归档根不同，所有命令统一传 `--archive /absolute/path/to/run`，保持原始 runs 与 evaluation 层级及清单内的绝对路径。预检仅核验训练与验证资产，不读取正式 Test。

- 检查 Exp07 历史版本、子模块、正式配置、快照与训练/验证逐文件 SHA256，核实 1057/316 个中心和原始尺寸。Stage-1 和 H0 路径取自只读 inference.cfg，与历史快照及 stage3.cfg 对齐。核对 H0 的 E10/2640，严格加载 D/R 全部键，核对可训练初始摘要和冻结摘要。
- 核验 Exp07 的 epochs.csv、E1/5/10 选优、latest、best、inference.cfg 哈希及冻结组。原归档最佳应为 E1。缺件、歧义或不一致时停止并记录具体证据，不替换来源。
- 保留 Exp07 的独占卡安排和 73,728 MiB 空闲显存参考要求，确认原生 BF16。新分支开销用生产短测复核。训练进程使用物理卡 UUID 绑定逻辑 0。预留新运行空间，三路 float32 预测约 7.91 GiB，另需 checkpoint、清单、日志和临时空间，建议至少 15 GiB。禁止自动降级。

## 短测和正式命令

```bash
python -Bu scripts/exp15.py production-smoke --gpu "$GPU" --run "$SMOKE" | tee "$R/logs/$ID.smoke"
test -s "$SMOKE/evaluation/completed.json"
cat "$SMOKE/gpu.json" "$SMOKE/selected.json"
cat "$SMOKE/evaluation/costs.csv"
```

短测使用实际初始化与归档 Exp07 最佳，截取训练序列 001 前八帧和验证序列 001 前五帧。保持 batch 4、patch 224、监督中心 128、12 workers、原图验证和完整模型。两轮每轮一步，E1 后受控中断，再恢复至 E2。四档标签仅重放验证帧以检查管线。预期日志有一次 Bounded verification interrupt，其后应出现 start=1，并产出 verification_only=true 的完成记录。实际正式训练前须核查峰值、梯度、冻结、空间一致性和配对输出。

经授权且短测通过后，在持久会话中运行下列命令。训练结束后单独执行评价，防止中途读取测试集。每次新训练使用不存在的 RUN。常规日志重定向到 RUN/training.log。

```bash
python -Bu scripts/exp15.py train --gpu "$GPU" --run "$RUN" | tee "$R/logs/$ID.train"
cat "$RUN/selected.json"
python -Bu scripts/exp15.py evaluate --gpu "$GPU" --run "$RUN" | tee "$R/logs/$ID.evaluate"
test -s "$RUN/evaluation/completed.json"
```

正式验证中最低 val_L_TRC 决定唯一 checkpoint。评价先核验锁定结果、协议、初始化、冻结摘要和 Exp07 各档 full/summary.json、manifest.csv、paired.json 的身份。归档 test_sharp、test_severity 和对应 evaluation 树必须在原位置。以两臂各自锁定的权重重新推理验证集和四档。新配对结果单独保存，不写回历史指标。

## 恢复和异常处理

中断后从 paths 文件恢复相同 RUN。确认旧进程已退出、资产和 Git 版本一致、无 OOM 或异常更新，再执行下列命令。若已生成 selected.json 则只执行评价。若失败在评价中，另取全新的报告名。

```bash
python -Bu scripts/exp15.py resume --gpu "$GPU" --run "$RUN"
python -Bu scripts/exp15.py evaluate --gpu "$GPU" --run "$RUN" --report "evaluation-$(date -u +%Y%m%dT%H%M%SZ)"
```

使用最后完整轮次的 latest.pt、原 optimizer_R、调度器、best、global_step 及 Python/NumPy/torch/CUDA RNG。普通训练保持相同随机调用顺序。原持久 worker 的内部随机状态未进 checkpoint，重启后不能承诺位级重现连续训练，需在交接中注明中断轮次。若尚未保存 E1、断电造成 CSV/哈希/权重不一致、协议改变、选优记录异常或冻结漂移，保留现场并另建 RUN，不手工改写记录。若 E10 已完整写入但缺少选优回执，resume 只核验封存。显存不足先检查卡占用和峰值，不能降低 batch、裁剪、分辨率、模型或精度。出现非有限梯度或预测时停止。

## 验收输出

|路径|复核内容|
|---|---|
|RUN/config_snapshot.json、inference.cfg、selected.json、stage3_hashes.json|实验身份、归档、源码、配置、唯一最佳 epoch、损失和 SHA256|
|RUN/epochs.csv、telemetry、gpu.json、parameters_*.json|十轮 2640 步、梯度和参数变化、冻结摘要、训练与验证时间和显存|
|报告目录的 completed.json|verification_only 必须为 false，记录表格和元数据摘要、四档 ID 及归档证据|
|Table_II.csv、Table_IV.csv、all_regions.csv|四档全图、Q30 五区域、三方法及全部未舍入增益|
|val、Q06、Q12、Q18、Q30 下的 per_image、per_sequence、pooled CSV|逐图、逐序列、区域像素数和三路 SSE、PSNR、增益|
|每个集合的 spatial_res、exp07/float、exp15/float|同次前向的 FP32 输出，另有输入、输出及来源摘要|
|EXP15_DIAGNOSTICS.md、diagnostics.json、count_vs_gain.csv、costs.csv|检测、分布、全零响应、区域关系、参数量、推理耗时与显存|

保留零像素空项及所有负增益。缺少 completed.json 的报告不可作为正式结果。
