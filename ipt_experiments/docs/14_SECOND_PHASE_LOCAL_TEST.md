# 第二阶段本地测试记录

2026-12-22，在独立实验分支 ipt-supplementary-experiments 开发。起点 `c24fa642c6b0732fce07011303fc99eae6387b91`。以下测试在本轮提交前运行，训练快照记录基线 HEAD 和工作树代码摘要。WSL、RTX 5060 Laptop 8151 MiB、CUDA 12.8、BF16、独立 .venv-ipt。所有测试均在仓库外的临时目录，未连接训练服务器，未执行正式轮数或全量模型评价。

## 数据和初始化

从本项目 [v1.0.0 发布页](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v1.0.0) 获取两份公开数据包和 Stage-1、Stage-3 初始化，逐项 SHA256 与 [资产清单](06_REMAINING_ASSETS.md) 相符。Stage-1 本地文件摘要仅用于本次验证，服务器须用原校准值。复用仓库外已校验的官方 SPyNet，实际加载 60 个张量，无缺失和意外键。

|检查|本地结果|
|---|---|
|正式清单预检|两套训练集各 1057 个五帧窗口，验证集各 316 个中心。General 和四档 Block-v1 各 461 个，均为 512×640。有序 ID 摘要相同|
|正式 Exp07 加载器|12 个 worker，训练首批 [4,1,5,224,224]，drop_last，264 步/轮。验证首批 [1,1,5,512,640]|
|Exp07 构建|MTRCNet 9,948,310 个参数，7 组可训练 476 个张量、3,535,819 个参数。冻结 847 个张量|
|单元与回归|91 项通过，包括既有 71 项。仅有 pytorch_wavelets 使用 pkg_resources 的弃用提醒|
|quick 联合短测|真实初始化、合成图，Exp05–09 各完成两次更新，第一轮后主动中断，重启后完成最佳重载与自动评价。共 24 份摘要，其中第二阶段 22 份。复验 Exp07 infer 和 score|
|空间一致性|三组冻结摘要一致，Res 训练前后、恢复时和最佳重载后不变。独立空间分支与四档已保存的 Spatial Res 比较，最大绝对误差均为 0|
|公开图像补充核对|用短测最佳权重，四档各取 6 个序列的首个五帧窗口，中心 128×128 裁剪。24 次完整前向，全部与独立 Res-only 一致，最大绝对误差 0。仅检查节点和调用次数|
|Exp08/09 production-smoke|真实数据，各两步，保留正式裁剪、batch、4 个 worker、标准容量和 SPyNet。验证和推理 512×640，各自中断恢复后完成 General 和四档共 10 项评价。每模型的 5 个目标使用同一权重哈希|
|第二阶段汇总|用 quick 结果生成 General 2 行、Block_v1 20 行、Exp07 区域 96 行、增益 32 行和对应逐序列 CSV。校验来源、最佳值与配对摘要。单元测试另用两个序列检查 SSE 和像素汇总|
|静态检查|Shell 脚本、文档 Bash 代码块、Git 差异均通过。Ruff 检查 ipt_experiments、测试、相关脚本与 common/config.py 通过。对照基线，三个 training 文件分别遗留 2、5、9 项原有诊断，规则、消息和源代码行一致，无新增|

本轮本地三组 Stage-3 的 Res SHA256 为 `d2cd64845f24687196cefed7debd5db7510123aeb388e88d5dd133c492f19dd8`，全部冻结参数 SHA256 为 `17d062d2327ad65b9967d1587fbab7a387276a9c5d0d48f9dbd3284244e3f977`。仅作为本次短测记录。服务器应对照本机实际已完成的三个 run。

quick 模式使用 1 个窗口、batch 1、workers 0、Stage-3 和 EDVR 训练裁剪 64，BasicVSR++ 训练裁剪 256。含 Exp07 的组合短测把 Block-v1 验证合成图限制在 128×128，测试图为 256×256。仅作软件验证。正式配置无此缩减。

## 实测显存

视频模型真实子集在本机串行执行。单位 MiB，取 PyTorch peak_allocated_mib 四舍五入，推理为五个目标中的最大值。

|模型|参数量|训练|验证|推理|
|---|---:|---:|---:|---:|
|EDVR standard|4,040,545|188|1085|1038|
|BasicVSR++ standard|7,396,783|1250|584|497|

## 本地复测

先设 PUB 指向已校验的仓库外资产目录，包含 datasets/data、datasets/data_block_v1 和两份初始化。设 STAGE1_SHA256 为公开 Stage-1 校验值。默认使用已有官方 SPyNet 缓存。下面只创建临时测试目录。

```bash
set -euo pipefail
source .venv-ipt/bin/activate
export OMP_NUM_THREADS=2 MKL_THREADING_LAYER=GNU PYTHONDONTWRITEBYTECODE=1
unset MTRC_IPT_CONFIG
python -B -m pytest -q tests
D="$(mktemp -d)"
export MTRC_IPT_CONFIG="$D/extended.toml"
export MTRC_IPT_GENERAL_ROOT="$PUB/datasets/data"
export MTRC_IPT_BLOCK_V1_ROOT="$PUB/datasets/data_block_v1"
export MTRC_IPT_CHECKPOINT_ROOT="$PUB"
export MTRC_IPT_RESULTS_ROOT="$D/isolated"
python scripts/extend_phase2_config.py --base ipt_experiments/config/experiments.toml --output "$MTRC_IPT_CONFIG"
python scripts/phase2.py preflight --stage1-sha256 "$STAGE1_SHA256"
python -Bu scripts/verify_pipeline.py --folder "$D/quick" --mode quick --real-init --gpu cuda:0 \
  --experiments exp07_trcm_full exp08_edvr_balanced exp09_basicvsrpp_balanced \
  exp05_trcm_point_sampling exp06_trcm_without_explicit_differences
python -Bu scripts/verify_pipeline.py --mode production-smoke --gpu cuda:0 \
  --experiments exp08_edvr_balanced exp09_basicvsrpp_balanced
(
  export MTRC_IPT_CONFIG="$D/quick/verify.toml"
  export MTRC_IPT_RESULTS_ROOT="$D/quick/results"
  export MTRC_IPT_GENERAL_ROOT="$D/quick/general" MTRC_IPT_BLOCK_V1_ROOT="$D/quick/block"
  python scripts/phase2.py spatial --run-id default --exp05-run-id default --exp06-run-id default --gpu cuda:0
  python scripts/phase2.py tables --run-id default
)
```

## SERVER_ONLY

本机显存低于 Exp07 正式门槛。真实 batch 4、224 裁剪的训练和原尺寸整网验证、原尺寸双输出推理及恢复需在服务器 production-smoke 完成。服务器实际 Exp05/06 与 Exp07 冻结摘要、校准初始化、物理卡映射和视频同卡并行峰值也须复核。正式 2640 步、视频收敛、全部 461 个中心的各档结果和跨序列收益均未在本地得出。按 [服务器任务书](16_CLAUDE_SERVER_TASK_PHASE2.md) 执行。
