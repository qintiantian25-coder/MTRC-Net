# Exp10 本地复核记录

2026-12-23，实验工作区 `MTRC-IPT-Experiments`，基线 `12a4f64521d31a0ffcb909996c9848c2cb12b0c0`。使用原有 .venv-ipt、Python 3.11.15、PyTorch 2.10.0+cu128、OpenCV 4.13.0 和 RTX 5060 Laptop 8GB。未连接训练服务器。正式 main、既有实验配置、历史权重、表格及四个子模块保持原状。本地数据和日志只在被 Git 忽略的 `results/phase4-local`。

## 资产

- [General v1](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/MTRC-General-v1.tar.gz) 归档 SHA256 为 `185a2cf51440d3bc956a58911db07fa5c755bb922879af4090a491ca9c377fa6`。本地仅提取 train 和 val。训练 2,191 个文件，7 序列 1,057 个完整窗口。验证 654 个文件，2 序列 316 中心。所有序列均有静态与闪光坐标。两个文件清单的内容摘要交集为空。按 4 张丢弃不足一批的尾部，预算为每轮 264 步。
- 训练中心摘要 `5860df504a6ea2448bb5b717817798e32dc94a5e5788b668a46bdc8d0fa34030`，验证中心摘要 `0dd9588084f7e146dd2aea375323cb4a841e056b7dee585cf24db6951fb3914c`。选择阶段以 General 专有的文件内容清单为准，仅文件名相同不足以证实来源。
- 三份公开权重与 [审计清单](PHASE4_INITIALIZATION_AUDIT.md) 匹配。本地独立初始化文件 SHA256 为 `33f38334aa1ac981b3a6b4a2b99b3f1aa8e8d6c86491b5b1516b65398fe030be`。两次独立构建的 1,323 个张量及初始化文件摘要均相同。冻结部分摘要 `67e679402779286211981b425420f24874c782fc8ebc8e7bf2f0f4e29993cc4b`。在历史 stage3_init.pt 中核对到 Stage-1 的 352 个和 Spatial Res 的 468 个同值张量。未将历史 TRCM 导入新模型。

## 软件回归

`python -B -m pytest -q tests` 覆盖项目原 123 项和第四阶段测试。最终版 143 项全部通过，含新增 20 项，耗时 162.58 秒。唯一 pytest 警告为第三方 pytorch_wavelets 使用已弃用的 pkg_resources。Ruff 检查实验包、脚本、测试和独立训练器。Python 编译语法、Shell 的 bash -n、交付单中的 Bash 代码、补丁空白均通过。本地用只打印参数的替身检查了 tmux 参数传递、单独日志与退出码，未启动正式作业。

新增测试覆盖来源白名单与摘要、冻结参数及 buffer、零输出和原生初始化、非零头的 KR 扰动、五帧与静态闪光合并、同步翻转、完整 224² 监督、整帧量化与 pooled Blind PSNR、OR 严格小于阈值、真实最高分和早停独立、累计阈值、恢复一致性、清单及链接隔离、封存前禁止读取测试、五目标双输出、区域集合差异、表格及防重入。五目标采用隔离的合成样本测试，不产生正式成绩。

## CUDA 实测

本地脚本使用真实 General 训练窗口及两个验证序列各首个中心的固定 96×96 裁剪。仅软件测试改为 batch 1、patch 96、workers 0，每轮一次更新，保留原生网络、三份已核验来源、BF16 训练、FP32 验证、Adam 和 T_max=100。短测做两次更新，中途从第一轮重建恢复、重载 Blind 最佳权重复验，另做连续两次更新作对照。初始 ΔT=0，MTRC-Net 与 Spatial Res 逐元素一致。第一步只有预测头末层两个张量有非零梯度，TRCM 变化 L2 为 0.000583082。第二步变化 L2 为 0.004548602。没有观察到非有限值或冻结漂移。该结果只能证明更新路径有效，无法证明长期学习效果。

|阶段|allocated 峰值 MiB|reserved 峰值 MiB|
|---|---:|---:|
|初始检查|599.1|940|
|训练|2342.9|2792|
|验证|673.1|2792|
|重载推理|658.6|2792|

上表取一次独立恢复轨迹。reserved 包含缓存分配器保留的显存。对照的 1,323 个状态张量完全相等，最大差值 0，Adam、scheduler、Python、NumPy、PyTorch 与 CUDA 随机数状态、训练进度、最佳记录和早停状态均一致。CUDA 报告 grid_sampler_2d_backward_cuda 存在非确定性，开启 warn_only 保留原算子。不能据单次重放承诺跨环境或长训练逐 bit 一致。

## 复验方式

将三份官方来源置于工作区的 `results/phase4-local`，同目录 data 下只需公开 General 的 train 和 val。使用未使用过的 init ID。

```bash
set -euo pipefail
P=.venv-ipt/bin/python
W="$PWD/results/phase4-local"
ID=local-$(date -u +%Y%m%dT%H%M%SZ)
"$P" -B scripts/phase4.py init --local-root "$W" --init-id "$ID"
"$P" -B scripts/phase4.py dry-run --strict --local-root "$W" --init-id "$ID"
"$P" -B scripts/verify_phase4_local.py --local-root "$W" --init-id "$ID" --gpu 0
"$P" -B -m pytest -q tests
```

## SERVER_ONLY

服务器真实来源文件与冻结链、实际目录和部署版本复核、独占卡准入、正式 batch 4 和 patch 224 的更新、12 worker、512×640 原尺寸全量验证、实际峰值及耗时、长训练和真实最佳 checkpoint、五个各 461 帧的评价与最终表格。不得将本地短测数据写入论文，也不从局部样本推算正式指标。
