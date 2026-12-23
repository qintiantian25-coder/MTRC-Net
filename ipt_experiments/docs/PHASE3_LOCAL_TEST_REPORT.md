# 第三阶段本地验证记录

2026-12-23 在独立实验工作区、基线 `6cf760ef74ea6fb498551193cd98500ebe61ee35` 上验证本次变更。使用原 `.venv-ipt`、Python 3.11、PyTorch 2.10、CUDA 12.8、NVIDIA GeForce RTX 5060 Laptop GPU，物理卡 0，8151 MiB。没有连接训练服务器或启动正式长训练。

## 回归与源码检查

- `pytest -q tests` 共 123 项通过，含原有 91 项和新增 32 项。唯一 pytest 警告为第三方 pytorch_wavelets 引用即将弃用的 pkg_resources。
- 新增覆盖启用与隔离、固定预算、无早停、历史来源定位、错误身份及 SHA256 拒绝、模型严格导入、优化器重置、冻结检查、阶段恢复、静态坐标、空区域损失、pooled 统计、四档清单、对比表及来源、并发门槛、失败隔离、跳过完成任务及进程锁。
- 对实验包、脚本和测试执行 Ruff、Python 语法检查。对 Shell 脚本和本轮交付命令执行 Bash 语法检查，检查暂存补丁的空白错误。

## 数据和 CUDA 测试

在 Git 工作区外使用[官方公开 Block-v1 发布包](https://github.com/qintiantian25-coder/MTRC-Net/releases/download/v1.0.0/MTRC-Block-v1.tar.gz)，SHA256 为 `effdc56287876cf276eb34063a1d6c6503283e4bad54af250a2acf50579f2a85`。完整检查得到 1057 个训练窗口、316 个验证中心，训练和验证均只有静态盲元坐标。四档测试的 461 个中心帧 ID 一致，摘要为 `b89ce89edbc6e47a64a863b9e8743ae3c159bd2488e29aa7a2b3168584d1354e`。每张中心图为 512×640。

本地缺少服务器五份最佳权重。使用独立测试模型状态和候选数据子集，通过正式 CLI 进行 production-smoke。只缩短测试样本和更新次数，保留标准容量、训练裁剪、batch、4 个 worker、实际后端及 512×640 验证和推理。视频模型的 E1 参数相对初始模型有变化。Exp14 的测试 SPyNet 先加载本地官方文件，再特意扰动一个参数创建独立来源，验证完整导入的 62 个状态张量含缓冲区，未被官方初值覆盖。WBTSN Stage II 使用新 Stage I 的最佳文件，冻结参数哈希全程一致。

|方法|短测更新次数|训练峰值 MiB|验证峰值 MiB|推理峰值 MiB|
|---|---|---:|---:|---:|
|BPCNet|2|2248|3378|3450|
|WBTSN|Stage I 2、G 2、D 2|1970|2212|2058|
|EDVR|2|256|1258|1258|
|BasicVSR++|2|1374|1882|1882|

以上为本地逐项测试的 PyTorch peak reserved，不能用于服务器容量校准。五个阶段均完成第一轮保存、受控中断、从最后一次 checkpoint 恢复、第二次更新、验证选优、最佳重载。每档一个实际测试中心，4×4 个微调后评分，以及相同子集 4×4 个未适配测试来源评分，生成四套汇总表。仅验证流程，未得出正式性能或公平性结论。重复调用四个模型的 Q30 评价已验证保留原文件时间戳。短测另有上游 torch.meshgrid 的兼容性提醒。

## 本地复验

从实验工作区执行。先设置 `MTRC_IPT_BLOCK_V1_ROOT` 指向解压后的公开数据根，保留本机缓存的官方 SPyNet 文件。以下命令只生成独立测试结果。

```bash
set -euo pipefail
source .venv-ipt/bin/activate
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_THREADING_LAYER=GNU
python -B -m pytest -q tests
ruff check ipt_experiments scripts tests
D="$(mktemp -d)"
export MTRC_IPT_CONFIG="$D/phase2.toml" MTRC_IPT_RESULTS_ROOT="$D/sources"
python -B scripts/extend_phase2_config.py --base ipt_experiments/config/experiments.toml --output "$MTRC_IPT_CONFIG"
python -Bu scripts/phase3.py check-data
python -Bu scripts/phase3.py smoke --gpu cuda:0 --fixture-weights --folder "$D/local"
```

## SERVER_ONLY

必须在服务器核实原第二阶段校准文件、五份真实权重和原始选优记录、16 个历史评价文件、真实来源下的短测、物理卡 0 映射、双进程 GPU 探测与实际 1–4 并发。完整 E5、E10、E20 诊断、80 轮固定预算、16×461 个正式预测、正式论文行与增益均需服务器执行。未在本地伪造这些结果。
