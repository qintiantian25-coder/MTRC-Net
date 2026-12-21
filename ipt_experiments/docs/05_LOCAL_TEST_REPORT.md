# 本地验证记录

2026-12-21，工作分支 ipt-supplementary-experiments，早停修订基线 b5d3b72。只在本机执行限量软件测试，未连接训练服务器，未执行正式预算。旧版测试和历史故障的原始记录可用 `git show 612985b:ipt_experiments/docs/05_LOCAL_TEST_REPORT.md` 查看。本轮复测早停、断点恢复、自动评价和全部单元测试。其余 GPU 容量、整帧验证及服务器预检数据沿用 b5d3b72 的本地记录。

## 环境和资产

WSL，RTX 5060 Laptop 8151 MiB，CUDA 12.8，BF16 可用。独立 .venv-ipt，Python 3.11.15、PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128、mmcv 1.5.3，DCNv2 使用 torchvision。公开 v1.0.0 两套数据与两份初始化在临时目录，官方 SPyNet 在仓库外缓存。实际 SHA256 见 [资产清单](06_REMAINING_ASSETS.md)。

|状态|本地检查|证据|
|---|---|---|
|PASS|计划与预检|覆盖本地路径后执行 server_preflight.sh，pip check、模型反传、严格路径检查及五份清单通过。共 6 个训练任务，100、100+60、100、100、10、10 轮，最多 480 轮，22 个基础目标|
|PASS|验证集与测试集|两套 val 的单帧和视频清单均为 316 个有效中心，ID 一致。General 与 Block-v1 的 Q06、Q12、Q18、Q30 测试各 6 个序列、461 个不重复中心，五份有序 ID 完全一致。此处核对全量清单，短测每个目标仅用 1 个中心|
|PASS|单元和集成回归|71 passed，1 个 pytorch_wavelets 对 pkg_resources 的弃用警告。包括原有两项 TRCM 消融测试、正式评价对照、三种最佳、版本与数据变更拒绝续训、调度、设备重排、来源与表格分离|
|PASS|早停和显式微调接口|CPU 小型替身、固定验证分数。BPCNet 与 WBTSN 两阶段各在第 8 轮中断，恢复保留 7 次未改善，BPCNet 与 Stage I 在第 40 轮、Stage II 在第 20 轮早停，自动用第 1 轮最佳完成五次评价。另测两种视频模型 40 轮下限、严格阈值、累计提升、小幅新高、满预算两种标记及断点一致性。另用合成测试检查独立 finetune 命令、来源验证、目录隔离和报告筛选|
|PASS|容量、权重、算子|标准和 light 两种视频容量均完成反传及 512×640 推理。标准 EDVR 4,040,545、BasicVSR++ 7,396,783 个参数。固定上游真实加载 SPyNet，60/60 张量，1,440,300 个标量，无缺失或意外键。缺文件、错误摘要和空路径均拒绝|
|PASS|早停修订 quick|Exp01–04 合成数据、5 个独立训练阶段各两轮。中断恢复后达到软件测试上限，均正常进入评价。验证了 max_epochs_reached 和 potentially_not_converged 两种记录。共 20 项评价通过，每个模型的五份主权重哈希一致。短测标记不代表正式模型收敛结论|
|PASS|quick（b5d3b72）|使用合成图和真实初始化完成 6 个任务、22 项评价，各阶段中断恢复，核对 I、II、IV、V。外部 4 项只训练 General，各自 5 次评价的所有最佳文件哈希相同，WBTSN 两阶段依赖一致。消融两项各评 Q30 一次|
|PASS|production-smoke 外部方法|仅用真实 General 子集训练，保留正式容量、SPyNet、DCN、batch、裁剪、4 个训练和验证 worker。BPCNet 与 WBTSN Stage I 的余弦周期均为 54,200 步。每阶段两次更新，中断并恢复，通过 20 次 512×640 评价。临时 Block-v1 根只有共享 GT 和四档测试数据。逐方法核对五次评价的完整权重哈希映射一致|
|PASS|Stage-3 真实数据加载|分别构造 Exp05 和 Exp06，实际读取首个训练批次 [4,1,5,224,224] 及验证批次 [1,1,5,512,640]，12 个持久化 worker。整网各 9,948,310 参数，可训练 7 组、476 个张量、3,535,819 参数。quick 中已检查 847 个冻结张量摘要不变、TRCM 更新、最佳重载、完整模型推理及恢复|
|SERVER_ONLY|两项消融的正式规格 GPU 短测|本机先前已在 512×640 的 Trainer_BlockV1.validate 出现 OOM。此次原尺寸只检查加载器。需要大显存卡完成真实初始化、batch 4、224 裁剪、原尺寸验证、最佳重载、完整推理和恢复。禁止自动降低训练或推理规格|
|SERVER_ONLY|部署环境及正式实验|复查服务器资产、真实多卡重排和并发、显存余量、正式训练及全量评价。VIII 等待真实红外数据和原脚本，IX 等待作者运动定义、粒度、分组及三种参考方法的逐图来源。未填论文数值|

## 本机外部方法显存

production-smoke 的 PyTorch 峰值已分配显存，单位 MiB，四舍五入。训练和验证取跨阶段峰值，推理取五个测试目标中最高值。记录的物理卡和逻辑卡均为 0。此表只反映本机小样本运行。调度还需考虑缓存、CUDA 上下文、显存余量和实际服务器环境。

|模型|训练|验证|推理|
|---|---:|---:|---:|
|BPCNet|1839|2252|2134|
|WBTSN|1127|1233|1002|
|EDVR standard|188|1085|1038|
|BasicVSR++ standard|1250|584|497|

## 复测命令

PUB 指向校验过的本地临时资产根。SPyNet 安装和服务器完整命令见 [运行手册](SERVER_RUNBOOK.md) 第 3–5 节。

```bash
export MTRC_IPT_GENERAL_ROOT="$PUB/datasets/data"
export MTRC_IPT_BLOCK_V1_ROOT="$PUB/datasets/data_block_v1"
export MTRC_IPT_CHECKPOINT_ROOT="$PUB"
export MTRC_IPT_RESULTS_ROOT="$PUB/final-preflight"
export MTRC_IPT_SPYNET="$HOME/.cache/mtrc-ipt/spynet_20210409-c6c1bd09.pth"
export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
P=.venv-ipt/bin/python
"$P" -B -m pytest -q tests
MTRC_IPT_PROJECT_ROOT="$PWD" scripts/server_preflight.sh
MTRC_IPT_CAPACITY=light "$P" -Bu -m ipt_experiments.cli smoke --gpu cuda:0 --components edvr basicvsrpp
"$P" -Bu scripts/verify_pipeline.py --mode quick --gpu cuda:0 \
    --experiments exp01_bpcnet exp02_wbtsn exp03_edvr exp04_basicvsrpp
"$P" -Bu scripts/verify_pipeline.py --mode quick --real-init --gpu cuda:0
"$P" -Bu scripts/verify_pipeline.py --mode production-smoke --gpu cuda:0 \
    --experiments exp01_bpcnet exp02_wbtsn exp03_edvr exp04_basicvsrpp
ruff check ipt_experiments scripts/verify_pipeline.py tests
git diff --check
```

所有 verification_only 输出留在独立临时目录。各次临时测试的 Git HEAD 是相应提交前的基线，training_revision.code_sha256 对应该次实际源码。正式运行请从最终提交重新建立 run_id。
