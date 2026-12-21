# 接管审计

2026-12-21 本地独立 worktree，分支 `ipt-supplementary-experiments`。接管点 `9d89447340247dadf4a580796a8d94c41dc75221`，正式基线 `aa713f6188fb516f3ea5d277ba708c8cc7a33916`。接管时工作区干净，四个 gitlink 与 [固定版本](THIRD_PARTY_PINS.md) 相符。未修改正式工作区、远端、服务器或既有结果。只读下载 README 指向的公开发布包供本地检查。可用 `git show 9d89447:ipt_experiments/runner.py` 等查看修复前证据。

## 沿执行链核查

|接管时证据|后果与处理|
|---|---|
|`runner.run_trcm` 直接运行 `training.main_semantic_stage2_mgtrc`，无 `--train`，该入口未安装 BlockV1 trainer|改走 `main.py --train` → `training/main_blockv1.py` → 正式构造、加载、训练和验证方法。消融专用循环在加载后接入，拒绝空批次、空验证、无更新和非有限指标|
|`training/train_semantic_stage2.py` 优化后无条件 clamp 冻结的 blind_res_scale_param|在消融中跳过该写操作，审计七个训练组、优化器、前后参数 SHA256。完整模型路径保留|
|`training/train.py`、`train_semantic_stage2.py` 的保存字段缺少 best_blockv1_trc，原循环在验证前写 latest，最佳落盘异常被吞|消融在验证之后原子写 latest，记录最佳轮次、损失、随机状态与变体，恢复时核对。最佳保存失败上抛。检查最新轮次、步数、优化器和最佳文件再完成|
|`evaluation.evaluate_experiment` 可以回退到无标签 best、latest，`inference/mtrc_inference.py` 两条快速通道硬编码 dense 差分|强制指定正式最佳文件和 original_fp32。单独 inference.cfg 保留初始权重。加载后核对实际采样和差分标志，检查最终融合|
|`models._load_module`、BPCNet、WBTSN 修改全局搜索路径和模块缓存|用局部导入绑定读固定源文件，测试 MTRC 与上游同进程导入。上游 Wave 的 FCSTN.forward 原样返回输入，保留该固定版本行为|
|WBTSN 读取不存在的 batch_size，Stage I 写根目录、Stage II 读 stage1，runtime 缺 frame_count，stage 关键字重复，阶段指标被覆盖|修正两个阶段的字段、目录、状态和依赖。冻结基础网络，校验 Stage I 哈希，恢复 G/D 双优化器。恢复两种小波模型上游按 batch 余弦学习率|
|CUDA 恢复 RNG 张量可能位于错误设备，原验证偷偷缩放输出|从 CPU 反序列化受信任的训练状态，拒绝验证尺寸错误。旧版依赖和硬编码 cuda 默认卡的问题见模型说明|
|仅有 dataset_root，四档执行 val，单帧与视频中心集合不同，正式加载器可用零图替代缺失 GT|训练根、测试根和共享 GT 分离，训练前检查 Stage-3 文件，测试统一五帧 manifest，拒绝缺帧、重复、错误对应和覆盖不全|
|原评价仅用量化图，盲元 PSNR 被区域字段覆盖，General 未排除无限逐图 PSNR|General 对齐 evaluate.py，Block 保存并评价浮点图。Boundary 复核后保留。详见评价协议|
|调度初次忙即失败，按一套默认数据评价，状态目录冲突，只有索引和按序列聚合|按训练集、变体和运行编号调度，GPU 忙等待，失败隔离，逐目标记录评价，按实测输出表格，Table IX 比对逐图 ID 与像素数|
|安装脚本无限制升级，mmcv-full 上限过宽，旧全包导入有无关依赖|隔离 .venv-ipt，固定版本，实际验证 torchvision DCNv2 路径。调度子进程显式设 GNU 线程层修复本机 MKL/libgomp 冲突|

## 保留与风险

- 复核 `models/stage3_trcm.py` 的时间优先槽位、几何掩码与残差构造，两种消融数学实现保留。默认网络、stage3.cfg、正式损失公式和第三方文件未改。
- 阶段切换遵循正式加载顺序。stage3_init 内的 model_D 会覆盖先读入的 Stage I 参数，冻结校验从完成加载后开始。不能把 stage2_model.pt 当作历史 Spatial Res。
- 本机 CUDA 验证包括合成数据全流程、公开发布包清单与真实初始化。8 GB 本机在真实 512×640 Stage-3 验证时出现 OOM，修正了原生异常堆栈超过 30 行导致的 OOM 误报。服务器必须在原始分辨率复测。证据和缺口见 05、06。随机恢复到 epoch 边界，多 worker 预取及 CUDA 非确定算子不保证逐位重放。

## 基于 612985b 的增量复核

本轮从 `612985b750404c8fdb237c0776162d16c1f3863b` 接续。正式模型、Trainer_BlockV1、stage3.cfg、上游 gitlink 及 III、VI、VII 的定义保持原样。主要变更及回归证据见 [本地报告](05_LOCAL_TEST_REPORT.md)。

- 容量从 light 改为 standard，SPyNet 从随机改为固定官方文件并核验逐张量内容。模型实际构造记录见 model.json，训练后不再把初始哈希当作训练所得权重的哈希。
- 外部方法原先各自取验证帧、仅按 MAE 保存最佳。现在按五帧有效中心对齐，使用数据集正式统计，分别保留三个验证指标的最佳轮次。Stage II 从相应 Stage I 最佳启动。正式消融继续按 L_TRC 保存。
- 短测原先丢弃 SPyNet 环境覆盖。现隔离输入与结果，继承模型及解释器设置，对照实际 loader、参数、权重与推理输出。正式规格检查见手册第 5 节。
- 原配置快照加入 Git、子模块、源码与输入内容摘要。评价另记推理和打分版本。调度按模型所需空闲显存排队，使用 UUID 对照物理卡与可见设备。本地单卡检查无法代替服务器多卡并发验证。

### 本轮最终训练安排

第一阶段以 [实验矩阵](02_EXPERIMENT_MATRIX.md) 为准。外部模型的 General 最佳权重直接测试 General 和 Block-v1。四个外部任务加两个消融共 6 项，最高 480 轮，22 项基础评价。核对基线时仅发现数值溢出处理的 patience。早停自第 1 轮计数，验证盲元 PSNR 比参考值累计提升严格超过 0.01 dB 时重置。达到最低轮数且累计 15 轮未重置才能早停。WBTSN Stage II 最低 20 轮，其他外部阶段最低 40 轮。真实最佳与早停参考分开保存。续训和完成检查核对各阶段的停止原因、计数和实际轮数。外部 Block-v1 训练从默认调度中移除，保留单独的显式微调命令。
