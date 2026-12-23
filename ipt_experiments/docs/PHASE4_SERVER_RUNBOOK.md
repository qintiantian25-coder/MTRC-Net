# Exp10 服务器运行手册

## 环境和只读边界

仅使用 `/root/Qtt/MTRC-IPT-Experiments` 的 `ipt-supplementary-experiments`。准备好现有 IPT Python 3.11、PyTorch CUDA、OpenCV、Git、tmux、nvidia-smi 和四个固定子模块。禁止改正式项目、旧实验、上游源码和历史 checkpoint。执行顺序及可复制命令见 [Claude 执行单](PHASE4_CLAUDE_TASK.md)。

|用途|服务器路径|
|---|---|
|来源|`/root/Qtt/MTRC-Net_Research_Archive_20261217/results`。若三文件在另一个已审计的目录，仅在 init 时指定 --weights，仍须通过所有原始 SHA256|
|General|`/root/Qtt/MTRC-Net_Research_Archive_20261217/data`|
|Block-v1|`/root/Qtt/MTRC-Net_Research_Archive_20261217/data_block_v1`，锁定后只用 test_sharp 和四档 test_severity|
|新增文件|`/root/Qtt/MTRC-IPT-Results/phase4` 下的 initializations、smoke、runs、logs|

独立入口拒绝所有 MTRC_IPT_* 环境覆盖。禁用旧矩阵的 profile 和快速验证开关。初始化、短测和正式训练分别使用新 ID。正式任务必须引用相同代码、协议、真实初始化、数据及硬件下通过的 smoke ID。模型状态按轮独立保存，单份约 54 MiB。按 100 轮及三路 float32 图像计算，仅 epoch 权重和 5×461×3×512×640 的原始预测约需 14 GiB，另预留 PNG、日志、失败现场和多次运行空间。建议启动前至少有 25 GiB 可用。

## 启动前检查

- `init` 逐项检查 [初始化白名单](PHASE4_INITIALIZATION_AUDIT.md)。只允许创建新目录。已有合格初始化可直接 preflight 复核。
- `preflight` 和 `dry-run --strict` 重新核验全部初始张量、版本、相对文件名和文件摘要、训练验证内容交叉、链接、帧连续性、成对 GT、静态及闪光掩码、数量和 264 步预算。只扫描已允许的六个 General train/val 子目录。权重清单和验证清单冲突均需停下报告。
- 使用公开 General v1 的摘要清单，训练 `a4f44910d4ca299bfcc01e0b3ff50e96029aa6ba35264f2b096e6a70d81c5308`，验证 `f898f88f3c0e9114f25e3ab3db080708ba30cb3c2adff7e63bc9fa9a71caf44a`。服务器若存在额外文件、重新编码或软硬链接，先报告差异，禁止改摘要放行。训练期间不读取任何测试路径。锁定 winner 后才检查测试路径、测试图像与训练验证图像的内容重叠、六序列与五目标中心一致性。
- 按物理 GPU 编号选择设备，程序使用 UUID 映射到 torch 逻辑编号。要求原生 BF16、无其他计算进程且空闲显存至少 73,728 MiB。获得设备锁和运行锁后检查，训练轮次、验证和评价目标之间复查其他进程。需在服务器调度层保留该卡，文件锁不能阻止其他用户绕过启动器。禁止降 batch、裁剪、容量、精度或切块。
- `production-smoke` 使用相同 batch 4、224²、12 workers、正式 Adam 和 100 轮余弦曲线。每轮只做一次更新，选验证序列 001、002 各首帧整图，首次更新后受控中断，重建模型恢复至第二次更新，严格重载最佳并复算盲区分数。该过程不打开测试集，不把短测权重用于正式初始化。

## 训练、恢复和 ETA

正式输出位于 `$R/runs/$RUN`。`snapshot.json` 固定训练代码、硬件、配置和数据身份。`sessions` 区分各次命令和可用显存，`gpu.json` 记录各阶段峰值。`status.json`、`selection.json`、`epochs.csv` 可用于监控。`initial` 保存初始恒等检查。每个 epoch 子目录包含逐图验证、训练审计、学习率、有效梯度与模块变化以及完整 checkpoint。`diagnostics` 另存关键轮。

每完成一轮先保存不可变 checkpoint，再原子提交 selection.json，最后发布 latest.pt、best_val_blind_psnr.pt 和 best_val_trc.pt。恢复从最近已提交**完整轮**边界开始。若在某轮中间中断，重放该轮，孤立目录留档。加载模型、Adam、CosineAnnealingLR、随机数、累计更新、最佳记录和早停状态。通过每轮 seed+epoch 重建采样和 worker 随机序列。BF16 使用 autocast，未启用 GradScaler。CUDA grid_sample 反向存在非确定性限制。

1. 若快照、数据、硬件或版本变化，保留旧运行，用新 ID 从头预检及短测。不要把回退模型用于论文。
2. 有 selection 且未封存时，确认原进程已退出，通过 `bash scripts/launch_phase4.sh resume "$RUN" "$SMOKE" "$INIT" "$GPU"` 恢复。同一目录存在 sealed.json 时，只允许评价恢复。若连快照都未写成功，用新运行 ID。
3. `monitor` 根据首个正式轮的 epoch_seconds（训练、验证及诊断，未计保存该轮大权重）输出 10、30、50、100 轮总小时数，依次取 T×10/3600、T×30/3600、T×50/3600、T×100/3600。剩余上限按已完成轮均值估算。早停、排队、初始化、存盘和五目标评价会影响总工时。禁用短测时长代替正式 T。
4. 出现非有限值、冻结漂移、无头部更新、异常梯度、身份冲突或 OOM 时保留现场。候选几何、弱补偿或边界指标警示仅作诊断，不自动改变协议。

## 评价及验收

正式结束并核验最佳后自动封存 `sealed.json`，随即评价 General 和四档 Block-v1。`verify-best` 可重复检查选优和摘要。已封存的评价因工程故障中断时，先查明原因，再执行 `bash scripts/launch_phase4.sh evaluate "$RUN" "$SMOKE" "$INIT" "$GPU"`，使用同一胜者写入新评价目录，失败目录保留。completed 运行不可重启。拒绝用其他 checkpoint、其他轮或其他运行的分数补表。

以最终 status.json 中的 directory 为准。检查 report.json、tables.json、Table_I、Table_II、Table_IV 的 raw/display CSV、四档增益、每个目标下的 manifest、predictions_sha256、逐图和逐序列结果、float、predictions 与分区检查。核实同一 SHA256、同一 461 中心、所有负增益和空区域记录。交付后停止。
