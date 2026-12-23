# 第三阶段 Block-v1 专项微调矩阵

本轮在已完成的 General 训练基础上，给四个外部方法各 20 轮 Block-v1 适配。正式目标为 4 个任务、5 个独立阶段、80 轮和 16 项评价。只发布 Table II、Table IV 对应的四行及微调前后增益。Table I 仍使用原 General 结果。Exp01–09 的默认配置、既有权重及表格保留。跳过 Exp10，不运行 MTRC-Net。

## 源码审计与复用

- 原通用 `finetune` 沿用目标模型的实验配置和目录，在同一模型名下查找 General 权重，无法准确区分 Exp04 与带独立实验目录的 Exp09。它也没有这四个固定来源的校验清单，且会沿用 General 的早停协议。
- `scripts/phase3.py` 在子进程内启用 `MTRC_IPT_PHASE3=1`。`settings` 先解析已校准的第二阶段 TOML，再由 `phase3.register` 从指定来源复制结构并应用 [第三阶段配置](../config/phase3.toml)。不写回配置文件。无显式 ID 的旧计划仍是 6 项。使用 `Paths.bind("general", source_run).run(source)` 定位原始目录，Exp09 自带 `phase2_id`。目标目录使用新的 `phase3_id`。
- 复用原始训练器、模型适配器、三种最佳权重、验证、推理与正式区域评价器。原 `launch` 每张卡只安排一个任务。新增队列仅调用指定 ID 的 `run --with-evaluation`，独立于旧调度进程。

## 配置与来源

| 实验 ID | 初始化 | 轮数 | batch | 裁剪 | 初始学习率 | 损失及约束 |
|---|---|---:|---:|---:|---|---|
| exp11_bpcnet_block | Exp01 best | 20 | 2 | 256² | 3e-6 | 原图像及 Haar 子带损失 |
| exp12_wbtsn_block | Exp02 Stage I best | 10 | 2 | 256² | 3e-6 | 原 Stage I 损失 |
| 同上，Stage II | Exp02 Stage II best 的 G/D | 10 | 2 | 256² | G、D 均为 2e-5 | 冻结新 Stage I 最佳模型，保留原 G/D 比例、残差、重建及对抗系数 |
| exp13_edvr_block | Exp03 best | 20 | 1 | 128² | 1e-5 | Standard、64 通道、8 形变组、五帧、原始 DCN 和原全图 L1 |
| exp14_basicvsrpp_block | Exp09 best | 20 | 1 | 256² | 1e-5 | Standard、64 通道、7 块、torchvision DCN、五帧、Region-Balanced L1、λ_normal=1 |

Exp01、02、03 来自 `ipt-20261221-200043`。Exp09 来自 `ipt-phase2-20261222T041033Z-6cf760e`，核验第 96 轮及验证分数。五份 SHA256 均在上述 TOML 固定，加载前核对文件，随后交叉校验训练快照、原始模型参数配置、运行身份、完成状态、选优记录、权重内的轮次和验证指标。WBTSN 还核验原 Stage II 关联的 Stage I 文件哈希。禁止更换为 Exp08、Exp04 或其他运行。

所有实验的 `training_dataset=block_v1`、`adaptation=block_v1_finetune`、`selection_metric=val_blind_psnr`、`selection_mode=max`。每轮按验证集 pooled Blind PSNR 严格选最高，`best.pt` 对应 `best_val_blind_psnr.pt`，同时保留 MAE、全图 PSNR 最佳权重和 `last.pt`。固定预算期间不早停。沿用参考增益阈值和最近轮数记录 `potentially_not_converged`，其余正常结束为 `max_epochs_reached`，均不加轮。测试集不参与选优。

## 初始化、恢复和诊断

首次严格导入模型状态并对照所有张量摘要。从第 0 轮、0 步开始，新建 Adam 和适用的学习率调度。BPCNet 和 WBTSN Stage I 的余弦周期为本阶段轮数乘每轮有效批次数。视频模型与 Stage II 保留原固定学习率。Exp14 整体导入 Exp09，单独核查 SPyNet 参数与缓冲区摘要，保持可训练，不再加载通用 SPyNet 文件。Stage II 只从 General 导入 G/D，独立建立两个优化器。每轮检查 Stage I 的 eval 状态、梯度及参数哈希。

恢复使用同一 RUN、同一配置、版本、数据清单与权重摘要。按阶段从最后完整 epoch 恢复模型、优化器、适用的 scheduler 和 scaler、epoch、global_step、随机数状态及选优历史。若落盘中断只缺最后一条 CSV，使用已校验的 checkpoint 记录补齐。已有不一致记录、文件损坏及摘要不符会停止。`training_summary.json` 记录阶段耗时、实际轮数、步数、学习率、最佳验证轮次和结束状态，Stage II 分列 G/D 更新次数。

Exp13 和 Exp14 在验证 E1、E5、E10、E20 对同一中心记录盲区及正常区输入输出绝对残差、量化变化比例、梯度范数及相对 General 和 E1 的参数变化。诊断取自原验证前向，不干预选优。

## 数据与论文统计

训练和验证分别读取 `train_*` 与 `val_*`，禁止跨分割路径和文件复用。静态盲元坐标足以监督 Block-v1，保留 General 均衡损失对 flash 文件的检查。Exp14 复用原按样本盲区及正常区分别求均值的损失，空区域贡献为 0。掩膜只用于损失、验证及统计。网络输入只含退化帧。

Q06、Q12、Q18、Q30 各用 461 个相同的 512×640 中心帧，每个模型四档使用同一组验证最佳权重。正式统计读 float32 预测，按原灰度尺度使用 float64 累积 SSE。pooled PSNR 为 `10 log10(255² × Σpixels / ΣSSE)`。复用原 Boundary、Interior、Depth 分区和 GT 掩膜。输出逐图、逐序列、全局 SSE、像素数、PSNR、清单、权重哈希与配置快照。

Table II 使用 Full PSNR，Table IV 使用 Q30 的 Interior、Depth 2–4、Depth 4–6、Depth ≥6、Boundary。四档对比用 Full，Q30 对比包含七个区域或范围。Before 来自对应 General 直接评价的原始文件。只有协议、样本数、ID 和完整清单摘要一致且双方值均有效时，才计算未舍入的 After − Before。不匹配时保留双方及 Reason，留空 Gain。来源缺失、重复、摘要损坏或权重错误需核查，禁止人工填数。
