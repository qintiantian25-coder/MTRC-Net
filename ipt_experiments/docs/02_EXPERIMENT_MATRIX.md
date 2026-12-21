# 实验矩阵

第一阶段固定 **6 个训练任务，最多 480 轮，22 个基础评价目标**。外部四个任务只在 General 上训练及选优。各自的同一份 General 最佳权重测试 General 和全部四档 Block-v1。4 + 16 + 2 = 22。Q30 一次预测同时产生全图、区域及深度指标。真实红外与运动汇总单列。

|ID / CLI 名称|训练、初始化|训练预算|验证与最佳来源|正式评价|
|---|---|---|---|---|
|Exp01 exp01_bpcnet|General 从头，灰度单帧|40–100 轮，batch 2，256，Adam 3e-5|同一训练根 val，最高盲元 PSNR，best.pt|General I，Block 四档 II、Q30 IV，可选 VIII|
|Exp02 exp02_wbtsn|General Stage I 从头，Stage II 冻结该次 stage1/best.pt|Stage I 40–100 轮，Stage II 20–60 轮，batch 2/2，256，3e-5，G/D 均 2e-4|同根 val，逐阶段最高盲元 PSNR，推理取 stage1/best.pt + stage2/best.pt|同 Exp01|
|Exp03 exp03_edvr|standard 64 通道、8 变形组，5 帧同分辨率，General 从头|40–100 轮，batch 1，128，Adam 1e-4，中心 L1|同根 val 的完整时窗，最高盲元 PSNR，best.pt|同 Exp01，另加 Q30 IX|
|Exp04 exp04_basicvsrpp|standard 64 通道、每分支 7 块，官方预训练 SPyNet，其余参数在 General 从头训练|40–100 轮，batch 1，256，Adam 1e-4，中心 L1|同 Exp03|同 Exp03|
|Exp05 exp05_trcm_point_sampling|仅 Block-v1，Stage I + stage3_init，中心点|10 轮，batch 4，224，5e-5|Block-v1 val，最低 L_TRC，model_stage2/model_best_blockv1_trc.pt|Q30 V|
|Exp06 exp06_trcm_without_explicit_differences|同 Exp05，保留 36 个邻域值，去掉差分|同 Exp05|同 Exp05|Q30 V|

正式视频默认 standard。调试可显式选 `MTRC_IPT_CAPACITY=light`，结果和权重分别进入各自的 variant 目录。调试时可用 `MTRC_IPT_SPYNET=random`，需另取 run_id。

外部阶段独立监控 `val_blind_psnr`（dB，max），`patience=15`，`min_delta=0.01`。从第 1 轮记录参考值，累计提升严格超过 0.01 dB 才重置计数。到达最低轮数时，若此前已连续 15 轮或以上未重置，可立即早停。所有严格提升均参与最佳权重保存。WBTSN Stage I 达到上限或早停后进入 Stage II，计数重新开始。Exp05/06 固定 10 轮，不启用早停。

Exp01–04 使用同根 val，每序列两端各排除两帧，公开数据每套均有 316 个有效验证中心。单帧模型只输入中心，视频输入对应五帧。训练仍允许单帧模型使用全部配对。General 和 Block-v1 的 `[selection]` 均默认 `val_blind_psnr`，后者汇总所有盲元 SSE 与计数。另存全图 MAE、全图 PSNR 最佳，详见 [选优与来源](04_EVALUATION_PROTOCOL.md)。

所有方法在正式 test 上只取完整五帧窗口中心。Exp05/06 沿用 stage3.cfg 的监督中心 128、BF16、验证周期及学习率策略，正式验证在第 1、5、10 轮。仅优化 mgdf_feature_extractor、mgdf_MMAR_blocks、mgdf_f_conv1、mgdf_d_conv、f_conv2、f_conv3、trc_head。IMAN 和检测器保留正式优化器对象且不 step。

第二阶段暂缓。仅 `finetune` 子命令可显式从已完成且通过哈希核验的 General 最佳权重开始 Block-v1 微调，需另给源 run_id、新 run_id 和轮次上限。EDVR、BasicVSR++ 在 TOML 预留各自学习率覆盖位置。WBTSN 分阶段加载基础网络和 G/D，优化器重建。第一阶段的 `adaptation=none` 与第二阶段的 `adaptation=block_v1_finetune` 按训练集、编号和汇总目录隔离。禁止根据 Block 测试指标挑选 checkpoint。

I 含逐图 PSNR/SSIM 和六项盲元指标，II 为四档 pooled PSNR，IV 为五个区域，V 加全图。VIII、IX 的依赖见 06。III、VI、VII 无新增行。
