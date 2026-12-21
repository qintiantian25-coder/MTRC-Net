# 实验矩阵

默认运行 4 个 General 和 6 个 Block-v1 任务。每个训练目录含模型、训练集、变体、run_id 四层。General 和 Block-v1 分开训练和选择权重。以下是可执行的新实验方案，未认定为历史初始化关系。

|ID / CLI 名称|训练、初始化|训练预算|验证与最佳来源|正式评价|
|---|---|---|---|---|
|Exp01 exp01_bpcnet|两套数据各自从头，灰度单帧|200 轮，batch 2，256，Adam 3e-5|同一训练根 val，最低重建 MAE，best.pt|General I，Block 四档 II、Q30 IV，可选 VIII|
|Exp02 exp02_wbtsn|两套数据分别 Stage I 从头，Stage II 冻结该次 stage1/best.pt|200+200 轮，batch 2/2，256，3e-5，G/D 均 2e-4|同根 val，逐阶段最低 MAE，推理取 stage1/best.pt + stage2/best.pt|同 Exp01|
|Exp03 exp03_edvr|两套数据各自从头，5 帧同分辨率|200 轮，batch 1，128，Adam 1e-4，中心 L1|同根 val 的完整时窗，最低 MAE，best.pt|同 Exp01，另加 Q30 IX|
|Exp04 exp04_basicvsrpp|两套数据各自从头，可显式指定 SPyNet 权重|200 轮，batch 1，256，Adam 1e-4，中心 L1|同 Exp03|同 Exp03|
|Exp05 exp05_trcm_point_sampling|仅 Block-v1，Stage I + stage3_init，中心点|10 轮，batch 4，224，5e-5|Block-v1 val，最低 L_TRC，model_stage2/model_best_blockv1_trc.pt|Q30 V|
|Exp06 exp06_trcm_without_explicit_differences|同 Exp05，保留 36 个邻域值，去掉差分|同 Exp05|同 Exp05|Q30 V|

Exp01、02 的训练和验证使用单帧配对。所有方法在正式 test 上只取完整五帧窗口中心。Exp05/06 沿用 stage3.cfg 的监督中心 128、BF16、验证周期及学习率策略，正式验证在第 1、5、10 轮。仅优化 mgdf_feature_extractor、mgdf_MMAR_blocks、mgdf_f_conv1、mgdf_d_conv、f_conv2、f_conv3、trc_head。IMAN 和检测器保留正式优化器对象且不 step。

可选微调使用 `MTRC_IPT_INIT_GENERAL_RUN` 指向已完成的 General run_id，仅对外部模型的 Block-v1 任务生效。按相同容量加载最佳模型，WBTSN 分阶段加载基础网络和 G/D，优化器重新开始。使用新 run_id，预算可通过独立 TOML 配置。真实红外默认用 General 最佳，变更 runtime.real_training_dataset 可切换至 block_v1。两项选择均须作者确认后用于论文。

I 含逐图 PSNR/SSIM 和六项盲元指标，II 为四档 pooled PSNR，IV 为五个区域，V 加全图。VIII、IX 的依赖见 06。III、VI、VII 无新增行。
