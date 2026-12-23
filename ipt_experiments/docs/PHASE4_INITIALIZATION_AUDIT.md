# Exp10 初始化来源与计算路径审计

基线 `12a4f64521d31a0ffcb909996c9848c2cb12b0c0`。使用 [项目公开发布的三个文件](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v1.0.0) 复核，与作者提供的服务器摘要一致。服务器原文件仍需原位复核。

|文件|SHA256|加载范围|
|---|---|---|
|stage1_model.pt|`ce64490e535d3409b1fe14a8e77dce98c5df861ff7a2ca410ee43964ebfbbec4`|IMAN 的全部 352 个张量，2,480,879 个参数，内部 epoch 64 对应 E65|
|stage2_model.pt|`8f12935ac6d544d8e31375bc0a5132fc4cf643d29b17a0a632412a140723daf7`|只读 R 字典中的 468 个空间张量，3,713,005 个参数。忽略附带的 D 和训练状态|
|stage3_init.pt|`1aa7bae23c7577ee7699dad84f4b7b1f7b1054145b317781fdf7354fff870b28`|历史 Block-v1 recipe E10。只取 detect_net 的 12 个张量、83,713 个参数，及 blind_res_conv1 的 2 个张量、57,680 个参数|

## 证据边界

IMAN 有 General Stage-1 E65 来源记录。Spatial Res 文件是从最终 stage3_model.pt 抽出的空间参数。General E570 记录、后续冻结日志及现存张量对照支持其历史来源，原始 E570 完整文件已经缺失。检测器的 General Stage-2 来源依赖服务器历史冻结链。blind_res_conv1 是同一检测路径必需的冻结输入，单独列示。当前文件的相等性无法独立证明完整训练史。不得将结论表述成已逐字节恢复原 E570，或所有模块都在本轮从零训练。

## 源码与白名单

1. `models/stage2_spatial.py` 在中心帧上运行 feature_extractor、SRB_blocks、res_conv1、upsample、res_conv2。`blind_res_conv1(Fw)` 经 ReLU 后与中心帧共同进入 detect_net。仅复制 detect_net 会改变检测器输入。
2. `models/stage3_trcm.py` 的 TRCM.forward 接受 KR，但正式稠密 36 候选与 36 几何通道的构造不使用 KR。因此 r_conv 保持新模型原生值并冻结。测试在非零预测头下扰动 r_conv，核对 ΔT、M_b 与两路输出。a_conv、blind_gate_conv 和三个旧融合标量也保留新模型原生值。`models/mtrc_net.py` 的 Eq. (4) 最终融合只用截断后的空间结果、独立检测掩码和 ΔT。
3. 以 seed 1234 新建 MTRCNet。mgdf_feature_extractor、mgdf_MMAR_blocks、mgdf_f_conv1、mgdf_d_conv、f_conv2、f_conv3、trc_head 全部使用原生初始化。476 个张量共 3,535,819 个参数。历史上已发现更新的 226 个及来源不确定的其余 250 个全部隔离。原生零值可能与旧文件某些数值相同，来源由加载路径和前后哈希证明。
4. `ipt_experiments/phase4_init.py` 校验原文件 SHA256 后用 weights_only 在 CPU 解包。旧 TRCM 值不会被索引导入。以原生状态为底，仅复制白名单键，未知状态、缺失键、形状或类型异常均拒绝，最终 strict=True 加载。模型共 1,323 个参数张量，847 个冻结，当前无注册 buffer。`provenance.json` 记录逐张量来源、维度、数目、训练属性和构建前后哈希，按模块记录参数与 buffer。`exp10_general_init.pt` 仅有 model，后续启动重新从三份来源逐键复建并核对。
5. 原 `training/train.py` 包含旧降档和 scheduler.step，`ipt_experiments/stage3.py` 对 Exp07 预算、中心窗及旧验证选优有专门约束。Exp10 独立管理 Adam 和每轮一次的 CosineAnnealingLR，校验每组实际 LR 与解析式及 last_epoch，复用 `Trainer_BlockV1._paper_trc_loss`。原训练器的 validate 会写最佳文件，因此独立实现整帧无副作用验证。

同一份初始化的文件摘要在每个训练、短测与恢复入口核验。跨平台重建时以各自生成的文件摘要和逐张量记录为准，禁止手工覆盖旧初始化。
