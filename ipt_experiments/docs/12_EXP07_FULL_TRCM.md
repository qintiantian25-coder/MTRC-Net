# Exp07 Full TRCM 受控实验

## 训练

`exp07_trcm_full` 显式设置 `ipt_experiment_id`。仅此标记使完整模型进入 IPT 的 `stage3.fit`。保留普通 Stage-3 的默认入口。`MODES` 将 full 映射为 dense 和显式差分开启。训练开始及最佳重载后检查实际 TRCM 模块的 5 帧、3×3 采样核、72 通道头、采样和差分开关。模型数学、检测、填洞和融合实现沿用正式源码。

|项|正式协议|
|---|---|
|模型、训练器|MTRCNet，Trainer_BlockV1|
|两份初始化|与 Exp05/06 同一 stage1_model.pt、stage3_init.pt，仅加载权重开始追加训练|
|Stage-3 来源|历史 Block-v1 recipe_E10，已经历 Block 训练|
|Stage-3 SHA256|`1aa7bae23c7577ee7699dad84f4b7b1f7b1054145b317781fdf7354fff870b28`|
|Stage-1 SHA256|以服务器外部校准记录为准，预检显式传入可信摘要|
|训练|seed 1234，batch 4，patch 224，中心监督 128，lr 5e-5，AMP BF16，梯度裁剪 0.5|
|损失与融合|paper_l1，lambda0=0.2，paper_fill|
|预算|1057 个窗口，drop_last，264 步/轮，10 轮共 2640 步，禁用早停|
|验证及选模|316 个中心，E1、E5、E10，严格更低的 val_L_TRC 才覆盖最佳，平手保留较早轮次|
|调度|正式最低空闲 73728 MiB，独占物理卡|

冻结 IMAN、Res、IBPD。仅更新 mgdf_feature_extractor、mgdf_MMAR_blocks、mgdf_f_conv1、mgdf_d_conv、f_conv2、f_conv3、trc_head 七组。分别检查参数梯度许可、优化器覆盖、冻结及 Res 摘要和可训练参数变化。首轮前、恢复入口、各轮结束见 `parameters_start_0.json`、`parameters_start_<已完成轮数>.json`、`parameters_end.json`。恢复时对照最初的冻结摘要，并恢复优化器、调度器、最佳值、步数和 RNG 状态。Exp07 把 NumPy 随机状态存为基础类型，受限加载初始化和自身 checkpoint。`stage3_hashes.json` 校验推理配置、最新和最佳权重。

## 同一前向的两路输出

每个五帧窗口以 `original_fp32`、512×640、不切块送入最佳完整模型一次。`infer_window` 取得原始前向结果与本次缓存。直接取出并校验以下两个节点。

```text
Spatial Res   Y_Res   = clamp(R_raw, 0, 1)
MTRC-Net      Y_final = clamp(Y_Res + M_b * Delta_T, 0, 1)
```

M_b 为模型的 paper_fill 预测掩膜。真实掩膜和 GT 仅参与离线计分。Input 取同一窗口退化中心帧。Q06、Q12、Q18、Q30 各自对齐共享 test_sharp 的 461 个有序中心，使用同一最佳权重。每档的 `spatial_res/`、`full/`、`input/` 都含 float 下的 float32 NPY、predictions 下的可视化 PNG、manifest.csv、summary.json 和三种粒度的 CSV。Input 的摘要记录同次运行的权重用于配对，Input 本身不经模型校正。

`scripts/phase2.py spatial` 另行做只读对照。加载已核验的最佳模型，仅运行中心帧的 feature_extractor、SRB_blocks、res_conv1、upsample、res_conv2 和截断。逐帧与同档保存的 Spatial Res NPY 比较，rtol=0、atol=1e-6，输出最大绝对误差。不重复完整前向，不以对照结果替换预测。核对三组 Stage-3 的初始化与训练前后冻结摘要。旧 Exp05/06 没有独立 Res 摘要时，核验覆盖整个 Res 的全部冻结参数摘要。完整记录在 `spatial_audit.json`。

## 统计量

- 网络预测先转 float64 再乘 255，和 uint8 GT 相减后平方。Input 直接用原始灰度值。PNG 只做显示和文件一致性核查。逐图计算像素数与 SSE，各序列及全体分别累积，再求 MSE 和 pooled PSNR，沿用正式 MSE 下限 1e-12。
- `per_image_metrics.csv`、`per_sequence_metrics.csv`、`pooled_metrics.csv` 每个区域一行，记录 pixels、sse、mse、psnr、pixel_ratio、sse_ratio。两个占比的分母分别为当前统计范围的全图像素数和全图 SSE。零像素时保留 0 计数与 SSE，MSE 和 PSNR 留空。零分母比例留空。
- Full 由 Blind 与 Non-blind 分割。Blind 由 Boundary 与 Interior 分割。复用正式连通域面积及距离门控。Depth 2–4、4–6 和 ≥6 取盲区中相应距离段。小连通域可能通过深度条件但未通过面积条件，只有深度段并集逐像素等于 Interior 才做该闭合检查。`depth_partition_images` 记录满足条件的图数。
- 每档上层保存 `per_image_gains.csv`、`per_sequence_gains.csv`、`pooled_gains.csv` 和 `paired.json`。PSNR 增益取 MTRC-Net 减 Spatial Res，SSE 降低量取 Spatial Res 减 MTRC-Net，相对降低量除以 Spatial Res 的 SSE。保留负值。分析跨序列稳定性时同时查逐序列像素数、SSE 和增益，不用序列 PSNR 的均值替代总体结果。
