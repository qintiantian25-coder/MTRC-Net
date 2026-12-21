# 模型适配与复核

版本以 [第三方固定提交](THIRD_PARTY_PINS.md) 为准。以下参数量由实际构造的模型参数求和，含冻结参数。适配位于 models.py、upstream.py 和 training.py，保留 gitlink。只加载固定代码中的必要模块，映射局部 imports，跳过未使用的包级数据、注册与训练脚本副作用。仅对可信源码和权重执行。

|网络|实际参数量|核查依据与适配|
|---|---:|---|
|BPCNet|9,767,809|Wave/unet.py，原灰度 UNet，padding=True。输出恢复图及 L、HL、LH、HH，按 train.py 的顺序对 Haar 目标做五项等权 MSE。FCSTN 为仓库内原始实现|
|WBTSN I|10,244,827|model.py，UNetWavelet，wf=6、BN，主图 MSE + 0.25 × 四子带 MSE 之和|
|WBTSN II|G 7,418,977，D 2,763,393|train_stage2.py 的 CorrectionNet 和 PatchDiscriminatorSN。base_ch=48、2 个残差块，输入 smooth 与 noisy。G 先更新，残差 L1 ×2、最终 L1 ×8、相对平均对抗 BCE ×0.0035，D 每次一次，两者 Adam betas=(0.5,0.999)。基础网络 eval、无梯度。最终为 smooth + correction|
|EDVR light / standard|1,077,105 / 4,040,545|BasicSR archs/edvr_arch.py 的构造默认宽度 64、变形组 8。轻量 32/4。两者提取 5、重建 10，TSA 开，hr_in 和 with_predeblur 开，predeblur.conv_first 改单通道，conv_last 从 64 输出 1，保留 x_center 残差。宽高补到 16 的倍数|
|BasicVSR++ light / standard|3,249,999 / 7,396,783|MMEditing basicvsr_pp.py 默认宽度 64，轻量 32，均每分支 7 块，16 变形组。is_low_res_input=False，灰度复制 RGB，输出取第 3 帧 RGB 算术平均。保留两轮双向传播、二阶对齐和同分辨率残差，输入至少 256，仅补齐到 4 的倍数|

BPCNet 和 WBTSN Stage I 使用每步余弦 LR，最低 1e-6。production-smoke 按完整 General 数据量和正式上限保留余弦周期。两者使用预设验证指标及多最佳保存。外部模型默认 FP32。两种视频网络未指定环境变量时均构建 standard，light 仅供调试。适配后的容量、灰度映射、训练预算和下述光流策略应一同报告。

## 固定版 BasicVSR++ 的 SPyNet

[官方说明](https://github.com/ckkelvinchan/BasicVSR_PlusPlus/blob/bbd417c6ac3b995148e98960f4b7458900774889/configs/README.md) 和 [同分辨率去噪配置](https://github.com/ckkelvinchan/BasicVSR_PlusPlus/blob/bbd417c6ac3b995148e98960f4b7458900774889/configs/basicvsr_plusplus_denoise.py) 指向 [OpenMMLab 的 SPyNet 文件](https://download.openmmlab.com/mmediting/restorers/basicvsr/spynet_20210409-c6c1bd09.pth)。实测 5,770,988 字节，SHA256 为 `c6c1bd09b52d05ba17f3e701f549d6faf5e314aabce8ae462c1c171a8d6c4914`。无外层 state_dict，直接为 OrderedDict。先核文件摘要，用 torch.load 的 CPU 和 weights_only 模式读取。固定版 mmedit/models/backbones/sr_backbones/basicvsr_net.py 的 SPyNet 在注册 mean/std 缓冲区前用 mmcv.runner.load_checkpoint 严格加载。再与 named_parameters 逐张量比较。实测匹配 60/60 个张量，共 1,440,300 个标量，missing 与 unexpected 均为空。文件缺失、错误或不匹配都会报错。下载和校验见 [手册第 3 节](SERVER_RUNBOOK.md)。

|方案|结构与损失|光流训练及学习率|
|---|---|---|
|固定仓库去噪配置|64 通道，15 块，Charbonnier|[上游训练器](https://github.com/ckkelvinchan/BasicVSR_PlusPlus/blob/bbd417c6ac3b995148e98960f4b7458900774889/mmedit/models/restorers/basicvsr.py) 在 step_counter 小于 5000 时冻结 SPyNet，达到 5000 时解冻。Adam 1e-4，betas=(0.9,0.99)，SPyNet 倍率 0.25，CosineRestart 周期 600000，最低 1e-7。REDS4 也冻结 5000 步，Vimeo90K BI/BD 为 fix_iter=-1|
|本次红外适配|64 通道，7 块，五帧输入，中心灰度 L1|沿用原有联合优化。默认先加载上述光流参数，第一步起与其余网络一起更新，无冻结期。Adam 固定 1e-4，betas=(0.9,0.999)，光流倍率 1。显式 random 只改变初始化。恢复和推理以对应训练 checkpoint 的完整网络参数为准|

固定版 BasicSR 的 arch_util.DCNv2Pack 在本机 torchvision 版本直接调用 torchvision.ops.deform_conv2d。固定版 MMEditing 的版本检查为 1.3.13 至 1.6。默认用 mmcv 1.5.3 的 CNN、初始化与权重工具，局部将 mmcv.ops 的 DCNv2 参数签名适配到 torchvision 带 mask 的真实可变形卷积。按 MMCV 初始化偏置为零，权重范围一致，保留上游 offset、mask、flow 和传播代码。未验证与原生 mmcv-full 的逐数值一致性。要核对原生路径，另用已验证的 mmcv-full 1.5.3 独立解释器，配置 dcn_backend="mmcv"。禁止在同一环境同时装 mmcv 和 mmcv-full。Kornia 只在上游未执行的训练脚本导入，本工程实际损失不调用它。
