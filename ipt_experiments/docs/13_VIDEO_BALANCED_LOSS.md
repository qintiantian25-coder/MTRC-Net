# Exp08 / Exp09 视频模型区域平衡 L1

|项目|Exp08 EDVR|Exp09 BasicVSR++|
|---|---|---|
|初始化来源|沿用 Exp03 初始化协议|沿用 Exp04 初始化协议，固定官方 SPyNet|
|standard 容量|64 通道，8 变形组|64 通道，每分支 7 块|
|输入|5 帧退化图像|5 帧退化图像|
|General 训练|batch 1，patch 128，lr 1e-4|batch 1，patch 256，lr 1e-4|
|选模与早停|最高验证 Blind PSNR，40–100 轮|最高验证 Blind PSNR，40–100 轮|

保留已有适配器、权重初始化、优化器、精度和 DCNv2 后端。SPyNet 使用 [官方文件](https://download.openmmlab.com/mmediting/restorers/basicvsr/spynet_20210409-c6c1bd09.pth)，SHA256 为 `c6c1bd09b52d05ba17f3e701f549d6faf5e314aabce8ae462c1c171a8d6c4914`。严格匹配 60 个张量，首步起共同训练。禁止随机回退、light、加载旧视频实验输出或在这些实验 ID 下微调。Exp03/04 原有全图 L1 和输出目录保留。

## 监督与记录

`train_mask/<序列>/blind_pixel_coords.csv` 提供静态坐标，`flash_pixel_coords.csv` 以 frame_name 筛选中心帧闪烁坐标。取并集并去重，缺少坐标文件或坐标无效时停止。无闪烁点的标注文件保留表头。读取后将布尔掩膜与图像一同补边、随机裁剪和水平、垂直翻转，沿用原随机数调用。该训练器没有额外旋转步骤。掩膜作为独立张量送入损失，模型始终仅接收五帧。禁止由 GT 差分生成掩膜或在推理阶段用真实掩膜修正输出。

对每个样本先按区域归一化，所有误差和除法使用 float32。令 M 为真实盲区，e 为预测与目标在 [0,1] 灰度尺度上的绝对差。

```text
L_blind  = sum(M * e) / max(sum(M), 1)
L_normal = sum((1 - M) * e) / max(sum(1 - M), 1)
L_total  = mean_batch(L_blind + lambda_normal * L_normal)
```

空区域贡献 0。正式 lambda_normal=1.0。`epochs.csv` 和状态记录 loss_total、loss_blind、loss_normal、blind_pixel_ratio、blind_pixel_count、normal_pixel_count、gradient_norm、learning_rate。损失和梯度范数按步平均，计数为全轮像素总数，比例由总数计算。梯度范数在解除 AMP 缩放后、更新前读取。

## 评价与诊断

General Val 共 316 个五帧有效中心。val_blind_psnr 按 dB 最大化，严格新高保存最佳，另存最低全图 MAE、最高全图 PSNR 和 last。早停自第一轮计数，仅相对参考值累计提升严格超过 0.01 dB 时重置，达到第 40 轮且累计至少 15 轮未重置才触发。达到预算上限按原协议记录状态，不自动加训。

General Test 与 Q06、Q12、Q18、Q30 各 461 个有效中心，全部使用同一 General 最佳，adaptation=none。General 使用 uint8 图像，Full PSNR、SSIM 逐图平均，Blind MAE、RMSE、PSNR 和 OR 按盲元像素汇总，OR@5/10/20 严格小于阈值。Block-v1 使用浮点预测与区域 pooled PSNR。测试集不参与选模、损失配置或预算调整。

`video_diagnostics.py` 仅在新实验开启。E1、5、10、20、30、40、60、80、100 中实际到达的轮次使用同一验证清单首个中心，复用该次预测和输入。诊断不做额外模型前向、采样、反传或选优。`diagnostics/E001.json` 等文件包含输入和输出的 uint8 Blind PSNR、浮点输出 Blind PSNR、输出相对输入的两区平均绝对残差（灰度级）、量化后盲元变化比例、相对 E1 参数的 L2 变化、梯度最大范数与异常标志。仅作观察，不能据此调整本批任务。空区域的不可定义量为 null。

E1 的 CPU 参数保存在 `diagnostics/epoch1_parameters.pt`，后续核对摘要与样本 ID，不作为模型初始化或恢复权重。损失或梯度异常会写入 failure.json 并由训练器报告失败。其他异常检查 status.json 和 training.log。不得移除报错后继续训练。需要对照诊断开销时可在新配置和新 RUN 中显式关闭 diagnostics。
