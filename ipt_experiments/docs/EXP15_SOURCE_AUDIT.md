# Exp15 开发前源码审计

审计基线为 `9a01cf45d9a465e326933b05d5e91c16c98a6f61`，本地与远端实验分支相同，工作树和四个子模块干净。对照 Exp07 训练版本 `6cf760e`，models、common、training 和 stage3.cfg 中增量只有独立的 train_trcm_general.py。以下结论来自现有计算图和运行入口。服务器归档及其指标未经本次本地访问。

## 从 IMAN 到 36 个候选

1. `models/model.py` 的 IMAN.forward 用五帧建立特征 F、退化核 KD 和运动特征 f，给出带中心约束的有界位移及置信量 f_Y。`models/stage2_spatial.py` 中恢复端实际消费 F、KD、f。MGDF 用图像与 F 的拼接、f 和 KD 的投影进入 MMAR，再由 f_conv2 粗估计、第一次 bwarp、拼接运动特征/粗补偿图/重复的中心图、f_conv3 精估计。TRCM 使用 f_conv3 hook 缓存的最终 fx，不能直接拿 f_Y 对齐概率。
2. ImageBWarp 的 scale 为 1。BT 展平，在目标 (x,y) 反查源 (x+u,y+v)，u、v 来自 fx 前两通道。backwarp 在 [-1,1] 网格上加 (2u/(W−1),2v/(H−1))，双线性、零填充、align_corners=True。warped_X 是采样灰度乘 sigmoid(fx[2])。`models/stage3_trcm.py` 再乘 exp(fx[3]) 得 warped_corr。log_q、反算的 x_raw 和 KR 均不进入 72 通道头。
3. TRCM.forward 先补偿再 unfold_taps。对每帧复制边缘一格，3×3 行优先展开。45 槽索引 9t+3r+c，去掉 t=2 的 [18,27)，保留 0、1、3、4 帧各九个。邻域位置使用该位置自己的运动场。backwarp_valid_mask 用同一归一化网格检查两轴绝对值 ≤1，再同序展开、去中心、detach 得 V。它不判断盲元。
4. res_conv2 的 hook 保存未截断 R_raw。compose_trcm_features 的前 36 路是 V×(C−R_raw)，后 36 路是 V。`Y_Res=clamp(R_raw,0,1)` 用于空间输出、监督目标和最终融合。若在差分中换成截断值，即使 P=0 也无法保证逐元素回归。头为 72→32→16→1，有偏置及 tanh，零输入不保证零输出。

## IBPD 依赖和可行性

`BRNet_SemanticStage2_Spatial.forward` 取 x[:,:,2:3]，独立运行 feature_extractor 和 SRB_blocks（保留初始特征，Fw 从 None 递推），从 Fw 取 relu(blind_res_conv1(Fw))。detect_net 接收分离梯度的特征和中心原图。IBPD 的 local_path 与 context_path 拼接后，head 输出原始 logits，forward 只做一次 sigmoid，值高表示盲元。既不需要其他帧的运动，也不依赖 MGDF、GT 或残差头。可对四个邻帧分别调用同一组冻结模块。不能复用仅含 feature_extractor 的 F_all 代替完整空间分支。

`models/mtrc_net.py` 的 paper_fill 对中心检测概率以 ≥0.5 二值化，填封闭孔形成 M_b，最终 clamp(Y_Res + M_b×Delta_T,0,1)。邻帧用后处理之前的连续概率。复用 ImageBWarp.flow_only 和原 unfold，四个源像素的概率按同一双线性权重混合，代表污染权重占比。不得乘图像置信、曝光或再做 sigmoid。固定检测支路在 eval/no_grad，R=V×(1−P) 分离梯度，原 C 对运动与光度的梯度路径保留。

## 训练与评价证据

- `ipt_experiments/runner.py::_trcm_config` 从 stage3.cfg 派生 full/dense/显式差分，内部标记 exp07_trcm_full。`training/main_semantic_stage2.py` 设置 seed 1234，training/main_blockv1.py 将数据入口替换成 get_dataset_mgtrc。训练用 BlindPixelDatasetCropAware 调用 common/data_blindpixel.py 父类，记录已有随机调用以对齐五帧监督掩膜，验证直接用父类。训练随机打乱、随机 x/y 裁剪、分别以 0.5 概率水平和垂直翻转。五帧，1057 个训练窗口，12 个持久 worker，batch 4，patch 224，drop_last，每轮 264 次更新。验证 batch 1，316 个中心。
- Stage-1 和历史 Block-v1 recipe_E10 的 stage3_init.pt 按 finetune 加载，后者摘要 `1aa7bae23c7577ee7699dad84f4b7b1f7b1054145b317781fdf7354fff870b28`。历史优化对象是原 TRCM，可能有利于几何基线。此对照只能回答这一起点追加训练的效果。
- `training/train_blockv1.py` 隔离其他损失。中心 128² 内分别平均盲区 |Delta_T−detach(GT−Y_Res)| 和正常区 |Delta_T|，后者乘 0.2。paper_l1 总权重 1。冻结 IMAN、空间和 IBPD，仅优化 mgdf_feature_extractor、mgdf_MMAR_blocks、mgdf_f_conv1、mgdf_d_conv、f_conv2、f_conv3、trc_head。沿用 training/train.py 与 train_semantic_stage2.py 的 Adam、5e−5、轮末调度（第十轮后 1e−5）、BF16、裁剪配置 0.5。
- `ipt_experiments/stage3.py::fit` 固定 10 轮，E1/5/10 以关闭 autocast 的全图验证，逐样本中心监督损失取均值。严格较小的 val_L_TRC 更新 model_best_blockv1_trc.pt，平手留早，latest.pt 保存恢复状态。无测试选优。冻结参数、空间哈希、步数、优化器及 RNG 均有检查或记录。
- `inference/mtrc_inference.py` 与 `ipt_experiments/paired_outputs.py` 的正式口径为四档相同 461 个中心，整图 512×640，original_fp32，同 forward 提取 Spatial Res 和最终预测。先转 float64 再乘 255，对原始 GT 计算 SSE，按像素汇总 PSNR。沿用原连通域和距离分区，不能把深度段并集无条件视为 Interior。
