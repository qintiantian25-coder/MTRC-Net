# Exp10 · General-only MTRC-Net 实验矩阵

## 研究问题与边界

在已审计的 General 冻结模块上，从原生初始化开始训练整个 TRCM，测量普通退化修复能力与跨退化泛化。所有更新、训练期诊断、选优及早停只使用 General 的训练和验证数据。历史冻结链的证据局限见 [初始化审计](PHASE4_INITIALIZATION_AUDIT.md)。本实验没有重训 IMAN、Spatial Res 和 IBPD，论文需说明冻结先验及其来源。

`exp10_mtrc_general` 独立于原矩阵。Exp01–09 和 Exp11–14 的配置、调度、checkpoint 路径及输出表均保持原样。一个训练任务，五个最终目标，每个目标的三个观测点来自相同输入和同一次完整前向。

|阶段|数据、口径和预算|
|---|---|
|训练|General 7 类退化，1,057 个连续五帧窗口，中心 GT，静态与闪光坐标取并集，图像、GT、掩码同步裁剪和翻转|
|优化|seed 1234，Adam，7 组，初始 LR 5e-5，CosineAnnealingLR 的 T_max 为 100，eta_min 1e-6，全局梯度裁剪 0.5，BF16 autocast，损失用 FP32|
|批次|batch 4，224×224，drop_last，12 workers，每轮 264 次更新，上限 26,400 次|
|目标|完整 224²，中心限制 0，paper_l1，blind，λ₀=0.2，总权重 1.0。盲区拟合 GT − clamp(R_raw,0,1)，正常区将补偿压向 0|
|融合|检测阈值 0.5，paper_fill 只填封闭孔洞，MTRC-Net = clamp(Spatial Res + M_b·ΔT,0,1)。真实掩码只供损失与统计使用|
|验证|每轮 General 316 中心，原始 512×640，batch 1，FP32，不切块。同步保存 Spatial Res 与 MTRC-Net 的盲区指标和增益|
|晋级|最高 pooled val_blind_psnr，mode=max，严格改善即保存，精确平手保留较早轮。最低 val_L_TRC 仅作对照|
|早停|E1 开始计数，只有相对参考值累计严格超过 0.01 dB 才更新参考并清零。最早 E30，连续 15 轮未达显著改善可在 E30 当轮停止。E100 封顶，最后 5 轮内有显著改善则标记 potentially_not_converged，不追加预算|

## 诊断

冻结网络保持 eval，仅七个训练子模块设为 train。初始化检查固定验证样本的零残差与输出恒等。每轮核对冻结状态、实际优化器覆盖、末层变化、梯度和更新次数。每轮首个训练 batch 和固定的首个验证中心记录外侧 8 像素与中心的误差、运动越界率及 36 个邻帧候选的有效比例。保存原始检测及填孔掩码稳定性摘要、Precision、Recall、IoU、盲区和正常区补偿幅度及输出变化率。固定帧的平均绝对 ΔT 连续 5 次 ≤ 1e-6 或候选全部无效时记录警示，阈值仅供诊断。E1、5、10、20、30、50、75、100 及实际结束轮另存重点快照。零初始化预测头允许上游首步零梯度。

## 正式评价

锁定 `best_val_blind_psnr.pt` 后才生成测试清单。General、Q06、Q12、Q18、Q30 每档 461 个同序中心、六条序列，报告 training_dataset=general、adaptation=none、目标、run_id、版本、权重与数据摘要。Input、Spatial Res、MTRC-Net 仅共享一份权重和一个空间输出。只生成本阶段三行，其他方法的既有表格不改写。

- Table I 使用 General 的 uint8 预测。Full PSNR、SSIM 逐图平均，盲区 MAE、RMSE、PSNR 和 OR 按像素汇总。OR@t 为绝对误差严格小于 t 的百分比。验证采用同一算法，另存全图 pooled PSNR 供核查。
- Table II 使用四档 Block-v1 的全图 pooled PSNR。Table IV 使用 Q30 的 Interior、Depth 2–4、4–6、≥6、Boundary。先将原始 FP32 预测提升至 float64，乘 255 后减 uint8 GT，汇总 SSE 和像素数再换算 dB。Input 使用原始 uint8。空区域保留零计数和空指标。
- 分区沿用面积至少 21、深度至少 2 的 Interior 和原有距离带。小连通域可能出现深度带落入 Boundary 的现象。`regions_check.csv/json` 记录交叠、并集缺失、多出像素及空区，禁止重划分区消除差异。
- 逐图、逐序列、总体均保存未舍入结果及增益。General 差值取完整模型减空间输出，Block 的 SSE reduction 取空间输出减完整模型。展示表 dB 和普通数值三位、SSIM 四位、OR 百分比两位。负收益原样披露，不按测试表现重选权重。
