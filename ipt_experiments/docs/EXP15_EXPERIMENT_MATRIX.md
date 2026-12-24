# Exp15 Reliability-aware TRCM 实验矩阵

[源码审计](EXP15_SOURCE_AUDIT.md) · [本地证据](EXP15_LOCAL_TEST_REPORT.md) · [服务器操作](EXP15_SERVER_RUNBOOK.md)

## 假设与对照

邻帧中几何可见的源像素仍可能是盲元。用冻结 IBPD 估计其双线性插值污染比例，检验对深层修复的影响，同时检查误报压低可用信息的风险。只有一项新增正式训练。不启动重训基线、损失搜索或新采样消融。

|项|Exp07 Full TRCM|Exp15 Reliability-aware TRCM|
|---|---|---|
|来源|归档验证最佳，保持只读|从与 Exp07 相同的 H0 开始|
|配置|默认 geometry_only|独立 exp15.cfg，predicted_soft|
|前 36 通道|Vᵢ(Cᵢ−R_raw)|Rᵢ(Cᵢ−R_raw)|
|后 36 通道|Vᵢ|Rᵢ=Vᵢ(1−Pᵢ)|
|参数总数 / 可训练|9,948,310 / 3,535,819|9,948,310 / 3,535,819|
|验证选优|严格最小 val_L_TRC|同左，平手保留更早轮次|

`scripts/exp15.py` 以 `exp15_reliability_trcm` 保存独立快照、日志、最佳和最新权重。`training.ipt_experiment_id` 仍选用 Exp07 的完整 Stage-3 执行路径，避免改变受限加载、验证容差和调度。实际模式由 [exp15] 指定，写入新 checkpoint，旧权重缺省解释为几何模式。H0 是明确允许的共同起点。禁止把 soft 权重交给缺少配置的通用推理入口。

## 实际前向

五帧按时间递增。第 0、1、3、4 帧分别经过冻结的 feature_extractor、SRB_blocks、blind_res_conv1、ReLU 和 detect_net。每张图只使用其自身的原始灰度和空间特征。head logits 经 IBPD 内部唯一的 sigmoid 得到盲元概率。中心槽仅占位，在 45→36 通道时被剔除。

对候选所在网格位置 q，`Pᵢ = Σⱼ wⱼ(q+flow(q)) · IBPD(xₜ)ⱼ`。四个双线性权重与图像共用 ImageBWarp.flow_only 内的 backwarp 网格，零填充，align_corners=True。P 表示灰度插值权重中预计来自盲元的份额。同步插值 1−P，只有补量严格等于零且源质量距 1 不足 1e−6 时将浮点饱和端恢复到 1。V 为原几何判定。补偿后再复制边缘、按帧和行列展开 3×3、沿用原索引。P 不乘光度增益、置信量，不阈值化或填洞。V=0 的可靠性严格为零。

冻结分支在每次训练前向中切回 eval，用 no_grad 计算，坐标和最终 R 均 detach。C 保留对位移、光度参数的梯度。仅用 x 和原共享模块，没有邻帧 GT 通道。原始 C 已包含 sigmoid 置信和指数校正。差分沿用未截断的 res_conv2 输出，空间结果和监督使用截断的 Y_Res。中心掩膜依旧 paper_fill，输出 clamp(Y_Res+M_b·Delta_T,0,1)。不加门控。即使某像素 72 路全零，头的偏置与卷积邻域仍可产生非零残差。

## 固定训练协议

- 来源为原 Exp07 的 Stage-1 和历史 Block-v1 recipe_E10。H0 SHA256 为 `1aa7bae23c7577ee7699dad84f4b7b1f7b1054145b317781fdf7354fff870b28`。完整模型、冻结组和七个可训练组必须一致。既有特征分布可能偏向 geometry_only，结论仅限同一历史初始化下追加 10 轮的比较。不能由此推断从头训练或其他数据集的优劣。
- 后续原生配对可以在固定种子完成模型构造后、加载 H0 前，用 `native_trcm_state` 留存一次七组原生参数。加载相同冻结来源后，两臂都用 `restore_native_trcm` 恢复该副本，逐张量核对。当前入口不调用这两个函数，不生成这项结果。
- seed 1234，保留原模型构造顺序、DataLoader、随机裁剪与双翻转，12 workers、persistent、prefetch 2、pin memory。Block-v1 共 1057 个五帧窗口，batch 4，patch 224²，监督中心 128²。drop_last，每轮 264 步，共 2640 步。Adam 5e−5，MultiStepLR 第 10 轮末降至 1e−5，无追加轮次。BF16、原有分组裁剪 0.5。无早停。
- paper_l1 只监督有符号残差。盲区目标为 detach(GT−Y_Res)，正常区目标为 0，分别平均 L1 后按 1 和 0.2 加权。316 个验证中心，E1/5/10。验证的中心损失用于选优，另对锁定的最佳模型做整帧验证诊断。Test 永远不参与选择。
- 四档各 461 个相同中心，原分辨率 512×640，FP32 不切块。逐图校验相同窗口、GT、真实掩膜和 Spatial Res。在同一环境重新前向两臂。预测转 float64 后乘 255 对 uint8 GT 求 SSE。按像素合并后求 PSNR，MSE 下限 1e−12。所有差值由原精度结果直接相减，负值保留。分区按原程序，空区域留空。

## 事先固定的诊断

验证最佳重载后才收集，每档与验证集单独计数。模型前向不读真实掩膜。离线加载源帧对应的固定和闪烁盲元坐标，按窗口出现次数计数，按时距及总体汇总源概率 ≥0.5 的 TP/FP/FN、Precision、Recall、IoU。分母为零时留空。P、R 的均值以 V=1 为主，另记全部槽位 R。输出 0.001 宽直方图，1 单列，分位数为最近秩所在箱的下界。

逐像素分别统计 V=1 和 R>0.5 的个数 0–36。无可靠候选与全部 R 精确为零分别计数。后者记录实际非零 Delta_T 数量和平均绝对值，并独立探测整幅零输入的预测头。每个分区按两种计数分组，报告像素数、Spatial Res/Exp15 的 SSE 和 pooled 增益。该关联不能单独证明因果。主观察 Full、Interior、Depth ≥6，同时报告 Blind、Boundary、两个中间深度段、正常区及跨序列表现。阈值只用于诊断，禁止据 Test 调整。

每步记录 optimizer_R.step 前、原分组裁剪后的总梯度 L2。每轮记录七组参数变化 L2、冻结与缓冲区摘要、训练和验证耗时及显存峰值。推理分臂预热一次并同步 GPU，时间仅含 infer_window，峰值含模型和缓存。新增成本主要为四次串行单帧空间特征和 IBPD、一次双通道运动采样及一次展开，无新增反向分支。正式成本以服务器实测为准。
