# 服务器资产与待确认定义

已在独立临时目录核验 [v1.0.0 发布包](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v1.0.0) 的 General、Block-v1 及两份初始化权重，未连接服务器。服务器的实际内容与历史实验所用版本仍须只读核对，已有路径为候选。以下是下载文件的 SHA256。归档文件摘要不直接适用于解压后的目录。

```text
effdc56287876cf276eb34063a1d6c6503283e4bad54af250a2acf50579f2a85  MTRC-Block-v1.tar.gz
185a2cf51440d3bc956a58911db07fa5c755bb922879af4090a491ca9c377fa6  MTRC-General-v1.tar.gz
ce64490e535d3409b1fe14a8e77dce98c5df861ff7a2ca410ee43964ebfbbec4  stage1_model.pt
1aa7bae23c7577ee7699dad84f4b7b1f7b1054145b317781fdf7354fff870b28  stage3_init.pt
c6c1bd09b52d05ba17f3e701f549d6faf5e314aabce8ae462c1c171a8d6c4914  spynet_20210409-c6c1bd09.pth
```

|用途|所需资产与待确认事项|缺失影响|
|---|---|---|
|General|/root/Qtt/MTRC-Net/data 下三个 split、七类退化及真实坐标 CSV。核对是否含闪烁标注、正式序列命名|I 与采用 General 权重的 VIII|
|Block-v1|/root/Qtt/MTRC-Net/data_block_v1，完整 train/val、共享 test_sharp、test_severity 四档各自的 test_blur/test_mask，检查每档 461 个中心|II、IV、V、IX|
|Stage-3|/root/Qtt/MTRC-Net/results/stage1_model.pt、stage3_init.pt。只加载来源经过确认的本地 PyTorch 权重|Exp05、06|
|视频|服务器显卡、驱动、可用显存、DCN 前后向。另按手册第 3 节下载并校验官方 SPyNet。若要求原生 MMCV，需经过验证的旧环境|Exp03、04|
|真实红外|核对真实序列、帧顺序、位深、裁剪、参考中心帧及历史 R5/R10/R20/R30/R50、LocalStd 程序、窗口和汇总定义|VIII|
|运动|公开测试仅 6 个序列。运动量算法、单位、粒度与分组规则待作者确定，不预设阈值或强行分组。历史 Spatial Res、Learned Direct、MTRC-Net 的逐图 Q30 统计、权重和实验来源|IX|

外部方法先只训练 General，按 General 验证盲元 PSNR 选优，同一权重直接测四档 Block-v1，使用 pooled 统计。视频为 standard，BasicVSR++ 使用 torchvision、官方 SPyNet 与全程联合训练。服务器需用 production-smoke 复测整帧显存与算子。General→Block 微调暂缓，等待作者确定后续范围与预算。真实红外使用 General 最佳权重，数据与原程序仍需作者提供。未核验原生 MMCV 与 torchvision 的逐数值一致性。正式 README 明示发布的 stage2_model.pt 不代表历史 Spatial Res。

## 缺失协议的接入方式

1. 在正式项目及 /root/Qtt/MTRC-Net_Research_Archive_20261217 只读寻找原始脚本和分组文件。匹配不明时记录路径、文件摘要、输入输出样例并交给作者。不要从已有数值推测公式。
2. 真实红外使用作者确认的 Python 评估器或其薄封装。命令行接收 `--manifest FILE --predictions DIR --output-json FILE`。JSON 含 per_image 数组和 pooled 对象，每图含相对路径 image，各记录含 R5、R10、R20、R30、R50、LocalStd 六个有限数字。统计方法、单位和汇总完全由正式脚本决定，程序只校验契约。若协议只有集合指标，暂缓接入，反馈真实输出格式。
3. 运动参考目录提供 spatial_res.csv、learned_direct.csv、mtrc_net.csv。每图一行，列为 sequence、image（如 seq/0003.png）、severity（Q30）、full_sse、full_count、blind_sse、blind_count、interior_sse、interior_count、depth_ge6_sse、depth_ge6_count。SSE 使用 255 尺度，不能用舍入的 PSNR 反推。每个历史 CSV 需附同名 .json，必填字段为 experiment_id、model（与文件主名一致）、git_revision、training_dataset、checkpoint（路径及摘要）、manifest、protocol、metrics_sha256（逐图 CSV 的 SHA256）。还应记录生成脚本。新运行直接读取同目录 summary.json。汇总随表保存。官方分组文件另给 sequence,motion_group。缺少可靠来源时不使用历史 CSV。
4. 尚未接入正式真实红外或运动资料时，其他独立训练和评价可继续。禁止用合成数据、论文旧记录、其他模型或其他检查点补表。
