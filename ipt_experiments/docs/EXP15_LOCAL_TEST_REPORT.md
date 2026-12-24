# Exp15 本地验证记录

2026-12-24，基线 `9a01cf45d9a465e326933b05d5e91c16c98a6f61`。仅使用本地独立实验工作区。未连接训练服务器，未启动正式训练，未使用正式 Test 样本或指标。下述结果只验证软件和计算路径。

## 真实资产

使用 [项目 v1.0.0 公开发布](https://github.com/qintiantian25-coder/MTRC-Net/releases/tag/v1.0.0) 的 Block-v1 归档，SHA256 为 `effdc56287876cf276eb34063a1d6c6503283e4bad54af250a2acf50579f2a85`。仅解包 train 和 val。Stage-1 及 H0 复用本地已校验的公开文件。所有素材和短测输出均在 Git 之外。

|核对项|值|
|---|---|
|训练|7 序列、1057 窗口，文件清单摘要 `e70aa2ac3a92e631fbd1e445a33d51ff81051b0904e4417d739c414d5e83a3d3`|
|验证|2 序列、316 中心，文件清单摘要 `2cacbb95f23751ada7a144d15f8dc1100079fb96bb547fadc3619fe2d6056714`|
|验证 ID|`0dd9588084f7e146dd2aea375323cb4a841e056b7dee585cf24db6951fb3914c`|
|stage1_model.pt|`ce64490e535d3409b1fe14a8e77dce98c5df861ff7a2ca410ee43964ebfbbec4`|
|stage3_init.pt|`1aa7bae23c7577ee7699dad84f4b7b1f7b1054145b317781fdf7354fff870b28`，历史 E10、2640 步，D/R 严格载入|
|冻结参数|`17d062d2327ad65b9967d1587fbab7a387276a9c5d0d48f9dbd3284244e3f977`|
|Spatial Res|`d2cd64845f24687196cefed7debd5db7510123aeb388e88d5dd133c492f19dd8`|

## 回归与独立对照

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_THREADING_LAYER=GNU
.venv-ipt/bin/python -B -m pytest -q tests scripts/experiment_a/test_a.py
ruff check ipt_experiments scripts tests models/candidate_reliability.py
```

159 项通过，耗时 183.79 秒。包括原有 151 项和 8 项新增测试。唯一警告来自 pytorch_wavelets 使用已弃用的 pkg_resources。Ruff 通过。

- 独立导出开发前提交的源码，在不同 Python 进程中用同一 H0、同一真实五帧验证窗口运行 CPU FP32。开发前与本版几何路径的 72 通道头输入、原始 res、Y_Res、blind_detect、M_b、delta_T、Y_final 全部逐元素相等，最大绝对差均为 0。
- 自动测试覆盖默认与显式 geometry_only、相同初始化与 RNG、检测 logits 单次 sigmoid、四帧概率、P 全零/全一、越界、变化的亚像素坐标、36 槽顺序、图像和流梯度、无 GT 推理、IBPD 与模拟 BN 缓冲区、原生控制参数导入。原有 IBPD 没有 BN，另加测试探针验证 eval 保护。
- 覆盖无效协议和清单拒绝、冻结哈希变动、选优平手、非验证轮恢复、模式串用、checkpoint 篡改、分区 SSE、闪烁盲元、零可靠性和测试隔离。

## RTX 5060 Laptop 8 GB CUDA 短测

使用 .venv-ipt、CUDA 12.8、物理 GPU 0、原生 BF16 和真实 H0。以下复跑时使用新目录。

```bash
.venv-ipt/bin/python -Bu scripts/exp15.py local-smoke \
  --block results/exp15-local/data_block_v1 --weights results/phase4-local \
  --run "results/exp15-local/replay-$(date -u +%Y%m%dT%H%M%SZ)" --gpu 0
```

本次最终记录在 `results/exp15-local/cuda-final`。训练和验证分别取序列 001 前五帧，固定裁剪 x=[96,192)、y=[304,400)，同步平移原始坐标。每侧仅一个中心，batch 1、patch 96、workers 0，中心监督覆盖整块。短测明确缩小输入以适应本机显存。正式配置仍为 4/224/128/12。两臂总参数均为 9,948,310，可训练 3,535,819，476 个可训练张量、847 个冻结张量。

|步骤|筛选损失|训练秒|验证秒|分组裁剪后总梯度 L2|参数变化 L2|
|---|---|---|---|---|---|
|E1|0.04350797086954117|4.629|2.220|0.70710635|0.06831363|
|E2|0.04241465404629707|4.796|1.910|0.70710647|0.04213113|

E1 落盘后受控中断，重新启动读取 latest.pt，恢复到 start=1，E2 后全局步数 2。最佳 E2 重载通过，短测权重 SHA256 为 `d0459eae4a261a5e77791523bc8840900a3d801161c9570625e00371905f229a`。冻结组、空间权重和缓冲区未变。裁剪按原训练器分组执行，合并范数可大于 0.5。

|阶段|峰值 allocated MiB|峰值 reserved MiB|
|---|---|---|
|Exp15 训练|2309.48|2760|
|Exp15 验证|653.46|2760|
|几何控制推理|630.13|822|
|Exp15 推理|630.30|814|

每个短测标签各预热一次再计时。五次相同验证窗口前向的均值为几何控制 353.26 ms、Exp15 666.19 ms。小图、单样本和系统负载影响大，不能据此推算服务器耗时或内存节省。

## 诊断和表格

验证窗口共 9216 像素，盲区 387、Interior 267、Boundary 120，三个深度段分别为 143、75、49。几何有效率 0.8994140625。源邻帧 IBPD 的 TP/FP/FN 为 1487/74/61。全部 R 为零的位置有 26 个，26 个 Delta_T 都非零，平均绝对值 0.0091668411。另对整个头输入置零，输出平均绝对值 0.0078608366，最大 0.0079539791。整幅零输入仍有响应，与卷积偏置相符。局部零输入还受相邻位置影响，未施加额外门控。

完成逐图、序列和 pooled 统计。Table II 4 行，Table IV 5 行，四档全区域 32 行，每个集合的计数与增益表 592 行，完成记录内 76 份文件摘要重新核验通过。四个测试档标签重放同一验证窗口。几何列使用 H0，未冒充归档 Exp07 最佳。短测分数不能用于论文。

## SERVER_ONLY

Exp07 的归档最佳、最终权重、原始训练快照和四档评价清单只在服务器。正式 CPU 预检、batch 4/224² 及 512×640 的 production-smoke、10 轮训练、316 中心最佳重评与四档 461 中心配对评价待授权执行。当前没有可报告的正式增益。
