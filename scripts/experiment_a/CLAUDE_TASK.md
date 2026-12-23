# 服务器 Claude 执行单 · MTRC-Net 实验 A

只执行 **A，现有 checkpoint 的 Block-v1 验证集全帧复评**。完成后核验、交付并停止。不要启动训练、B、C 或后续测试。所有已有权重、数据、代码、历史结果、表格和论文保持只读。不要拉取或切换 Git 版本，不要提交、推送或改动环境。不要调用训练器的 validate、正式 Test CLI、调度器或跨档汇总。不得检索或读取 Test 数据、指标、预测及含 Test 结果的状态文件，不得据此改变任何决策。

## 开始前

1. 将收到的 ZIP 存为 `/root/Qtt/IPT_EXPERIMENT_A_12a4f64.zip`。用发送方提供的 SHA256 核对整个文件。不要在已有工作区解压或覆盖任何文件。可以在现有持久终端或新 tmux 中执行下列命令，确保同一终端保留 `PKG`。
2. 确认使用现成的 IPT 环境。如解释器位于别处，设置 `A_PYTHON` 为已验证的解释器绝对路径。无需安装依赖。只有预检和软件自检在 CPU 运行。实际推理使用物理卡编号，单卡独占，至少 73,728 MiB 空闲。若卡忙，等待空闲。严禁中断其他任务、调整分辨率、精度或分块规避显存限制。
3. 环境为 Linux、Python 3.11、服务器原 PyTorch 与 OpenCV，需有 bash、git、flock、sha256sum、nvidia-smi 和 tar。仅在正式实验工作区运行。下面命令不访问远程。

```bash
set -euo pipefail
umask 077
cd /root/Qtt/MTRC-IPT-Experiments
test "$(git branch --show-current)" = ipt-supplementary-experiments
test "$(git rev-parse HEAD)" = 12a4f64521d31a0ffcb909996c9848c2cb12b0c0
ZIP=/root/Qtt/IPT_EXPERIMENT_A_12a4f64.zip
sha256sum "$ZIP"
PKG=$(mktemp -d /root/Qtt/ipt-experiment-A-XXXXXXXX)
python3 -m zipfile -e "$ZIP" "$PKG"
(cd "$PKG" && sha256sum -c SHA256SUMS)
printf 'PKG=%s\n' "$PKG"
R=/root/Qtt/MTRC-IPT-Results
SRC="$R/runs/exp07_trcm_full/trcm/block_v1/full/ipt-phase2-20261222T041033Z-6cf760e"
test -d "$SRC/model_stage2"
find "$SRC/model_stage2" -maxdepth 1 -type f -printf '%f\n'
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
```

## 确定候选后执行一次

- 必须有历史 H0、Exp07 E1、E10。脚本按原 `config_snapshot.json`、`inference.cfg`、`stage3_hashes.json`、`epochs.csv`、`val_manifest.json` 和 `parameters_start_0.json`、`parameters_end.json` 核验。H0 为历史 recipe E10，追加轮次 0。E1 为 `model_best_blockv1_trc.pt`，E10 为 `latest.pt`。Stage-1 与 H0 用原配置指向的绝对路径。核验 E1 的 264 步及 E10 的 2,640 步。`bv1_val_e0001.json`、`bv1_val_e0005.json` 和 `bv1_val_e0010.json` 存在时交叉核对。日志缺失就保留空项。
- 核查本次 Exp07 的模型归档和已有校验清单。仅当能确认 E5 文件来自同一运行且有**归档时已存在**的独立 SHA256 证据时，把下方 `EXTRA=()` 替换成 `EXTRA=(--e5 "$E5" --e5-proof "$PROOF")`，两变量均为绝对路径。凭据采用标准 sha256sum 格式，每行摘要加两个空格再加文件名，必须能唯一匹配。脚本复核内部 epoch=4、1,320 步、历史最优和冻结参数。禁止把现在从候选计算的哈希当作期望值。只有 E5 日志、没有独立凭据就排除 E5，明确写明查验情况。发现摘要冲突应暂停汇报，禁止跳过错误候选后重新挑选。
- 仅当验证集原目录已迁移时，可在下方数组追加 `--data "$VAL_ROOT"`，指向包含三个 val 子目录的父目录。每个文件必须与原 Exp07 归档清单逐字节一致。禁止用训练集、正式测试集或其他数据替换。
- 可选的单独资产预检命令为 `bash "$PKG/launch.sh" --preflight`，有 E5 时附相同参数。下方正式命令已自动包含该步骤，直接执行一次即可。GPU 数字用物理编号。请在 tmux 中前台执行并监控至退出。

```bash
EXTRA=()
bash "$PKG/launch.sh" --gpu 0 "${EXTRA[@]}"
```

启动器先验包，再运行隔离的软件测试与 CPU 权重预检。自检只用临时合成数据，不能作为实验结果。正式运行核对预检快照，采用原 `load_formal_model` 和 `infer_window`。原加载器可能打印 Finetune 或优化器配置，仅用于加载权重。没有训练循环、反向传播、参数更新或 checkpoint 保存。每次前向仅传入五帧图像，GT 和真实掩码只用于统计。

## 运行协议与报告

- 只读取 `val_blur`、`val_sharp`、`val_mask`，316 个有序中心，001 有 266 个，002 有 50 个。完整验证的中心摘要为 `0dd9588084f7e146dd2aea375323cb4a841e056b7dee585cf24db6951fb3914c`。每个候选只做 316 次原始 512×640、batch 1、FP32 整图前向，共 948 次，有 E5 时共 1,264 次。 禁止 AMP、TF32 和 tiling。
- 同一前向提取 Spatial Res、MTRC-Net、ΔT、原始 B_pred 和填充后 M_b。验证融合恒等式以及 H0 与后续各帧输入、GT、真实掩码、冻结输出和预测掩码的逐字节一致性。预测 FP32 转 float64 后乘 255，减 uint8 GT，SSE 用 float64。PSNR 按 10 log₁₀(255² / max(ΣSSE / Σ像素, 10⁻¹²)) 计算。记录 Full、Blind、Interior、Depth 2–4、4–6、≥6、Boundary 和 Non-blind。按正式分区函数本地逐帧实测 Depth ≥6 有 892,422 像素，规划表少计 2 个，不能人为凑数。
- 最差 1% 按每个统计范围的全部深层像素独立排序，取 ceil(N/100)，平手按帧、行、列排序。报告其对深层和全图 SSE 的贡献，同时列出最差 10%、累计一半误差所需的比例、开启与关闭 SSE、截断、残差方向和幅度误差。禁止剔除极端像素或平滑结果。
- E1 是固定参照。总体晋级增益门槛依次为 Full +0.020、Depth ≥6 +0.050、Interior +0.030、Blind 0、Boundary −0.050 dB。每条序列的前三项均须 ≥ −0.10 dB。合格者按上述顺序用原始精度比较，同分取追加步数少者。只记录决策，保留所有负增益。关闭区误差给出固定门控下的理想上界。只提出 B、C 建议，不得执行。
- 依据规划文档 `IPT_BLOCK_V1_PSNR_OPTIMIZATION_PLAN.md`，SHA256 为 `1c4739c799c1feac4176bba0cf0c4fe56ea126d478f619f66b90548d88a7ca4b`。执行所需协议已经包含在包内。无需下载规划或额外资料。

## 完成标准与交付

- 输出均为新目录。`$R/psnr_study/check-*/A` 是 CPU 预检，`$R/psnr_study/audit-*/A` 是实际复评，`$R/psnr_study/launch-*` 保存启动日志和交付压缩包。进度以每个候选的实际中心帧计数为准。
- 正式目录保留 `preregistered.json`、`validation_manifest.csv`、`val_manifest.json`、`decision.json`、`status.json`、`SHA256SUMS`、`EXPERIMENT_A_AUDIT.md`。每个候选保留严格加载记录、逐帧摘要、逐帧与逐序列统计、深层逐像素数据、最差 1% 清单及完整精度 JSON。`deep_pixels.npz` 中坐标和 frame_index 从 0 开始，gt 为原始 uint8，res、net 和 delta 为未量化的归一化 FP32。帧序与 `frames.csv` 对应。
- 启动器最后自动调用 `verify.py`，用 CSV 和 NPZ 复算 pooled 指标、深层误差及晋级结论。仅在退出码为 0 且出现 `EXPERIMENT_A_VERIFIED` 和 `RETURN_ARCHIVE` 时报告完成。可用 `"$A_PYTHON" -B "$PKG/verify.py" "$AUDIT_DIR"` 独立复核，需先设置解释器和实际目录。
- 如遇资产不齐、数据差异、权重不符、冻结不一致、OOM、非有限值或其他错误，保留失败目录及日志，汇报具体错误。不得将部分输出视为完成，不得用日志复原缺失预测。禁止改阈值、跳过检查、覆盖历史或自动重跑挑结果。
- 将 `EXPERIMENT_A_AUDIT.md`、`experiment_A_verified.tar.gz` 及压缩包 SHA256 交还用户。简报须包含候选来源、E5 是否可核验、Full 排名、H0 的相对位置、五项关键指标与两序列差异、掩码关闭与开启的深层 SSE、尾部集中度、B/C 各自建议及证据局限。未实测的数值一律留空。交付后停止。
