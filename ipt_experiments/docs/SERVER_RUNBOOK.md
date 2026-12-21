# 服务器操作手册

以下命令使用 Bash。在同一个 shell 中执行各节，重连时恢复环境、路径和原 run_id。实验代码提交由作者推送。新训练只写独立结果目录。

## 1 获取代码和固定子模块

```bash
set -euo pipefail
cd /root/Qtt
BRANCH=ipt-supplementary-experiments
if [[ ! -e MTRC-IPT-Experiments ]]; then
    git clone --branch "$BRANCH" --single-branch \
      https://github.com/qintiantian25-coder/MTRC-Net.git MTRC-IPT-Experiments
fi
cd /root/Qtt/MTRC-IPT-Experiments
git status --short --branch
git remote -v
test "$(git branch --show-current)" = "$BRANCH"
test -z "$(git status --porcelain)"
git pull --ff-only origin "$BRANCH"
git submodule update --init --recursive
git rev-parse HEAD
git submodule status --recursive
git submodule foreach --recursive 'test -z "$(git status --porcelain)"'
```

确认与作者提供的提交及 [固定列表](THIRD_PARTY_PINS.md) 一致。若已有工作区有改动、分支不符或无法快进，保留现场。勿在正式仓库切换分支。

## 2 环境、日志和路径

```bash
cd /root/Qtt/MTRC-IPT-Experiments
export MTRC_IPT_PROFILE=server PYTHONDONTWRITEBYTECODE=1
export MTRC_IPT_GENERAL_ROOT=/root/Qtt/MTRC-Net/data
export MTRC_IPT_BLOCK_V1_ROOT=/root/Qtt/MTRC-Net/data_block_v1
export MTRC_IPT_CHECKPOINT_ROOT=/root/Qtt/MTRC-Net/results
export MTRC_IPT_RESULTS_ROOT=/root/Qtt/MTRC-IPT-Results
export MTRC_IPT_CAPACITY=light
export IPT_GPU=cuda:0
R="$MTRC_IPT_RESULTS_ROOT"
RUN="ipt-$(date +%Y%m%d-%H%M%S)"
L="$R/logs/$RUN"
mkdir -p "$L"
printf 'RUN=%s\n' "$RUN"
git rev-parse HEAD | tee "$L/revision.txt"
git submodule status --recursive | tee "$L/submodules.txt"
nvidia-smi | tee "$L/gpu.txt"
df -h . "$R"
command -v tmux
export IPT_PYTHON="$(command -v python3.11)"
scripts/setup_server.sh 2>&1 | tee "$L/install.log"
source .venv-ipt/bin/activate
python -m pip check
python -m pip freeze > "$L/requirements-resolved.txt"
ipt_cli() { python -Bu -m ipt_experiments.cli "$@"; }
```

若系统没有 python3.11，可在现有 conda 上执行 `conda create -y -n mtrc_ipt_core python=3.11`，再设 `export IPT_PYTHON="$(conda run -n mtrc_ipt_core python -c 'import sys; print(sys.executable)')"`。setup 只在当前工程 .venv-ipt 安装，已有目录须确认属于本工程。所用 PyTorch 2.10.0、torchvision 0.25.0 为 cu128 构建，依赖可兼容的 NVIDIA 驱动。无须安装完整 BasicSR、MMEditing。使用 mmcv 1.5.3 的 Python 工具和 torchvision DCNv2。系统需有 OpenCV 所需的 libGL 和 GLib。禁止在正式 MTRC 环境直接执行安装。

## 3 资产核对与运行方案

```bash
G="$MTRC_IPT_GENERAL_ROOT"
B="$MTRC_IPT_BLOCK_V1_ROOT"
C="$MTRC_IPT_CHECKPOINT_ROOT"
for dataset in "$G" "$B"; do
    for split in train val test; do
        for part in blur sharp mask; do
            test -d "$dataset/${split}_${part}"
        done
    done
done
for q in Q06 Q12 Q18 Q30; do
    test -d "$B/test_severity/$q/test_blur"
    test -d "$B/test_severity/$q/test_mask"
done
sha256sum "$C/stage1_model.pt" "$C/stage3_init.pt" | tee "$L/init.sha256"
ipt_cli plan --run-id "$RUN" | tee "$L/plan.log"
ipt_cli dry-run --strict --run-id "$RUN"
```

核对 06 中的来源。允许分别设置 MTRC_IPT_SEVERITY_ROOT、MTRC_IPT_STAGE1_CHECKPOINT、MTRC_IPT_TRCM_INIT_CHECKPOINT。覆盖后按实际路径检查。真实红外和运动参考尚未落实时保持相应变量未设置。某个独立任务缺文件时，限制 dry-run 和 launch 的 --experiments、--datasets 范围，不要改路径模拟数据已就绪。

下列可选方案必须在预检前选定，同一 run_id 的恢复、推理和汇总保持相同设置。更改默认参数时复制 TOML 到结果根下的独立文件，通过 `export MTRC_IPT_CONFIG="$L/experiments.toml"` 指定。保留原件。不要将 verification_only 用作正式配置。

- 视频上游构造容量用 `export MTRC_IPT_CAPACITY=standard`。SPyNet 预训练用 `export MTRC_IPT_SPYNET=/实际权重绝对路径`。未指定时随机初始化。
- 微调需先完成对应 General 任务并保存其 run_id。再设 `export MTRC_IPT_INIT_GENERAL_RUN="$GENERAL_RUN"`，使用新的 run_id 和 --datasets block_v1。不要与尚未完成的源任务同时提交。表格按 run_id 汇总，需分别保留源 General 和微调 Block 的报告。
- 有单独兼容环境时以 MTRC_IPT_EDVR_PYTHON、MTRC_IPT_BASICVSRPP_PYTHON 指定 Python 3.11 解释器绝对路径。launch 按任务调用。直接 smoke、run、infer、score、evaluate 要用相应解释器。原生 mmcv-full 路线需要匹配的独立构建且在独立 TOML 指定 dcn_backend="mmcv"，该路线本地未验证。

## 4 CUDA、关键算子与正式清单

```bash
python -B -c 'import torch,torchvision,mmcv; print(torch.__version__,torchvision.__version__,mmcv.__version__,torch.version.cuda); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.cuda.is_bf16_supported())'
scripts/server_preflight.sh 2>&1 | tee "$L/preflight.log"
python -B -m pytest -q tests 2>&1 | tee "$L/unit.log"
ipt_cli smoke --gpu "$IPT_GPU" --components edvr basicvsrpp
```

预检执行全矩阵路径检查、模型反传、两种视频网络 512×640 推理并创建 General 与四档清单。若只能启动子集，显式执行相应 dry-run --strict、smoke --components 和 `ipt_cli manifest --target Q30` 等子命令。核对 manifests 下每档 461 个相同中心帧与共享 GT。检查 BF16、显存和磁盘，面向正式 GPU 评估能否同时容纳训练、整帧验证和推理。请使用与 nvidia-smi 对应的物理卡号，避免外部 CUDA_VISIBLE_DEVICES 重编号。

## 5 六组限量短测

```bash
V="$R/verification/$RUN"
mkdir -p "$V"
python -Bu scripts/verify_pipeline.py --folder "$V/synthetic" --gpu "$IPT_GPU" \
    2>&1 | tee "$L/synthetic.log"
python -Bu scripts/verify_pipeline.py --folder "$V/stage3" --gpu "$IPT_GPU" --stage3-subset 4 \
    2>&1 | tee "$L/stage3-check.log"
```

每次指定不存在的新子目录。第一次使用合成数据跑 10 项、22 次评价。第二次只复制 Block-v1 首个序列的 8 张 train、5 张 val、5 张 Q30 帧及对应 GT、坐标，调用真实权重。按 224、batch 4 每轮更新一次，运行两轮，验证与推理保留原分辨率。程序会在第一轮后注入一次受控中断，WBTSN 分两阶段注入，最终应打印 PASS。查看各自 verification.log 和 results/runs 下日志。无真实数据时可用 --real-init 配合合成帧先验证权重。所有短测仅用于验证软件，禁止并入正式结果。

## 6 单任务、并发和全矩阵启动

以下启动方式按需选择，同一机器避免多个调度器争抢同一张卡。实例中使用上一节已验证的方案。单任务示例指定 GPU，在显存与利用率满足条件后训练和自动评价。

```bash
IPT_SESSION="ipt-$RUN" scripts/launch_server.sh --strict --run-id "$RUN" \
  --experiments exp05_trcm_point_sampling --datasets block_v1 --gpu "$IPT_GPU"
```

只启动指定的多个任务，自动分配空闲卡。

```bash
IPT_SESSION="ipt-$RUN" scripts/launch_server.sh --strict --run-id "$RUN" --gpu auto \
  --experiments exp03_edvr exp04_basicvsrpp --datasets general block_v1
```

一次启动全部 10 个允许任务，未配置真实红外时自动评价 22 个目标。tmux 会显示调度日志位置。

```bash
IPT_SESSION="ipt-$RUN" scripts/launch_server.sh --strict --run-id "$RUN" --gpu auto
```

若只需前台训练，执行 `ipt_cli run --run-id "$RUN" --experiment exp01_bpcnet --dataset general --gpu auto`。加 --with-evaluation 可自动评价。直接 run 指定 cuda:N 会直接使用该卡。launch 每卡一个任务，默认使用率需低于 20%，空闲显存至少 2048 MiB，每 60 秒检查。此阈值只供排队，无法保证大模型能放入显存。按服务器短测实测容量在启动前提高 runtime.memory_reserve_mib，可用 max_parallel_jobs 限制并发。

## 7 监控和恢复

```bash
tmux list-sessions
ipt_cli status
ipt_cli monitor --experiment exp02_wbtsn
find "$R/runs" -path "*/$RUN/status.json" -print
tail -n 60 "$R/runs/trcm/block_v1/point_sampling/$RUN/training.log"
scripts/monitor_server.sh
```

tail 示例仅用于存在的任务。监控脚本按 Ctrl+C 退出，调度继续运行。ETA 按已记录的轮时估计，WBTSN 按当前阶段显示，首次完成一轮前无估计。查看 status.json 的 state、stage、epoch、global_step、train_loss、val_psnr、oom、evaluation_state、evaluation_errors。检查是否有非有限步、验证失败、显存吃紧、磁盘不足或持续无进度。

恢复前核对 tmux、nvidia-smi 和原运行进程。重新登录时重新导出相同变量，恢复原 RUN，核对源码、TOML、权重和数据，勿创建新的时间编号。没有活动写入者时重发原 launch 命令。例如恢复整个默认矩阵可执行下列命令。

```bash
IPT_SESSION="ipt-$RUN" scripts/launch_server.sh --strict --run-id "$RUN" --gpu auto
```

按最近完整 epoch 恢复。外部模型用 last.pt，WBTSN 按 stage1、stage2 依次恢复，TRCM 用 model_stage2/latest.pt。训练已完成且哈希一致的任务跳过训练，重新检查评价，已完整预测的目标复用预测。若缺少正式 best、配置有变、哈希不符，先排查并保留旧目录，禁止重命名 latest 充当 best。仅需补评可使用下一节命令。

## 8 单独推理、评价和表格

下面的任务应已有相应训练记录。infer 写预测，score 只读已完成的预测并计算指标，evaluate 按需推理并评价。选用实际完成的实验和 run_id。

```bash
ipt_cli infer --experiment exp03_edvr --dataset block_v1 --target Q30 --run-id "$RUN" --gpu "$IPT_GPU"
ipt_cli score --experiment exp03_edvr --dataset block_v1 --target Q30 --run-id "$RUN"
ipt_cli evaluate --experiment exp01_bpcnet --dataset general --target general --run-id "$RUN" --gpu "$IPT_GPU"
ipt_cli evaluate-severities --experiment exp04_basicvsrpp --dataset block_v1 --run-id "$RUN" --gpu "$IPT_GPU"
ipt_cli evaluate --experiment exp05_trcm_point_sampling --dataset block_v1 --target Q30 --run-id "$RUN" --gpu "$IPT_GPU"
ipt_cli tables --run-id "$RUN"
ipt_cli results-index
```

自动评价同样执行这些目标。若有正式真实红外数据和原始评价程序，先按 06 核对接口，再在同一 shell 配置下列实际路径。未落实的可选路径不要启用。

```bash
export MTRC_IPT_REAL_IR_ROOT="$REAL_SEQUENCE_DIR"
export MTRC_IPT_REAL_EVALUATOR="$APPROVED_PYTHON_ADAPTER"
ipt_cli manifest --target real_ir
for method in exp01_bpcnet exp02_wbtsn exp03_edvr exp04_basicvsrpp; do
    ipt_cli evaluate --experiment "$method" --dataset general --target real_ir --run-id "$RUN" --gpu "$IPT_GPU"
done
```

上例按默认 General 权重。作者选择 Block 权重时在独立 TOML 的 runtime.real_training_dataset 和命令中均使用 block_v1。若在训练前配好真实红外路径和程序，launch 会自动追加这些目标。只有数据时可先 infer。评估器不得在输出中漏掉或重复样本。

如已取得正式运动清单与三个历史方法的逐图 CSV 和元数据，设置以下两项。tables 会从当前 run_id 选择 EDVR 和 BasicVSR++ 的 Q30 记录。

```bash
export MTRC_IPT_MOTION_MANIFEST="$APPROVED_MOTION_CSV"
export MTRC_IPT_MOTION_REFERENCE_ROOT="$APPROVED_REFERENCE_DIR"
ipt_cli tables --run-id "$RUN"
```

需要明确选择五个文件时，可指定两个视频模型的 per_image_metrics.csv 绝对路径，保留同目录 summary.json。

```bash
D="$MTRC_IPT_MOTION_REFERENCE_ROOT"
ipt_cli table-ix --run-id "$RUN" --manifest "$MTRC_IPT_MOTION_MANIFEST" \
  --method spatial_res="$D/spatial_res.csv" --method learned_direct="$D/learned_direct.csv" \
  --method mtrc_net="$D/mtrc_net.csv" --method edvr="$EDVR_Q30_CSV" \
  --method basicvsrpp="$BASICVSRPP_Q30_CSV"
```

## 9 故障定位与保存

```bash
nvidia-smi
df -h "$R"
python -m pip check
python -B -m torch.utils.collect_env > "$L/torch-env.txt"
find "$R/runs" -path "*/$RUN/*.log" -exec grep -iEn 'out of memory|traceback|nan|non.finite|error:' {} + || true
find "$R/runs" -path "*/$RUN/status.json" -print -exec cat {} \;
```

- DCN 或导入错误先核对 gitlink、Python、torch 与 torchvision CUDA 构建、mmcv 版本，分别跑 --components edvr 或 basicvsrpp。无匹配算子时保留堆栈，暂停该方法。禁止退化成普通卷积。
- OOM 先确认是训练、验证还是推理。选择更大或独占的 GPU，在同一设置下重试。正式 Stage-3 要验证 batch 4 和整帧 original_fp32，禁止用大幅 padding、缩图或切片改变正式协议。
- NaN/Inf 查看首个异常步骤、学习率、初始化和输入。复核参数审计与权重来源。保留堆栈和失败状态，交回本地修复。缺图、缺 GT、缺坐标或 ID 不一致时检查清单与实际根，禁止用 val 或其他档替代。
- 运行结束再做只读留档。保留 runs、evaluation、tables、manifests、logs 全目录及原路径。下例额外导出小型审计包和文件哈希，预测及权重仍保留在原结果根。

```bash
ipt_cli tables --run-id "$RUN" | tee "$L/report-path.txt"
ipt_cli status > "$L/final-status.txt"
(
    cd "$R"
    find runs evaluation tables -type f -path "*/$RUN/*" -print0 | sort -z | xargs -0 -r sha256sum > "$L/run.sha256"
    find runs evaluation tables -type f -path "*/$RUN/*" \
      ! -name '*.pt' ! -name '*.npy' ! -path '*/predictions/*' -print0 > "$L/metadata.list"
    tar -czf "$RUN-audit-$(date +%Y%m%d-%H%M%S).tar.gz" --null -T "$L/metadata.list" logs
)
```

按报告核对各表、缺失项和来源。向作者报告各实验的运行状态、权重、指标、表格目录和缺失资产。不要将审计包、数据集或权重提交到 Git。
