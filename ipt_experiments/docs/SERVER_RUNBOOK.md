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
export MTRC_IPT_CAPACITY=standard
export MTRC_IPT_SPYNET="$HOME/.cache/mtrc-ipt/spynet_20210409-c6c1bd09.pth"
unset MTRC_IPT_CONFIG MTRC_IPT_INIT_GENERAL_RUN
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

只在仓库外存放权重。下列命令下载固定仓库指向的官方文件。已有同名文件时先验证，摘要不一致时停止，保留现场。离线可先把同一文件复制到该路径。

```bash
mkdir -p "$(dirname "$MTRC_IPT_SPYNET")"
URL=https://download.openmmlab.com/mmediting/restorers/basicvsr/spynet_20210409-c6c1bd09.pth
SHA=c6c1bd09b52d05ba17f3e701f549d6faf5e314aabce8ae462c1c171a8d6c4914
if [[ ! -e "$MTRC_IPT_SPYNET" ]]; then
    tmp="$(mktemp "$(dirname "$MTRC_IPT_SPYNET")/spynet.XXXXXX")"
    curl -fL --retry 3 "$URL" -o "$tmp"
    printf '%s  %s\n' "$SHA" "$tmp" | sha256sum -c -
    mv "$tmp" "$MTRC_IPT_SPYNET"
fi
printf '%s  %s\n' "$SHA" "$MTRC_IPT_SPYNET" | sha256sum -c -
```

检查数据树、初始化权重和计划。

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

- 未设置容量时默认为 standard，EDVR 64 通道、8 变形组，BasicVSR++ 64 通道、每分支 7 块。SPyNet 默认使用上面的缓存文件，从第一步按 1e-4 联合训练。缺失、摘要错误或参数不匹配立即报错。调试才使用 `MTRC_IPT_CAPACITY=light` 或 `MTRC_IPT_SPYNET=random`，另取 run_id。
- 默认计划应有 General 的 4 个外部模型和 Block-v1 的 2 个消融。上限依次为 100、100+60、100、100、10、10，共 480 轮。外部每阶段以 `[selection].general` 独立选优，默认取最高 val_blind_psnr，所有严格新高均保存。早停监控 val_blind_psnr（dB，max），min_delta=0.01，patience=15。自第 1 轮计数，累计提升严格超过 0.01 dB 才更新参考并重置计数。达到 40 轮（WBTSN Stage II 为 20 轮）且连续至少 15 轮未重置时立即早停。消融保持正式预算和最低 L_TRC。第一阶段不执行外部模型的 Block-v1 训练。
- 有单独兼容环境时以 MTRC_IPT_EDVR_PYTHON、MTRC_IPT_BASICVSRPP_PYTHON 指定 Python 3.11 解释器绝对路径。launch 按任务调用。直接 smoke、run、infer、score、evaluate 要用相应解释器。原生 mmcv-full 路线需要匹配的独立构建且在独立 TOML 指定 dcn_backend="mmcv"，该路线本地未验证。

## 4 CUDA、关键算子与正式清单

```bash
python -B -c 'import torch,torchvision,mmcv; print(torch.__version__,torchvision.__version__,mmcv.__version__,torch.version.cuda); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.cuda.is_bf16_supported())'
scripts/server_preflight.sh 2>&1 | tee "$L/preflight.log"
python -B -m pytest -q tests 2>&1 | tee "$L/unit.log"
ipt_cli smoke --gpu "$IPT_GPU" --components edvr basicvsrpp
```

预检执行全矩阵路径检查、模型反传、两种视频网络 512×640 推理并创建 General 与四档清单。若只能启动子集，显式执行相应 dry-run --strict、smoke --components 和 `ipt_cli manifest --target Q30` 等子命令。核对 manifests 下每档 461 个相同中心帧与共享 GT。检查 BF16、显存和磁盘，面向正式 GPU 评估能否同时容纳训练、整帧验证和推理。检查预检日志中的链接、SHA256、SPyNet 匹配数 60 和两份空键列表。命令行 cuda:N 对应 nvidia-smi 物理编号。程序按 UUID 将其映射为可见的 torch 逻辑编号，外部模型调用 set_device，Stage-3 子进程只暴露对应 UUID 并核对逻辑设备 0。启动前检查 CUDA_VISIBLE_DEVICES 和各物理卡可见性。

## 5 限量短测与 SERVER_ONLY 校准

```bash
V="$R/verification/$RUN"
mkdir -p "$V"
python -Bu scripts/verify_pipeline.py --mode quick --real-init --folder "$V/quick" --gpu "$IPT_GPU" 2>&1 | tee "$L/quick.log"
python -Bu scripts/verify_pipeline.py --mode production-smoke --folder "$V/external" --gpu "$IPT_GPU" \
    --experiments exp01_bpcnet exp02_wbtsn exp03_edvr exp04_basicvsrpp 2>&1 | tee "$L/external.log"
python -Bu scripts/verify_pipeline.py --mode production-smoke --folder "$V/stage3" --gpu "$IPT_GPU" \
    --experiments exp05_trcm_point_sampling exp06_trcm_without_explicit_differences 2>&1 | tee "$L/stage3.log"
find "$V" -name gpu.json -print -exec cat {} \; > "$L/peaks.log"
```

每个 --folder 指定不存在的新目录。quick 为合成数据、0 worker 和缩小批次，检查 6 项训练与 22 次评价。production-smoke 用真实文件副本、真实初始化和正式模型设置，外部 4 项训练对应 20 次评价，消融 2 项对应 2 次评价。去掉 --experiments 也可一次跑完。短测各阶段两轮，正式规格短测每轮一次更新，第一轮后受控中断并恢复。WBTSN 两阶段分别检查。外部训练只读取 General，四档直接测试复用原最佳。消融使用 8 张训练图、5 张验证图和 5 张 Q30 图，训练 batch 4、224、12 个持久化 worker，按 512×640 验证并重载最佳权重执行完整 original_fp32 推理。旧 --stage3-subset 只用于 quick 调试。

确认 PASS，核对 effective.json、verification.log、各任务 model.json、stage2_model.json、config_snapshot.json 和 epochs.csv。外部默认 4 个 worker。实际 SPyNet 摘要、DCN、容量、批量、裁剪、学习率、冻结哈希及恢复轮次须符合正式配置。短测的 verification_only 数据与输出独立，禁止进入正式表格。

按模型读取 runs 下 gpu.json 的 training、validation 及 evaluation 下的 inference。记录 peak_allocated_mib、peak_reserved_mib、物理卡、逻辑卡、UUID、型号、CUDA 和 BF16。用目标服务器各阶段实测最大需求加运行余量，编辑独立 TOML 的 [gpu_min_free_mib]，正式启动前重跑计划。初始值仅供排队，单位 MiB。

|bpcnet|wbtsn|edvr_standard|basicvsrpp_standard|point_sampling|without_explicit_differences|
|---:|---:|---:|---:|---:|---:|
|3072|4096|4096|5120|12288|12288|

```bash
cp -n ipt_experiments/config/experiments.toml "$L/experiments.toml"
export MTRC_IPT_CONFIG="$L/experiments.toml"
# 在该副本中填写实际显存门槛后复查计划
ipt_cli dry-run --strict --run-id "$RUN"
```

## 6 单任务、并发和全矩阵启动

以下启动方式按需选择，同一机器避免多个调度器争抢同一张卡。实例中使用上一节已验证的方案。单任务示例指定 GPU，在显存与利用率满足条件后训练和自动评价。

```bash
IPT_SESSION="ipt-$RUN" scripts/launch_server.sh --strict --run-id "$RUN" \
  --experiments exp05_trcm_point_sampling --datasets block_v1 --gpu "$IPT_GPU"
```

只启动指定的多个任务，自动分配空闲卡。

```bash
IPT_SESSION="ipt-$RUN" scripts/launch_server.sh --strict --run-id "$RUN" --gpu auto \
  --experiments exp03_edvr exp04_basicvsrpp --datasets general
```

一次启动第一阶段全部 6 个任务，自动完成 4 个 General、16 个跨数据集 Block-v1 和 2 个消融 Q30 评价。Q30 已含区域和深度。真实红外与运动额外统计。tmux 会显示调度日志位置。

```bash
IPT_SESSION="ipt-$RUN" scripts/launch_server.sh --strict --run-id "$RUN" --gpu auto
```

若只需前台训练，执行 `ipt_cli run --run-id "$RUN" --experiment exp01_bpcnet --dataset general --gpu auto`。加 --with-evaluation 可自动评价。直接 run 指定 cuda:N 时检查空闲显存，不足则报错。launch 每卡一个任务，默认利用率低于 20%，空闲显存至少为该模型门槛和 2048 MiB 全局下限的较大值，每 60 秒复查，可用 max_parallel_jobs 限制并发。短测用下限进行校准。出现 OOM 保留日志，换足够大的 GPU，禁止自动降低 batch、裁剪、模型容量或推理精度。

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

每个外部阶段均写入 best_val_mae.pt、best_val_full_psnr.pt、best_val_blind_psnr.pt、last.pt 和与预设最佳字节一致的 best.pt。selection.json 记录各轮最佳分数、摘要与早停计数。WBTSN Stage II 冻结并核对 Stage I 正式最佳。达到上限或经核验的早停都能进入后续阶段及自动评价。只在 val 选优。

检查每阶段 selection.json 的 early_stopping 和 last.pt 中的对应状态。对照 epochs.csv、status.json 核实 actual_epochs、best_epoch、reference_epoch、bad_epochs 和 stop_reason。验证提升恰好 0.01 dB 时只继续累计耐心，若创下新高仍更新最佳权重。WBTSN 两阶段分别检查 stage1/ 与 stage2/。两轮 quick 或 production-smoke 的有效最低轮数为 2，仅限独立测试配置。

|stop_reason|判定和操作|
|---|---|
|early_stopping|达到最低轮数且满足耐心条件，在上限前结束。允许进入下一阶段或评价|
|max_epochs_reached|达到上限，最后 5 轮没有超过阈值的参考值更新。按预设最佳评价|
|potentially_not_converged|达到上限，最后 5 轮仍有超过阈值的参考值更新。标记可能尚未收敛，按预设最佳评价，禁止自动加训|

计数从首轮开始，首轮建立参考值不计作提升。协议已变更，旧版断点须保留在原 run_id，使用新编号运行修订协议。

config_snapshot.json、train_manifest.json 与 val_manifest.json 用于恢复。Git HEAD、四个子模块实际提交、源码、数据内容、初始化权重、模型配置、消融、光流来源或选优策略变化时拒绝原地续训。保留原目录，需新实验时执行 `RUN="ipt-$(date +%Y%m%d-%H%M%S)"`，重新设置 `L="$R/logs/$RUN"`，建目录并复查配置后按第 6 节启动。禁止直接编辑旧快照。

## 8 单独推理、评价和表格

下面的任务应已有相应训练记录。infer 写预测，score 只读已完成的预测并计算指标，evaluate 按需推理并评价。选用实际完成的实验和 run_id。

```bash
ipt_cli infer --experiment exp03_edvr --dataset general --target Q30 --run-id "$RUN" --gpu "$IPT_GPU"
ipt_cli score --experiment exp03_edvr --dataset general --target Q30 --run-id "$RUN"
ipt_cli evaluate --experiment exp01_bpcnet --dataset general --target general --run-id "$RUN" --gpu "$IPT_GPU"
ipt_cli evaluate-severities --experiment exp04_basicvsrpp --dataset general --run-id "$RUN" --gpu "$IPT_GPU"
ipt_cli evaluate --experiment exp05_trcm_point_sampling --dataset block_v1 --target Q30 --run-id "$RUN" --gpu "$IPT_GPU"
ipt_cli tables --run-id "$RUN"
ipt_cli results-index
```

--dataset 指训练集，--target 指测试目标。核对各外部模型五份 summary.json 的 training_dataset=general、adaptation=none、checkpoint_sha256 和完整 checkpoint 映射一致。WBTSN 同时核对 Stage I 与 II。检查 training_revision、inference_revision、evaluation_revision 和 report.json 的 sources。若有正式真实红外数据和原始评价程序，先按 06 核对接口，再在同一 shell 配置下列实际路径。未落实的可选路径不要启用。

```bash
export MTRC_IPT_REAL_IR_ROOT="$REAL_SEQUENCE_DIR"
export MTRC_IPT_REAL_EVALUATOR="$APPROVED_PYTHON_ADAPTER"
ipt_cli manifest --target real_ir
for method in exp01_bpcnet exp02_wbtsn exp03_edvr exp04_basicvsrpp; do
    ipt_cli evaluate --experiment "$method" --dataset general --target real_ir --run-id "$RUN" --gpu "$IPT_GPU"
done
```

使用同一 General 最佳。若在训练前配好真实红外路径和程序，launch 会自动追加这些目标。只有数据时可先 infer。评估器不得在输出中漏掉或重复样本。

公开测试只有 6 个序列，等待作者确定运动量及分组粒度，禁止按结果选择阈值或强行分组。如已取得正式运动清单与三个历史方法的逐图 CSV 和元数据，设置以下两项。tables 会从当前 run_id 选择 EDVR 和 BasicVSR++ 的 Q30 记录。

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

### 第二阶段预留入口，第一阶段禁止执行

仅当作者后续决定专项微调时，使用独立 `finetune`，从已完成的 General 正式最佳开始。旧环境变量不能启动微调。默认 launch、run 和 --datasets block_v1 不会启动外部 Block-v1 训练。各视频模型在独立 TOML 的 [finetune.edvr] 或 [finetune.basicvsrpp] 可预设学习率。需明确给出新编号和轮次预算，WBTSN 另需 --epochs-stage2。以下只定义命令模板，不调用。

```bash
run_approved_video_finetune() {
    ipt_cli finetune --experiment "$1" --from-general-run "$RUN" --run-id "$2" \
        --epochs "$3" --gpu "$IPT_GPU" --with-evaluation
    ipt_cli tables --run-id "$2" --adaptation block_v1_finetune
}
```

微调按 Block-v1 val pooled 盲元 PSNR 选优，训练集目录为 block_v1，另记 adaptation=block_v1_finetune。默认 tables 仅汇总直接评价和两项消融。Table IX 不混用两类视频权重。历史来源接口见 06。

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
