# 本地功能验证记录

日期 2026-12-21。实验 worktree，代码基于 9d89447。未连接训练服务器，未执行正式训练。以下所有短测只用于软件验收。模型指标、初始化状态与表格文件均在临时目录，不能作为论文结果。

## 环境与检查结果

本机 WSL，RTX 5060 Laptop，8151 MiB，驱动 572.97，CUDA 12.8。开发解释器 .venv 为 Python 3.13.9，使用现有 PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128、NumPy 2.3.5、OpenCV 4.13.0.92、einops 0.7.0，加装 pytorch-wavelets 1.3.0、PyWavelets 1.9.0、mmcv 1.5.3。开发环境 mmcv 使用 Python 3.11 构建的纯 Python wheel。另从空目录按 setup_server.sh 建立 .venv-ipt，Python 3.11.15、torch 2.10.0+cu128、torchvision 0.25.0+cu128 和 mmcv 1.5.3。pip check、单元测试与全套 CUDA 冒烟均通过。

|状态|项目|执行证据|
|---|---|---|
|PASS|单元和协议测试|Python 3.11 最终运行 40 passed，1 个 pkg_resources 弃用警告。核对缺帧、重复、排序、缺 GT/坐标、四档共享 GT、预测覆盖、val 拒绝、结果隔离、缺 best、空表、位深、等待、失败隔离、OOM 和运行筛选|
|PASS|General 统计|用相同样例实际调用 evaluation/evaluate.py，八列按原程序舍入精度逐项一致。另测严格小于、静态与闪烁坐标去重、逐图平均与 pooled 的区别|
|PASS|区域与运动|小连通域覆盖深度 2，核验 Boundary 与深度统计差别。构造逐图记录核验 Table IX 增益、像素数、方法缺项、ID、Q30 和哈希拒绝。真实分组未运行|
|PASS|默认与消融|真实 MTRCNet 的 32×32 受控前向，捕获 72 通道预测头输入。验证 dense 默认、非中心扰动、槽位 4/13/22/31、有效性、显式差分、负残差与掩码内外融合。受控 detector hook 仅存在于测试|
|PASS|CUDA 冒烟|BPCNet 与 WBTSN I 的小波损失反传，WBTSN II 生成与判别前向，TRCM 采样梯度。EDVR 和 BasicVSR++ light/standard 均检查关键梯度、整帧 512×640 推理。light 全套峰值 853 MiB，standard 视频测试 1235 MiB，仅为冒烟值|
|PASS|合成数据真实 CLI 全流程|开发环境与独立 Python 3.11 环境各跑通 10 个调度任务、22 次评价。后者加载发布的 Stage-3 初始化权重。I、II、IV、V 的 CSV/Markdown 分别核对 32、16、20、12 个测量单元格，另跑 monitor、tables、infer 和 score。每个训练阶段 2 轮，batch 1，单序列 5 帧，每帧 256×256，BasicVSR++ 裁剪 256，其余 64。完整日志和结果写入独立 verification_only 目录|
|PASS|公开数据与初始化|README 指向的 v1.0.0 两个数据包、stage1_model.pt、stage3_init.pt 对照发布 SHA256 一致。实际建表前清单检查与 10 个任务的 strict 预检通过。两组消融用发布权重和合成输入另跑两轮及恢复，2 次评价均通过|
|FAIL|真实 512×640 Stage-3 验证|Exp05 实际 224×224、batch 1 正向、反传、更新和冻结检查成功，随后在 Trainer_BlockV1.validate 的 IMAN 特征提取发生 CUDA out of memory，任务失败，未标完成。已修复长原生堆栈的 OOM 摘要识别并加测试。正式分辨率仍需服务器复测|
|PASS|真实帧限量复测|另建临时副本，保留原始训练图、224 裁剪、batch 1，val 和 Q30 各用首个五帧窗口，在首个标注点附近取 192×192 并同步平移、过滤坐标。两组均完成两次更新、中断、恢复、验证、最佳重载、推理、评价及 Table V。仅验证处理链，不能证明整帧可运行|
|PASS|真实帧外部模型全尺寸推理|将合成短测的四个外部方法 General 最佳权重重载至 Python 3.11 CPU，用公开 General 清单首个完整五帧窗口做尺寸及有限值检查。单帧取中心图，视频取五帧。四者均输出 [1,1,512,640]，无论文指标|
|PASS|部署预检|本地覆盖工程、数据、权重和结果根后执行 scripts/server_preflight.sh，退出码 0，获得五份清单。仅证明同一脚本在本机可执行|
|PASS|跨训练集初始化|合成数据，Python 3.11 CPU，Exp01 加载已完成的 2 轮 General 最佳权重，以不同 run_id 在 Block 微调 1 轮，自动执行四档评价。另测拒绝错误容量及 verification_only 混用|
|PASS|本机 tmux|以临时根覆盖 server profile，调度已有 Exp01 General 合成任务。观察到 GPU 忙时等待，空闲后记录 SKIP completed，验证 best 后评价及汇总，子进程 exit=0|
|SKIPPED|本地正式预算|按任务约束未跑外部 200 轮或消融 10 轮。未用 test 选择权重或调参，未训练完整 MTRC-Net|
|SERVER_ONLY|训练服务器|核对实际数据与资产版本，多卡并发与空闲阈值，显卡和 BF16，Stage-3 的 batch 4、224、正式 worker 和 512×640 原尺寸验证/推理，所有模型长程训练与正式最佳权重全量评价|
|SERVER_ONLY|待提供协议|Table VIII 只用测试替身验证字段及 ID，未实现未提供的公式。IX 只测试统计接口。作者的历史脚本、运动清单及三套逐图统计未取得。可选原生 mmcv-full 算子及与 torchvision 的数值等价未测|

## 六个实验的端到端覆盖

所有实验均经实际 CLI 读取配置与数据，构造上游模型或正式 Stage-3 模型，前向、有限损失、梯度和参数更新、验证、保存最佳与最后状态。Block 任务第一轮完整保存后主动触发中断，核验 failed 状态，再由 launch 恢复。按轮检查训练损失、权重、评价文件和完成状态。外部模型 General 任务同时验证无中断路径。下表为合成数据软件测试次数。

|实验|主要额外检查|训练任务|评价次数|状态|
|---|---|---:|---:|---|
|Exp01|局部导入、五输出、Haar、外部 best/last 与优化器|2|5|PASS|
|Exp02|各阶段独立注入一次中断，Stage I 最优哈希冻结，Stage II G/D 双更新与恢复|2|5|PASS|
|Exp03|predeblur 灰度、残差保留、DCN 梯度和中心输出|2|5|PASS|
|Exp04|五帧 RGB、双向传播、SPyNet 和可变形对齐梯度，输出灰度|2|5|PASS|
|Exp05|正式 main.py --train、Trainer_BlockV1、paper_l1、paper_fill、point_sampling、最佳权重重载|1|1|PASS|
|Exp06|同上，检查 dense、explicit_differences=False 与残差融合|1|1|PASS|

运行时审计记录 7 个可训练组、476 个张量、3,535,819 个可训练参数，847 个冻结张量。恢复后日志打印 start=1。比较训练前后 SHA256，冻结参数不变且 TRCM 发生更新。没有精度等价或论文复现结论。

## 可重复命令

```bash
export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
IPT_PYTHON="$HOME/anaconda3/envs/env311/bin/python" scripts/setup_server.sh
.venv-ipt/bin/python -B -m pytest -q tests
.venv-ipt/bin/python -Bu -m ipt_experiments.cli smoke --gpu cuda:0
P=.venv/bin/python
"$P" -B -m pytest -q tests
"$P" -Bu -m ipt_experiments.cli smoke --gpu cuda:0
MTRC_IPT_CAPACITY=standard "$P" -Bu -m ipt_experiments.cli smoke --gpu cuda:0 --components edvr basicvsrpp
"$P" -Bu scripts/verify_pipeline.py
ruff check ipt_experiments scripts/verify_pipeline.py tests
for script in scripts/*.sh; do bash -n "$script"; done
git diff --check
```

将 PUB 指向已校验的本地临时资产根。两个包分别解压到 datasets/data、datasets/data_block_v1，两个初始化文件直接放在 PUB 下。资产具体 SHA256 见 06。

```bash
export MTRC_IPT_GENERAL_ROOT="$PUB/datasets/data"
export MTRC_IPT_BLOCK_V1_ROOT="$PUB/datasets/data_block_v1"
export MTRC_IPT_CHECKPOINT_ROOT="$PUB"
export MTRC_IPT_RESULTS_ROOT="$PUB/check-results"
MTRC_IPT_PROJECT_ROOT="$PWD" scripts/server_preflight.sh
MKL_THREADING_LAYER=GNU .venv-ipt/bin/python -Bu scripts/verify_pipeline.py --gpu cuda:0 --real-init
"$P" -Bu -m ipt_experiments.cli dry-run --strict
for target in general Q06 Q12 Q18 Q30; do
    "$P" -Bu -m ipt_experiments.cli manifest --target "$target"
done
"$P" -Bu scripts/verify_pipeline.py --real-init --experiments \
    exp05_trcm_point_sampling exp06_trcm_without_explicit_differences
```

两套数据各自得到 train 1085 张单帧、1057 个五帧窗口，val 324 张单帧、316 个五帧窗口。实际读取验证图为 512×640。General 测试 6 序列、461 中心，均具备 flash_pixel_coords.csv。Block-v1 四档均 6 序列、461 中心，逐个比较有序相对路径一致。GT 来自外层 test_sharp。单独的 `"$P" -Bu scripts/verify_pipeline.py --stage3-subset 1` 触发了上表记录的本机显存限制。服务器请按 SERVER_RUNBOOK 的 --stage3-subset 4 进行原尺寸短测。

补充验证时的路径变量均指向临时目录。SMALL 指向上述缩小的 Block-v1 副本。V 指向一次完整合成测试的输出根，shorter.toml 由 verify.toml 仅将 epochs 从 2 改为 1 得到，保留 verification_only。

```bash
MTRC_IPT_BLOCK_V1_ROOT="$SMALL" "$P" -Bu scripts/verify_pipeline.py --stage3-subset 1
(
    export MTRC_IPT_GENERAL_ROOT="$V/general" MTRC_IPT_BLOCK_V1_ROOT="$V/block"
    export MTRC_IPT_CHECKPOINT_ROOT="$V" MTRC_IPT_RESULTS_ROOT="$V/results"
    export MTRC_IPT_PROJECT_ROOT="$PWD" MTRC_IPT_CONFIG="$V/verify.toml"
    IPT_SESSION=ipt-local-check scripts/launch_server.sh --strict --datasets general --experiments exp01_bpcnet --gpu auto
    MTRC_IPT_CONFIG="$V/shorter.toml" MTRC_IPT_INIT_GENERAL_RUN=default \
        .venv-ipt/bin/python -Bu -m ipt_experiments.cli run --experiment exp01_bpcnet \
        --dataset block_v1 --run-id short-transfer --gpu cpu --with-evaluation
)
```


外部模型全尺寸验证复现片段如下。V 和 PUB 指向上一节所述的测试及数据目录，运行时在仓库根。

```bash
export PUB V
.venv-ipt/bin/python -B - <<'PYTHON'
from pathlib import Path
import csv, json, os, torch
from ipt_experiments.inference import load_predictor
from ipt_experiments.data import _read_gray, _to_tensor

root = Path(os.environ["V"]) / "results/runs"
manifests = Path(os.environ["PUB"]) / "check-results/manifests/general"
with next(manifests.glob("*.csv")).open() as stream:
    row = next(csv.DictReader(stream))
keys = ("previous_2", "previous_1", "input_path", "next_1", "next_2")
x = torch.stack([_to_tensor(_read_gray(Path(row[k]))) for k in keys]).unsqueeze(0)
for name in ("bpcnet", "wbtsn", "edvr", "basicvsrpp"):
    folder = next((root / name / "general").glob("*/default"))
    cfg = json.loads((folder / "config_snapshot.json").read_text())
    assert cfg["verification_only"]
    files = [folder / "best.pt"]
    if name == "wbtsn":
        files = [folder / "stage1/best.pt", folder / "stage2/best.pt"]
    predict = load_predictor(cfg["experiment"], folder, files, torch.device("cpu"))
    with torch.inference_mode():
        y = predict(x if name in ("edvr", "basicvsrpp") else x[:, 2])
        assert y.shape == (1, 1, 512, 640) and torch.isfinite(y).all()
    print(name, tuple(y.shape), "OK")
PYTHON
```
