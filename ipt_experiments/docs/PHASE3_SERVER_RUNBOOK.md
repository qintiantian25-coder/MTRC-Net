# 第三阶段服务器运行手册

完整可复制命令见 [Claude 任务书](PHASE3_CLAUDE_TASK.md)，实验配置见[矩阵](PHASE3_EXPERIMENT_MATRIX.md)。仅运行 Exp11–14。旧结果、校准 TOML、数据、子模块和历史 General 权重均只读。

## 上线前检查

使用已有 `.venv-ipt` 和第二阶段实际提交的外部校准文件。保持 worker、DCN、显存阈值和模型解释器覆盖。确认第二阶段配置哈希和本次交付的完整 Git HEAD，核对四个 gitlink 及工作区。所有命令从独立实验仓库根目录运行。`MTRC_IPT_CONFIG` 指向原第二阶段 TOML。`scripts/phase3.py` 在当前进程及其子进程中启用新矩阵。请勿将该开关写入全局启动文件。

| 命令 | 检查要点 |
|---|---|
| `check-data` | 不需要历史权重。逐帧检查训练、验证、四档测试图像、GT、掩膜和中心清单，检查分割间路径及硬链接重叠 |
| `preflight` | 检查四个模型的正式计划、五份固定初始化、历史选优记录及 16 份原始 General 直接评价。检测到协议或清单差异会提醒，比较表会注明原因 |
| `smoke` | 必须指定全新目录。按实际训练规格从真实数据复制少量连续样本，每阶段两个 epoch，每轮一个完整 batch，验证与各档测试各一个原尺寸中心。每阶段主动中断一次并重启。读取实际模型、学习率、调度周期、worker、冻结摘要及权重来源，复查最佳重载和四档评分 |
| `probe` | 独立于短测 run，在短测数据及结果根上同时调用两个 CLI，检查资源和进程退出。复用真实来源，不读入刚才适配后的结果作为初始化 |
| `launch` | 校验真实短测、设备、代码和配置。并发上限大于 1 时还要求同批次 probe。只安排指定四个任务，完成后自动生成表格 |
| `monitor` 和 `tables` | 分别查看队列与训练状态，或独立核验正式表格。重复发布相同来源时校验已保存的文件，不覆盖旧报告 |

不能使用本地 `--fixture-weights` 生成的 profile 启动正式任务。短测有单独的 `verification_only` 配置、数据、运行和表格目录。真实来源短测不计算和完整测试集的增益。

## 单卡队列

目标物理 GPU 0 为 NVIDIA RTX PRO 6000 Blackwell Workstation Edition，预期总显存约 97887 MiB。检查 UUID 与进程内逻辑卡映射、CUDA、BF16、CPU、内存以及磁盘余量。16 项评价共 7376 个中心预测，仅 float32 单通道文件内容就约 9 GiB，另需容纳 PNG、训练权重、日志和短测。

- 队列按 Exp14、Exp13、Exp11、Exp12 排队。`--max-parallel` 为 1–4，默认上限 4，先投放至多 2 项。使用新控制器，禁止使用旧的暂停调度器。
- 每任务取校准阈值和 `ceil(1.25 × 峰值) + 1024 MiB` 较大者。峰值取真实单项短测及双进程实测中训练、验证、推理的最大 reserved 显存。将当前空闲显存与在途任务加候选任务的总预留比较，给同时验证、上下文和缓存留余量。
- 第三、第四项逐项准入。默认每 30 秒采样，至少连续两个区间 GPU 利用率低于 80%，且各运行中任务均有有效训练进展，速度至少为该阶段短测速率和历史采样峰值中较高者的 65%。启动或退出后重新计数。验证或评价阶段缺乏有效训练进展时不扩到三、四项。任务退出释放名额后可按基础并发补位。这些是保守的调度规则，实际并发由当前负载决定。
- `$R/phase3/$RUN/queue.json` 和 `monitor.jsonl` 记录 PID、进程退出码、显存、利用率、step/s、状态及训练 ETA。ETA 取已完成轮次的平均耗时乘剩余轮数，尚无完整轮次时为空。WBTSN 两阶段共 20 轮，阶段切换会改变估算，推理和排队耗时另计。
- GPU 控制器锁、实验级 `.job.lock` 及训练 `.lock` 防止重复运行。日志分为各自的 `scheduler.log`、`training.log`、`status.json` 和 `gpu.json`。单任务异常后不会自动降低 batch、裁剪、容量或精度。其他独立任务继续运行，最终退出码会反映失败。

## 中断与恢复

不要删锁、猜测哈希、改 CSV、覆盖旧 checkpoint 或强行接管仍在运行的进程。先核实 tmux、队列 PID 及 `nvidia-smi`。重新进入 Bash 时，先将 L 设为已记录的本次绝对日志目录，再执行以下命令查看状态。

```bash
cd /root/Qtt/MTRC-IPT-Experiments
source .venv-ipt/bin/activate
source "$L/environment.sh"
test "$(git rev-parse HEAD)" = "$EXPECTED_HEAD"
sha256sum -c "$L/config.sha256"
tail -n 40 "$L/launch.log"
python -Bu scripts/phase3.py monitor --run-id "$RUN"
```

仅在旧控制器及子进程均已退出、故障已排除、版本与数据仍一致时，用原 RUN、原配置、原短测 profile 重发任务书第 3 节的 `tmux new-session` 命令。程序对已完成训练和评价做完整性检查后跳过。训练已完成而评价中断时自动复用已有有效输出，补齐剩余目标。OOM、NaN、Inf、数据或权重异常时保留日志、设备状态和出错文件并汇报。涉及协议、代码、数据、来源或配置改变时需独立新 RUN，不能用旧 RUN 接着训练。不要按中途指标重跑。

## 交付验收

在 `$R/runs/<实验ID>/<模型>/block_v1/<容量或default>/$RUN/` 核对 `initialization.json`、`model.json`、`epochs.csv`、`selection.json`、`training_summary.json`、`config_snapshot.json`、`status.json` 和实际权重。WBTSN 的初始化和权重分别位于 `stage1` 与 `stage2`。两个阶段各 10 轮，Stage II 每轮的 Stage I 哈希必须相同。视频模型检查 `diagnostics/E001、E005、E010、E020.json`。配合 `status.json` 内的 `evaluations` 查阅四档浮点输出、逐图和逐序列文件。各任务同时满足 `state=completed` 和 `evaluation_state=completed`，四个退出码均为 0。

正式发布目录为 `$R/tables/$RUN/phase3/<来源摘要>/`。每表各有完整精度 CSV、`_paper.csv`、双精度展示 Markdown，以及含原值、三位小数和来源的 JSON。`report.json` 记录来源、各阶段训练摘要、排除的增益和表格摘要。Table II、IV 各 4 行，Before_After 共 16 行，Q30_Before_After 共 28 行。精度计算使用完整数值。检查所有 Gain 留空的原因。
