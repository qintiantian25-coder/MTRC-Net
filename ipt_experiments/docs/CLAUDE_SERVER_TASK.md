# 交给服务器 Claude 的执行任务

你负责在服务器完成 MTRC-Net 转投 IPT 的六组补充实验。只在 /root/Qtt/MTRC-IPT-Experiments 操作实验分支 ipt-supplementary-experiments。所有新结果写入 /root/Qtt/MTRC-IPT-Results。正式仓库 /root/Qtt/MTRC-Net、历史归档 /root/Qtt/MTRC-Net_Research_Archive_20261217、既有结果和权重均只读。禁止强制重置、清理工作区、修改原环境或改写第三方源码。

1. 从 https://github.com/qintiantian25-coder/MTRC-Net.git 获取已推送的实验分支。已有独立仓库先检查分支与本地改动，再 fast-forward。核对作者提供的提交和四个子模块。阅读 ipt_experiments/docs/SERVER_HANDOFF.md、SERVER_RUNBOOK.md、02_EXPERIMENT_MATRIX.md、04_EVALUATION_PROTOCOL.md 和 06_REMAINING_ASSETS.md。按 runbook 中的命令执行。
2. 记录 GPU、驱动、空闲显存、磁盘、Python 与包版本。建立仓库内独立 .venv-ipt。核查 General、Block-v1、四档 test_severity 和两份初始化权重。缺少资源时记录路径和被阻塞的实验，继续可独立执行的任务。只读查找真实红外脚本、正式运动分组和历史逐图统计，不能根据论文数值或恢复效果选择规则。
3. 完成 SERVER_ONLY 检查，包括实际服务器上的算子与显存、统一清单、六组短测、Stage-3 真实初始化和一批真实数据的 batch 4 验证。短测独立存放，禁止当作论文结果。核对冻结哈希与恢复后变体，检查无 NaN/Inf。四档各有 461 个相同中心帧。
4. 使用作者确定的训练方案和新 run_id 启动符合条件的实验。保留真实启动命令及配置。现有默认方案与待确认项见 06。两套训练数据均独立执行时共 10 个任务。若采用 General 微调，先完成对应 General 权重，再以明确来源启动 Block。WBTSN 自动分两阶段。禁止用 test 选优。Exp05/06 只能改动规定的候选采样或显式差分构造。
5. 在 tmux 运行，检查 scheduler.log、training.log、epochs.csv、status.json、显存和 ETA。出现错误时保存日志，确认没有重复进程，再用相同环境和 run_id 恢复。禁止为消除 OOM 自动降低正式预算、变更容量、替换算子或调整精度。遇到核心算法错误，把复现命令、版本、配置、堆栈及最小复现输入说明交回本地 Codex。
6. 使用经过校验的最佳权重推理并评价。核对 General、四档 Block 和 Q30 区域。仅在历史脚本和协议齐全时追加真实红外与运动评价。按 report.json 核对 I、II、IV、V、VIII、IX 的来源、缺项、原始精度和 Markdown。保留 III、VI、VII。禁止填写推测值、套用历史数值或覆盖作者记录。
7. 回报提交号、显卡环境、资产与协议选择、逐任务进度或故障、最佳轮次与权重摘要、清单 ID、各目标结果路径、表格报告、缺失项、日志和可恢复命令。没有实测的任务标记未完成，说明原因。
