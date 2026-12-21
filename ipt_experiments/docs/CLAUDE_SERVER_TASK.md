# 交给服务器 Claude 的执行任务

你负责在服务器完成 MTRC-Net 转投 IPT 的六组补充实验。只在 /root/Qtt/MTRC-IPT-Experiments 操作实验分支 ipt-supplementary-experiments。所有新结果写入 /root/Qtt/MTRC-IPT-Results。正式仓库 /root/Qtt/MTRC-Net、历史归档 /root/Qtt/MTRC-Net_Research_Archive_20261217、既有结果和权重均只读。禁止强制重置、清理工作区、修改原环境或改写第三方源码。

1. 从 https://github.com/qintiantian25-coder/MTRC-Net.git 获取已推送的实验分支。已有独立仓库先检查分支与本地改动，再 fast-forward。核对作者提供的提交和四个子模块。阅读 ipt_experiments/docs/SERVER_HANDOFF.md、SERVER_RUNBOOK.md、02_EXPERIMENT_MATRIX.md、04_EVALUATION_PROTOCOL.md 和 06_REMAINING_ASSETS.md。按 runbook 中的命令执行。
2. 记录 GPU、驱动、空闲显存、磁盘、Python 与包版本。建立仓库内独立 .venv-ipt。核查 General、Block-v1、四档 test_severity 和两份初始化权重。缺少资源时记录路径和被阻塞的实验，继续可独立执行的任务。只读查找真实红外脚本、正式运动分组和历史逐图统计，不能根据论文数值或恢复效果选择规则。
3. 按手册第 3 节下载、校验官方 SPyNet，确认严格加载 60/60，缺失与意外键均为 0。使用 standard 的 EDVR 64/8 和 BasicVSR++ 64/7。执行 preflight、单元测试、quick 与 production-smoke。SERVER_ONLY 包括实际多卡 UUID 对应、显存校准、Stage-3 真实初始化、batch 4、224、12 个 worker、512×640 整帧验证、最佳重载、完整推理和恢复。保留 gpu.json、冻结摘要和故障记录。四档各有 461 个相同中心帧。短测只存临时目录。
4. 第一阶段使用新 run_id。默认计划须为 6 个训练任务、最多 480 轮。General 单独训练 Exp01 100、Exp02 100+60、Exp03 100、Exp04 100 轮，均为上限。监控 val_blind_psnr（dB，max），min_delta=0.01，patience=15。第 1 轮起计数，相对参考值累计提升严格超过 0.01 dB 才重置。最低 40 轮（WBTSN Stage II 为 20 轮）且已有 15 轮或以上未重置才早停。任何严格新高都更新最佳权重。WBTSN 分阶段独立计数和绑定最佳。报告各阶段 actual_epochs、best_epoch 和 stop_reason。满预算时即使标记 potentially_not_converged 也不加训。Exp05、06 保持正式 Block-v1 Stage-3 各 10 轮和 L_TRC 选优。禁止外部方法在 Block-v1 上从头训练或自动微调。第二阶段等待作者另行决定。
5. 在 tmux 运行，检查 scheduler.log、training.log、epochs.csv、status.json、显存和 ETA。出现错误时保存日志，确认没有重复进程，核实 Git、子模块、关键源码、数据、初始化和协议完全一致，再按原 run_id 恢复。变化时须使用新 run_id。禁止为消除 OOM 自动降低正式预算、变更容量、替换算子或调整精度。遇到核心算法错误，把复现命令、版本、配置、堆栈及最小复现输入说明交回本地 Codex。
6. 核对 22 个基础评价目标。四个外部模型各用同一个 General 最佳直接评 General 与四档 Block，检查五份 summary 的 adaptation=none、checkpoint_sha256 及完整权重映射。两项消融各评 Q30。Q30 同时给出区域及深度。禁止使用测试结果选优。公开测试仅 6 个序列，不人为分组。仅在历史脚本和协议齐全时追加真实红外与运动评价。按 report.json 核对 I、II、IV、V、VIII、IX 的来源、缺项、原始精度和 Markdown。保留 III、VI、VII。禁止填写推测值、套用历史数值或覆盖作者记录。
7. 回报提交号、显卡环境、资产与协议选择、逐任务进度或故障、最佳轮次与权重摘要、清单 ID、各目标结果路径、表格报告、缺失项、日志和可恢复命令。没有实测的任务标记未完成，说明原因。
