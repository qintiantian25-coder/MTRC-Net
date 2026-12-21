# IPT 补充实验服务器交接

接收者为运行实验的 Claude。先取得作者推送的提交号，核对独立工作区、分支、子模块、数据和权重，再按 [SERVER_RUNBOOK](SERVER_RUNBOOK.md) 执行。可直接把 [CLAUDE_SERVER_TASK](CLAUDE_SERVER_TASK.md) 交给执行者。

## 交付边界

- 仅读取 /root/Qtt/MTRC-Net 和 /root/Qtt/MTRC-Net_Research_Archive_20261217。独立仓库为 /root/Qtt/MTRC-IPT-Experiments，全部新增正式结果写在 /root/Qtt/MTRC-IPT-Results。保留原环境、作者权重、历史论文记录与第三方许可证。禁止更新第三方到最新版本。
- 复查 [接管审计](01_CURRENT_BRANCH_AUDIT.md)、[固定提交](THIRD_PARTY_PINS.md)、[实验矩阵](02_EXPERIMENT_MATRIX.md)、[模型差异](03_MODEL_ADAPTATION.md)、[评价协议](04_EVALUATION_PROTOCOL.md)、[本地验证](05_LOCAL_TEST_REPORT.md) 和 [资产缺口](06_REMAINING_ASSETS.md)。本地只验证了软件和小样本，正式实验尚待服务器执行。
- 默认一轮计划为 General 4 个任务、Block-v1 6 个任务。外部方法默认独立训练，按 val MAE 选优。视频方法默认为 32 通道 light，BasicVSR++ 用 torchvision DCNv2、随机初始化 SPyNet。须明确记录作者选择的容量、权重来源和微调方案。独立批次使用不同 run_id。同一次论文汇总的模型用相同 run_id。
- Exp05/06 使用正式 main.py --train、MTRCNet 和 Trainer_BlockV1。检查 training.cfg、inference.cfg、parameters_start_*.json 与 parameters_end.json，只有七组 TRCM 可训练。paper_l1、lambda0=0.2、paper_fill 和 blockv1_trc 均在运行时核验。只有 model_best_blockv1_trc.pt 可用于评价。latest.pt 用于恢复。勿运行默认完整模型训练。
- 所有方法统一五帧中心。四档必须各有 461 个相同 ID，GT 共享。保持正式统计精度与数据隔离。真实红外评价用作者提供的程序。Table IX 只接收事先固定的清单及五方法逐图统计。无来源的结果留缺。III、VI、VII 保持原样。

## 完成标准

1. 服务器留下版本、环境、显卡、空间、资产哈希、预检和短测日志。短测只写独立临时目录，任何 verification_only 指标禁止进入论文。
2. 逐任务查看 runs/<model>/<training_dataset>/<variant>/<run_id>/。state=completed 表示训练轮数及权重检查已通过。还须核对 evaluation_state、evaluations、evaluation_errors 及每个目标的 summary.json。单独执行 infer/score 的证据在 evaluation/，不会自动改写调度状态。
3. 每个评价保留清单、预测、原始统计、协议和权重哈希。Block-v1 保留 float/。取 tables 命令打印的 report.json，检查 generated、incomplete 和 sources。每个表格版本随测量来源分目录存放，IX 另附来源文件。
4. 发现 OOM、非有限值、导入或算子错误时保留故障位置、版本、调用、完整日志和状态。其余独立实验可以继续。模型结构、损失、采样、冻结策略、区域或统计定义出错时交回本地 Codex。
