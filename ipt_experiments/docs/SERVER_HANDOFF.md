# IPT 补充实验服务器交接

接收者为运行实验的 Claude。先取得作者推送的提交号，核对独立工作区、分支、子模块、数据和权重，再按 [SERVER_RUNBOOK](SERVER_RUNBOOK.md) 执行。可直接把 [CLAUDE_SERVER_TASK](CLAUDE_SERVER_TASK.md) 交给执行者。

## 交付边界

- 仅读取 /root/Qtt/MTRC-Net 和 /root/Qtt/MTRC-Net_Research_Archive_20261217。独立仓库为 /root/Qtt/MTRC-IPT-Experiments，全部新增正式结果写在 /root/Qtt/MTRC-IPT-Results。保留原环境、作者权重、历史论文记录与第三方许可证。禁止更新第三方到最新版本。
- 复查 [接管审计](01_CURRENT_BRANCH_AUDIT.md)、[固定提交](THIRD_PARTY_PINS.md)、[实验矩阵](02_EXPERIMENT_MATRIX.md)、[模型差异](03_MODEL_ADAPTATION.md)、[评价协议](04_EVALUATION_PROTOCOL.md)、[本地验证](05_LOCAL_TEST_REPORT.md) 和 [资产缺口](06_REMAINING_ASSETS.md)。本地只验证了软件和小样本，正式实验尚待服务器执行。
- 第一阶段共 6 个训练任务，最多 480 轮。General 训练 BPCNet 100、WBTSN 100+60、EDVR 100、BasicVSR++ 100 轮，均为上限。各阶段独立监控 General 验证盲元 PSNR，mode=max，min_delta=0.01 dB。第 1 轮起计数，相对参考值累计提升严格超过阈值才重置。最低 40 轮（WBTSN Stage II 为 20 轮）且连续 15 轮未重置时可早停。任何严格新高都保存最佳权重。Stage II 验证 Stage I 最佳哈希。若满预算时记录 potentially_not_converged，保留该标记并按原计划评价，不追加轮次。Stage-3 两项各 10 轮。独立微调入口默认关闭，本阶段禁止启动外部 Block-v1 训练或微调。
- 两个视频模型默认 standard，EDVR 64/8、BasicVSR++ 64/7。按手册第 3 节取得并校验官方 SPyNet，确认 60 个参数张量全匹配，torchvision DCNv2 可用。光流从第一步联合训练。不得自动改 light 或随机初始化。
- SERVER_ONLY 按手册第 5 节运行 production-smoke，检查真实初始化、batch 4、224、正式 workers、512×640 及恢复。确认每个阶段的 gpu.json 和物理卡映射，按服务器峰值调整各自显存门槛。正式任务禁止用降配掩盖 OOM。
- Exp05/06 使用正式 main.py --train、MTRCNet 和 Trainer_BlockV1。检查 training.cfg、inference.cfg、parameters_start_*.json 与 parameters_end.json，只有七组 TRCM 可训练。paper_l1、lambda0=0.2、paper_fill 和 blockv1_trc 均在运行时核验。只有 model_best_blockv1_trc.pt 可用于评价。latest.pt 用于恢复。勿运行默认完整模型训练。
- 核对 22 个基础评价目标。每个外部方法用同一 General 最佳直接评 General 和 Block-v1 四档，adaptation=none，共 20 项。消融各评 Q30 一次。所有方法统一五帧中心。四档必须各有 461 个相同 ID，GT 共享。保持正式统计精度与数据隔离。真实红外评价用作者提供的程序。公开测试仅 6 个序列，Table IX 等待作者确定运动量和分组粒度，只接收事先固定的清单及五方法逐图统计。无来源的结果留缺。III、VI、VII 保持原样。

## 完成标准

1. 服务器留下版本、环境、显卡、空间、资产哈希、预检和短测日志。短测只写独立临时目录，任何 verification_only 指标禁止进入论文。
2. 逐任务查看 runs/<model>/<training_dataset>/<variant>/<run_id>/。state=completed 表示训练轮数及权重检查已通过。还须核对 evaluation_state、evaluations、evaluation_errors 及每个目标的 summary.json。单独执行 infer/score 的证据在 evaluation/，不会自动改写调度状态。
3. 逐方法核对五个目标的 checkpoint_sha256 和完整 checkpoint 映射相同。每个评价保留清单、预测、原始统计、协议和权重哈希。Block-v1 保留 float/。取 tables 命令打印的 report.json，检查 generated、incomplete 和 sources。每个表格版本随测量来源分目录存放，IX 另附来源文件。
4. 恢复需匹配 Git、四个子模块、关键源码、训练与验证数据摘要、权重及训练协议。发生变化时保留旧记录并使用新 run_id。发现 OOM、非有限值、导入或算子错误时保留故障位置、版本、调用、完整日志和状态。其余独立实验可以继续。模型结构、损失、采样、冻结策略、区域或统计定义出错时交回本地 Codex。
