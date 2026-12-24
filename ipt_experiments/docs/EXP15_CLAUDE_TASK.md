# Exp15 服务器执行交接

请在已获授权的训练服务器处理 Exp15 Reliability-aware TRCM。先明确本次授权范围。只授权核查时停在预检，只授权短测时停在 production-smoke。正式训练和评价需有明确授权。不要启动其他实验。

1. 阅读 [源码审计](EXP15_SOURCE_AUDIT.md)、[实验矩阵](EXP15_EXPERIMENT_MATRIX.md)、[本地测试](EXP15_LOCAL_TEST_REPORT.md)，按 [服务器运行手册](EXP15_SERVER_RUNBOOK.md) 在独立的 ipt-supplementary-experiments 工作区逐段执行。把用户交付的完整 Git 提交号导出为 EXPECTED_HEAD。不得改动 main、子模块、归档、既有结果或测试协议。
2. 回报实际 HEAD、四个子模块、环境、GPU UUID 和空闲显存。用 `python -Bu scripts/exp15.py preflight` 核验 Exp07 E1、E10、Stage-1、recipe_E10、冻结组、初始 TRCM 及 1057/316 个中心。任何不匹配保留日志并停止，不能改快照或跳过校验。
3. 用独立的 SMOKE 目录在独占 BF16 卡上做 production-smoke。核对 batch 4、224²、中心 128、12 workers、两步、中断恢复、最佳重载和 512×640 整帧推理。汇报时间、峰值、七组变化、IBPD 冻结和零输入头响应。四档短测仅检查验证窗口的路由，不能当作论文结果。
4. 获授权后另开新 RUN。在持久会话中单独运行 train。记录验收节点 E1、E5、E10，保留所有变化。只用更低的验证 L_TRC 更新最佳。恢复前复查同一运行身份并用 resume。不要手动挑轮次、改超参数、调整检测阈值、降级配置或切换原生初始化。
5. 训练封存后运行 evaluate。核对旧清单和初始化，确认每个模型四档只用一个最佳 SHA256，461 个中心逐一相同，整图 FP32、SSE float64、pooled PSNR。保留逐图、逐序列、每区域证据、所有负增益和空项。以 verification_only=false 的 completed.json 验收。
6. 回传 RUN、报告路径、完整权重摘要、选优历史、Table II/IV、配对增益、时延和显存、候选分位数和计数、IBPD Precision/Recall/IoU、全零可靠性时残差、分序列一致性及限制。明确双方共用已训练过的几何基线初始化。若出现 OOM、NaN、冻结漂移、清单或哈希冲突，保留原现场和命令输出，报告具体阻塞。

禁止用测试表现选择任何配置，禁止将短测或历史数字填入新结果。
