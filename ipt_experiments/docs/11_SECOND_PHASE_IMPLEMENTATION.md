# 第二阶段实现与边界

本阶段增加三个显式实验。第一阶段原始 TOML、六项默认计划、22 个基础评价目标、原有运行路径和表格入口保持兼容。沿用旧配置时看不到新增实验。使用扩展文件时仍须点名新实验，禁止无参数启动整个计划。

|实验 ID|配置来源|训练与选模|测试目标|
|---|---|---|---|
|exp07_trcm_full|Exp05 的 Stage-3 训练设置，full 模式|Block-v1 固定 10 轮，最低 val_L_TRC|四档，每档同次前向的 Spatial Res 和 MTRC-Net，另计 Input|
|exp08_edvr_balanced|Exp03 standard，重新初始化|General 最多 100 轮，最高 val_blind_psnr|General 和四档 Block-v1|
|exp09_basicvsrpp_balanced|Exp04 standard，重新初始化，官方 SPyNet|General 最多 100 轮，最高 val_blind_psnr|General 和四档 Block-v1|

三项共 14 个评价目标、22 份输出摘要，均为 `adaptation=none`。视频实验禁止启动 Block-v1 微调，不复用已训练的 Exp03/04 最佳权重。测试集只作最终评价。论文和表格中空间分支统一写作 Spatial Res。历史数值追溯已结束，旧预测不参与计分、选模或验收。

## 配置与隔离

`scripts/extend_phase2_config.py` 读取服务器实际使用的校准 TOML，向显存表添加 `full = 73728`，在文件尾追加 `ipt_experiments/config/phase2.toml`。工具解析扩展前后内容并逐项比较，拒绝重复扩展、非法覆盖和已存在的输出文件。`settings.py` 先应用原来的容量、SPyNet、短测等设置，再复制已解析父配置。`config_snapshot.json` 保存实际生效参数。部署时不得将仓库默认 TOML 复制到原校准路径。

同一批实验可共用一个全新 RUN 标识。实验 ID 也进入路径，即使使用相同 RUN，也不会占用第一阶段目录。

```text
$R/runs/<实验ID>/<model>/<训练集>/<variant>/<RUN>/
$R/evaluation/<实验ID>/<model>/<训练集>/<variant>/<RUN>/<测试集>/<目标>/best-<摘要>/test/<清单摘要>/
$R/tables/<RUN>/phase2/<来源摘要>/
```

每次训练锁定具体运行目录。Git HEAD、四个子模块、关键源码、训练与验证文件摘要、初始化、协议和有效配置与快照不符时，换用全新 RUN。已完成任务先核验 checkpoint，后续评价区分训练、推理和计分版本。不得覆盖历史文件或跳过校验。第一阶段 tables 命令忽略第二阶段结果。第二阶段单独执行 `scripts/phase2.py tables`，缺项、重复清单、权重漂移、来源冲突或空间审计未通过时停止。

## 执行顺序

先读 [Exp07](12_EXP07_FULL_TRCM.md) 和 [视频损失](13_VIDEO_BALANCED_LOSS.md)。核对 [本地验证范围](14_SECOND_PHASE_LOCAL_TEST.md)。正式部署按 [运行手册](15_SECOND_PHASE_SERVER_RUNBOOK.md) 和 [任务书](16_CLAUDE_SERVER_TASK_PHASE2.md) 执行。先由 Exp07 独占一张卡，完成四档评价及空间一致性核验。再让 Exp08 和 Exp09 在同一卡上并行。没有自动续接其他实验的入口。
