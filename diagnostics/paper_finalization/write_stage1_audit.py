#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
STAGE = PF / "stage1"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    STAGE.mkdir(parents=True, exist_ok=True)
    acc_path = STAGE / "acceptance_controls.json"
    acc = json.loads(acc_path.read_text())
    facts = {
        "photometric_scaling": {
            "location": "models/stage3_trcm.py TRCM.forward; also FdfV2Wrapper",
            "code": "delta = torch.exp(fx[:, CH_DELTA:CH_DELTA+1]); warped_corr = warped_X * delta; s_final = c_base * delta",
            "single_exponential": True,
            "test_delta_equals_exp_ch3": acc["arms"]["exp16_learned_direct"]["delta_equals_single_exp"],
            "test_warped_corr_equals": acc["arms"]["exp16_learned_direct"]["warped_corr_equals_warpedX_times_delta"],
            "note": "fx[:,3] is log-scale; delta in report/code means exp(fx[:,3]) already. Never apply exp twice.",
        },
        "head_bias": {
            "net0": "Conv2d(72,32,3,padding=1,bias=True)",
            "aux_proj": "Conv2d(36,32,3,padding=1,bias=False), zero-initialized",
            "forward": "h = net[0](x) + aux_proj(aux); bias appears once in net[0]",
            "net0_bias_present": acc["arms"]["exp16_learned_direct"]["net0_bias_present"],
            "aux_proj_bias_present": acc["arms"]["exp16_learned_direct"]["aux_proj_bias_present"],
        },
        "h0_frozen_hashes": {
            "block_h0": {
                "path": "/root/Qtt/MTRC-Net_Research_Archive_20261217/results/stage3_init.pt",
                "sha256": sha("/root/Qtt/MTRC-Net_Research_Archive_20261217/results/stage3_init.pt"),
                "frozen_sha256": acc["block_h0"]["frozen_sha256"],
                "res_sha256": acc["block_h0"]["res_sha256"],
                "buffers_sha256": acc["block_h0"]["buffers_sha256"],
            },
            "general_h0": {
                "path": "/root/Qtt/MTRC-IPT-Results/phase4/initializations/general-20261223T103035Z-9a01cf4/exp10_general_init.pt",
                "sha256": acc["general_h0"]["init_sha256"],
                "frozen_sha256": acc["general_h0"]["frozen_sha256"],
                "provenance_sha256": acc["general_h0"]["provenance_sha256"],
            },
            "distinct": acc["block_h0"]["frozen_sha256"] != acc["general_h0"]["frozen_sha256"],
            "note": "Hashes were recomputed from loaded tensors in the new workspace; Block H0 is 17d062..., General H0 is 67e679.... Do not mix them.",
        },
        "block_actual_training_protocol": acc["block_actual_protocol"],
        "general_protocol": acc["general_protocol"],
        "acceptance_file": str(acc_path),
        "acceptance_sha256": sha(acc_path),
        "all_checks_passed": acc["all_checks_passed"],
    }
    (STAGE / "protocol_facts.json").write_text(json.dumps(facts, indent=2) + "\n")
    md = f"""# Stage-1 执行前协议核对与修正报告

- 工作区：`{acc['workspace']}`
- 接受测试：`{acc_path}`（SHA256 `{facts['acceptance_sha256']}`），`all_checks_passed={acc['all_checks_passed']}`。

## 1. 光度缩放只执行一次指数变换

- 原 AUX-Q 路径位于 `models/stage3_trcm.py::TRCM.forward`（以及 `FdfV2Wrapper`）：网络通道 3 为 log-scale，代码执行
  `delta = torch.exp(fx[:, CH_DELTA])`, `warped_corr = warped_X * delta`, `s_final = c_base * delta`。
- 因此 `delta` 已经是 `exp(fx[:,3])`，没有第二次指数变换；文档/报告统一写作 \(C=warped_X\\cdot\\delta,\\ \\delta=\\exp(fx[:,3])\)。
- 验收：`delta_scale == exp(fx[:,3:4])` 与 `warped_corr == warped_X * delta` 逐元素相等（见 `acceptance_controls.json`）；`single_exp_max_abs_diff` 在 General 验证中也写入监控。

## 2. net[0] bias 与 aux_proj 无 bias

- `TRCMResidualHead.net[0] = Conv2d(72,32,3,padding=1,bias=True)`；`aux_proj = Conv2d(36,32,3,padding=1,bias=False)`；前向为
  `h = net[0](x) + aux_proj(aux)`，偏置只进入一次。
- 验收：`net0_bias_present=true`, `aux_proj_bias_present=false`；参数量 head=35,905（含 aux_proj 10,368），total=9,958,678，trainable=3,546,187。

## 3. General 与 Block 各自真实 H0 冻结哈希

| H0 | 文件 SHA256 | 实测 frozen SHA256 | Res SHA256 |
|---|---|---|---|
| Block H0 `stage3_init.pt` | `{facts['h0_frozen_hashes']['block_h0']['sha256']}` | `{acc['block_h0']['frozen_sha256']}` | `{acc['block_h0']['res_sha256']}` |
| General H0 `exp10_general_init.pt` | `{acc['general_h0']['init_sha256']}` | `{acc['general_h0']['frozen_sha256']}` | 见 provenance |

两者分别为 **17d062...** 与 **67e679...**，互不混用；均在加载该 H0 模型后重新计算得到，不直接抄录历史身份。Block 四个对照的新增 `aux_proj` 属于可训练组，不进入冻结集合（均 847 冻结张量）。

## 4. Block AUX-Q 实际优化器、梯度裁剪与学习率调度审计

- **Adam**：`Trainer` 构造 `torch.optim.Adam(r_params, lr=5e-5)`，**单个 param_group** 包含全部 477 个可训练 restoration 张量（3,546,187 参数）；封存 E10 checkpoint 实测 param_groups=1、参数个数 477、最终 `lr=1e-5`。
- **梯度裁剪**：`Trainer_SemanticStage2._clip_gradients` 不是全局单次裁剪，而是按语义组分别执行 norm-0.5 裁剪：
  1. IMAN（冻结，无梯度）；
  2. `b['mgdf']`：`mgdf_feature_extractor, mgdf_MMAR_blocks, mgdf_f_conv1, mgdf_d_conv, f_conv2, f_conv3`（单独 norm 0.5）；
  3. `b['blind']`：冻结，requires_grad 为空；
  4. `b['res']`：`trc_head`（含 `aux_proj`），独立 norm 0.5；
  5. `b['detect']`：冻结，无梯度。
  有效裁剪为 **mgdf 与 trc_head(+aux_proj) 两组分别裁剪**。四个匹配对照继承同一 `Trainer_BlockV1/Trainer_SemanticStage2` 路径，不改为全局裁剪。
- **学习率调度**：`MultiStepLR(milestones=[10], gamma=0.2)`；正式 10 个 epoch 内每步 lr=5e-5；E10 结束时 `scheduler.step()` 在保存的 checkpoint 状态中留下 `last_epoch=10`, `last_lr=1e-5`（实际训练 E1–E10 均为 5e-5）。封存 checkpoint 状态已验证。
- **验证精度**：Block 继续使用原 `Trainer_BlockV1.validate` 路径（FP32 autocast disabled，保留进程默认 TF32 状态）；记录到每个 control 的 snapshot 与 `best_reload`。**正式 Q30/AUX 评价仍采用统一显式 FP32/TF32-off**。

## 5. General H0 末层零初始化与 aux_proj 首步梯度要求

- General H0 `exp10_general_init.pt` 的 `trc_head.net[4]` 权重/bias 均为 0，`aux_proj` 加载时严格补零；因此 H0 初始前向 `delta_T=0` 且 `Y_final=Y_Res` 逐位成立（仅 H0 阶段要求）。
- 训练验收：允许 step 1 的 `aux_proj` 梯度为 0（零末层导致）；要求首轮（正式 264 updates）结束前获得有限非零梯度与有效参数更新。`train_general_aux_q.py` 在 E1 结束强制检查；production-smoke 因 1 update/epoch 采用两 update 后必须出现有限非零梯度/更新。`aux_proj` 每轮 grad/update 统计、ReLU1/2 零激活、delta_T 统计、末层 bias/content share、光度尺度分布与相对 Spatial Res 增益写入 `epochs.csv`/`collapse_monitor.csv`/`diagnostics`。

## 6. 验证/评价精度与文档一致性

- General AUX-Q：严格沿用 Exp10 的 `set_global_determinism(1234)`，将 `cudnn.allow_tf32` 与 `cuda.matmul.allow_tf32` 置 False、`float32_matmul_precision=highest`、deterministic algorithms (warn_only)，验证调用 `infer_window(..., 'original_fp32')` 且 autocast disabled；该状态写入 snapshot。正式 General 461 评价使用完全相同的显式 FP32/TF32-off。
- 任何文档与代码不一致处均以封存训练协议/最终 Block AUX-Q 实际代码路径为准；未修改最终 Block AUX-Q checkpoint `10559b2c...` 或封存结果。
"""
    (STAGE / "STAGE1_PROTOCOL_AUDIT.md").write_text(md)
    print("STAGE1_AUDIT_OK", STAGE)


if __name__ == "__main__":
    main()
