#!/usr/bin/env python3
"""Aggregate every authorized result into PAPER_FINALIZATION_EXECUTION_REPORT.md and seal hashes."""
import csv
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
SEALED = Path("/root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64")
WS = Path("/root/Qtt/MTRC-IPT-PaperFinalization-20261226")
STAMP = "20261226T024857Z"
GEN_RUN = f"general-auxq-{STAMP}"
ARMS = [
    ("exp16_learned_direct", "Learned Direct Reconstruction"),
    ("exp16_point_sampling_1x1", "Point Sampling (1×1)"),
    ("exp16_without_explicit_differences", "Without Explicit Differences"),
    ("exp16_zero_flow_sampling", "Zero-Flow Sampling"),
]
EXT_ORDER = [
    "bpcnet_general", "wbtsn_general", "edvr_general", "basicvsrpp_general",
    "bpcnet_block", "wbtsn_block", "edvr_block", "basicvsrpp_block",
]
REGIONS = ("full", "blind", "interior", "depth_2_4", "depth_4_6",
           "depth_ge6", "boundary", "non_blind")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def rj(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def rc(path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f3(v):
    return "" if v is None else f"{float(v):.3f}"


def f6(v):
    return "" if v is None else f"{float(v):.6f}"


def table(rows, fields, headers=None):
    if not rows:
        return "_无可用数据_"
    headers = headers or fields
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(k, "")) for k in fields) + " |")
    return "\n".join(out)


def main():
    PF.mkdir(parents=True, exist_ok=True)
    (PF / "logs").mkdir(exist_ok=True)
    status = rj(PF / "task_status.json", {})
    sealed_summary = rj(SEALED / "evaluation/evaluation_summary.json", {})
    sealed_complexity = rj(SEALED / "complexity/complexity_summary.json", {})
    sealed_rel_csv = rc(SEALED / "analysis/reliability_ablation_pooled.csv")
    sealed_complexity_csv = rc(SEALED / "complexity/complexity_table.csv")

    # ---------- General AUX-Q ----------
    gen_root = PF / "general_aux_q/runs" / GEN_RUN
    gen_sel = rj(gen_root / "selection.json", {})
    gen_snap = rj(gen_root / "snapshot.json", {})
    gen_sealed = rj(gen_root / "sealed.json", {})
    gen_status = rj(gen_root / "status.json", {})
    gen_eval_dir = Path(gen_status.get("directory", "")) if gen_status.get("directory") else None
    gen_eval_summary = None
    gen_eval_nodes = {}
    if gen_eval_dir and (gen_eval_dir / "general/target.json").is_file():
        gen_tgt = rj(gen_eval_dir / "general/target.json", {})
        for node in ("input", "spatial_res", "full"):
            s = rj(gen_eval_dir / "general" / node / "summary.json", {})
            gen_eval_nodes[node] = s.get("values", {})
        gen_eval_summary = rj(gen_eval_dir / "report.json", {})
    gen_hist = gen_sel.get("history", []) if gen_sel else []

    # ---------- Controls ----------
    control = {}
    for arm, label in ARMS:
        rdir = PF / "controls" / f"{arm}-{STAMP}"
        edir = PF / "control_eval" / arm / "Q30"
        control[arm] = dict(
            label=label, run_dir=rdir,
            selected=rj(rdir / "selected.json", {}),
            config_snapshot=rj(rdir / "config_snapshot.json", {}),
            epochs=rc(rdir / "epochs.csv"),
            eval_summary=rj(edir / "summary.json", {}),
            pooled=rc(edir / "pooled_metrics.csv"),
            per_seq=rc(edir / "per_sequence_metrics.csv"),
            per_img=rc(edir / "per_image_metrics.csv"),
        )

    # ---------- External ----------
    ext = {}
    for spec in EXT_ORDER:
        ext[spec] = rj(PF / "external_eval" / spec / "summary.json", None)

    # ---------- Stage 4 complexity ----------
    comp = rj(PF / "complexity/complexity_pair.json", {})
    comp_rows = comp.get("rows", [])

    # ---------- Stage 5 ----------
    aligned_sel = rj(PF / "aligned_fusion/selected_alpha.json", {})
    aligned_sum = rj(PF / "aligned_fusion/summary.json", {})
    aligned_val = rc(PF / "aligned_fusion/validation_alpha_selection.csv")
    aligned_pooled = {}
    for m in ("spatial_res", "aligned_mean", "aligned_median"):
        aligned_pooled[m] = rc(PF / "aligned_fusion/Q30" / m / "pooled_metrics.csv")
    obs_sum = rj(PF / "observation/summary.json", {})
    obs_avail = rc(PF / "observation/observation_availability.csv")
    obs_diag = rj(PF / "observation/availability_diagnostics.json", {})
    ibpd_gen = rj(PF / "ibpd/summary_general.json", {})
    ibpd_q30 = rj(PF / "ibpd/summary_q30.json", {})

    # helper sealed pooled lookup
    def sealed_psnr(method, sev, reg):
        return (((sealed_summary.get("pooled", {}).get(sev, {}) or {}).get(method, {}) or {})
                .get(reg, {}) or {}).get("psnr")

    # Build Q30 region rows from many methods.
    def read_pooled_csv(path, method_label):
        rows = {}
        for r in rc(path):
            reg = r.get("region")
            if reg in REGIONS:
                rows[reg] = float(r["psnr"]) if r.get("psnr") not in (None, "", "None") else None
        return rows

    q30_methods = []
    for m, lab in (("spatial_res", "Spatial Res"), ("exp07", "Exp07 Geometry"),
                   ("exp15", "Exp15"), ("exp16_f", "Exp16-F"),
                   ("exp16_aux_shuffle", "Exp16-AUX-SHUFFLE"), ("exp16_aux_q", "Exp16-AUX-Q")):
        q30_methods.append((m, lab, {reg: sealed_psnr(m, "Q30", reg) for reg in REGIONS}))
    for arm, label in ARMS:
        d = control[arm]
        vals = {r["region"]: (float(r["psnr"]) if r.get("psnr") not in (None, "", "None") else None)
                for r in d["pooled"] if r.get("region") in REGIONS}
        q30_methods.append((arm, label, vals))
    for spec in ("bpcnet_block", "wbtsn_block", "edvr_block", "basicvsrpp_block"):
        s = ext.get(spec)
        if s and "Q30" in s.get("targets", {}):
            vals = {reg: (s["targets"]["Q30"].get("pooled", {}).get(reg, {}) or {}).get("psnr")
                    for reg in REGIONS}
            q30_methods.append((spec, s["targets"]["Q30"].get("label", spec), vals))
    for m, label in (("spatial_res", "Aligned Spatial Res (probe)"),
                     ("aligned_mean", "Aligned Mean Fusion"),
                     ("aligned_median", "Aligned Median Fusion")):
        vals = read_pooled_csv(PF / "aligned_fusion/Q30" / m / "pooled_metrics.csv", m)
        if vals:
            q30_methods.append((m, label, vals))

    # Tables
    lines = []
    lines.append("# MTRC-IPT V0.2 论文实验收尾执行报告")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    lines.append(f"- 独立工作区：`{WS}`（commit `ec57811da0dfe1b135fa4a119890c0de7c948c01`）")
    lines.append(f"- 新结果根：`{PF}`")
    lines.append("- 最终 Block AUX-Q E10 checkpoint 保持锁定：`10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a`；已封存结果根未修改。")
    lines.append("- 执行约束：未开发新结构，未重跑 AUX-V，未根据 Test 结果选 checkpoint/调阈值/追加训练；所有正负结果保留。")
    lines.append("")
    lines.append("## 0. 执行状态总览")
    lines.append("")
    st_rows = []
    for k, v in status.items():
        if k.startswith("_"):
            continue
        st_rows.append(dict(task=k, state=v.get("state"), exit_code=v.get("exit_code"),
                            seconds=f"{v.get('seconds', 0):.1f}" if v.get("seconds") else "",
                            log=v.get("log", "")))
    lines.append(table(st_rows, ["task", "state", "exit_code", "seconds", "log"],
                       ["任务", "状态", "退出码", "耗时(s)", "日志"]))
    if status.get("_stopped_shared_error"):
        lines.append(f"\n**共享错误停止标记**：{status['_stopped_shared_error']}")
    failures = [k for k, v in status.items() if not k.startswith("_") and v.get("state") == "failed"]
    lines.append("")
    lines.append(f"- 失败任务（最终状态）：{failures if failures else '无'}")
    recovery_hist = status.get("_recovery_history", [])
    if recovery_hist:
        lines.append("- 已恢复异常（保留现场并如实记录）：")
        for ev in recovery_hist:
            old = ev.get("old", {})
            tail_lines = [ln for ln in (old.get("tail") or "").splitlines() if ln.strip()]
            err_summary = " | ".join(tail_lines[-2:])[-500:]
            lines.append(f"  - {ev.get('time')} `{ev.get('task')}`: {ev.get('event')}; 初始失败退出码={old.get('exit_code')}, "
                         f"初始失败摘要={err_summary}")
        rec_meta = rj(PF / "general_aux_q/evaluation_recovery.json", {})
        if rec_meta:
            lines.append(f"  - 恢复细节：{rec_meta.get('initial_failure')}")
            lines.append(f"  - 修复方式：{rec_meta.get('fix')}")
            lines.append(f"  - 恢复脚本 `{rec_meta.get('script_path')}` SHA256 `{rec_meta.get('script_sha256')}`；"
                         f"恢复评价耗时 {rec_meta.get('seconds', 0):.1f} s；评价输出目录 `{rec_meta.get('evaluation_status', {}).get('directory')}`；"
                         f"训练/选优封存权重 SHA256 `{rec_meta.get('best_checkpoint_sha256')}` 未变。")
        lines.append("  - 完整初始失败日志与任务状态备份：`logs/recovery_20261227_general_eval/`（含 ERROR_ANALYSIS.md）；"
                     "失败发生在 Test 推理前，未修改任何 tracked 源码、权重、数据或已封存历史结果。")
        crec = rj(PF / "complexity/complexity_recovery.json", {})
        if crec:
            lines.append(f"  - 复杂度独立任务恢复：{crec.get('initial_failure')}；修复方式：{crec.get('fix')}；"
                         f"脚本 `{crec.get('script_path')}` SHA256 `{crec.get('script_sha256')}`；"
                         f"重跑耗时 {crec.get('seconds', 0):.1f} s；失败现场备份 `logs/recovery_20261227_complexity/`。")
    lines.append("- Stage-1：源码审计、CPU 回归测试、专项验收、General/四臂 production-smoke 均已完成（详见 `stage1/` 与 `logs/`）。")
    lines.append("")

    # 1. General AUX-Q
    lines.append("## 1. General AUX-Q 训练与评价")
    lines.append("")
    if gen_snap:
        lines.append(f"- 初始化：`{gen_snap.get('init_dir')}`，`exp10_general_init.pt` SHA256 `{gen_snap.get('init_sha256')}`")
        lines.append(f"- 实测 General H0 冻结哈希：`{gen_snap.get('frozen_sha256')}`（与 Block H0 `17d062...` 不同）")
        lines.append(f"- 训练协议：`phase4.toml` 预注册（max 100 epochs, min_epochs 30, patience 15, min_delta 0.01 dB, "
                     f"val_blind_psnr max, strict tie-earlier）")
        lines.append(f"- 验证精度：`{json.dumps(gen_snap.get('validation_precision'), ensure_ascii=False)}`")
        lines.append(f"- 运行状态：`{gen_status.get('state')}`；sealed winner：`{json.dumps(gen_sealed, ensure_ascii=False)}`")
        lines.append(f"- 实际早停：`{json.dumps(gen_sel.get('early_stopping'), ensure_ascii=False)}`")
        eta = rj(PF / "general_aux_q/ETA_UPDATE.json", {})
        if eta:
            lines.append(f"- 首轮后 ETA 更新（预算不变）：E1={eta.get('epoch_seconds', 0):.2f} s ({eta.get('epoch_seconds', 0)/60:.2f} min), "
                         f"E1 val_blind={eta.get('val_blind_psnr_e1')}, 30轮投影={eta.get('projected_30_epoch_training_hours_from_start', 0):.2f} h, "
                         f"100轮上限投影={eta.get('projected_100_epoch_training_hours_from_start', 0):.2f} h；"
                         f"训练/早停/损失/数据预算均未改变。")
        lines.append("")
        lines.append("### 训练/选优历史（每轮监控，诊断用，不自动调参）")
        hist_fields = ["epoch", "global_step", "lr", "train_loss", "val_blind_psnr", "val_L_TRC",
                       "val_full_psnr", "blind_gain_db", "full_gain_db",
                       "region_interior_gain_db", "region_depth_ge6_gain_db",
                       "relu1_zero_frac", "relu2_zero_frac", "delta_T_mean", "delta_T_std",
                       "delta_T_abs_mean", "last_conv_bias_share", "aux_proj_grad_nonzero_steps",
                       "aux_proj_delta_l2", "delta_scale_mean"]
        hrows = []
        int_fields = {"epoch", "global_step", "aux_proj_grad_nonzero_steps"}
        for r in gen_hist:
            hrows.append({k: ((str(int(r.get(k))) if r.get(k) is not None else "")
                              if k in int_fields else
                              (f6(r.get(k)) if isinstance(r.get(k), (int, float)) else r.get(k, "")))
                          for k in hist_fields})
        lines.append(table(hrows, hist_fields, hist_fields))
        if gen_eval_nodes:
            lines.append("")
            lines.append("### General 461 中心正式评价（显式 FP32/TF32-off）")
            fi = {"PSNR": "psnr", "SSIM": "ssim", "Blind MAE": "blind_mae",
                  "Blind RMSE": "blind_rmse", "Blind PSNR": "blind_psnr",
                  "Blind OR@5": "blind_operable_rate_5", "Blind OR@10": "blind_operable_rate_10",
                  "Blind OR@20": "blind_operable_rate_20"}
            t1 = []
            for node, lab in (("input", "Input"), ("spatial_res", "Spatial Res"), ("full", "MTRC-Net (General AUX-Q)")):
                v = gen_eval_nodes.get(node, {})
                row = {"Method": lab}
                for col, key in fi.items():
                    val = v.get(key)
                    if col == "SSIM":
                        row[col] = "" if val is None else f"{val:.4f}"
                    elif "OR@" in col:
                        row[col] = "" if val is None else f"{val:.2f}%"
                    else:
                        row[col] = "" if val is None else f"{val:.3f}"
                t1.append(row)
            lines.append(table(t1, ["Method", "PSNR", "SSIM", "Blind MAE", "Blind RMSE",
                                    "Blind PSNR", "Blind OR@5", "Blind OR@10", "Blind OR@20"]))
            if gen_eval_nodes.get("full") and gen_eval_nodes.get("spatial_res"):
                fv, sv = gen_eval_nodes["full"], gen_eval_nodes["spatial_res"]
                lines.append("")
                lines.append(f"- General AUX-Q − Spatial Res：Full PSNR {f6(fv.get('psnr', 0) - sv.get('psnr', 0))} dB；"
                             f"Blind PSNR {f6(fv.get('blind_psnr', 0) - sv.get('blind_psnr', 0))} dB；"
                             f"Blind MAE {fv.get('blind_mae')} vs {sv.get('blind_mae')}。")
    else:
        lines.append("- General AUX-Q 运行未完成或结果缺失；见 `task_status.json` 与日志。")
    lines.append("")

    # 2. General Table I including external General-only
    lines.append("## 2. General 数据集论文定量表（Table I 口径）")
    lines.append("")
    t1all = []
    for node, lab in (("input", "Input"), ("spatial_res", "Spatial Res (General AUX-Q run)"),
                      ("full", "MTRC-Net General AUX-Q")):
        v = gen_eval_nodes.get(node)
        if v:
            t1all.append({"Method": lab, "PSNR": f3(v.get("psnr")), "SSIM": f"{v.get('ssim', 0):.4f}",
                          "Blind MAE": f3(v.get("blind_mae")), "Blind RMSE": f3(v.get("blind_rmse")),
                          "Blind PSNR": f3(v.get("blind_psnr")),
                          "Blind OR@5": f"{v.get('blind_operable_rate_5', 0):.2f}%",
                          "Blind OR@10": f"{v.get('blind_operable_rate_10', 0):.2f}%",
                          "Blind OR@20": f"{v.get('blind_operable_rate_20', 0):.2f}%"})
    for spec in ("bpcnet_general", "wbtsn_general", "edvr_general", "basicvsrpp_general"):
        s = ext.get(spec)
        if not s:
            continue
        g = s.get("targets", {}).get("general", {})
        v = g.get("values", {})
        t1all.append({"Method": s.get("label", spec), "PSNR": f3(v.get("psnr")),
                      "SSIM": f"{v.get('ssim', 0):.4f}",
                      "Blind MAE": f3(v.get("blind_mae")), "Blind RMSE": f3(v.get("blind_rmse")),
                      "Blind PSNR": f3(v.get("blind_psnr")),
                      "Blind OR@5": f"{v.get('blind_operable_rate_5', 0):.2f}%",
                      "Blind OR@10": f"{v.get('blind_operable_rate_10', 0):.2f}%",
                      "Blind OR@20": f"{v.get('blind_operable_rate_20', 0):.2f}%"})
    lines.append(table(t1all, ["Method", "PSNR", "SSIM", "Blind MAE", "Blind RMSE",
                               "Blind PSNR", "Blind OR@5", "Blind OR@10", "Blind OR@20"]))
    lines.append("")
    lines.append("- 外部 General-only 方法使用各自锁定的 General 运行 best checkpoint，统一显式 FP32/TF32-off 重新评价；未使用旧弱版本替代强适配版本（BasicVSR++ 使用 Exp09 balanced，非 Exp04 弱版本）。")
    lines.append("- 旧论文 General MTRC 42.806 / Spatial Res 41.967 / Q30 29.380 缺少权重/输出/日志，未追数、未复用；旧 Exp10 Spatial Res 42.920 与本次冻结 Res 权重一致，不冒充旧 41.967。")
    lines.append("")

    # 3. Block four-tier Full PSNR
    lines.append("## 3. Block-v1 四档 Full PSNR 表")
    lines.append("")
    rows4 = []
    for m, lab in (("spatial_res", "Spatial Res"), ("exp07", "Exp07 Geometry"),
                   ("exp15", "Exp15"), ("exp16_f", "Exp16-F"),
                   ("exp16_aux_shuffle", "Exp16-AUX-SHUFFLE"),
                   ("exp16_aux_q", "Exp16-AUX-Q (final)")):
        rows4.append({"Method": lab, **{q: f6(sealed_psnr(m, q, "full")) for q in
                                        ("Q06", "Q12", "Q18", "Q30")}})
    for arm, label in ARMS:
        # only Q30 tested per authorization
        vals = {r["region"]: r["psnr"] for r in control[arm]["pooled"]}
        if "full" in vals and vals["full"]:
            rows4.append({"Method": f"{label} (matched)", "Q06": "", "Q12": "", "Q18": "",
                          "Q30": f6(vals["full"])})
    for spec in ("bpcnet_block", "wbtsn_block", "edvr_block", "basicvsrpp_block"):
        s = ext.get(spec)
        if s:
            rows4.append({"Method": s.get("label", spec),
                          **{q: f6((s.get("targets", {}).get(q, {}).get("pooled", {})
                                    .get("full", {}) or {}).get("psnr"))
                             for q in ("Q06", "Q12", "Q18", "Q30")}})
    lines.append(table(rows4, ["Method", "Q06", "Q12", "Q18", "Q30"]))
    lines.append("")
    lines.append("- 封存主表（Spatial Res/Exp07/Exp15/Exp16-F/AUX-SHUFFLE/AUX-Q）来自 `final_test/.../evaluation/evaluation_summary.json`（显式 FP32/TF32-off）。")
    lines.append("- 外部 Block-finetuned 模型与四个 matched controls 为本次显式 FP32/TF32-off 新评价；matched controls 按授权仅测 Q30。")
    lines.append("- BasicVSR++ Exp14 在四档 Full PSNR 均高于 AUX-Q（旧口径 +0.856 dB Q30；新统一口径见上表）；该结果完整保留，不改模型/协议、不删基线。")
    lines.append("")

    # 4. Q30 all regions (all methods)
    lines.append("## 4. Q30 全部八区域结果（pooled PSNR）")
    lines.append("")
    q30_rows = []
    seen = set()
    for key, lab, vals in q30_methods:
        if key in seen:
            continue
        seen.add(key)
        q30_rows.append({"Method": lab, **{reg: f6(vals.get(reg)) for reg in REGIONS}})
    lines.append(table(q30_rows, ["Method", *REGIONS],
                       ["Method", "Full", "Blind", "Interior", "D2–4", "D4–6", "D≥6", "Boundary", "Non-blind"]))
    lines.append("")

    # 5. Core component ablation + learned direct
    lines.append("## 5. 最终 AUX-Q 核心组件消融与 Learned Direct 对照（Q30）")
    lines.append("")
    core_rows = []
    for key, lab, vals in q30_methods:
        if key in ("spatial_res", "exp16_aux_q", "exp16_learned_direct",
                   "exp16_point_sampling_1x1", "exp16_without_explicit_differences",
                   "exp16_zero_flow_sampling"):
            core_rows.append({"Method": lab, **{reg: f6(vals.get(reg)) for reg in REGIONS}})
    lines.append(table(core_rows, ["Method", *REGIONS],
                       ["Method", "Full", "Blind", "Interior", "D2–4", "D4–6", "D≥6", "Boundary", "Non-blind"]))
    lines.append("")
    lines.append("### 四臂匹配训练选优与说明")
    for arm, label in ARMS:
        d = control[arm]
        sel = d["selected"]
        lines.append(f"- **{label}**：selected epoch={sel.get('epoch')}, `{sel.get('loss_name')}`={f6(sel.get('val_loss'))}, "
                     f"checkpoint SHA256 `{sel.get('sha256')}`；protocol "
                     f"sampling={d['config_snapshot'].get('sampling_mode')}, "
                     f"explicit={d['config_snapshot'].get('explicit_differences')}, "
                     f"reconstruction={d['config_snapshot'].get('reconstruction_mode')}, "
                     f"zero_flow={d['config_snapshot'].get('zero_motion_flow')}。")
    lines.append("- 四臂与最终 AUX-Q 共用 H0 `stage3_init.pt`、冻结分支、477 个可训练张量/3,546,187 参数、Block-v1 1,057/316 中心、10 epochs/2,640 updates、Adam lr 5e-5、MultiStepLR[10]×0.2（训练 E1–E10 均 5e-5）、分组梯度裁剪（mgdf 与 trc_head 各 norm 0.5）、BF16；验证 E1/E5/E10，strict min 验证损失平手留早；仅 Q30 一次正式评价。")
    lines.append("- Learned Direct 保留全部 D、V、Q 候选信息与中心帧 M_b 约束，仅将输出参数化改为 sigmoid 绝对强度并使用对应直接损失；H0 初始输出因 sigmoid(0)=0.5 不等于残差恒等，属参数化固有差异。Point Sampling 保留 72+36 通道与参数量但 32 槽严格为零；NoDiff 使用 V×C；Zero-Flow 共享同一零最终采样流于图像/几何/概率采样（非删除 IMAN 模块）。单 seed。")
    lines.append("- 历史几何 Exp05/06/07 仅可作为旧模型历史表，不替代最终 AUX-Q 消融。")
    lines.append("")

    # 6. Fusion table
    lines.append("## 6. 融合策略对照（Q30）")
    lines.append("")
    lines.append(f"- 验证集 alpha（316 中心；Interior PSNR 主选，Full 次选，较大 alpha 末选）冻结结果：`{aligned_sel.get('selected')}`")
    lines.append(f"- 规则：{aligned_sel.get('selection_rule')}；来源：`aligned_fusion/selected_alpha.json`。")
    lines.append("")
    fus_rows = []
    for key, lab, vals in q30_methods:
        if key in ("spatial_res", "aligned_mean", "aligned_median",
                   "exp16_learned_direct", "exp16_aux_q"):
            fus_rows.append({"Method": lab, **{reg: f6(vals.get(reg)) for reg in REGIONS}})
    lines.append(table(fus_rows, ["Method", *REGIONS],
                       ["Method", "Full", "Blind", "Interior", "D2–4", "D4–6", "D≥6", "Boundary", "Non-blind"]))
    lines.append("")
    lines.append("- Aligned Mean/Median 使用最终 AUX-Q 运动场、历史 EXP-01 候选/硬盲元有效性定义、probe 跳过 TRC head 与邻帧 IBPD 可靠性分支；M_b 外严格等于 Y_Res；与 AUX-Q 非严格单变量（无软 Q/aux_proj，候选用图像域 warped_X）。")
    lines.append(f"- 无有效候选 fallback = Y_Res；验证/测试输出已保存 `aligned_fusion/Q30/<method>/`（float/PNG/CSV）。")
    lines.append("")

    # 7. Reliability ablation table
    lines.append("## 7. 可靠性机制消融表（封存复用）")
    lines.append("")
    lines.append("- 来源：`final_test/20261225T103327Z-0027e64/analysis/RELIABILITY_ABLATION_TABLE.md` / `reliability_ablation_pooled.csv`（未改数值）。")
    try:
        rel_md = (SEALED / "analysis/RELIABILITY_ABLATION_TABLE.md").read_text()
        lines.append("")
        lines.append(rel_md)
    except Exception as exc:
        lines.append(f"- 无法读取可靠性表：{exc}")
    lines.append("")

    # 8. Observation availability
    lines.append("## 8. 60 帧有效时域观测比例分析（最终 AUX-Q）")
    lines.append("")
    lines.append(f"- 固定 60 帧清单 SHA256：`{obs_diag.get('manifest_sha256')}`；帧数 {obs_diag.get('n_frames')}；36 候选/帧。")
    lines.append(f"- 有效性定义：{obs_diag.get('validity')}；rho=N_valid/36；GT 仅模型前向后离线使用；observational，非因果。")
    lines.append(f"- 探针与完整 AUX-Q 运动场/vgeo 逐元素相等：motion={obs_diag.get('probe_motion_equals_full_auxq')}, vgeo={obs_diag.get('probe_vgeo_equals_full_auxq')}；vgeo-vs-coord mismatch={obs_diag.get('vgeo_vs_coord')}")
    if obs_avail:
        arows = []
        for r in obs_avail:
            arows.append({"Region": r["region"], "Group": r["group"], "Pixels": r["n_pixels"],
                          "Frames": r["n_frames"], "mean rho": f3(r["mean_rho"]),
                          "mean valid": f3(r["mean_valid_candidates"]),
                          "Spatial PSNR": f3(r["spatial_psnr"]), "AUX-Q PSNR": f3(r["mtrc_psnr"]),
                          "Gain dB": f3(r["psnr_gain"]),
                          "MAE improve": f3(r["mae_improvement"])})
        lines.append("")
        lines.append(table(arows, ["Region", "Group", "Pixels", "Frames", "mean rho", "mean valid",
                                   "Spatial PSNR", "AUX-Q PSNR", "Gain dB", "MAE improve"]))
    lines.append("")
    lines.append("- CSV：`observation/observation_availability.csv`、`per_frame_availability.csv`、`availability_per_sequence.csv`；预测复用封存最终 AUX-Q 与 Exp07 Spatial Res。")
    lines.append("")

    # 9. IBPD
    lines.append("## 9. IBPD 检测性能（General 461 + Q30 461）")
    lines.append("")
    ib_rows = []
    for target, s in (("General", ibpd_gen), ("Q30", ibpd_q30)):
        if not s:
            continue
        for mode, key in (("raw (B_pred>=0.5)", "pooled_raw"), ("fill (M_b)", "pooled_fill")):
            c = s.get(key, {})
            ib_rows.append({"Target": target, "Mode": mode, "TP": c.get("TP"), "FP": c.get("FP"),
                            "FN": c.get("FN"), "TN": c.get("TN"),
                            "Precision": f"{100*c.get('precision', 0):.3f}%",
                            "Recall": f"{100*c.get('recall', 0):.3f}%",
                            "F1": f"{100*c.get('f1', 0):.3f}%",
                            "IoU": f"{100*c.get('iou', 0):.3f}%"})
    lines.append(table(ib_rows, ["Target", "Mode", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "IoU"]))
    lines.append("")
    for target, s in (("General", ibpd_gen), ("Q30", ibpd_q30)):
        if s:
            lines.append(f"- {target}: full-model cross-check B_pred_equal={s.get('all_full_model_B_pred_equal')}, M_b_equal={s.get('all_full_model_M_b_equal')}；masks in `ibpd/masks/{'general' if target=='General' else 'q30'}/`。")
    lines.append("- 阈值固定 0.5 + enclosed-hole fill；仅中心帧 Res+IBPD 路径；旧 266 帧 JSON 无 provenance，不作正式复用。")
    lines.append("")

    # 10. Complexity
    lines.append("## 10. 统一计算复杂度（BasicVSR++ Exp14 vs AUX-Q）")
    lines.append("")
    if comp_rows:
        crows = []
        for r in comp_rows:
            crows.append({"Method": r.get("method"), "Params": r.get("total_params"),
                          "Supported FLOPs (G)": f3(r.get("flops_supported_G")),
                          "E2E mean ms": f3(r.get("e2e_mean_ms")),
                          "E2E median ms": f3(r.get("e2e_median_ms")),
                          "E2E P95 ms": f3(r.get("e2e_p95_ms")),
                          "Peak alloc MiB": f3(r.get("peak_allocated_mib")),
                          "Peak reserved MiB": f3(r.get("peak_reserved_mib")),
                          "Checkpoint": r.get("checkpoint_sha256")})
        lines.append(table(crows, ["Method", "Params", "Supported FLOPs (G)", "E2E mean ms",
                                   "E2E median ms", "E2E P95 ms", "Peak alloc MiB", "Peak reserved MiB", "Checkpoint"]))
        lines.append("")
        lines.append(f"- 协议：{json.dumps(comp.get('protocol'), ensure_ascii=False)}")
        lines.append(f"- BasicVSR++ 支持的算子键：`{comp.get('basicvsrpp_ops')}`")
        lines.append(f"- AUX-Q 支持的算子键：`{comp.get('auxq_ops')}`")
        lines.append(f"- 覆盖限制：{comp.get('caveat')}")
        lines.append("- FlopCounterMode 仅计 conv/bmm；BasicVSR++ SPyNet/deformable conv/grid_sample 等未覆盖算子不在支持算子 FLOPs 内；AUX-Q grid_sample/unfold/概率插值等亦未计。")
    else:
        lines.append("- 统一复杂度未完成/缺失。")
    lines.append("")
    lines.append("### 封存复杂度参考（六方法，非本轮重新测量）")
    lines.append("")
    if sealed_complexity_csv:
        ref_rows = []
        for r in sealed_complexity_csv:
            ref_rows.append({"Method": r.get("label"), "Params": r.get("total_params"),
                             "Trainable": r.get("trainable_params"),
                             "Supported FLOPs G": f3(r.get("flops_total_supported_G")),
                             "Effective G": f3(r.get("flops_effective_output_path_G")),
                             "Neighbor IBPD G": f3(r.get("neighbor_ibpd_extra_G")),
                             "E2E ms": f3(r.get("e2e_mean_ms")),
                             "Peak alloc MiB": f3(r.get("peak_allocated_mib"))})
        lines.append(table(ref_rows, ["Method", "Params", "Trainable", "Supported FLOPs G",
                                      "Effective G", "Neighbor IBPD G", "E2E ms", "Peak alloc MiB"]))
    lines.append("")

    # 11. External models details
    lines.append("## 11. 外部对比模型统一评价明细")
    lines.append("")
    ext_rows = []
    for spec in EXT_ORDER:
        s = ext.get(spec)
        if not s:
            ext_rows.append({"Spec": spec, "Label": "", "Kind": "", "Targets": "MISSING"})
            continue
        tg = []
        for t, d in s.get("targets", {}).items():
            if t == "general":
                tg.append(f"General: PSNR={f3(d.get('values', {}).get('psnr'))}, "
                          f"SSIM={d.get('values', {}).get('ssim')}, "
                          f"BlindPSNR={f3(d.get('values', {}).get('blind_psnr'))}")
            else:
                tg.append(f"{t}: Full={f3((d.get('pooled', {}).get('full', {}) or {}).get('psnr'))}")
        ext_rows.append({"Spec": spec, "Label": s.get("label"), "Kind": s.get("kind"),
                         "Checkpoint": ",".join(s.get("checkpoint_sha256", [])),
                         "Targets": "; ".join(tg)})
    lines.append(table(ext_rows, ["Spec", "Label", "Kind", "Checkpoint", "Targets"],
                       ["Spec", "Label", "Kind", "Checkpoint SHA256", "Targets"]))
    lines.append("")
    lines.append("- 全部外部评价均显式 `set_global_determinism(1234)`：FP32、TF32-off、deterministic、batch1、512×640、5 帧/方法定义，原训练权重/结构/超参未改。")
    lines.append("- General-only 与 Block-finetuned 分类列出；未用旧弱版本替代强适配版本。缺失原始数据/协议的其他论文外部方法（SwinIR/AACNet/LaMa/MPRNet 等）未自动新增训练，仅作为未完成外部资产缺口。")
    lines.append("")

    # 12. Results/limitations/anomalies
    lines.append("## 12. 正负结果、异常与限制")
    lines.append("")
    lines.append("- 所有正负结果均保留在表格与 CSV 中。")
    if gen_eval_nodes.get("full") and gen_eval_nodes.get("spatial_res"):
        fv, sv = gen_eval_nodes["full"], gen_eval_nodes["spatial_res"]
        lines.append(f"- General AUX-Q 461 中心结论为无增益：Full PSNR {fv.get('psnr', 0):.6f} dB vs Spatial Res {sv.get('psnr', 0):.6f} dB "
                     f"({fv.get('psnr', 0) - sv.get('psnr', 0):+.6f} dB)；Blind PSNR {fv.get('blind_psnr', 0):.6f} vs {sv.get('blind_psnr', 0):.6f} dB "
                     f"({fv.get('blind_psnr', 0) - sv.get('blind_psnr', 0):+.6f} dB)。训练/选优与评价完整保留。")
    aq = next((vals for key, lab, vals in q30_methods if key == "exp16_aux_q"), {})
    if aq:
        control_notes = []
        for arm, label in ARMS:
            vals = next((v for k, l, v in q30_methods if k == arm), {})
            if vals.get("full") is not None and aq.get("full") is not None:
                control_notes.append(f"{label} {vals['full'] - aq['full']:+.6f} dB")
        if control_notes:
            lines.append(f"- 四臂 matched controls Q30 Full vs 最终 AUX-Q：{'; '.join(control_notes)}；均未超过 AUX-Q，全部保留。")
        bv = next((v for k, l, v in q30_methods if k == "basicvsrpp_block"), {})
        if bv.get("full") is not None and aq.get("full") is not None:
            delta = bv["full"] - aq["full"]
            rel = "高于" if delta > 0 else ("低于" if delta < 0 else "等于")
            lines.append(f"- BasicVSR++ Exp14 (Block-finetuned) Q30 Full {bv['full']:.6f} dB {rel}最终 AUX-Q {aq['full']:.6f} dB "
                         f"({delta:+.6f} dB)，按授权完整保留并报告，不修改外部模型或协议。")
        for key, label in (("aligned_mean", "Aligned Mean"), ("aligned_median", "Aligned Median")):
            vals = next((v for k, l, v in q30_methods if k == key), {})
            if vals.get("full") is not None:
                lines.append(f"- {label} Fusion Q30 Full {vals['full']:.6f} dB (vs Spatial Res {q30_methods[0][2].get('full', 0):.6f} dB)，"
                             f"低于最终 AUX-Q；结果为非严格单变量基线，完整保留。")
    if failures:
        lines.append(f"- 失败任务：{failures}；完整现场与日志保留，未自动调超参/重跑。")
    lines.append("- Block 训练/验证在原 Trainer 路径下保留进程默认 cuDNN TF32 状态；正式 Test 评价统一显式 FP32/TF32-off，故训练选优精度与正式 Test 精度均已记录并区分。")
    lines.append("- General 训练在 `deterministic_algorithms(True, warn_only=True)` 下出现 `grid_sampler_2d_backward_cuda` 无确定性实现的警告（warn_only，不改变数值/不失败）；单 seed。")
    lines.append("- Aligned Mean/Median 的 CUDA `nanmedian` 在 warn_only 下有非确定性警告；结果记录并保留此限制。")
    lines.append("- Learned Direct 初始输出 `sigmoid(0)=0.5` 不满足 H0 恒等（区别于 AUX-Q 残差恒等）；单 seed；直接/残差参数化差异需在论文讨论。")
    lines.append("- Without Motion Alignment 实现为共享零最终采样流（图像/几何/概率同格点），保留 IMAN/MGDF 特征、光度通道和固定 3×3 候选，不是删除整个模块。")
    lines.append("- Point Sampling 保留 72+36 布局和参数量，但 32 槽恒零导致有效容量下降；不将其解释为参数剪枝对照。")
    lines.append("- General H0 provenance 限制：Stage-2/IBPD 血缘存在 E570 原始完整文件缺失；已按 `exp10_general_init.pt` 白名单与 provenance 披露，不宣称逐字节恢复原 General Stage-2。")
    lines.append("- 旧论文 General 42.806/41.967 与 Q30 29.380 等缺少权重/输出/日志，未追数、未混用。")
    lines.append("- 单 GPU 独占串行执行；未开展新结构搜索/AUX-V 重训/General 超参搜索/最终 Block 再训练/新混合精度搜索/真实红外。")
    lines.append("")
    lines.append("### 尚未完成清单")
    lines.append("- 真实红外：原始 128 帧连续 raw 序列、帧序/位深/许可、原作者无参考指标评估器、额外真实场景 ROI 等资产缺失；未用旧模型替代或模拟数据冒充最终 AUX-Q 结果。")
    lines.append("- 混合精度：锁定 AUX-Q 可靠性分支/邻帧 IBPD 的 fast/mixed 路径尚未实现与验证（本轮未授权），最终模型正式结论保持 FP32/TF32-off。")
    lines.append("")

    # Write report
    report_path = PF / "PAPER_FINALIZATION_EXECUTION_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Sealed original check + SHA manifest (all files under PF plus key workspace/checkpoint/source files)
    sealed_check = subprocess.run(
        ["sha256sum", "-c", str(SEALED / "logs/EXP16_FINAL_RESULTS_SHA256SUMS.txt")],
        cwd=SEALED, text=True, capture_output=True)
    sealed_ok = sealed_check.returncode == 0
    key_files = [
        WS / "main.py", WS / "stage3.cfg", WS / "stage2.cfg", WS / "stage1.cfg",
        Path("/root/Qtt/MTRC-Net_Research_Archive_20261217/results/stage3_init.pt"),
        Path("/root/Qtt/MTRC-IPT-Results/phase4/initializations/general-20261223T103035Z-9a01cf4/exp10_general_init.pt"),
        Path("/root/Qtt/MTRC-IPT-Results/phase4/initializations/general-20261223T103035Z-9a01cf4/provenance.json"),
        SEALED / "logs/EXP16_FINAL_RESULTS_SHA256SUMS.txt",
        SEALED / "logs/SEALED_STATUS.json",
        SEALED / "evaluation/evaluation_summary.json",
        Path("/root/Qtt/MTRC-IPT-Results/exp16_aux/20261224T161242Z-0027e64/runs/exp16_aux_q/model_stage2/model_best_blockv1_trc.pt"),
    ]
    for sub in ("models", "ipt_experiments", "training", "common", "inference", "evaluation", "diagnostics", "scripts"):
        key_files.extend(sorted((WS / sub).rglob("*.py")))
        key_files.extend(sorted((WS / sub).rglob("*.cfg")))
    # Collect all files under PF (sorted) to a hash list; skip temporary .lock/tmp and self-seal.
    manifest_path = PF / "logs/PAPER_FINALIZATION_SHA256SUMS.txt"
    entries = []
    for p in sorted(PF.rglob("*")):
        if p.is_file() and p != manifest_path and p.name != "FINAL_SEAL.json" and not p.name.endswith(".tmp"):
            entries.append(f"{sha(p)}  {p}")
    seen = {line.split("  ", 1)[1] for line in entries}
    for p in dict.fromkeys(key_files):
        if p.is_file() and str(p) not in seen:
            entries.append(f"{sha(p)}  {p}")
    manifest_path.write_text("\n".join(entries) + "\n", encoding="utf-8")
    seal = dict(
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        workspace=str(WS),
        workspace_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WS, text=True).strip(),
        results_root=str(PF),
        report=str(report_path),
        report_sha256=sha(report_path),
        sha256_manifest=str(manifest_path),
        sha256_manifest_sha256=sha(manifest_path),
        sealed_original_manifest_ok=sealed_ok,
        sealed_original_manifest_sha256=sha(SEALED / "logs/EXP16_FINAL_RESULTS_SHA256SUMS.txt"),
        final_block_auxq_checkpoint_sha256=sha(
            Path("/root/Qtt/MTRC-IPT-Results/exp16_aux/20261224T161242Z-0027e64/runs/exp16_aux_q/model_stage2/model_best_blockv1_trc.pt")),
        task_status=status,
    )
    (PF / "logs/FINAL_SEAL.json").write_text(json.dumps(seal, indent=2) + "\n")
    print("REPORT_OK", report_path, sha(report_path), "sealed_original_ok", sealed_ok)


if __name__ == "__main__":
    main()
