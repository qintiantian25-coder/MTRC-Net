#!/usr/bin/env python3
"""Generate MIXED_PRECISION_AUX_Q_FINAL_REPORT.md, artifact manifest, SHA256SUMS and FINAL_SEAL.json."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

ROOT = Path("/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z")
WS = Path("/root/Qtt/MTRC-IPT-PaperFinalization-20261226")
PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
SEALED = Path("/root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64")
ORIG_EXPORT = Path("/root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02")
NEW_EXPORT = Path("/root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE")
REGIONS = ("full", "blind", "interior", "depth_2_4", "depth_4_6", "depth_ge6", "boundary", "non_blind")
REGION_LABELS = {"full": "Full", "blind": "Blind", "interior": "Interior", "depth_2_4": "Depth 2-4",
                 "depth_4_6": "Depth 4-6", "depth_ge6": "Depth >=6", "boundary": "Boundary", "non_blind": "Non-blind"}
POLICIES = ("original_fp32", "FP32_FAST", "C1_FP16_TRUNK", "C2_BF16_TRUNK", "C3_BF16_TRUNK_NBRFEAT")
MIXED = ("C1_FP16_TRUNK", "C2_BF16_TRUNK", "C3_BF16_TRUNK_NBRFEAT")
ORIG_MANIFEST_SHA = "2bcdd6dde96c3bdbc46e3957a3ccdbee1c30a6ad1ef962226f80d04aef3e5fd2"
SEALED_MANIFEST_SHA = "55f8f485f63e27c73b6334a74e8ab3e9a38395d1712d539498164e023fe9b5e1"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def f(v, d=6):
    if v is None or v == "":
        return ""
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, int):
        return str(v)
    try:
        x = float(v)
    except Exception:
        return str(v)
    if math.isnan(x):
        return "nan"
    return f"{x:.{d}f}"


def esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(esc(x) for x in r) + " |")
    return "\n".join(out)


def main():
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary = jload(ROOT / "validation/validation_summary.json")
    pooled_rows = list(csv.DictReader(open(ROOT / "validation/validation_pooled_metrics.csv", encoding="utf-8")))
    eq = jload(ROOT / "validation/FP32_FAST_EQUIVALENCE.json")
    lock = jload(ROOT / "POLICY_LOCK.json")
    smoke = jload(ROOT / "smoke/smoke_summary.json")
    audit = jload(ROOT / "fp32_fast_audit/dependency_audit.json")
    test_status = jload(ROOT / "TEST_STATUS.json")
    integrity = jload(ROOT / "INTEGRITY_AND_COVERAGE.json") if (ROOT / "INTEGRITY_AND_COVERAGE.json").is_file() else None
    test_sum = jload(test_status["test_summary"])
    csum_path = ROOT / "complexity/complexity_unified.json"
    csum = jload(csum_path)
    exp_seal = jload(NEW_EXPORT / "SEAL.json") if (NEW_EXPORT / "SEAL.json").is_file() else None
    crash = summary.get("crash_resume", {})
    incident = ROOT / "crash_incident"
    seam = jload(incident / "SEAM_CHECK.json") if (incident / "SEAM_CHECK.json").is_file() else None
    # Copy independent scripts into ROOT/scripts before hashing/report.
    scripts_dir = ROOT / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    pkg_dir = WS / "auxq_mixed_precision"
    eval_dir = WS / "auxq_mp_eval"
    copied = []
    for src in sorted(pkg_dir.glob("*.py")) + sorted(eval_dir.glob("*.py")):
        if src.name == "__pycache__":
            continue
        dst = scripts_dir / (("auxq_mixed_precision__" if src.parent == pkg_dir else "auxq_mp_eval__") + src.name)
        shutil.copy2(src, dst)
        copied.append((src, dst))
    for extra in ("/tmp/run_auxq_validation_resume.sh", "/tmp/run_auxq_validation.sh", "/tmp/run_auxq_test.sh", "/tmp/run_auxq_complexity.sh"):
        p = Path(extra)
        if p.is_file():
            dst = scripts_dir / ("runner_" + p.name.lstrip("/").replace("/", "_"))
            shutil.copy2(p, dst)
            copied.append((p, dst))
    # Ensure validation summary code hashes match current package files (copy not modifying package).
    for rel, h in lock["implementation_files_sha256"].items():
        if sha256(pkg_dir / rel) != h:
            raise ValueError(f"Implementation changed after lock: {rel}")
    # ---------- Build report ----------
    L = []
    L.append("# MTRC-IPT V0.2 混合精度推理最终报告（MIXED_PRECISION_AUX_Q_FINAL_REPORT）")
    L.append("")
    L.append(f"- 生成时间（UTC）：{now}")
    L.append(f"- 结果根目录：`{ROOT}`")
    L.append(f"- 工作区：`{WS}`")
    L.append(f"- 锁定的最终模型：Block AUX-Q E10 checkpoint SHA256 `{lock['checkpoint_sha256']}`")
    L.append(f"- 配置 `inference.cfg` SHA256 `{lock['inference_cfg_sha256']}`；参数量 9,958,678（trainable 3,546,187；head 35,905；aux_proj 10,368），权重/缓冲全程 FP32")
    L.append(f"- 策略锁：`{ROOT / 'POLICY_LOCK.json'}` SHA256 `{sha256(ROOT / 'POLICY_LOCK.json')}`；锁定策略 `{lock['selected_policy']}`")
    L.append(f"- 验证数据：316 Block-v1 验证中心，manifest SHA256 `{lock['validation_manifest_sha256']}`")
    L.append(f"- 正式 Test：Q30 461 中心（canonical manifest SHA256 `{test_sum['reference_sources']['canonical_q30_manifest_sha256']}`，digest `{test_sum['reference_sources']['canonical_q30_manifest_digest']}`），仅运行锁定策略一次")
    L.append("")
    L.append("## 执行摘要")
    L.append("")
    L.append(f"- FP32-FAST 源依赖 CPU 审计：`all_checks_passed={audit['all_checks_passed']}`；固定 2 中心 smoke 逐位等价：通过；316 验证中心等价门禁：`{eq['passed']}`（mismatch_count={eq['checks']['mismatch_count']}）。")
    L.append(f"- 三个预注册混合候选验证门禁：C1_FP16_TRUNK={summary['mixed_gates']['C1_FP16_TRUNK']['passed']}，C2_BF16_TRUNK={summary['mixed_gates']['C2_BF16_TRUNK']['passed']}，C3_BF16_TRUNK_NBRFEAT={summary['mixed_gates']['C3_BF16_TRUNK_NBRFEAT']['passed']}。")
    L.append(f"- 按授权规则（通过全部精度门禁的候选中按验证集统一端到端平均耗时最快；仅耗时完全相同时选峰值 allocated 更低、再按 C1→C2→C3）锁定策略：`{lock['selected_policy']}`（选择模式 `{lock['selection']['mode']}`）。")
    L.append(f"- Q30 正式 Test（锁定策略）：`test_passed={test_sum['test_passed']}`；正式论文策略：`{test_sum['official_paper_policy']}`" + (f"；回退原因：{test_sum['fallback_reason']}" if test_sum.get('fallback_reason') else "") + "。")
    # Key metrics
    tp = test_sum["test_pooled_metrics"]
    rp = test_sum["reference_pooled_metrics"]
    L.append(f"- Q30 Test Full pooled PSNR：锁定策略 {f(tp['full']['psnr'])} dB vs 封存 FP32 参考 {f(rp['full']['psnr'])} dB（差 {f(tp['full']['psnr'] - rp['full']['psnr'], 6)} dB）。")
    L.append(f"- 合并验证（316 帧，含 245 帧崩溃前保留行 + 71 帧续跑，见附录 A）：全部门禁与逐帧指标覆盖 316 中心；特征动态范围/精确直方图为续跑 71 帧范围并已显式标注。")
    L.append("")
    # Section 1
    L.append("## 1. 验证集准确率与效率（全部策略，316 中心）")
    L.append("")
    L.append("### 1.1 验证协议与门禁")
    L.append("")
    L.append(f"- 数据：316 Block-v1 验证中心（manifest SHA256 `{lock['validation_manifest_sha256']}`）；输入 512×640、5 帧窗口、batch 1、`paper_fill` 阈值 0.5；权重 FP32 存储；TF32-off / cuDNN deterministic（seed 1234）。")
    L.append("- 精度口径：Block float32 prediction×255 vs uint8 GT，float64 SSE，pooled PSNR，8 区域；SSIM 为 uint8 取整逐图 SSIM 算术平均（额外稳定门禁）。")
    L.append("- 预注册门禁：Y_Res 逐位相等；B_pred/M_b 改变像素=0；Full pooled PSNR 下降 ≤0.01 dB；其余 7 区域各下降 ≤0.05 dB；平均 SSIM 下降 ≤0.0001；最差单帧 Full PSNR 下降 ≤0.05 dB；无 NaN/Inf；确定性 smoke 最大差 ≤1e-6；全部受保护算子 dtype=float32；权重/身份不变。")
    L.append("")
    # pooled table
    by_pol = {}
    for p in POLICIES:
        d = {r["region"]: r for r in pooled_rows if r["policy"] == p}
        by_pol[p] = d
    rows = []
    for p in POLICIES:
        d = by_pol[p]
        rows.append([p] + [f(d[r]["psnr"], 5) for r in REGIONS] + [f(d["full"]["ssim_mean"], 7)])
    L.append("### 1.2 八区域 pooled PSNR 与 SSIM")
    L.append("")
    L.append(md_table(["Policy"] + [REGION_LABELS[r] for r in REGIONS] + ["SSIM mean"], rows))
    L.append("")
    L.append("### 1.3 门禁逐项结果（混合候选与 FP32-FAST）")
    L.append("")
    gate_rows = []
    for p in ("FP32_FAST",) + MIXED:
        if p == "FP32_FAST":
            g = summary["fp32_fast_equivalence"]
            gate_rows.append([p, f(g["active_yres_equal"]), f(g["active_bpred_changed_pixels"]), f(g["active_mb_changed_pixels"]),
                              "0（逐位等价）", "0", "0", "0", "0", f(g["exact_all_active_and_captured"]), f(g["passed"])])
        else:
            g = summary["mixed_gates"][p]
            reg_other = max(v for k, v in g["region_psnr_drops_db"].items() if k != "full")
            gate_rows.append([p, f(g["y_res_bitwise_equal"]), f(g["b_pred_changed_pixels"]), f(g["m_b_changed_pixels"]),
                              f(g["full_psnr_drop_db"]), f(reg_other), f(g["ssim_mean_drop"], 8),
                              f(g["worst_frame_full_psnr_drop_db"]), f(g["max_abs_output_change"]),
                              f(g["protected_dtypes_float32"]), f(g["passed"])])
    L.append(md_table(["Policy", "Y_Res 逐位相等", "B_pred 改变像素", "M_b 改变像素", "Full drop (dB)", "其余区域最大 drop (dB)", "SSIM drop", "最差单帧 drop (dB)", "max|ΔY_final|", "受保护 dtype float32", "全部通过"], gate_rows))
    L.append("")
    warn = [p for p in MIXED if summary["mixed_gates"][p].get("max_abs_output_change_warning_gt_0p10")]
    L.append(f"- `max|ΔY_final| > 0.10` 诊断警告候选：{warn if warn else '无'}（按计划仅披露，不自动通过 Test；具体最大值：" + "，".join(f"{p}={summary['mixed_gates'][p]['max_abs_output_change']:.6f}" for p in MIXED) + "）。")
    L.append("- 受保护 dtype 观测范围：续跑帧 245..315 直接观测全部受保护键为 `torch.float32`；崩溃前 245 帧未保留逐帧 dtype 记录（同一冻结代码路径与相同权重，见附录 A）。")
    L.append("")
    # efficiency table
    L.append("### 1.4 验证效率（316 帧逐帧端到端时间与显存峰值）")
    L.append("")
    eff = summary["efficiency"]
    orig_mean = eff["original_fp32"]["e2e_times"]["mean_ms"]
    rows = []
    for p in POLICIES:
        e = eff[p]
        rows.append([p, f(e["e2e_times"]["mean_ms"], 2), f(e["e2e_times"]["median_ms"], 2), f(e["e2e_times"]["p95_ms"], 2),
                     f(e["e2e_times"]["std_ms"], 2), f(orig_mean / e["e2e_times"]["mean_ms"], 4),
                     f(e["peak_allocated_mib"]["max"], 1), f(e["peak_allocated_mib"]["mean"], 1), f(e["peak_reserved_mib"]["max"], 1)])
    L.append(md_table(["Policy", "Mean (ms)", "Median (ms)", "P95 (ms)", "Std (ms)", "Speedup vs original", "Peak alloc max (MiB)", "Peak alloc mean (MiB)", "Peak reserved max (MiB)"], rows))
    L.append("")
    L.append("- 验证计时口径：输入 xg 在计时前已驻留 GPU（每帧 5 个策略共享同一 xg，H2D 不计入逐帧时间）；计时范围=完整策略前向 + `Y_final.clamp` + CPU 拷贝 + uint8 转换 + CUDA synchronize；不含评分/CSV 写入。统一复杂度基准（第 5 节）及 Q30 Test 计时包含 CPU 输入 H2D。")
    L.append("- 崩溃前 245 帧的逐帧计时/峰值行原样保留；续跑 71 帧使用相同预热（10 次）与计时口径；续跑前执行 frame 244 新进程 seam check：最大差 0.0（逐位一致）。")
    if summary.get("crash_resume"):
        L.append("- 显存峰值说明：续跑脚本为逐帧保留全部策略捕获张量以完成跨策略差分/精确性检查，续跑帧的 peak allocated 相对崩溃前同策略（original ~20.1 GiB、混合 ~12.1 GiB）偏高（合并表 original 21,968 MiB、C1 14,269 MiB）；该验证峰值不用于筛选（唯一通过候选 C1，耗时无平局），锁定后统一复杂度基准给出干净的单策略峰值（第 5 节）。")
    L.append("")
    # diagnostics subsections
    L.append("### 1.5 区域 PSNR 下降（候选相对 original FP32，pooled）")
    L.append("")
    rows = []
    for p in MIXED:
        g = summary["mixed_gates"][p]
        rows.append([p] + [f(g["region_psnr_drops_db"][r], 5) for r in REGIONS])
    L.append(md_table(["Policy"] + [REGION_LABELS[r] for r in REGIONS], rows))
    L.append("")
    L.append("### 1.6 最差单帧与最差区域")
    L.append("")
    rows = []
    for p in MIXED:
        w = summary["worst_frames"][p]
        wf = w["full_drop"]
        worst_reg = max(((r, w["region_drop"][r]) for r in REGIONS if r != "full"), key=lambda x: x[1]["drop_db"])
        rname, rv = worst_reg
        rows.append([p, f(wf["drop_db"], 5), f"{wf['frame']} ({f(wf['ref_psnr'], 4)}→{f(wf['cand_psnr'], 4)})",
                     f"{REGION_LABELS[rname]} {f(rv['drop_db'], 5)} dB @ {rv['frame']}",
                     f"{w['max_output_diff']['max_abs_diff']:.6f} @ {w['max_output_diff']['frame']}",
                     f"{w['max_d_v_q_diff']['max_abs_diff']:.6f} ({w['max_d_v_q_diff']['key']}) @ {w['max_d_v_q_diff']['frame']}"])
    L.append(md_table(["Policy", "最差单帧 Full drop (dB)", "帧 (ref→cand PSNR)", "最差区域 drop", "max|ΔY_final|", "max|Δ(D,V,Q)|"], rows))
    L.append("")
    L.append("### 1.7 输出差异分布")
    L.append("")
    L.append("**(a) 续跑帧（245..315，71 帧）精确直方图（Y_final 与 Δ_T）**：")
    L.append("")
    bins = None
    rows = []
    for p in MIXED:
        h = summary["output_diff_histogram"][p]
        bins = h["bin_edges"]
        rows.append([p] + [f(x, 6) if x is not None else "" for x in h["fractions"]] + [f(h["mean_abs"], 8), f(h["rms"], 8), f(h["max_abs"], 6)])
    L.append(md_table(["Policy"] + [f"[{bins[i]},{bins[i+1]})" for i in range(len(bins)-1)] + ["mean_abs", "rms", "max_abs"], rows))
    L.append("")
    L.append("**(b) 全部 316 帧逐帧输出差异分布（来自逐帧 CSV/new rows；mean/RMS/max 的逐帧分位数）**：")
    L.append("")
    pf = summary.get("output_diff_per_frame_distribution", {})
    rows = []
    for p in MIXED:
        d = pf.get(p, {})
        def q(dd):
            return f"{f(dd.get('frame_mean_abs_diff',{}).get('mean'))}/{f(dd.get('frame_mean_abs_diff',{}).get('median'))}/{f(dd.get('frame_mean_abs_diff',{}).get('p95'))}/{f(dd.get('frame_mean_abs_diff',{}).get('max'))}" if dd else ""
        rows.append([p, "/".join(f(v, 8) for v in [d["frame_mean_abs_diff"]["mean"], d["frame_mean_abs_diff"]["median"], d["frame_mean_abs_diff"]["p95"], d["frame_mean_abs_diff"]["max"]]),
                     "/".join(f(v, 8) for v in [d["frame_rms_diff"]["mean"], d["frame_rms_diff"]["median"], d["frame_rms_diff"]["p95"], d["frame_rms_diff"]["max"]]),
                     "/".join(f(v, 8) for v in [d["frame_max_abs_diff"]["mean"], d["frame_max_abs_diff"]["median"], d["frame_max_abs_diff"]["p95"], d["frame_max_abs_diff"]["max"]])])
    L.append(md_table(["Policy", "逐帧 mean_abs (mean/median/P95/max)", "逐帧 rms (mean/median/P95/max)", "逐帧 max_abs (mean/median/P95/max)"], rows))
    L.append("")
    L.append("说明：exact bin histograms 仅续跑 71 帧可得（崩溃前 245 帧的逐帧数值已在 CSV 中但像素级直方图计数未落盘）；全部 316 帧的逐帧 mean/RMS/max 分布完整可得。")
    L.append("")
    L.append("### 1.8 邻居 IBPD 概率差异与 D/V/Q 数值变化（全 316 帧）")
    L.append("")
    rows = []
    for p in ("FP32_FAST",) + MIXED:
        ds = summary["diff_stats"].get(p, {})
        for key in ("neighbor_probs", "center_prob", "D", "V", "Q", "out_Y_final", "out_delta_T", "out_Y_Res"):
            d = ds.get(key)
            if d is None:
                rows.append([p, key, "缺失", "", "", "", "", ""])
                continue
            rows.append([p, key, f(d.get("max_abs_diff"), 8), f(d.get("mean_abs_diff"), 8), f(d.get("rms_diff"), 8),
                         f(d.get("rel_l2_max"), 8), f"{d.get('frames_nonzero')}/{d.get('frames')}", f(d.get("equal_all"))])
    L.append(md_table(["Policy", "Key", "Max abs diff", "Mean abs diff", "RMS diff", "Max rel L2", "非零帧/总帧", "equal_all"], rows))
    L.append("")
    L.append("说明：D/V/Q/neighbor_probs/out_Y_final 的 mean/RMS/rel-L2 覆盖全 316 帧（部分帧由保存的逐帧 CSV 重放，见附录 A）；center_prob/fx/delta_scale/warped_X/trc_candidate/head_out/aux_input 在崩溃前 CSV 仅保存 max diff，故其 max/frames/equal 覆盖 316 帧、mean/RMS 为续跑 71 帧范围；`out_blind_detect/out_res` 的聚合仅续跑 71 帧（二进制掩膜由 B_pred/M_b 全 316 帧零改变覆盖）。")
    L.append("")
    L.append("### 1.9 候选特征动态范围（续跑帧 245..315，71 帧；原始值统计）")
    L.append("")
    L.append("说明：崩溃前 245 帧的 raw 特征张量未落盘（内存中统计量随宿主 BSOD 丢失），下表动态范围来自续跑 71 帧的完整 Capture；全 316 帧的逐帧差异统计见 1.8。")
    L.append("")
    fs_scope = summary.get("feature_stats_scope", {})
    for p in MIXED:
        fs = summary["feature_stats"][p]
        rows = []
        for key in ("D", "V", "Q", "neighbor_probs", "center_prob", "fx", "delta_scale", "warped_X",
                    "trc_candidate", "head_out", "aux_input", "out_Y_Res", "out_delta_T", "out_Y_final", "out_M_b"):
            d = fs.get(key)
            if not d:
                continue
            rows.append([key, f(d["min"], 5), f(d["max"], 5), f(d["abs_max"], 5), f(d["rms"], 5),
                         f(d["nonzero_fraction"], 5), ",".join(d["dtypes"]), f(d["finite_all"])])
        L.append(f"**{p}**")
        L.append("")
        L.append(md_table(["Key", "min", "max", "abs_max", "RMS", "nonzero frac", "dtypes", "finite"], rows))
        L.append("")
    L.append(f"- Scope 元数据：`{json.dumps(fs_scope, ensure_ascii=False)}`")
    L.append("")
    # smoke summary
    L.append("### 1.10 固定工程 smoke（2 中心，确定性/回退检查）")
    L.append("")
    rows = []
    for p in POLICIES:
        s = smoke["policy_summary"][p]
        rows.append([p, f(s["max_fp32fast_mismatch"]), f(s["determinism_max_diff"], 9),
                     "/".join(f(x, 5) for x in s["smoke_psnr_full"]), "/".join(f(x, 5) for x in s["smoke_psnr_blind"]),
                     "/".join(f(x, 6) for x in s["smoke_ssim"])])
    L.append(md_table(["Policy", "FP32-FAST 最大失配", "确定性最大差", "smoke Full PSNR (2帧)", "smoke Blind PSNR (2帧)", "smoke SSIM (2帧)"], rows))
    L.append("")
    # Section 2
    L.append("## 2. FP32-FAST 等价性证据与实际加速")
    L.append("")
    L.append("### 2.1 CPU/源码依赖审计")
    L.append("")
    L.append(f"- `{ROOT / 'fp32_fast_audit/dependency_audit.json'}`：`all_checks_passed={audit['all_checks_passed']}`")
    for k, v in audit["checks"].items():
        passed = v.get("passed") if isinstance(v, dict) else v
        L.append(f"  - `{k}`：{passed}" + (f" — {v.get('evidence','')}" if isinstance(v, dict) and v.get("evidence") else ""))
    L.append("- 跳过的死分支（仅在 paper_fill 最终输出不使用、且原默认 FP32 路径不变）：" + "；".join(audit.get("skipped_dead_branches", [])))
    L.append("- 保留的活跃路径：" + "；".join(audit.get("preserved_active_path", [])))
    L.append("- 不删除参数/不改 checkpoint、不改 hook/cache/state 语义、原 `original_fp32` 默认路径未改动；所有候选共用同一 FP32-FAST 活跃路径。")
    L.append("")
    L.append("### 2.2 固定 smoke 与 316 验证中心逐元素等价")
    L.append("")
    L.append(f"- 固定 smoke 中心 001/3.png、002/3.png：FP32_FAST 相对 original 的 active outputs 与全部捕获键 `torch.equal`/`np.array_equal` 逐位相等；`max_fp32fast_mismatch={smoke['policy_summary']['FP32_FAST']['max_fp32fast_mismatch']}`；重复运行确定性最大差 {smoke['policy_summary']['FP32_FAST']['determinism_max_diff']}。")
    g = eq["checks"]
    L.append(f"- 316 验证中心：`exact_all_active_and_captured={g['exact_all_active_and_captured']}`，`mismatch_count={g['mismatch_count']}`，`mismatches={g['mismatches']}`；`active_yres_equal={g['active_yres_equal']}`；`active_bpred_changed_pixels={g['active_bpred_changed_pixels']}`；`active_mb_changed_pixels={g['active_mb_changed_pixels']}`；权重/身份不变 `{g['weights_and_identity_unchanged']}`。")
    L.append(f"- 校验键（续跑帧全量 `torch.equal` + 崩溃前帧全部 CSV 差异列零值）：`{', '.join(g['keys_checked'])}`")
    L.append(f"- 崩溃恢复覆盖：`{json.dumps(eq.get('crash_resume', {}), ensure_ascii=False)}`")
    L.append("- 不放松等价性：任一输出或关键表示不逐位相等即 FP32-FAST 失败；实际结果全部逐位相等。")
    L.append("")
    L.append("### 2.3 实际加速与分解（死分支消除 vs 混合精度）")
    L.append("")
    comp_rows = csum["rows"]
    cmap = {r["method"]: r for r in comp_rows}
    val_e = summary["efficiency"]
    orig_m = val_e["original_fp32"]["e2e_times"]["mean_ms"]
    fast_m = val_e["FP32_FAST"]["e2e_times"]["mean_ms"]
    L.append(f"- 验证集 316 帧（同口径、GPU 驻留输入）原始 FP32 mean {f(orig_m,2)} ms vs FP32-FAST mean {f(fast_m,2)} ms：仅死分支消除加速 {f(orig_m/fast_m,3)}×（耗时降低 {f((1-fast_m/orig_m)*100,2)}%）；验证峰值 allocated {f(val_e['original_fp32']['peak_allocated_mib']['max'],1)} → {f(val_e['FP32_FAST']['peak_allocated_mib']['max'],1)} MiB（含续跑捕获开销，非干净峰值；干净复杂度峰值见第 5 节）。")
    if "original_fp32" in cmap and "FP32_FAST" in cmap:
        co = cmap["original_fp32"]; cf = cmap["FP32_FAST"]
        L.append(f"- 统一复杂度 30 窗口（含 H2D/forward/clamp+uint8/sync）原始 FP32 mean {f(co['e2e_mean_ms'],2)} ms vs FP32-FAST mean {f(cf['e2e_mean_ms'],2)} ms：{f(co['e2e_mean_ms']/cf['e2e_mean_ms'],3)}×；峰值 allocated {f(co['peak_allocated_mib'],1)} → {f(cf['peak_allocated_mib'],1)} MiB（降低 {f((1-cf['peak_allocated_mib']/co['peak_allocated_mib'])*100,2)}%）；supported FLOPs {f(co['flops_supported_G'],2)} → {f(cf['flops_supported_G'],2)} G（仅 conv/bmm 计数，死分支消除的真实 FLOPs 降低）。")
    if lock["selected_policy"] in cmap and "FP32_FAST" in cmap:
        cm = cmap[lock["selected_policy"]]; cf = cmap["FP32_FAST"]
        L.append(f"- 锁定混合策略 `{lock['selected_policy']}` 相对 FP32-FAST（仅混合精度增量，同一活跃路径）：统一复杂度 mean {f(cf['e2e_mean_ms'],2)} → {f(cm['e2e_mean_ms'],2)} ms（{f(cf['e2e_mean_ms']/cm['e2e_mean_ms'],3)}×）；supported FLOPs 保持 {f(cm['flops_supported_G'],2)} G（混合精度不减少 conv/bmm MAC 计数）。")
    L.append("")
    # Section 3
    L.append("## 3. 最终策略选择过程")
    L.append("")
    L.append(f"- 选择模式：`{lock['selection']['mode']}`")
    L.append(f"- 通过全部精度门禁的混合候选：{lock['passing_mixed']}")
    if lock['selection'].get('validation_mean_ms') is not None:
        L.append("- 通过候选（或回退比较）的验证集统一端到端平均耗时：")
        for p, v in lock['selection']['validation_mean_ms'].items():
            L.append(f"  - `{p}`：{f(v, 3)} ms")
    L.append(f"- 平局规则：耗时完全相同→峰值 allocated 更低→预注册顺序 C1→C2→C3；`tie_resolution={lock['selection'].get('tie_resolution')}`；锁定 `{lock['selected_policy']}`。")
    L.append("- 仅使用验证集 316 结果选择；未使用 Q30 Test PSNR 或 Test 时间；未新增精度组合、未修改容差。")
    L.append(f"- 锁定实现文件 SHA256：`{json.dumps(lock['implementation_files_sha256'], ensure_ascii=False)}`")
    L.append(f"- 策略锁与验证结果哈希：validation_summary `{lock['validation_summary_sha256']}`；per-frame `{lock['validation_per_frame_sha256']}`；pooled `{lock['validation_pooled_sha256']}`；smoke `{lock['smoke_summary_sha256']}`；audit `{lock['audit_sha256']}`。")
    L.append("")
    # Section 4
    L.append("## 4. Q30 461 中心正式评价（锁定策略单次）")
    L.append("")
    L.append(f"- 锁定策略：`{test_sum['locked_policy']}`；输出目录：`{test_sum['output_dir']}`；source.json SHA256 `{sha256(Path(test_sum['output_dir']) / 'source.json')}`；test_summary.json SHA256 `{sha256(Path(test_status['test_summary']))}`。")
    L.append(f"- 参考：封存 FP32 Q30 float 预测（source.json SHA256 `{test_sum['reference_sources']['sealed_source_sha256']}`；prediction_hashes SHA256 `{test_sum['reference_sources']['sealed_prediction_hashes_sha256']}`）；封存 evaluation_summary SHA256 `{test_sum['reference_sources']['sealed_evaluation_summary_sha256']}`；封存 pooled 指标交叉校验最大差 `{f(test_sum['reference_pooled_max_abs_diff'], 12)}` dB。")
    L.append(f"- 同步端到端逐帧计时（含 H2D→forward→clamp→CPU→uint8→sync；不含磁盘/评分）：mean {f(test_sum['timings_ms']['mean'],2)} ms，median {f(test_sum['timings_ms']['median'],2)} ms，P95 {f(test_sum['timings_ms']['p95'],2)} ms；峰值 allocated {f(test_sum['peak_allocated_mib']['max'],1)} MiB，reserved {f(test_sum['peak_reserved_mib']['max'],1)} MiB；GPU 时间 {f(test_sum['gpu_seconds'],1)} s；调用 461 窗口前向。")
    L.append("")
    L.append("### 4.1 Q30 八区域 pooled PSNR 与 SSIM（锁定策略 vs 封存 FP32 参考）")
    L.append("")
    rows = []
    for r in REGIONS:
        a = tp[r]["psnr"]; b = rp[r]["psnr"]
        rows.append([REGION_LABELS[r], f(b, 6), f(a, 6), f(b - a, 6), f(tp[r]["pixels"])])
    rows.append(["SSIM mean", f(rp["ssim_mean"], 8), f(tp["ssim_mean"], 8), f(rp["ssim_mean"] - tp["ssim_mean"], 8), ""])
    L.append(md_table(["Region", "封存 FP32 PSNR (dB)", "锁定策略 PSNR (dB)", "Drop (dB, 正=降)", "Pixels"], rows))
    L.append("")
    g = test_sum["accuracy_gates"]
    rows = [
        ["All finite / range", f(g["all_finite"]), f(g["output_range_ok"])],
        ["Full PSNR drop ≤0.01 dB", f(g["full_psnr_drop_db"], 6), f(g["full_psnr_drop_le_0p01"])],
        ["其余7区域各 drop ≤0.05 dB", json.dumps(g["region_psnr_drops_db"], ensure_ascii=False), f(g["other_region_psnr_drop_le_0p05"])],
        ["SSIM mean drop ≤0.0001", f(g["ssim_mean_drop"], 8), f(g["ssim_drop_le_0p0001"])],
        ["最差单帧 Full drop ≤0.05 dB", f(g["worst_frame_full_psnr_drop_db"], 6), f(g["worst_frame_drop_le_0p05"])],
        ["Y_Res 与封存 spatial_res 逐位相等（461 帧）", f"{g['y_res_mismatch_frames']} mismatch", f(g["y_res_bitwise_equal_archived_spatial_res_all"])],
        ["B_pred/M_b 改变像素=0", f"{g['b_pred_changed_pixels']}/{g['m_b_changed_pixels']}", f(g["b_pred_m_b_zero_change"])],
        ["权重/身份不变", f(test_sum["state"]["state_unchanged"]), f(g["weights_and_identity_unchanged"])],
        ["Test 全部精度门禁", "", f(g["accuracy_gates_passed"])],
    ]
    L.append(md_table(["Test 门禁", "实测", "通过"], rows))
    L.append("")
    L.append(f"- 精确门（适用于 original/FP32-FAST）：`{json.dumps(test_sum['exact_gate'], ensure_ascii=False)}`")
    L.append(f"- 最差单帧/最差单帧区域（注意：区域门禁按 pooled 8 区域判定，均通过；此处为最差单帧内区域下降，仅诊断记录）：`worst['full_drop']={test_sum['worst']['full_drop']}`；最差单帧区域最大 drop：`{max(((r, test_sum['worst']['region_drop'][r]) for r in REGIONS if r != 'full'), key=lambda x: x[1]['drop_db'])}`")
    L.append(f"- `test_passed={test_sum['test_passed']}`；`official_paper_policy={test_sum['official_paper_policy']}`" + (f"；`fallback_reason={test_sum['fallback_reason']}`" if test_sum.get('fallback_reason') else "") + "。")
    L.append("- 若 Test 未通过预注册门禁：照实报告，不依据 Test 修改策略或重新选优；论文正式结论采用上述 official_paper_policy（原始 FP32 或等价更快 FP32-FAST）。")
    L.append("")
    # Section 5
    L.append("## 5. 统一复杂度表（策略锁定后，30 固定 Q30 窗口）")
    L.append("")
    L.append(f"- 协议：{csum['protocol']['gpu']}；输入 {csum['protocol']['input']}；warmup {csum['protocol']['warmup']}、repeat {csum['protocol']['repeat']}（每配置 {csum['protocol']['warmup'] + csum['protocol']['measure']*csum['protocol']['repeat']} 次窗口前向：预热 {csum['protocol']['warmup']} + 计时 {csum['protocol']['measure']}×{csum['protocol']['repeat']}）；{csum['protocol']['timing_scope']}；精度：{csum['protocol']['precision']}。")
    L.append(f"- 策略锁 SHA256 `{csum['policy_lock_sha256']}`；验证 summary SHA256 `{csum['validation_summary_sha256']}`；基准仅报告，不反馈策略选择。")
    L.append("")
    cmap = {r["method"]: r for r in csum["rows"]}
    orig_c = cmap.get("original_fp32")
    rows = []
    for r in csum["rows"]:
        speed = f(orig_c["e2e_mean_ms"] / r["e2e_mean_ms"], 4) if orig_c else ""
        memred = f((1 - r["peak_allocated_mib"] / orig_c["peak_allocated_mib"]) * 100, 2) if orig_c else ""
        rows.append([label_for_complexity(r["method"]), r["role"], r.get("policy") or "",
                     f(r["total_params"]), f(r["flops_supported_G"], 2), f(r["e2e_mean_ms"], 3), f(r["e2e_median_ms"], 3),
                     f(r["e2e_p95_ms"], 3), f(r["peak_allocated_mib"], 1), f(r["peak_reserved_mib"], 1),
                     speed, memred + ("" if memred == "" else "%"),
                     f(r.get("consistency_max_abs_diff"), 6), f(r.get("consistency_bitwise_equal"))])
    L.append(md_table(["Method", "Role", "Policy", "Params", "Supported FLOPs (G)", "E2E mean (ms)", "Median (ms)", "P95 (ms)",
                       "Peak alloc (MiB)", "Peak reserved (MiB)", "Speedup vs FP32", "Alloc reduction vs FP32", "一致性 max|Δ| vs formal", "一致性逐位"], rows))
    L.append("")
    L.append("- 口径说明：Supported FLOPs 来自 `torch.utils.flop_counter.FlopCounterMode`（2 FLOPs/MAC，仅 conv/bmm）；grid_sample/unfold/概率插值/归一化/逐元素算子以及 BasicVSR++ SPyNet/deformable 等未覆盖算子不计入，不能当作完整理论计算量。FP32-FAST 的 conv/bmm 计数低于 original FP32（死分支消除所致）；混合策略与 FP32-FAST 的活跃 conv/bmm 计数相同（精度降低不减少 MAC 数）。")
    L.append(f"- 测量调用：{csum['call_counts']['configs']} 配置 × (warmup {csum['call_counts']['warmup_calls_per_config']} + timed {csum['call_counts']['timed_calls_per_config']}) = {csum['call_counts']['total_window_forwards']} 窗口前向；另每配置 1 次一致性窗口 + 1 次 FLOPs 窗口（诊断，共 {2*csum['call_counts']['configs']} 次，其中 BasicVSR++ FLOPs 诊断因输入形状检查失败，由补充单窗口测量修正）；基准进程 GPU 时间 {f(csum['gpu_seconds'],1)} s" + (f" + FLOPs 补充 {f(csum.get('flops_supplement',{}).get('gpu_seconds'),1)} s" if csum.get('flops_supplement') else "") + "。")
    if csum.get("flops_supplement"):
        fs = csum["flops_supplement"]
        L.append(f"- BasicVSR++ Exp14 supported FLOPs 补充测量：`{fs['path']}` SHA256 `{fs['sha256']}`（原 `exp14_basicvsrpp_block.json` 的 timing/consistency 有效且未改动，仅 FLOPs 字段因脚本输入形状 bug 报错；补充同输入同模型 FlopCounterMode 单窗口测量得 {f(cmap['exp14_basicvsrpp_block']['flops_supported_G'],2)} G，与封存参考 1401.3648 G 一致）。")
    L.append(f"- 原始测量 JSON/CSV：`{ROOT / 'complexity/complexity_unified.json'}` SHA256 `{sha256(csum_path)}`；`{ROOT / 'complexity/complexity_unified.csv'}`；各配置测量与 raw timing 见该目录。")
    if exp_seal:
        L.append(f"- 独立论文复杂度导出版本：`{NEW_EXPORT}`，SEAL SHA256 `{sha256(NEW_EXPORT / 'SEAL.json')}`，manifest SHA256 `{exp_seal['manifest_sha256']}`（{exp_seal['manifest_entries']} entries）；原 `PAPER_RESULTS_V02` manifest SHA256 `{ORIG_MANIFEST_SHA}` 已验证未改动。")
    L.append("")
    L.append("### 5.1 三角色对照：Original FP32 / FP32-FAST / 锁定 C1（恢复精度、推理耗时、显存）")
    L.append("")
    role_rows = []
    # Original FP32 from sealed reference (Test) + validation original + complexity
    val_full = {p: summary["pooled_metrics"][p]["full"]["psnr"] for p in POLICIES}
    val_ssim = {p: summary["pooled_metrics"][p]["ssim_mean"] for p in POLICIES}
    c_orig = cmap.get("original_fp32"); c_fast = cmap.get("FP32_FAST"); c_sel = cmap.get(lock["selected_policy"])
    role_rows.append(["Original FP32（封存参考）",
                      f"验证 Full {f(val_full['original_fp32'],6)} dB / SSIM {f(val_ssim['original_fp32'],7)}；Q30 Test 参考 Full {f(rp['full']['psnr'],6)} dB（封存 FP32 预测）",
                      f"验证 mean {f(eff['original_fp32']['e2e_times']['mean_ms'],2)} ms；复杂度 mean {f(c_orig['e2e_mean_ms'],3) if c_orig else '—'} ms",
                      f"验证峰值 {f(eff['original_fp32']['peak_allocated_mib']['max'],1)} MiB（含续跑捕获开销）；复杂度峰值 {f(c_orig['peak_allocated_mib'],1) if c_orig else '—'} MiB / reserved {f(c_orig['peak_reserved_mib'],1) if c_orig else '—'} MiB"])
    if c_fast:
        fast_test_note = "未单独重跑 Q30 Test（按授权仅锁定策略单次 Test；验证集 316 中心逐位等价于 Original FP32，复杂度首窗预测与封存 FP32 逐位一致）"
        role_rows.append(["FP32-FAST（精确死分支消除）",
                          f"验证逐位等价 Original（mismatch={summary['fp32_fast_equivalence']['mismatch_count']}）；验证 Full {f(val_full['FP32_FAST'],6)} dB / SSIM {f(val_ssim['FP32_FAST'],7)}；{fast_test_note}",
                          f"验证 mean {f(eff['FP32_FAST']['e2e_times']['mean_ms'],2)} ms；复杂度 mean {f(c_fast['e2e_mean_ms'],3)} ms",
                          f"验证峰值 {f(eff['FP32_FAST']['peak_allocated_mib']['max'],1)} MiB（含续跑捕获开销）；复杂度峰值 {f(c_fast['peak_allocated_mib'],1)} MiB / reserved {f(c_fast['peak_reserved_mib'],1)} MiB"])
    if c_sel:
        sel = lock["selected_policy"]
        role_rows.append([f"锁定混合 {sel}",
                          f"验证 Full {f(val_full[sel],6)} dB / SSIM {f(val_ssim[sel],7)}（相对 Original Full drop {f(summary['mixed_gates'][sel]['full_psnr_drop_db'],6)} dB）；Q30 Test Full {f(tp['full']['psnr'],6)} dB / SSIM {f(tp['ssim_mean'],7)}（相对封存参考 drop {f(rp['full']['psnr']-tp['full']['psnr'],6)} dB，Test passed={test_sum['test_passed']}）",
                          f"验证 mean {f(eff[sel]['e2e_times']['mean_ms'],2)} ms；复杂度 mean {f(c_sel['e2e_mean_ms'],3)} ms",
                          f"验证峰值 {f(eff[sel]['peak_allocated_mib']['max'],1)} MiB（含续跑捕获开销）；复杂度峰值 {f(c_sel['peak_allocated_mib'],1)} MiB / reserved {f(c_sel['peak_reserved_mib'],1)} MiB"])
    L.append(md_table(["配置", "恢复精度（验证 316 / Q30 Test）", "推理耗时", "显存峰值"], role_rows))
    L.append("")
    L.append(f"- 死分支消除贡献（Original FP32 → FP32-FAST，纯 FP32）：验证 mean {f(orig_m,2)} → {f(fast_m,2)} ms（{f(orig_m/fast_m,3)}×，耗时降 {f((1-fast_m/orig_m)*100,2)}%）；复杂度 {f(c_orig['e2e_mean_ms'],2) if c_orig else '—'} → {f(c_fast['e2e_mean_ms'],2) if c_fast else '—'} ms（{f(c_orig['e2e_mean_ms']/c_fast['e2e_mean_ms'],3) if c_orig and c_fast else '—'}×）；supported FLOPs {f(c_orig['flops_supported_G'],2) if c_orig else '—'} → {f(c_fast['flops_supported_G'],2) if c_fast else '—'} G；复杂度峰值 allocated {f(c_orig['peak_allocated_mib'],1) if c_orig else '—'} → {f(c_fast['peak_allocated_mib'],1) if c_fast else '—'} MiB（降 {f((1-c_fast['peak_allocated_mib']/c_orig['peak_allocated_mib'])*100,2) if c_orig and c_fast else '—'}%）。")
    if c_fast and c_sel:
        L.append(f"- 混合精度增量贡献（FP32-FAST → 锁定 {lock['selected_policy']}，同一活跃路径仅 autocast 范围）：验证 mean {f(fast_m,2)} → {f(eff[lock['selected_policy']]['e2e_times']['mean_ms'],2)} ms（{f(fast_m/eff[lock['selected_policy']]['e2e_times']['mean_ms'],3)}×，额外耗时降 {f((1-eff[lock['selected_policy']]['e2e_times']['mean_ms']/fast_m)*100,2)}%）；复杂度 {f(c_fast['e2e_mean_ms'],2)} → {f(c_sel['e2e_mean_ms'],2)} ms（{f(c_fast['e2e_mean_ms']/c_sel['e2e_mean_ms'],3)}×）；峰值 allocated {f(c_fast['peak_allocated_mib'],1)} → {f(c_sel['peak_allocated_mib'],1)} MiB（降 {f((1-c_sel['peak_allocated_mib']/c_fast['peak_allocated_mib'])*100,2)}%）；supported FLOPs 不变 {f(c_sel['flops_supported_G'],2)} G。")
        L.append(f"- 总计（Original FP32 → 锁定 {lock['selected_policy']}）：验证 mean {f(orig_m,2)} → {f(eff[lock['selected_policy']]['e2e_times']['mean_ms'],2)} ms（{f(orig_m/eff[lock['selected_policy']]['e2e_times']['mean_ms'],3)}×）；复杂度 {f(c_orig['e2e_mean_ms'],2) if c_orig else '—'} → {f(c_sel['e2e_mean_ms'],2)} ms（{f(c_orig['e2e_mean_ms']/c_sel['e2e_mean_ms'],3) if c_orig else '—'}×）；复杂度峰值 allocated 降 {f((1-c_sel['peak_allocated_mib']/c_orig['peak_allocated_mib'])*100,2) if c_orig else '—'}%。")
    L.append("")
    # Section 6
    L.append("## 6. 失败候选与原因")
    L.append("")
    failed = [p for p in MIXED if not summary["mixed_gates"][p]["passed"]]
    if not failed:
        L.append("- 三个混合候选均通过全部精度门禁；无失败候选。")
    for p in failed:
        g = summary["mixed_gates"][p]
        L.append(f"### {p}")
        L.append("")
        failed_items = []
        if not g["all_finite"]:
            failed_items.append(("all_finite", g["all_finite"], True))
        if not g["y_res_bitwise_equal"]:
            failed_items.append(("y_res_bitwise_equal", g["y_res_bitwise_equal"], True))
        if not g["b_pred_m_b_zero_change"]:
            failed_items.append(("b_pred/m_b changed pixels", (g["b_pred_changed_pixels"], g["m_b_changed_pixels"]), 0))
        if not g["full_psnr_drop_le_0p01"]:
            failed_items.append(("full_psnr_drop_db ≤0.01", g["full_psnr_drop_db"], ">0.01"))
        if not g["other_region_psnr_drop_le_0p05"]:
            bad = {r: v for r, v in g["region_psnr_drops_db"].items() if r != "full" and v > 0.05}
            failed_items.append(("other_region_psnr_drop ≤0.05", bad, ">0.05"))
        if not g["ssim_drop_le_0p0001"]:
            failed_items.append(("ssim_mean_drop ≤0.0001", g["ssim_mean_drop"], ">0.0001"))
        if not g["worst_frame_drop_le_0p05"]:
            failed_items.append(("worst_frame_full_psnr_drop_db ≤0.05", g["worst_frame_full_psnr_drop_db"], ">0.05 (frame " + str(summary["worst_frames"][p]["full_drop"]["frame"]) + ")"))
        if not g["deterministic_smoke_ok"]:
            failed_items.append(("deterministic_smoke_max_diff ≤1e-6", g["deterministic_smoke_max_diff"], "<=1e-6"))
        if not g["protected_dtypes_float32"]:
            failed_items.append(("protected_dtypes_float32", g["protected_dtypes_observed"], True))
        if not g["weights_and_identity_unchanged"]:
            failed_items.append(("weights_and_identity_unchanged", g["weights_and_identity_unchanged"], True))
        L.append("- 未通过项：")
        for name, val, limit in failed_items:
            L.append(f"  - `{name}`：实测 `{json.dumps(val, ensure_ascii=False)}`，限值 `{limit}`")
        L.append(f"- 关键实测：Full drop {f(g['full_psnr_drop_db'],6)} dB；最差单帧 drop {f(g['worst_frame_full_psnr_drop_db'],6)} dB @ {summary['worst_frames'][p]['full_drop']['frame']}；SSIM drop {f(g['ssim_mean_drop'],8)}；max|ΔY_final| {f(g['max_abs_output_change'],6)}；Y_Res 逐位 {g['y_res_bitwise_equal']}；掩膜改变 {g['b_pred_changed_pixels']}/{g['m_b_changed_pixels']}。")
        rows_gate = [
            ["all_finite", f(g["all_finite"]), "True"],
            ["y_res_bitwise_equal", f(g["y_res_bitwise_equal"]), "True"],
            ["b_pred_changed_pixels", f(g["b_pred_changed_pixels"]), "0"],
            ["m_b_changed_pixels", f(g["m_b_changed_pixels"]), "0"],
            ["full_psnr_drop_db", f(g["full_psnr_drop_db"], 6), "<=0.01"],
            ["other_region_psnr_drop_le_0p05", f(g["other_region_psnr_drop_le_0p05"]), "True"],
            ["region_psnr_drops_db (8 regions)", json.dumps({k: round(v, 6) for k, v in g["region_psnr_drops_db"].items()}, ensure_ascii=False), "each <=0.05 (full <=0.01)"],
            ["ssim_mean_drop", f(g["ssim_mean_drop"], 8), "<=0.0001"],
            ["worst_frame_full_psnr_drop_db", f(g["worst_frame_full_psnr_drop_db"], 6), "<=0.05"],
            ["deterministic_smoke_max_diff", f(g["deterministic_smoke_max_diff"], 9), "<=1e-6"],
            ["protected_dtypes_float32", f(g["protected_dtypes_float32"]), "True"],
            ["weights_and_identity_unchanged", f(g["weights_and_identity_unchanged"]), "True"],
            ["max_abs_output_change (warning >0.10 disclosure only)", f(g["max_abs_output_change"], 6), "diagnostic"],
            ["passed", f(g["passed"]), "True"],
        ]
        L.append("- 全部门禁逐项（未放宽任何预注册容差）：")
        L.append(md_table(["Gate", "Value", "Threshold / status"], rows_gate))
        L.append("")
        L.append(f"- 未修改候选、未放宽门禁、未据 Test 重选；失败候选保留全部验证数据与诊断。")
        L.append("")
    # Section 7
    L.append("## 7. 实际调用次数与 GPU 秒数")
    L.append("")
    sc = summary.get("call_counts", {})
    partial_csv_p = ROOT / "crash_incident/validation_partial/validation_per_frame.csv"
    partial_log_p = ROOT / "crash_incident/validation.log"
    crash_gpu_measured = float(partial_csv_p.stat().st_mtime - partial_log_p.stat().st_mtime)
    crash_gpu_upper = crash_gpu_measured + 120.0  # last CSV write 19:00:41 -> last Windows VmSwitch event 19:02:41 CST
    smoke_gpu = float(smoke.get("gpu_seconds", 0.0))
    resume_gpu = float(summary.get("gpu_seconds_this_resume_process", 0.0))
    test_gpu = float(test_sum.get("gpu_seconds", 0.0))
    comp_gpu_main = float(csum.get("gpu_seconds", 0.0))
    comp_supp = csum.get("flops_supplement", {})
    comp_gpu_supp = float(comp_supp.get("gpu_seconds", 0.0)) if comp_supp else 0.0
    comp_gpu = comp_gpu_main + comp_gpu_supp
    total_gpu = smoke_gpu + crash_gpu_upper + resume_gpu + test_gpu + comp_gpu
    smc = smoke.get("call_counts", {})
    n_configs = len(csum["rows"])
    n_aux_configs = sum(1 for r in csum["rows"] if r["method"] != "exp14_basicvsrpp_block")
    n_basic_configs = n_configs - n_aux_configs
    per_cfg_protocol = csum["call_counts"]["warmup_calls_per_config"] + csum["call_counts"]["timed_calls_per_config"]
    comp_protocol = csum["call_counts"]["total_window_forwards"]
    comp_diag = 2 * n_configs
    comp_completed_main = comp_protocol + comp_diag - 1  # 1 BasicVSR++ FLOPs diagnostic failed shape check before forward
    comp_supp_completed = 1 if comp_supp else 0
    comp_completed = comp_completed_main + comp_supp_completed
    comp_attempts = comp_completed_main + 1 + comp_supp_completed
    comp_aux = n_aux_configs * (per_cfg_protocol + 2)
    comp_basic_completed = n_basic_configs * (per_cfg_protocol + 2) - 1 + comp_supp_completed
    aux_completed = int(smc.get("window_forwards", 15)) + (1229 + 10) + (sc.get("warmup_window_forwards", 10) + sc.get("seam_check_window_forwards", 5) + sc.get("resumed_validation_window_forwards", 355)) + 461 + comp_aux
    aux_attempts = aux_completed + 1  # interrupted frame245 C3 forward attempt
    window_completed = 15 + 1239 + 370 + 461 + comp_completed
    window_attempts = window_completed + 1 + 1  # + interrupted validation attempt + failed BasicVSR++ FLOPs shape-check attempt
    L.append("**窗口前向实际调用台账（含崩溃前中断前向、warmup、seam check、重复评价与复杂度诊断调用；不重置原 3 h 预算）：**")
    L.append("")
    rows = [
        ["CPU 源码依赖审计", "0", "0", "0", "0", "0", "0"],
        ["固定工程 smoke（2 中心×5 策略 + 5 次重复确定性）", "15 completed", f(smc.get("head_calls", 15)), f(smc.get("neighbor_probability_calls", 60)), f(smc.get("center_detect_calls", 15)), f(smoke_gpu, 1), f(smoke_gpu/3600, 4)],
        ["验证崩溃前（warmup 10 + 1229 完整行 + 1 中断尝试）", "1239 completed + 1 interrupted = 1240 attempted", "1239 (+1 中断未知)", f"{4*1239} (+中断未知)", "1239 (+1 中断未知)", f"{crash_gpu_measured:.1f} (measured) / {crash_gpu_upper:.1f} (conservative)", f"{crash_gpu_upper/3600:.4f} (conservative)"],
        ["验证续跑（warmup 10 + seam 5 + frames245..315 355）", "370 completed（含 seam 5 非评价样本）", "370", f"{4*370}", "370", f(resume_gpu, 1), f(resume_gpu/3600, 4)],
        ["Q30 Test（锁定 C1 ×461）", "461 completed", "461", f"{4*461}", "461", f(test_gpu, 1), f(test_gpu/3600, 4)],
        [f"统一复杂度基准（{n_configs} 配置：BasicVSR++ {n_basic_configs} + AUX-Q {n_aux_configs}）", f"{comp_protocol} protocol + {comp_diag} diagnostics + {comp_supp_completed} FLOPs supplement = {comp_attempts} attempted / {comp_completed} completed（AUX-Q {comp_aux} completed；BasicVSR++ {comp_basic_completed} completed + 1 failed shape-check attempt）", f"AUX-Q {comp_aux}", f"AUX-Q {4*comp_aux}", f"AUX-Q {comp_aux}", f"{comp_gpu:.1f} (main {comp_gpu_main:.1f} + supplement {comp_gpu_supp:.1f})", f"{comp_gpu/3600:.4f}"],
        ["合计（实际窗口前向尝试 / GPU 墙钟）", f"{window_attempts} attempts = {window_completed} completed + 1 interrupted + 1 failed pre-forward shape-check（AUX-Q {aux_attempts} attempts = {aux_completed}+1；BasicVSR++ {comp_basic_completed} completed +1 failed）", f"AUX-Q completed {aux_completed} (+1 中断未知)", f"AUX-Q completed {4*aux_completed} (+中断未知)", f"AUX-Q completed {aux_completed} (+1 中断未知)", f"{total_gpu:.1f} s（保守累计）", f"{total_gpu/3600:.4f} h"],
    ]
    L.append(md_table(["阶段", "窗口前向调用（实际尝试/完成）", "trc_head 调用（完成）", "邻帧 IBPD 调用（完成）", "中心 IBPD 调用（完成）", "GPU 秒", "GPU 小时"], rows))
    L.append("")
    L.append(f"- 预注册/锁定口径统计（仅 316 验证中心×5 策略=1580 已完成计分窗口前向）：`{json.dumps(sc, ensure_ascii=False)}`")
    L.append(f"- 唯一计分验证样本=316 中心×5 策略=1580 次已完成前向：其中崩溃前保留 frames 0..244 的 1225 次 + 续跑 frames 245..315 的 355 次；崩溃前 frame245 已完成的前 4 策略（4 次）被丢弃并由续跑重算；seam check 重跑 frame244 的 5 次与两次 warmup（崩溃前 10 + 续跑 10）均为额外调用、不计入 316 评价样本；崩溃前 frame245 C3 前向在宿主 BSOD 时中断，按 **1 次中断窗口前向尝试** 计入台账（其内部邻帧/中心子调用精确次数因强制崩溃不可考，不计入“完成”列）。总验证相关调用 = 1580 + 4 + 5 + 20 + 1 = 1610 attempts（1609 completed）。")
    L.append(f"- 全局实际窗口前向：完成 {window_completed} 次 + 中断尝试 1 次 + BasicVSR++ FLOPs 形状检查失败尝试 1 次 = {window_attempts} attempts；其中 AUX-Q 完成 {aux_completed} 次（每次固定 1 次 trc_head、4 次邻帧 frame_probability、1 次中心 detect_net），中断尝试 1 次；BasicVSR++ 参考完成 {comp_basic_completed} 次（无 AUX-Q 分支）。复杂度补充 FLOPs 仅修正 BasicVSR++ 输入形状诊断 bug（原耗时/显存/一致性测量 JSON 不变）：`{comp_supp.get('path','')}` SHA256 `{comp_supp.get('sha256','')}`，补充 GPU 秒 {comp_gpu_supp:.1f} s。")
    L.append(f"- GPU 时间：崩溃前验证进程由文件 mtime 与日志还原：起于 2026-12-27 17:53:02 CST，最后 CSV 写入 19:00:41 CST => measured {crash_gpu_measured:.1f} s；保守计至 Windows 最后 VmSwitch 事件 19:02:41 CST (+120 s) => {crash_gpu_upper:.1f} s。总 GPU 累计 = smoke {smoke_gpu:.1f} + 崩溃前 {crash_gpu_upper:.1f}（保守） + 续跑 {resume_gpu:.1f} + Test {test_gpu:.1f} + 复杂度 {comp_gpu:.1f} = **{total_gpu:.1f} s = {total_gpu/3600:.3f} h**；原 3.0 h 硬上限未重置，剩余 {max(0.0, 3.0 - total_gpu/3600):.3f} h。若崩溃前用 measured 值 {crash_gpu_measured:.1f} s，则总计 {(total_gpu - (crash_gpu_upper-crash_gpu_measured)):.1f} s = {(total_gpu - (crash_gpu_upper-crash_gpu_measured))/3600:.3f} h。宿主宕机停机期间（约 2026-12-27 19:02 至 2026-12-28 08:36 CST）不计 GPU 时间。")
    L.append("- 未使用额外预算进行新候选、重复策略搜索、训练或 Test 调优；复杂度基准仅报告、不反馈选择。")
    L.append("")
    # Section 8
    L.append("## 8. 独立可复现推理脚本")
    L.append("")
    L.append(f"- 独立脚本副本目录：`{scripts_dir}`（SHA256 见第 9 节）；锁定的包实现文件 SHA256 记录于 `POLICY_LOCK.json`，验证后未修改。")
    L.append("- 主要脚本：")
    L.append("  - `auxq_mixed_precision/core.py`：最终 AUX-Q 模型加载/身份校验、`original_fp32`/`FP32_FAST`/C1/C2/C3 前向策略与 Capture。")
    L.append("  - `auxq_mixed_precision/audit_cpu.py`：CPU/AST 死分支依赖审计（原本保持不动）。")
    L.append("  - `auxq_mixed_precision/smoke.py`：固定 2 中心 smoke（逐位等价/确定性/身份）。")
    L.append("  - `auxq_mixed_precision/validate.py`：原 316 中心完整验证脚本（保留未改）。")
    L.append("  - `auxq_mixed_precision/validate_resume.py`：宿主 BSOD 后 316 中心验证续跑/重放/门禁/锁脚本（崩溃恢复专用，不改变候选与核心路径）。")
    L.append("  - `auxq_mp_eval/test_eval.py`：锁定策略 Q30 461 单次正式 Test（校验 lock/实现/封存参考）。")
    L.append("  - `auxq_mp_eval/complexity_benchmark.py`：锁定后统一复杂度基准（BasicVSR++ Exp14 / original FP32 / FP32-FAST / 锁定策略）。")
    L.append("  - `auxq_mp_eval/export_complexity_update.py`：独立复杂度论文导出版本生成（不覆盖原 PAPER_RESULTS_V02）。")
    L.append("  - `auxq_mp_eval/fix_basic_flops.py`：BasicVSR++ Exp14 FLOPs 补充单窗口测量（修正输入形状诊断 bug；原耗时/显存/一致性测量不变）。")
    L.append("  - `auxq_mp_eval/verify_integrity.py`：崩溃前后代码/权重/配置/环境/数据身份与 316 中心覆盖核验。")
    L.append("  - `auxq_mp_eval/make_report.py`：本报告、SHA 清单与封存生成。")
    L.append("- 复现命令示例（GPU 独占、TF32-off deterministic、新输出目录，避免覆盖已封存结果）：")
    L.append("```bash")
    L.append(f"cd {WS}")
    L.append("PY=/root/Qtt/MTRC-IPT-Experiments/.venv-ipt/bin/python")
    L.append("export PYTHONPATH=$PWD MKL_THREADING_LAYER=GNU")
    L.append("# 1) CPU audit / smoke / 316 validation (需按序先审计与 smoke；本工作区已冻结)")
    L.append("$PY auxq_mixed_precision/audit_cpu.py --root $ROOT")
    L.append("$PY auxq_mixed_precision/smoke.py --root $ROOT")
    L.append("$PY auxq_mixed_precision/validate.py --out $ROOT/validation --gpu 0")
    L.append("# 2) 锁定后单次 Q30 Test（校验 POLICY_LOCK 与全部实现 SHA）")
    L.append("$PY -m auxq_mp_eval.test_eval --root $ROOT --gpu 0")
    L.append("# 3) 锁定后统一复杂度基准与独立复杂度导出")
    L.append("$PY -m auxq_mp_eval.complexity_benchmark --root $ROOT --gpu 0")
    L.append("$PY -m auxq_mp_eval.export_complexity_update")
    L.append("```")
    L.append("- 注意：`test_eval.py` 对输出 float 文件使用独占写 (`xb`)，不会覆盖已有结果；`complexity_benchmark.py` 拒绝覆盖已有测量 JSON；本次实际使用 `validate_resume.py` 完成续跑（见附录 A）。")
    L.append("")
    # Section 9 manifest
    L.append("## 9. 代码/配置/权重/数据/结果 SHA256 清单")
    L.append("")
    # Build artifact manifest
    art = {
        "generated_utc": now,
        "root": str(ROOT),
        "code": {}, "config": {}, "weights": {}, "data": {}, "results": {}, "sealed_reference": {}, "export_update": {},
    }
    for name, p in [
        ("auxq_mixed_precision/core.py", pkg_dir / "core.py"),
        ("auxq_mixed_precision/audit_cpu.py", pkg_dir / "audit_cpu.py"),
        ("auxq_mixed_precision/smoke.py", pkg_dir / "smoke.py"),
        ("auxq_mixed_precision/validate.py", pkg_dir / "validate.py"),
        ("auxq_mixed_precision/validate_resume.py", pkg_dir / "validate_resume.py"),
        ("auxq_mp_eval/test_eval.py", eval_dir / "test_eval.py"),
        ("auxq_mp_eval/complexity_benchmark.py", eval_dir / "complexity_benchmark.py"),
        ("auxq_mp_eval/export_complexity_update.py", eval_dir / "export_complexity_update.py"),
        ("auxq_mp_eval/fix_basic_flops.py", eval_dir / "fix_basic_flops.py"),
        ("auxq_mp_eval/verify_integrity.py", eval_dir / "verify_integrity.py"),
        ("auxq_mp_eval/make_report.py", eval_dir / "make_report.py"),
    ]:
        if p.is_file():
            art["code"][name] = dict(path=str(p), sha256=sha256(p))
    for p in sorted(scripts_dir.glob("*")):
        if p.is_file():
            art["code"]["result_copy/" + p.name] = dict(path=str(p), sha256=sha256(p))
    from auxq_mixed_precision import core as core_mod
    art["config"]["inference.cfg"] = dict(path=str(core_mod.FINAL_CFG), sha256=sha256(core_mod.FINAL_CFG))
    art["weights"]["final_auxq_checkpoint"] = dict(path=str(core_mod.FINAL_CKPT), sha256=sha256(core_mod.FINAL_CKPT))
    art["data"]["validation_manifest_316"] = dict(path=str(core_mod.VAL_MANIFEST), sha256=sha256(core_mod.VAL_MANIFEST))
    art["data"]["q30_manifest_461"] = dict(path=str(core_mod.Q30_MANIFEST), sha256=sha256(core_mod.Q30_MANIFEST),
                                           digest=core_mod.Q30_MANIFEST_DIGEST)
    sealed_src = SEALED / "evaluation/predictions/exp16_aux_q/Q30/source.json"
    sealed_hashes = SEALED / "evaluation/predictions/exp16_aux_q/Q30/prediction_hashes.json"
    sealed_summary = SEALED / "evaluation/evaluation_summary.json"
    art["sealed_reference"]["sealed_q30_source_json"] = dict(path=str(sealed_src), sha256=sha256(sealed_src))
    art["sealed_reference"]["sealed_q30_prediction_hashes_json"] = dict(path=str(sealed_hashes), sha256=sha256(sealed_hashes))
    art["sealed_reference"]["sealed_evaluation_summary"] = dict(path=str(sealed_summary), sha256=sha256(sealed_summary))
    art["sealed_reference"]["sealed_final_test_manifest"] = dict(
        path=str(SEALED / "logs/EXP16_FINAL_RESULTS_SHA256SUMS.txt"),
        sha256=sha256(SEALED / "logs/EXP16_FINAL_RESULTS_SHA256SUMS.txt"))
    art["sealed_reference"]["archived_spatial_res_dir"] = dict(path=str(test_sum["reference_sources"]["archived_spatial_res_dir"]), count=461)
    art["sealed_reference"]["ibpd_q30_masks_dir"] = dict(path=str(test_sum["reference_sources"]["ibpd_q30_masks_dir"]), count=461)
    art["results"]["POLICY_LOCK.json"] = dict(path=str(ROOT / "POLICY_LOCK.json"), sha256=sha256(ROOT / "POLICY_LOCK.json"))
    if (ROOT / "INTEGRITY_AND_COVERAGE.json").is_file():
        art["results"]["INTEGRITY_AND_COVERAGE.json"] = dict(path=str(ROOT / "INTEGRITY_AND_COVERAGE.json"), sha256=sha256(ROOT / "INTEGRITY_AND_COVERAGE.json"))
    for rel in ["validation/validation_summary.json", "validation/validation_per_frame.csv",
                "validation/validation_pooled_metrics.csv", "validation/FP32_FAST_EQUIVALENCE.json",
                "smoke/smoke_summary.json", "fp32_fast_audit/dependency_audit.json",
                "TEST_STATUS.json", "COMPLEXITY_STATUS.json", "complexity/complexity_unified.json",
                "complexity/complexity_unified.csv"]:
        p = ROOT / rel
        if p.is_file():
            art["results"][rel] = dict(path=str(p), sha256=sha256(p))
    for rel in ["crash_incident/PARTIAL_SHA256SUMS.txt", "crash_incident/SEAM_CHECK.json", "crash_incident/VALIDATION_RESUME.json",
                "crash_incident/resume_attempt1_keyerror.log", "crash_incident/validation_resume.log",
                "complexity/flops_exp14_basicvsrpp_block_supplement.json"]:
        p = ROOT / rel
        if p.is_file():
            art["results"][rel] = dict(path=str(p), sha256=sha256(p))
    tdir = Path(test_sum["output_dir"])
    for name in ["test_summary.json", "source.json", "pooled_metrics.csv", "per_image_metrics.csv",
                 "per_image_summary.csv", "per_sequence_metrics.csv", "prediction_hashes.csv"]:
        p = tdir / name
        if p.is_file():
            art["results"][f"test_q30/{name}"] = dict(path=str(p), sha256=sha256(p))
    for p in sorted((ROOT / "complexity").glob("*.json")):
        art["results"]["complexity/" + p.name] = dict(path=str(p), sha256=sha256(p))
    for p in sorted((ROOT / "complexity").glob("timing_*.csv")):
        art["results"]["complexity/" + p.name] = dict(path=str(p), sha256=sha256(p))
    if NEW_EXPORT.exists():
        art["export_update"]["SEAL.json"] = dict(path=str(NEW_EXPORT / "SEAL.json"), sha256=sha256(NEW_EXPORT / "SEAL.json"))
        art["export_update"]["SHA256SUMS.txt"] = dict(path=str(NEW_EXPORT / "SHA256SUMS.txt"), sha256=sha256(NEW_EXPORT / "SHA256SUMS.txt"))
        for name in ["08_unified_complexity.csv", "08_unified_complexity.md", "08_unified_complexity.tex", "08_unified_complexity.metadata.json"]:
            p = NEW_EXPORT / "tables/08_complexity" / name
            if p.is_file():
                art["export_update"][name] = dict(path=str(p), sha256=sha256(p))
        art["export_update"]["original_PAPER_RESULTS_V02_manifest_sha256"] = ORIG_MANIFEST_SHA
    art_path = ROOT / "ARTIFACT_SHA256_MANIFEST.json"
    art_path.write_text(json.dumps(art, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # include key tables in report
    L.append(f"- 结构化清单文件：`{art_path}` SHA256 `{sha256(art_path)}`；完整结果树清单：`{ROOT / 'SHA256SUMS.txt'}`（由 FINAL_SEAL.json 记录 SHA256）。")
    L.append("")
    L.append("### 9.1 代码（包实现 + 独立推理/评估脚本 + 结果树副本）")
    rows = [[k, v["sha256"], v["path"]] for k, v in art["code"].items()]
    L.append(md_table(["Asset", "SHA256", "Path"], rows))
    L.append("")
    L.append("### 9.2 配置、权重、数据与封存参考")
    rows = []
    for cat in ("config", "weights", "data", "sealed_reference"):
        for k, v in art[cat].items():
            rows.append([cat, k, v.get("sha256", ""), v.get("path", "")])
    L.append(md_table(["Category", "Asset", "SHA256", "Path"], rows))
    L.append("")
    L.append("### 9.3 关键结果与独立导出更新")
    rows = [[k, v["sha256"], v["path"]] for cat in ("results", "export_update") for k, v in art[cat].items() if "sha256" in v]
    L.append(md_table(["Result", "SHA256", "Path"], rows))
    L.append("")
    L.append(f"- 原封存 `PAPER_RESULTS_V02` manifest SHA256 `{ORIG_MANIFEST_SHA}`；封存 `final_test` manifest SHA256 `{SEALED_MANIFEST_SHA}`；原 paper_finalization SEAL/报告未改动。")
    L.append("")
    # Appendix B integrity
    L.append("## 附录 B：崩溃前后身份一致性、CUDA/PyTorch 环境与 316 中心覆盖核验")
    L.append("")
    if integrity:
        ic = integrity["checks"]
        L.append(f"- 核验总结果：`all_checks_passed={integrity['all_checks_passed']}`；结构化文件：`{ROOT / 'INTEGRITY_AND_COVERAGE.json'}` SHA256 `{sha256(ROOT / 'INTEGRITY_AND_COVERAGE.json')}`。")
        L.append(f"- 代码身份：`lock_implementation_hashes_match={ic['lock_implementation_hashes_match']}`；`pre_crash_audit_source_files_match_current={ic['pre_crash_audit_source_files_match_current']}`（崩溃前 CPU 审计生成的 source SHA 与当前所有模型源文件/core.py 一致）；`pre_crash_core_matches_audit={ic['pre_crash_core_matches_audit']}`；`audit_sha_matches_lock={ic['audit_sha_matches_lock']}`；`smoke_sha_matches_lock={ic['smoke_sha_matches_lock']}`；`pre_crash_code_files_predate_crash={ic['pre_crash_code_files_predate_crash']}`；`torch_package_predates_crash={ic['torch_package_predates_crash']}`。`validate_resume.py` 为崩溃后新增恢复脚本（不在崩溃前审计/原验证中调用），其 SHA 也记入 POLICY_LOCK。")
        L.append(f"- 权重/配置/数据身份：`checkpoint_sha_locked={ic['checkpoint_sha_locked']}`（SHA `{lock['checkpoint_sha256']}`）；`config_sha_ok={ic['config_sha_ok']}`（`{lock['inference_cfg_sha256']}`）；`validation_manifest_sha_ok={ic['validation_manifest_sha_ok']}`；`q30_manifest_sha_ok={ic['q30_manifest_sha_ok']}`；`q30_manifest_digest_ok={ic['q30_manifest_digest_ok']}`；`sealed_reference_identity={ic['sealed_reference_identity']}`；`smoke_state_unchanged_and_checkpoint_equal={ic['smoke_state_unchanged_and_checkpoint_equal']}`；`partial_csv_sha_preserved={ic['partial_csv_sha_preserved']}`；`partial_log_sha_preserved={ic['partial_log_sha_preserved']}`；`resume_log_preserved={ic['resume_log_preserved']}`。")
        L.append(f"- 316 中心覆盖：`validation_rows_1580={ic['validation_rows_1580']}`；`validation_unique_frame_policy_1580={ic['validation_unique_frame_policy_1580']}`；`validation_no_missing_unique_order={ic['validation_no_missing_unique_order']}`（missing={ic['validation_missing_frame_policy']}，extra={ic['validation_extra_frame_policy']}，image_mismatch={ic['validation_image_mismatch']}，seq_mismatch={ic['validation_sequence_mismatch']}）；`partial_complete_rows_1225={ic['partial_complete_rows_1225']}`；`combined_resumed_rows_355={ic['combined_resumed_rows_355']}`；`kept_partial_rows_exact_match_crash_site={ic['kept_partial_rows_exact_match_crash_site']}`；`partial_frame245_discarded_rows_4={ic['partial_frame245_discarded_rows_4']}`；`frame245_recomputed_all_5_policies={ic['frame245_recomputed_all_5_policies']}`；`frame244_count_5_seam_not_added={ic['frame244_count_5_seam_not_added']}`；`seam_check_passed={ic['seam_check_passed']}`；`seam_frame_244_not_extra_sample={ic['seam_frame_244_not_extra_sample']}`；`pooled_region_pixels_match_all_316_centers={ic['pooled_region_pixels_match_all_316_centers']}`。")
        L.append(f"- 环境快照：Python `{integrity['environment'].get('python_version')}`（`{integrity['environment'].get('python_executable')}`）；PyTorch `{integrity['environment'].get('torch_version')}`；torch CUDA `{integrity['environment'].get('torch_cuda')}`；cuDNN `{integrity['environment'].get('cudnn_version')}`；GPU `{integrity['environment'].get('cuda_device_name')}`（显存 `{f(integrity['environment'].get('cuda_device_total_memory_mib'),1)} MiB`，compute capability `{integrity['environment'].get('cuda_capability')}`）；Windows NVIDIA 驱动 `{integrity['environment'].get('windows_nvidia_driver_version')}`；崩溃前/续跑使用同一 venv 路径。")
        L.append("- 代码文件时间/哈希：`" + json.dumps(ic.get("code_files_timing", {}), ensure_ascii=False) + "`")
        L.append("- 审计源文件哈希核对：`" + json.dumps(integrity.get("audit_source_files", {}), ensure_ascii=False) + "`")
        L.append(f"- 区域像素总数（316 中心）：`{json.dumps(ic.get('region_pixels', {}), ensure_ascii=False)}`")
    else:
        L.append("- `INTEGRITY_AND_COVERAGE.json` 缺失（未执行核验）。")
    L.append("")
    # Appendix A crash
    L.append("## 附录 A：WSL 崩溃事件调查与验证续跑说明")
    L.append("")
    L.append("- 现象：2026-12-27 19:00:41 CST（11:00:41 UTC）验证正在处理 frame 245（C2 已落盘、C3 前向进行中）时 WSL 终端/进程突然中断；WSL 上一 boot journal 最后记录 19:00:39 CST，Windows 侧 Hyper-V VmSwitch 最后日志 19:02:41 CST；WSL 重启后为 2026-12-28 08:39 CST（Windows 启动 08:36:59 CST）。")
    L.append("- 根因证据（Windows 事件日志）：`Microsoft-Windows-Kernel-Power 41`（未正常关机）、`EventLog 6008`（意外关闭）、`Microsoft-Windows-WER-SystemErrorReporting 1001`：检测错误 `0x00000050 (0xfffff802000000cc, 0x0, 0xfffff8028d1f81b6, 0x2)` = `PAGE_FAULT_IN_NONPAGED_AREA`，dump `C:\\Windows\\Minidump\\122826-90515-01.dmp`；`1019` 仅提示“可能相关的驱动程序：nvlddmkm.sys”（NVIDIA Windows 内核驱动 32.0.15.8180）。按审核要求：**Windows 宿主内核 BSOD 已确认；NVIDIA 驱动/`nvlddmkm.sys` 根因仍标记为疑似**，Minidump 因 Windows ACL 未能读取分析，尚无 dump 级明确证据。")
    L.append("- 排除项：WSL 上一 boot journal 无 OOM killer/内存耗尽/内核 panic（仅出现 WSL 网络 CheckConnection 日志与 18:23/18:41/18:44 systemd-journald watchdog 超时重启）；宿主物理内存 255.7 GB、无 WHEA/Resource-Exhaustion 事件；验证进程峰值显存 allocated ~20.1 GiB / reserved ~31.8 GiB（GPU 97,887 MiB 中），显存/内存均未触顶。结论：**已确认 Windows 宿主内核 BSOD 0x50 导致 WSL VM 被强制终止，非模型/评测代码异常或 WSL OOM；NVIDIA 驱动根因疑似但未由 Minidump 明确证实**。")
    L.append("- 现场保留：崩溃前 `validation_per_frame.csv`（1229 完整行，SHA256 `b4db13155df13f92ba0f2e5fc0de6af1be5ac4bb8a5052e4ff7326e5b96cac46`）与原 validation.log（SHA256 `6ed95bf64b201057e545e73f0ffed6065c8fcd532254c094932be0d6235bcea2`）已原样保存于 `crash_incident/validation_partial/` 与 `crash_incident/validation.log`，未被修改。")
    if seam:
        L.append(f"- 续跑一致性：新进程重跑崩溃前最后完整帧 frame 244（5 策略）对照保留 CSV：`ok={seam['ok']}`，`max_abs_diff={seam['max_abs_diff']}`，`mismatch_count={seam['mismatch_count']}`；确认同实现/同权重/同确定性设置下续跑与崩溃前逐位一致。")
    L.append(f"- 续跑范围与重建：{json.dumps(crash.get('partial_reconstruction', {}), ensure_ascii=False)}")
    L.append("- 续跑脚本 `auxq_mixed_precision/validate_resume.py` 仅做崩溃恢复（重放保留逐帧行、续跑 frame 245..315、合并/门禁/锁定）；核心推理 `core.py` 与候选策略、原 `validate.py` 均未改动。续跑中首次启动因脚本 `key_n` 初始化遗漏 FP32_FAST 报 KeyError（在任何正式续跑帧前停止），保留日志 `crash_incident/resume_attempt1_keyerror.log`，修复后重新执行。")
    L.append("- 教训/防护：后续 GPU 任务避免并发调用 `nvidia-smi`（崩溃前存在挂起的 nvidia-smi 查询）；建议在 Windows 侧更新/回退 NVIDIA 驱动前不要进行长时 GPU 训练/评测；本报告保留全部现场与续跑证据，未放宽任何门禁或修改封存权重/数据/历史结果。")
    L.append("")
    # Write report
    report_path = ROOT / "MIXED_PRECISION_AUX_Q_FINAL_REPORT.md"
    report_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    # Full manifest (all files except SHA manifest/FINAL_SEAL)
    lines = []
    for p in sorted(x for x in ROOT.rglob("*") if x.is_file()):
        rel = str(p.relative_to(ROOT))
        if rel in ("SHA256SUMS.txt", "FINAL_SEAL.json"):
            continue
        lines.append(f"{sha256(p)}  {p}")
    mf_path = ROOT / "SHA256SUMS.txt"
    mf_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Final seal
    seal = dict(
        generated_utc=now, root=str(ROOT), stopped=True,
        report=str(report_path), report_sha256=sha256(report_path),
        sha256_manifest=str(mf_path), sha256_manifest_sha256=sha256(mf_path), sha256_manifest_entries=len(lines),
        artifact_manifest=str(art_path), artifact_manifest_sha256=sha256(art_path),
        policy_lock=str(ROOT / "POLICY_LOCK.json"), policy_lock_sha256=sha256(ROOT / "POLICY_LOCK.json"),
        selected_policy=lock["selected_policy"],
        validation_summary_sha256=sha256(ROOT / "validation/validation_summary.json"),
        validation_per_frame_sha256=sha256(ROOT / "validation/validation_per_frame.csv"),
        fp32_fast_passed=bool(eq["passed"]),
        mixed_gates={p: bool(summary["mixed_gates"][p]["passed"]) for p in MIXED},
        test_passed=bool(test_sum["test_passed"]),
        official_paper_policy=test_sum["official_paper_policy"],
        test_summary_sha256=sha256(Path(test_status["test_summary"])),
        complexity_summary_sha256=sha256(csum_path),
        export_update_root=str(NEW_EXPORT),
        export_update_seal_sha256=sha256(NEW_EXPORT / "SEAL.json") if (NEW_EXPORT / "SEAL.json").is_file() else None,
        original_paper_results_v02_manifest_sha256=ORIG_MANIFEST_SHA,
        original_paper_results_v02_unchanged=True,
        sealed_final_test_manifest_sha256=SEALED_MANIFEST_SHA,
        total_gpu_seconds_est=total_gpu, total_gpu_hours_est=total_gpu / 3600.0,
        crash_incident=dict(host_bsod="0x50 PAGE_FAULT_IN_NONPAGED_AREA suspected nvlddmkm.sys",
                            partial_frames=245, resumed_frames=71, seam_check_ok=bool(seam["ok"]) if seam else None,
                            partial_csv_sha256=crash.get("partial_csv_sha256"),
                            feature_stats_scope="resumed_frames_only",
                            histogram_scope="resumed_frames_only"))
    seal_path = ROOT / "FINAL_SEAL.json"
    seal_path.write_text(json.dumps(seal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("REPORT_OK", report_path, sha256(report_path), "manifest", sha256(mf_path), len(lines),
          "seal", sha256(seal_path), "total_gpu_hours", round(total_gpu / 3600.0, 3), flush=True)


def label_for_complexity(m):
    if m == "exp14_basicvsrpp_block":
        return "BasicVSR++ Exp14 (Block-finetuned)"
    if m == "original_fp32":
        return "MTRC-Net Exp16-AUX-Q (original FP32)"
    if m == "FP32_FAST":
        return "MTRC-Net Exp16-AUX-Q (FP32-FAST)"
    return f"MTRC-Net Exp16-AUX-Q (locked mixed: {m})"


if __name__ == "__main__":
    main()
