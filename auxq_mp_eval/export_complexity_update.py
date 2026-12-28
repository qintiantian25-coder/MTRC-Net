#!/usr/bin/env python3
"""Create an independent updated paper complexity export (never overwrites PAPER_RESULTS_V02).

Copies the sealed PAPER_RESULTS_V02 tree into PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE,
replaces only table 08 (unified inference complexity) with the post-lock measurements
(BasicVSR++ Exp14 reference, original FP32, FP32-FAST if passed, locked mixed policy),
updates index/README/SEAL/SHA manifest in the new copy, and verifies the original
PAPER_RESULTS_V02 manifest hashes unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
from pathlib import Path

ROOT = Path("/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z")
ORIG = Path("/root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02")
NEW = Path("/root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE")
ORIG_MANIFEST_SHA = "2bcdd6dde96c3bdbc46e3957a3ccdbee1c30a6ad1ef962226f80d04aef3e5fd2"
ORIG_SEAL_SHA = None  # computed and recorded


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_hash(root: Path, rel: str) -> str:
    return sha256(root / rel)


def verify_manifest(root: Path, manifest_name="SHA256SUMS.txt") -> tuple[str, int]:
    mf = root / manifest_name
    entries = 0
    for line in mf.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, p = line.split("  ", 1)
        # manifest stores absolute paths; map to current root by relative suffix
        if p.startswith(str(ORIG) + "/"):
            rel = p[len(str(ORIG)) + 1:]
        elif p.startswith(str(NEW) + "/"):
            rel = p[len(str(NEW)) + 1:]
        else:
            raise ValueError(f"Unexpected manifest path prefix: {p}")
        if sha256(root / rel) != h:
            raise ValueError(f"Manifest mismatch: {root / rel}")
        entries += 1
    return sha256(mf), entries


def write_manifest(root: Path, out_name="SHA256SUMS.txt") -> tuple[str, int]:
    lines = []
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        rel = str(p.relative_to(root))
        if rel in ("SHA256SUMS.txt", "SEAL.json"):
            continue
        lines.append(f"{sha256(p)}  {p}")
    mf = root / out_name
    mf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sha256(mf), len(lines)


def label_for(row):
    m = row["method"]
    if m == "exp14_basicvsrpp_block":
        return "BasicVSR++ Exp14 (Block-finetuned)"
    if m == "original_fp32":
        return "MTRC-Net Exp16-AUX-Q (original FP32)"
    if m == "FP32_FAST":
        return "MTRC-Net Exp16-AUX-Q (FP32-FAST)"
    return f"MTRC-Net Exp16-AUX-Q (locked mixed: {m})"


def md_escape(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def tex_escape(s):
    repl = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}", "×": r"$\times$", "≥": r"$\geq$", "≤": r"$\leq$",
            "–": "--", "—": "---"}
    return "".join(repl.get(ch, ch) for ch in str(s))


def main():
    require_new = not NEW.exists()
    if not require_new:
        raise ValueError(f"Refusing to overwrite existing export {NEW}")
    # Verify original manifest and seal.
    orig_mf_sha, orig_n = verify_manifest(ORIG)
    if orig_mf_sha != ORIG_MANIFEST_SHA:
        raise ValueError(f"Original PAPER_RESULTS_V02 manifest changed: {orig_mf_sha}")
    orig_seal = json.loads((ORIG / "SEAL.json").read_text())
    orig_seal_sha = sha256(ORIG / "SEAL.json")
    if orig_seal.get("manifest_sha256") != orig_mf_sha:
        raise ValueError("Original SEAL manifest mismatch")
    complex_summary_path = ROOT / "complexity/complexity_unified.json"
    csum = json.loads(complex_summary_path.read_text())
    lock_path = ROOT / "POLICY_LOCK.json"
    lock = json.loads(lock_path.read_text())
    val_path = ROOT / "validation/validation_summary.json"
    test_status_path = ROOT / "TEST_STATUS.json"
    test_status = json.loads(test_status_path.read_text())
    test_sum_p = Path(test_status["test_summary"])
    test_sum = json.loads(test_sum_p.read_text())
    # Copy tree.
    shutil.copytree(ORIG, NEW)
    # Build updated table 08.
    tdir = NEW / "tables/08_complexity"
    rows = csum["rows"]
    base = rows[0]
    csv_cols = ["Method", "Params", "Supported_FLOPs_G", "E2E_mean_ms", "E2E_median_ms",
                "E2E_p95_ms", "Peak_allocated_MiB", "Peak_reserved_MiB", "Checkpoint_SHA256"]
    out_rows = []
    for r in rows:
        out_rows.append(dict(
            Method=label_for(r), Params=r["total_params"], Supported_FLOPs_G=r["flops_supported_G"],
            E2E_mean_ms=r["e2e_mean_ms"], E2E_median_ms=r["e2e_median_ms"], E2E_p95_ms=r["e2e_p95_ms"],
            Peak_allocated_MiB=r["peak_allocated_mib"], Peak_reserved_MiB=r["peak_reserved_mib"],
            Checkpoint_SHA256=r["checkpoint_sha256"]))
    csv_path = tdir / "08_unified_complexity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader(); w.writerows(out_rows)
    # Speedup / memory reduction relative to original FP32 row.
    orig = next(r for r in rows if r["method"] == "original_fp32")
    extra_rows = {}
    for r in rows:
        extra_rows[r["method"]] = dict(
            label=label_for(r), role=r["role"], policy=r.get("policy"), params=r["total_params"],
            flops_supported_G=r["flops_supported_G"], e2e_mean_ms=r["e2e_mean_ms"],
            e2e_median_ms=r["e2e_median_ms"], e2e_p95_ms=r["e2e_p95_ms"],
            e2e_min_ms=r["e2e_min_ms"], e2e_max_ms=r["e2e_max_ms"], e2e_std_ms=r["e2e_std_ms"],
            peak_allocated_mib=r["peak_allocated_mib"], peak_reserved_mib=r["peak_reserved_mib"],
            speedup_e2e_mean_vs_original_fp32=float(orig["e2e_mean_ms"] / r["e2e_mean_ms"]),
            e2e_mean_reduction_pct_vs_original_fp32=float(
                (1.0 - r["e2e_mean_ms"] / orig["e2e_mean_ms"]) * 100.0),
            peak_allocated_reduction_pct_vs_original_fp32=float(
                (1.0 - r["peak_allocated_mib"] / orig["peak_allocated_mib"]) * 100.0),
            peak_reserved_reduction_pct_vs_original_fp32=float(
                (1.0 - r["peak_reserved_mib"] / orig["peak_reserved_mib"]) * 100.0),
            peak_allocated_ratio_vs_original_fp32=float(r["peak_allocated_mib"] / orig["peak_allocated_mib"]),
            checkpoint_sha256=r["checkpoint_sha256"], consistency_max_abs_diff=r["consistency_max_abs_diff"],
            consistency_bitwise_equal=r["consistency_bitwise_equal"],
        )
    # MD / TeX.
    md = [f"# Unified Inference Complexity: BasicVSR++ Exp14 vs AUX-Q (Post-Lock FP32 / FP32-FAST / Locked Mixed Precision)",
          "",
          "Independent updated export under `PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE` (original `PAPER_RESULTS_V02` untouched).",
          "Same GPU, input windows, warmup, repeats, precision protocol and synchronization scope as the pre-registered plan.",
          "",
          "## Table", ""]
    md.append("| " + " | ".join(csv_cols) + " |")
    md.append("|" + "|".join("---:" if c in ("Params", "Supported_FLOPs_G", "E2E_mean_ms", "E2E_median_ms",
                                            "E2E_p95_ms", "Peak_allocated_MiB", "Peak_reserved_MiB") else "---"
                             for c in csv_cols) + "|")
    for r in out_rows:
        vals = []
        for c in csv_cols:
            v = r[c]
            if c in ("Params",):
                vals.append(str(int(v)))
            elif c in ("Supported_FLOPs_G", "E2E_mean_ms", "E2E_median_ms", "E2E_p95_ms",
                       "Peak_allocated_MiB", "Peak_reserved_MiB"):
                vals.append(f"{float(v):.3f}")
            else:
                vals.append(str(v))
        md.append("| " + " | ".join(md_escape(x) for x in vals) + " |")
    md += ["", "## 模型身份与策略 (Model identities and policies)", ""]
    for r in rows:
        md.append(f"- `{label_for(r)}` — role: `{r['role']}` | policy: `{r.get('policy')}` | checkpoint: `{r['checkpoint_sha256']}`"
                  f" | params: {r['total_params']} | vs original FP32: speedup {extra_rows[r['method']]['speedup_e2e_mean_vs_original_fp32']:.3f}x,"
                  f" E2E reduction {extra_rows[r['method']]['e2e_mean_reduction_pct_vs_original_fp32']:.2f}%,"
                  f" peak allocated reduction {extra_rows[r['method']]['peak_allocated_reduction_pct_vs_original_fp32']:.2f}%.")
    md += ["", "## 评价协议 (Evaluation protocol)",
           csum["protocol"]["gpu"] + "; " + csum["protocol"]["precision"] + "; input: " + csum["protocol"]["input"] +
           f"; warmup {csum['protocol']['warmup']}, repeat {csum['protocol']['repeat']} ({csum['protocol']['measure']*csum['protocol']['repeat']} timed iterations/config); "
           "timing scope: " + csum["protocol"]["timing_scope"] + ".",
           "", "## 统计口径 (Statistical caliber)",
           "Supported FLOPs from torch.utils.flop_counter.FlopCounterMode (2 FLOPs/MAC; conv/bmm only). "
           "The FP32-FAST path skips source-audited dead branches under paper_fill, so its counted conv/bmm FLOPs are lower than original FP32; "
           "the mixed policies execute the same active conv/bmm arithmetic as FP32-FAST (reduced precision does not reduce counted MACs). "
           "Uncovered operators (grid_sample, unfold, probability interpolation, normalization, elementwise, SPyNet/deformable for BasicVSR++) are NOT counted. "
           "E2E includes all executed branches and H2D/quantization/sync; supported FLOPs are not a complete theoretical cost.",
           "", "## 数据来源与 SHA256 (Data sources and SHA256)", ""]
    srcs = [complex_summary_path, Path(csum["policy_lock_path"]), val_path, test_sum_p,
            Path(csum["measurement_sources"]["exp14_basicvsrpp_block"]["path"])]
    for s in srcs:
        if s.is_file():
            md.append(f"- `{s}` | SHA256 `{sha256(s)}`")
    for m, info in csum["measurement_sources"].items():
        md.append(f"- raw measurement `{m}`: `{info['path']}` | SHA256 `{info['sha256']}`")
    md += ["", "## 说明 (Notes)",
           f"- Locked inference policy from validation-only selection: `{csum['locked_policy']}`; FP32-FAST exact equivalence passed: {csum['fp32fast_passed']}.",
           "- FP32-FAST (if present) isolates source-audited dead-branch elimination at full FP32; locked mixed policy adds only the pre-registered autocast scope.",
           "- Q30 Test outcome and official paper policy are reported in `MIXED_PRECISION_AUX_Q_FINAL_REPORT.md`; complexity results were measured after policy lock and never used for selection.",
           "- BasicVSR++ Exp14 timing/consistency are from the original post-lock measurement; its supported FLOPs field was corrected by a supplemental single-window FlopCounterMode measurement after an input-shape diagnostic bug (recorded in metadata extra.flops_supplement).",
           "- Original sealed `PAPER_RESULTS_V02` was verified unchanged (manifest SHA256 `" + ORIG_MANIFEST_SHA + "`).",
           "- `08b_sealed_six_method_complexity_reference` remains the archived six-method FP32 reference, not re-measured."]
    md_path = tdir / "08_unified_complexity.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    # TeX
    tex = ["% Table: Unified Inference Complexity: BasicVSR++ Exp14 vs AUX-Q (Post-Lock FP32 / FP32-FAST / Locked Mixed Precision)",
           "% Description: Independent updated export; same protocol as pre-registered plan; original PAPER_RESULTS_V02 untouched.",
           "% Policy lock: " + str(lock_path) + " SHA256 " + sha256(lock_path),
           "% Evaluation protocol: " + csum["protocol"]["precision"] + "; " + csum["protocol"]["timing_scope"],
           "% Statistical caliber: FlopCounterMode counts conv/bmm only; uncovered ops not counted; E2E includes all executed branches.",
           "\\begin{table}[htbp]", "\\centering", "\\small",
           "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
           "Method & Params & FLOPs (G) & Mean (ms) & Median (ms) & P95 (ms) & Peak alloc (MiB) & Peak res (MiB) & Checkpoint \\\\",
           "\\midrule"]
    for r in out_rows:
        tex.append(" & ".join([tex_escape(str(r["Method"])), str(int(r["Params"])), f"{float(r['Supported_FLOPs_G']):.1f}",
                               f"{float(r['E2E_mean_ms']):.1f}", f"{float(r['E2E_median_ms']):.1f}",
                               f"{float(r['E2E_p95_ms']):.1f}", f"{float(r['Peak_allocated_MiB']):.1f}",
                               f"{float(r['Peak_reserved_MiB']):.1f}", r["Checkpoint_SHA256"][:12] + "..."]) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    tex_path = tdir / "08_unified_complexity.tex"
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")
    # Metadata JSON
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    identities = []
    for r in rows:
        identities.append(dict(
            method_id=r["method"], label=label_for(r), role=r["role"], policy=r.get("policy"),
            kind=("block_finetuned" if r["method"] == "exp14_basicvsrpp_block" else "final_block_aux_q_inference_policy"),
            checkpoint_sha256=r["checkpoint_sha256"],
            identity_notes=("locked external Block-finetuned checkpoint; model=basicvsrpp" if r["method"] == "exp14_basicvsrpp_block"
                            else "LOCKED final Block-v1 AUX-Q E10 runtime inference policy on untouched FP32 weights; 9,958,678 params / 3,546,187 trainable; threshold 0.5; paper_fill."),
            extra=extra_rows[r["method"]]))
    sources = [dict(path=str(s), sha256=sha256(s), role="source") for s in
               [complex_summary_path, lock_path, val_path, test_sum_p, test_status_path] if s.is_file()]
    for m, info in csum["measurement_sources"].items():
        sources.append(dict(path=info["path"], sha256=info["sha256"], role=f"measurement:{m}"))
    if csum.get("flops_supplement"):
        fs = csum["flops_supplement"]
        sources.append(dict(path=fs["path"], sha256=fs["sha256"], role="flops_supplement:exp14_basicvsrpp_block"))
    for m in [r["method"] for r in rows]:
        rawp = ROOT / "complexity" / f"timing_{m}.csv"
        if rawp.is_file():
            sources.append(dict(path=str(rawp), sha256=sha256(rawp), role=f"raw_timing:{m}"))
    metadata = dict(
        table_id="08_unified_complexity",
        title="Unified Inference Complexity: BasicVSR++ Exp14 vs AUX-Q (Post-Lock FP32 / FP32-FAST / Locked Mixed Precision)",
        description="Post-lock unified complexity measurement (non-selection) including BasicVSR++ Exp14 reference, original FP32, FP32-FAST (if exact-passed) and the locked mixed policy.",
        generated_utc=now,
        model_identities=identities,
        evaluation_protocol=(csum["protocol"]["gpu"] + "; " + csum["protocol"]["precision"] + "; input: " +
                             csum["protocol"]["input"] + f"; warmup {csum['protocol']['warmup']}, repeat {csum['protocol']['repeat']} "
                             f"({csum['protocol']['measure']*csum['protocol']['repeat']} timed iterations/config); timing scope: " +
                             csum["protocol"]["timing_scope"] + "; excludes disk I/O and scoring."),
        statistical_caliber=("Supported FLOPs from torch.utils.flop_counter.FlopCounterMode (2 FLOPs/MAC; conv/bmm only); "
                             "uncovered operators (grid_sample/unfold/probability interpolation/normalization/elementwise; SPyNet/deformable for BasicVSR++) "
                             "are not counted; FP32-FAST has lower counted conv/bmm FLOPs due to source-audited dead-branch elimination; "
                             "mixed policies have the same active conv/bmm MACs as FP32-FAST; supported FLOPs are not directly comparable to a complete theoretical cost."),
        source_sealed_root=str(ORIG),
        source_sealed_manifest=str(ORIG / "SHA256SUMS.txt"),
        source_sealed_manifest_sha256=ORIG_MANIFEST_SHA,
        source_paper_finalization_root=str(ROOT),
        data_sources=sources,
        notes=[
            "This is an independent updated export; original PAPER_RESULTS_V02 was verified unchanged and is not modified.",
            f"Locked policy: {csum['locked_policy']}; FP32-FAST exact equivalence passed: {csum['fp32fast_passed']}; selection used validation-only mean E2E time.",
            "FP32_FAST isolates source-audited dead-branch elimination at full FP32; locked mixed policy adds only the pre-registered autocast scope (no new precision combinations).",
            "Q30 Test result and official paper fallback are documented in MIXED_PRECISION_AUX_Q_FINAL_REPORT.md; complexity measurements never feedback to policy selection.",
            "08b_sealed_six_method_complexity_reference is retained unchanged from PAPER_RESULTS_V02.",
        ],
        extra=dict(protocol=csum["protocol"], policy_lock_path=str(lock_path), policy_lock_sha256=sha256(lock_path),
                   locked_policy=csum["locked_policy"], fp32fast_passed=csum["fp32fast_passed"],
                   rows_by_method=extra_rows, call_counts=csum["call_counts"],
                   measurement_sources=csum["measurement_sources"], gpu_seconds=csum["gpu_seconds"],
                   flops_supplement=csum.get("flops_supplement"),
                   gpu_seconds_including_flops_supplement=csum.get("gpu_seconds_including_flops_supplement"),
                   original_paper_results_v02_manifest_sha256=ORIG_MANIFEST_SHA,
                   original_paper_results_v02_seal_sha256=orig_seal_sha),
        row_count=len(out_rows),
        columns=[{"key": c, "display": c} for c in csv_cols],
        output_files={},
    )
    meta_path = tdir / "08_unified_complexity.metadata.json"
    metadata["output_files"] = dict(
        csv=dict(file="tables/08_complexity/08_unified_complexity.csv", sha256=sha256(csv_path)),
        markdown=dict(file="tables/08_complexity/08_unified_complexity.md", sha256=sha256(md_path)),
        latex=dict(file="tables/08_complexity/08_unified_complexity.tex", sha256=sha256(tex_path)),
    )
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Update table index JSON/CSV & TABLE_INDEX.md in new copy.
    idx_json_path = NEW / "metadata/table_index.json"
    idx = json.loads(idx_json_path.read_text())
    for e in idx:
        if e["table_id"] == "08_unified_complexity":
            e["title"] = metadata["title"]
            e["rows"] = len(out_rows)
            e["csv_sha256"] = sha256(csv_path)
            e["markdown_sha256"] = sha256(md_path)
            e["latex_sha256"] = sha256(tex_path)
            e["metadata_sha256"] = sha256(meta_path)
    idx_json_path.write_text(json.dumps(idx, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    idx_csv_path = NEW / "metadata/table_index.csv"
    with idx_csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = list(idx[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(idx)
    lines = ["# PAPER_RESULTS_V02_MIXED_PRECISION_UPDATE Table Index", "",
             "| Table ID | Title | Rows | CSV | Markdown | LaTeX | Metadata | CSV SHA256 |",
             "|---|---|---:|---|---|---|---|---|"]
    for e in idx:
        lines.append(f"| `{e['table_id']}` | {e['title']} | {e['rows']} | `{e['csv']}` | `{e['markdown']}` | `{e['latex']}` | `{e['metadata_json']}` | `{e['csv_sha256']}` |")
    (NEW / "TABLE_INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Update README.
    readme = (NEW / "README.md").read_text(encoding="utf-8")
    update_note = f"""
## Mixed-precision post-lock complexity update (independent version)

- Generated (UTC): {now}
- Baseline verified unchanged: `/root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02` (manifest SHA256 `{ORIG_MANIFEST_SHA}`, original `SEAL.json` SHA256 `{orig_seal_sha}`).
- Only `tables/08_complexity/08_unified_complexity.*` was replaced in this independent copy with the post-lock unified complexity measurement:
  - BasicVSR++ Exp14 (Block-finetuned) reference;
  - MTRC-Net Exp16-AUX-Q original FP32;
  - MTRC-Net Exp16-AUX-Q FP32-FAST (exact dead-branch elimination; if validation passed);
  - MTRC-Net Exp16-AUX-Q locked mixed-precision policy `{csum['locked_policy']}`.
- All other tables (including `08b_sealed_six_method_complexity_reference`) are unchanged copies from PAPER_RESULTS_V02.
- Complexity source: `/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/complexity/complexity_unified.json` (SHA256 `{sha256(complex_summary_path)}`).
- Policy lock: `/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/POLICY_LOCK.json` (SHA256 `{sha256(lock_path)}`).
- Full validation/Test report: `/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z/MIXED_PRECISION_AUX_Q_FINAL_REPORT.md`.
- Q30 Test status: locked policy passed={test_sum['test_passed']}, official paper policy={test_sum['official_paper_policy']}.
- All hashes in this independent export are recorded in `SHA256SUMS.txt` and `SEAL.json`; regenerated after copy/update.
"""
    (NEW / "README.md").write_text(readme + update_note, encoding="utf-8")
    # Reproducibility note + copy export script into new copy.
    rep_dir = NEW / "reproducibility/mixed_precision_update"
    rep_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__).resolve(), rep_dir / Path(__file__).name)
    (rep_dir / "COMPLEXITY_UPDATE_NOTES.md").write_text(
        f"# Complexity update export notes\n\nGenerated UTC: {now}\n\n"
        f"- Original root verified unchanged: manifest SHA256 `{ORIG_MANIFEST_SHA}`, {orig_n} entries checked.\n"
        f"- New root: `{NEW}`.\n"
        f"- Replaced table: `08_unified_complexity` (rows: {len(out_rows)}).\n"
        f"- Policy lock: `{lock_path}` SHA256 `{sha256(lock_path)}`.\n"
        f"- Complexity summary: `{complex_summary_path}` SHA256 `{sha256(complex_summary_path)}`.\n"
        f"- Q30 Test summary: `{test_sum_p}` SHA256 `{sha256(test_sum_p)}`; passed={test_sum['test_passed']}; official={test_sum['official_paper_policy']}.\n"
        f"- Script: `{Path(__file__).resolve()}` SHA256 `{sha256(Path(__file__).resolve())}`.\n"
        "Original `PAPER_RESULTS_V02` was not written to; verified again after export.\n", encoding="utf-8")
    # New manifest + seal in new root.
    mf_sha, mf_n = write_manifest(NEW)
    # Verify original again.
    orig_mf_after, orig_n_after = verify_manifest(ORIG)
    if orig_mf_after != ORIG_MANIFEST_SHA or orig_n_after != orig_n:
        raise ValueError("Original PAPER_RESULTS_V02 changed during export!")
    seal = dict(
        generated_utc=now, root=str(NEW), table_count=len(idx),
        table_index_sha256=sha256(NEW / "TABLE_INDEX.md"),
        manifest=str(NEW / "SHA256SUMS.txt"), manifest_sha256=mf_sha, manifest_entries=mf_n,
        source_sealed_manifest_sha256=orig_seal.get("source_sealed_manifest_sha256"),
        source_sealed_original_verified=True,
        original_paper_results_v02_root=str(ORIG),
        original_paper_results_v02_manifest_sha256=ORIG_MANIFEST_SHA,
        original_paper_results_v02_seal_sha256=orig_seal_sha,
        original_paper_results_v02_verified_unchanged=True,
        update_scope="tables/08_complexity/08_unified_complexity.{csv,md,tex,metadata.json}; README; TABLE_INDEX; metadata/table_index; reproducibility/mixed_precision_update; SHA256SUMS; SEAL",
        locked_policy=csum["locked_policy"], fp32fast_passed=csum["fp32fast_passed"],
        q30_locked_test_passed=bool(test_sum["test_passed"]),
        q30_official_paper_policy=test_sum["official_paper_policy"],
        complexity_summary_sha256=sha256(complex_summary_path),
        policy_lock_sha256=sha256(lock_path),
    )
    (NEW / "SEAL.json").write_text(json.dumps(seal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("EXPORT_UPDATE_OK", NEW, "rows", len(out_rows), "manifest", mf_sha, "entries", mf_n,
          "original_unchanged", orig_mf_after == ORIG_MANIFEST_SHA, flush=True)


if __name__ == "__main__":
    main()
