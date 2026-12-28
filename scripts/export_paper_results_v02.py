#!/usr/bin/env python3
"""Export the sealed paper results into the independent PAPER_RESULTS_V02 tree.

Read-only with respect to all sealed result roots.  Every exported table has
CSV, Markdown, LaTeX and a structured metadata JSON recording model identity,
evaluation protocol, statistical caliber, data sources and SHA256 hashes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path("/root/Qtt/MTRC-IPT-Results/PAPER_RESULTS_V02")
RESULTS = Path("/root/Qtt/MTRC-IPT-Results")
SEALED = RESULTS / "final_test/20261225T103327Z-0027e64"
PF = RESULTS / "paper_finalization/20261226T024857Z"
WS = Path("/root/Qtt/MTRC-IPT-PaperFinalization-20261226")
GEN_RUN = PF / "general_aux_q/runs/general-auxq-20261226T024857Z"
GEN_STATUS = json.loads((GEN_RUN / "status.json").read_text())
assert GEN_STATUS.get("state") == "completed", GEN_STATUS
GEN_EVAL = Path(GEN_STATUS["directory"])
SEALED_MANIFEST_SHA = "55f8f485f63e27c73b6334a74e8ab3e9a38395d1712d539498164e023fe9b5e1"
GEN_MANIFEST = RESULTS / "manifests/general/9eead46b7d37a17c9c791244925491cba38638a7f4b780be83fb9c36caca0e1c.csv"
Q_MANIFESTS = {
    "Q06": RESULTS / "manifests/Q06/61d9b67b7614d8d8d92c8f4ed841888c72e9b9a74df084b08ef765c026b521a4.csv",
    "Q12": RESULTS / "manifests/Q12/b320a9a9545fba75fe0b88848c748d211dc6858556da35d6aaeb7b4d267183e4.csv",
    "Q18": RESULTS / "manifests/Q18/fbdc633c2b1ccea90b890e83a49cd7cc11b41cbbe1ec2b2a26226b530320f9ac.csv",
    "Q30": RESULTS / "manifests/Q30/40a0e60d6c7505745e838a1f608c46adf63abe170f0c1e9ecf2698a0bbcaf14c.csv",
}
SEVS = ("Q06", "Q12", "Q18", "Q30")
REGIONS = ("full", "blind", "interior", "depth_2_4", "depth_4_6", "depth_ge6", "boundary", "non_blind")
REGION_LABELS = {
    "full": "Full", "blind": "Blind", "interior": "Interior",
    "depth_2_4": "Depth 2-4", "depth_4_6": "Depth 4-6", "depth_ge6": "Depth >=6",
    "boundary": "Boundary", "non_blind": "Non-blind",
}
SEALED_METHODS = (
    ("spatial_res", "Spatial Res"),
    ("exp07", "Exp07 Geometry"),
    ("exp15", "Exp15"),
    ("exp16_f", "Exp16-F"),
    ("exp16_aux_shuffle", "Exp16-AUX-SHUFFLE"),
    ("exp16_aux_q", "Exp16-AUX-Q (final)"),
)
CONTROLS = (
    ("exp16_learned_direct", "Learned Direct Reconstruction"),
    ("exp16_point_sampling_1x1", "Point Sampling (1x1)"),
    ("exp16_without_explicit_differences", "Without Explicit Differences"),
    ("exp16_zero_flow_sampling", "Zero-Flow Sampling"),
)
EXT_GENERAL = (
    ("bpcnet_general", "BPCNet Exp01 (General-only)"),
    ("wbtsn_general", "WBTSN Exp02 (General-only)"),
    ("edvr_general", "EDVR Exp03 (General-only)"),
    ("basicvsrpp_general", "BasicVSR++ Exp09 (General-only, balanced)"),
)
EXT_BLOCK = (
    ("bpcnet_block", "BPCNet Exp11 (Block-finetuned)"),
    ("wbtsn_block", "WBTSN Exp12 (Block-finetuned)"),
    ("edvr_block", "EDVR Exp13 (Block-finetuned)"),
    ("basicvsrpp_block", "BasicVSR++ Exp14 (Block-finetuned)"),
)

HASH_CACHE: dict[str, str] = {}
SOURCES: dict[str, dict] = OrderedDict()
TABLES: list[dict] = []
MODEL_IDENTITIES: dict[str, dict] = OrderedDict()


def sha256_file(path) -> str:
    key = str(Path(path))
    if key not in HASH_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        HASH_CACHE[key] = h.hexdigest()
    return HASH_CACHE[key]


def use_source(path, role: str, table_id: str | None = None) -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing source asset: {p}")
    key = str(p)
    h = sha256_file(p)
    entry = SOURCES.setdefault(key, {"path": key, "sha256": h, "roles": [], "tables": []})
    if role not in entry["roles"]:
        entry["roles"].append(role)
    if table_id and table_id not in entry["tables"]:
        entry["tables"].append(table_id)
    out = {"path": key, "sha256": h, "role": role}
    return out


def rj(path, role="json", table_id=None):
    use_source(path, role, table_id)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rc(path, role="csv", table_id=None):
    use_source(path, role, table_id)
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv_raw(path: Path, rows: list[dict], fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def col(key, md, tex=None, kind="float", decimals=4, signed=False):
    return dict(key=key, md=md, tex=tex if tex is not None else md,
                kind=kind, decimals=decimals, signed=signed)


def fmt_cell(v, c):
    if v is None or v == "":
        return ""
    if c["kind"] == "text":
        return str(v)
    if c["kind"] == "int":
        return str(int(round(float(v))))
    x = float(v)
    if c["decimals"] == 0:
        return str(int(round(x)))
    s = f"{x:.{c['decimals']}f}"
    if c["signed"] and x >= 0:
        s = "+" + s
    return s


def csv_val(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    return v


def tex_escape(s) -> str:
    s = str(s)
    repl = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "×": r"$\times$", "≥": r"$\geq$", "≤": r"$\leq$",
        "–": "--", "—": "---", "α": r"$\alpha$", "Δ": r"$\Delta$",
        "→": r"$\rightarrow$",
    }
    return "".join(repl.get(ch, ch) for ch in s)


def md_escape(s) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def md_table(cols, rows):
    out = ["| " + " | ".join(md_escape(c["md"]) for c in cols) + " |",
           "|" + "|".join("---:" if c["kind"] in ("float", "int") else "---" for c in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(md_escape(fmt_cell(r.get(c["key"]), c)) for c in cols) + " |")
    return "\n".join(out)


def identity_lines(ids):
    out = []
    for m in ids:
        ck = m.get("checkpoint_sha256")
        if isinstance(ck, (list, tuple)):
            ck = ", ".join(str(x) for x in ck)
        out.append(f"- `{m.get('method_id')}` — {m.get('label')} | kind: {m.get('kind')} | "
                   f"checkpoint: `{ck}` | {m.get('identity_notes', '')}")
    return "\n".join(out)


def make_table_metadata(table_id, title, description, model_ids, evaluation_protocol,
                        statistical_caliber, data_sources, notes=None, extra=None):
    return dict(
        table_id=table_id,
        title=title,
        description=description,
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        model_identities=model_ids,
        evaluation_protocol=evaluation_protocol,
        statistical_caliber=statistical_caliber,
        source_sealed_root=str(SEALED),
        source_sealed_manifest=str(SEALED / "logs/EXP16_FINAL_RESULTS_SHA256SUMS.txt"),
        source_sealed_manifest_sha256=SEALED_MANIFEST_SHA,
        source_paper_finalization_root=str(PF),
        data_sources=data_sources,
        notes=notes or [],
        extra=extra or {},
    )


def emit_table(table_id, folder_name, slug, title, description, cols, rows, metadata):
    folder = ROOT / "tables" / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / f"{slug}.csv"
    md_path = folder / f"{slug}.md"
    tex_path = folder / f"{slug}.tex"
    meta_path = folder / f"{slug}.metadata.json"
    # CSV full precision
    csv_rows = [{c["key"]: csv_val(r.get(c["key"])) for c in cols} for r in rows]
    write_csv_raw(csv_path, csv_rows, [c["key"] for c in cols])
    # Markdown
    lines = [f"# {title}", "", description, "", "## Table", "", md_table(cols, rows), ""]
    lines.append("## 模型身份 (Model identities)")
    lines.append("")
    lines.append(identity_lines(metadata["model_identities"]))
    lines.append("")
    lines.append("## 评价协议 (Evaluation protocol)")
    lines.append("")
    lines.append(str(metadata["evaluation_protocol"]))
    lines.append("")
    lines.append("## 统计口径 (Statistical caliber)")
    lines.append("")
    lines.append(str(metadata["statistical_caliber"]))
    lines.append("")
    lines.append("## 数据来源与 SHA256 (Data sources and SHA256)")
    lines.append("")
    lines.append("| 文件 | 角色 | SHA256 |")
    lines.append("|---|---|---|")
    for s in metadata["data_sources"]:
        lines.append(f"| `{s['path']}` | {md_escape(s['role'])} | `{s['sha256']}` |")
    lines.append("")
    if metadata.get("notes"):
        lines.append("## 备注与限制 (Notes and limitations)")
        lines.append("")
        for n in metadata["notes"]:
            lines.append(f"- {n}")
        lines.append("")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # LaTeX
    tex = []
    tex.append(f"% Table: {title}")
    tex.append(f"% Description: {description}")
    tex.append("% Model identities:")
    for m in metadata["model_identities"]:
        ck = m.get("checkpoint_sha256")
        if isinstance(ck, (list, tuple)):
            ck = ", ".join(str(x) for x in ck)
        tex.append(f"%   {m.get('method_id')} | {m.get('label')} | kind={m.get('kind')} | "
                   f"checkpoint={ck} | {m.get('identity_notes', '')}")
    tex.append(f"% Evaluation protocol: {metadata['evaluation_protocol']}")
    tex.append(f"% Statistical caliber: {metadata['statistical_caliber']}")
    tex.append("% Data sources and SHA256:")
    for s in metadata["data_sources"]:
        tex.append(f"%   {s['path']} | {s['role']} | {s['sha256']}")
    for n in metadata.get("notes") or []:
        tex.append(f"% Note: {n}")
    align = "".join("l" if c["kind"] == "text" else "r" for c in cols)
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\centering")
    tex.append(r"\small")
    tex.append(f"\\caption{{{tex_escape(title)}}}")
    tex.append(f"\\label{{tab:{table_id}}}")
    tex.append(f"\\begin{{tabular}}{{{align}}}")
    tex.append(r"\hline")
    tex.append(" & ".join(tex_escape(c["tex"]) for c in cols) + r" \\")
    tex.append(r"\hline")
    for r in rows:
        tex.append(" & ".join(tex_escape(fmt_cell(r.get(c["key"]), c)) for c in cols) + r" \\")
    tex.append(r"\hline")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")
    # Metadata JSON (with output hashes)
    metadata = dict(metadata)
    metadata["row_count"] = len(rows)
    metadata["columns"] = [dict(key=c["key"], display=c["md"], kind=c["kind"],
                                 decimals=c["decimals"], signed=c["signed"]) for c in cols]
    metadata["output_files"] = {
        "csv": {"file": str(csv_path.relative_to(ROOT)), "sha256": sha256_file(csv_path)},
        "markdown": {"file": str(md_path.relative_to(ROOT)), "sha256": sha256_file(md_path)},
        "latex": {"file": str(tex_path.relative_to(ROOT)), "sha256": sha256_file(tex_path)},
    }
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    TABLES.append(dict(
        table_id=table_id, title=title, folder=str(folder.relative_to(ROOT)),
        rows=len(rows), csv=str(csv_path.relative_to(ROOT)),
        markdown=str(md_path.relative_to(ROOT)), latex=str(tex_path.relative_to(ROOT)),
        metadata_json=str(meta_path.relative_to(ROOT)),
        csv_sha256=sha256_file(csv_path),
        markdown_sha256=sha256_file(md_path),
        latex_sha256=sha256_file(tex_path),
        metadata_sha256=sha256_file(meta_path),
    ))
    return metadata


def add_model(mid, label, kind, checkpoint=None, training_dataset="", adaptation="",
              run_dir="", selection=None, identity_notes="", extra=None):
    MODEL_IDENTITIES[mid] = dict(
        method_id=mid, label=label, kind=kind, checkpoint_sha256=checkpoint,
        training_dataset=training_dataset, adaptation=adaptation, run_dir=run_dir,
        selection=selection, identity_notes=identity_notes, extra=extra or {},
    )


# ---------------------------------------------------------------------------
# Source metadata and model registry
# ---------------------------------------------------------------------------
sealed_check = subprocess.run(
    ["sha256sum", "-c", str(SEALED / "logs/EXP16_FINAL_RESULTS_SHA256SUMS.txt")],
    cwd=SEALED, text=True, capture_output=True)
SEALED_ORIGINAL_VERIFIED = sealed_check.returncode == 0
use_source(SEALED / "logs/EXP16_FINAL_RESULTS_SHA256SUMS.txt", "sealed original SHA256 manifest", "metadata")
use_source(SEALED / "logs/SEALED_STATUS.json", "sealed original status", "metadata")

eval_summary = rj(SEALED / "evaluation/evaluation_summary.json", "sealed formal evaluation summary", "01")
pooled_rows_sealed = rc(SEALED / "evaluation/metrics/pooled_metrics.csv", "sealed pooled metrics", "01")
per_image_sealed = rc(SEALED / "evaluation/metrics/per_image_metrics.csv", "sealed per-image metrics", "10")
per_seq_sealed = rc(SEALED / "evaluation/metrics/per_sequence_metrics.csv", "sealed per-sequence metrics", "10")
exp07_verify = rj(SEALED / "evaluation/reuse/exp07_archive_verification.json", "archived Exp07 verification", "01")
rel_rows = rc(SEALED / "analysis/reliability_ablation_pooled.csv", "sealed reliability ablation pooled", "06")
rel_summary = rj(SEALED / "analysis/reliability_ablation_summary.json", "sealed reliability ablation summary", "06")
sealed_complexity = rj(SEALED / "complexity/complexity_summary.json", "sealed complexity summary", "08")
sealed_complexity_rows = rc(SEALED / "complexity/complexity_table.csv", "sealed complexity table", "08")

gen_target = rj(GEN_EVAL / "general/target.json", "General target provenance", "01")
gen_report = rj(GEN_EVAL / "report.json", "General evaluation report", "01")
gen_nodes = {}
for node in ("input", "spatial_res", "full"):
    gen_nodes[node] = rj(GEN_EVAL / "general" / node / "summary.json", f"General {node} summary", "01")
    use_source(GEN_EVAL / "general" / node / "per_image_metrics.csv", f"General {node} per-image metrics", "10")
    use_source(GEN_EVAL / "general" / node / "per_sequence_metrics.csv", f"General {node} per-sequence metrics", "10")
use_source(GEN_EVAL / "general/manifest.csv", "General evaluation centers manifest copy", "10")
use_source(GEN_EVAL / "general/predictions_sha256.csv", "General prediction SHA256 index", "10")
use_source(GEN_MANIFEST, "General canonical 461-center manifest", "01")

# External metadata
ext_root = {}
for spec, _ in EXT_GENERAL + EXT_BLOCK:
    ext_root[spec] = rj(PF / "external_eval" / spec / "summary.json", f"external {spec} root summary", "11")

# Control metadata
controls_meta = {}
for arm, label in CONTROLS:
    root = PF / "controls" / f"{arm}-20261226T024857Z"
    ev = PF / "control_eval" / arm / "Q30"
    controls_meta[arm] = dict(
        run=root, eval=ev,
        selected=rj(root / "selected.json", f"{arm} selection", "05"),
        snapshot=rj(root / "config_snapshot.json", f"{arm} config snapshot", "05"),
        summary=rj(ev / "summary.json", f"{arm} Q30 evaluation summary", "05"),
        pooled=rc(ev / "pooled_metrics.csv", f"{arm} Q30 pooled metrics", "05"),
        per_img=rc(ev / "per_image_metrics.csv", f"{arm} Q30 per-image metrics", "10"),
        per_seq=rc(ev / "per_sequence_metrics.csv", f"{arm} Q30 per-sequence metrics", "10"),
    )

# Aligned metadata
aligned_sel = rj(PF / "aligned_fusion/selected_alpha.json", "Aligned Mean/Median alpha selection", "03")
aligned_summary = rj(PF / "aligned_fusion/summary.json", "Aligned Mean/Median evaluation summary", "03")
aligned_pooled = {}
for m in ("spatial_res", "aligned_mean", "aligned_median"):
    aligned_pooled[m] = rc(PF / "aligned_fusion/Q30" / m / "pooled_metrics.csv",
                           f"Aligned {m} Q30 pooled metrics", "03")
    use_source(PF / "aligned_fusion/Q30" / m / "per_image_metrics.csv", f"Aligned {m} per-image metrics", "10")
    use_source(PF / "aligned_fusion/Q30" / m / "per_sequence_metrics.csv", f"Aligned {m} per-sequence metrics", "10")
    use_source(PF / "aligned_fusion/Q30" / m / "per_image_summary.csv", f"Aligned {m} per-image summary", "10")
    use_source(PF / "aligned_fusion/Q30" / m / "prediction_hashes.csv", f"Aligned {m} prediction hashes", "10")
for p in ("validation_alpha_selection.csv",):
    use_source(PF / "aligned_fusion" / p, "Aligned validation alpha selection", "03")

# IBPD metadata
ibpd_root = PF / "ibpd"
ibpd_summary = rj(ibpd_root / "summary.json", "IBPD summary", "07")
ibpd_gen = rj(ibpd_root / "summary_general.json", "IBPD General summary", "07")
ibpd_q30 = rj(ibpd_root / "summary_q30.json", "IBPD Q30 summary", "07")
for f in ("per_image_general.csv", "per_image_q30.csv", "per_sequence_general_raw.csv",
          "per_sequence_general_fill.csv", "per_sequence_q30_raw.csv", "per_sequence_q30_fill.csv"):
    use_source(ibpd_root / f, "IBPD per-image/per-sequence metrics", "10")

# Observation metadata
obs_root = PF / "observation"
obs_diag = rj(obs_root / "availability_diagnostics.json", "Observation availability diagnostics", "09")
obs_summary = rj(obs_root / "summary.json", "Observation availability summary", "09")
obs_rows = rc(obs_root / "observation_availability.csv", "Observation availability summary CSV", "09")
for f in ("per_frame_availability.csv", "availability_per_sequence.csv"):
    use_source(obs_root / f, "Observation availability per-frame/per-sequence metrics", "10")
OBS60_MANIFEST = Path("/root/Qtt/MTRC-Net_Research_Archive_20261217/jstars_revision/EXP03_temporal_robustness/configs/sample_manifest.csv")
use_source(OBS60_MANIFEST, "Original 60-frame Q30 sample manifest", "09")

# Complexity metadata
comp_pair = rj(PF / "complexity/complexity_pair.json", "Unified complexity pair", "08")
comp_recovery = rj(PF / "complexity/complexity_recovery.json", "Complexity recovery record", "08")
comp_basic_detail = rj(PF / "complexity/exp14_basicvsrpp_block.json", "BasicVSR++ complexity detail", "08")
comp_aux_detail = rj(PF / "complexity/exp16_aux_q.json", "AUX-Q complexity detail", "08")
for f in ("timing_exp14_basicvsrpp_block.csv", "timing_exp16_aux_q.csv"):
    use_source(PF / "complexity" / f, "Complexity raw timing CSV", "08")

# Model registry: General
add_model("general_input", "Input (degraded center frame)", "input_baseline", None,
          "general", "none", identity_notes="Degraded center frame as input baseline (uint8).")
add_model("general_spatial_res", "Spatial Res (General AUX-Q run)", "spatial_res_baseline",
          gen_target.get("checkpoint_sha256"),
          "general", "none",
          identity_notes="Y_Res output of frozen spatial restoration branch of the General AUX-Q E18 run; summary inherits run checkpoint SHA; not a separately trained General model.")
add_model("general_aux_q", "MTRC-Net General AUX-Q", "general_aux_q_final",
          gen_target.get("checkpoint_sha256"), "general", "none", run_dir=str(GEN_RUN),
          selection={"epoch": gen_report.get("selected", {}).get("epoch"),
                     "metric": gen_report.get("selected", {}).get("metric"),
                     "value": gen_report.get("selected", {}).get("value")},
          identity_notes=f"General AUX-Q E18; init exp10_general_init.pt SHA 33f38334aa1ac981b3a6b4a2b99b3f1aa8e8d6c86491b5b1516b65398fe030be; frozen SHA {gen_target.get('frozen_sha256')}; full Y_final.")
for spec, label in EXT_GENERAL:
    root = ext_root[spec]
    tg = rj(PF / "external_eval" / spec / "general/summary.json", f"{spec} General summary", "01")
    add_model(spec, label, root.get("kind"), root.get("checkpoint_sha256"),
              tg.get("target"), "none" if root.get("kind") == "general_only" else root.get("kind"),
              run_dir=root.get("run_dir"), selection=root.get("selection"),
              identity_notes=f"locked external General-only checkpoint; model={root.get('model')}; target={tg.get('target')}; "
                             f"selection=best by validation; no re-training/fine-tuning this round.")
# Model registry: Block sealed
sealed_ck = eval_summary["checkpoint_sha256"]
add_model("spatial_res", "Spatial Res", "spatial_res_baseline", sealed_ck["spatial_res"],
          "block_v1", "none",
          identity_notes="Sealed evaluation_summary checkpoint mapping shares SHA with Exp07 archive; Spatial Res baseline (Y_Res) evaluated in sealed final_test; outputs verified bitwise against archived spatial_res.")
add_model("exp07", "Exp07 Geometry", "geometry_trcm", sealed_ck["exp07"],
          "block_v1", "none",
          identity_notes="Historical full geometry TRCM (no AUX-Q); archived Exp07 predictions verified against TF32-off evaluation (reuse verification all_within_1e-9=true); used as reliability/geometry reference, not final AUX-Q.")
add_model("exp15", "Exp15", "reliability_ablation_model", sealed_ck["exp15"],
          "block_v1", "none",
          identity_notes="Reliability ablation comparison model; sealed formal TF32-off rerun; not final model.")
add_model("exp16_f", "Exp16-F", "reliability_ablation_model", sealed_ck["exp16_f"],
          "block_v1", "none",
          identity_notes="Reliability ablation comparison model; sealed formal TF32-off rerun; not final model.")
add_model("exp16_aux_shuffle", "Exp16-AUX-SHUFFLE", "reliability_aux_shuffle", sealed_ck["exp16_aux_shuffle"],
          "block_v1", "none",
          identity_notes="Same architecture/parameters/init/protocol as AUX-Q with spatial correspondence shuffled; sealed formal TF32-off rerun; not final model.")
add_model("exp16_aux_q", "Exp16-AUX-Q (final)", "final_block_aux_q",
          sealed_ck["exp16_aux_q"], "block_v1", "none",
          identity_notes="LOCKED final Block-v1 AUX-Q E10; checkpoint SHA256 10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a; 9,958,678 params / 3,546,187 trainable; threshold 0.5; paper_fill.")
for arm, label in CONTROLS:
    m = controls_meta[arm]
    sel = m["selected"]
    snap = m["snapshot"]
    add_model(arm, label + " (matched)", "matched_control", sel.get("sha256"), "block_v1", "none",
              run_dir=str(m["run"]),
              selection={"epoch": sel.get("epoch"), "val_loss": sel.get("val_loss"),
                         "loss_name": sel.get("loss_name")},
              identity_notes=f"H0 stage3_init.pt SHA 1aa7bae23c7577ee7699dad84f4b7b1f7b1054145b317781fdf7354fff870b28; "
                             f"sampling={snap.get('sampling_mode')}, explicit_differences={snap.get('explicit_differences')}, "
                             f"reconstruction_mode={snap.get('reconstruction_mode')}, zero_motion_flow={snap.get('zero_motion_flow')}; "
                             f"same 477 trainable tensors/3,546,187 params, 10 epochs/2,640 updates, seed 1234; selected strictly by min validation loss "
                             f"({sel.get('loss_name')}={sel.get('val_loss')}).")
for spec, label in EXT_BLOCK:
    root = ext_root[spec]
    add_model(spec, label, root.get("kind"), root.get("checkpoint_sha256"),
              "block_v1", "block_finetuned", run_dir=root.get("run_dir"),
              selection=root.get("selection"),
              identity_notes=f"locked external Block-finetuned checkpoint(s); model={root.get('model')}; no re-training/fine-tuning this round.")
add_model("aligned_mean", "Aligned Mean Fusion (probe, alpha=0.5)", "aligned_probe_fusion",
          aligned_summary.get("checkpoint_sha256"), "block_v1", "none",
          identity_notes="Non-exact one-variable baseline: final AUX-Q motion field; probe skips learned soft Q/aux_proj and neighbor IBPD reliability branch; candidate validity = vgeo * hard center-IBPD blind_valid; alpha=0.5 selected on 316 validation centers; not a separately trained model.")
add_model("aligned_median", "Aligned Median Fusion (probe, alpha=0.5)", "aligned_probe_fusion",
          aligned_summary.get("checkpoint_sha256"), "block_v1", "none",
          identity_notes="Non-exact one-variable baseline: final AUX-Q motion field; probe skips learned soft Q/aux_proj and neighbor IBPD reliability branch; candidate validity = vgeo * hard center-IBPD blind_valid; alpha=0.5 selected on 316 validation centers; not a separately trained model.")

# Protocols / calibers
GENERAL_PROTOCOL = (
    "Explicit FP32, TF32 disabled (cuDNN and matmul), float32_matmul_precision=highest, "
    "deterministic algorithms enabled (warn_only), autocast disabled; 512x640 full-frame, batch 1, no tiling; "
    "5-frame windows centered at each of the 461 canonical General centers; locked checkpoints; external models use their "
    "locked original adapter/input convention without weight/structure/hyperparameter changes; target threshold fixed 0.5 for MTRC models."
)
GENERAL_CALIBER = (
    "General protocol: prediction is quantized to uint8 as round(raw*255) (input baseline already uint8). "
    "PSNR and SSIM are computed per image against uint8 GT and averaged over 461 images (arithmetic mean of per-image values; "
    "NOT pooled SSE). Blind MAE, Blind RMSE, Blind PSNR and Blind OR@5/10/20 are pooled over all blind pixels of all 461 images "
    "(uint8 prediction vs uint8 GT, float64 accumulation): Blind PSNR = 10*log10(255^2 / max(MSE_blind, 1e-12)); "
    "OR@t = 100 * (#blind pixels with |err| < t gray levels) / N_blind, t in {5,10,20} gray levels. "
    "General per-image mean PSNR must not be mixed with Block-v1 pooled PSNR."
)
BLOCK_PROTOCOL = (
    "Explicit FP32, TF32 disabled (cuDNN and matmul), float32_matmul_precision=highest, deterministic algorithms enabled "
    "(warn_only), autocast disabled; 512x640 full-frame, batch 1, no tiling; 5-frame windows centered at each of the 461 canonical centers; "
    "locked checkpoints; paper_fill with threshold 0.5 for MTRC models. Sealed methods Exp15/Exp16-F/Exp16-AUX-SHUFFLE/Exp16-AUX-Q "
    "and Spatial Res were evaluated TF32-off in sealed final_test; archived Exp07 predictions were verified against TF32-off evaluation "
    "(all_within_1e-9=true) and reused; matched controls and external Block models were newly evaluated in this round with the identical "
    "TF32-off FP32 full-frame protocol."
)
BLOCK_CALIBER = (
    "Block-v1 protocol: prediction is unquantized float32 clamped to [0,1]; error = prediction_float32 * 255 - uint8 GT; "
    "float64 squared error accumulated over all pixels in each region across all 461 centers; "
    "pooled PSNR = 10*log10(255^2 / max(SSE/N, 1e-12)). This is pooled over all pixels, not per-image mean; predictions are NOT "
    "rounded to uint8 before scoring. Regions are formed from GT blind mask after inference (no GT at inference): Full=all pixels; "
    "Blind=GT blind pixels; Interior=connected blind components with area>=21 and distanceTransform depth>=2 (8-connectivity, mask size 5); "
    "Depth 2-4/4-6/>=6 = blind & depth bands [2,4), [4,6), >=6; Boundary=Blind & ~Interior; Non-blind=~Blind. "
    "Block-v1 pooled PSNR must not be mixed with General per-image mean PSNR."
)

# ---------------------------------------------------------------------------
# Table 01 — General all methods + eight metrics
# ---------------------------------------------------------------------------
rows01 = []
field_map_general = [
    ("PSNR_dB", "PSNR (dB)", "psnr", 4),
    ("SSIM", "SSIM", "ssim", 4),
    ("Blind_MAE", "Blind MAE (gray levels)", "blind_mae", 4),
    ("Blind_RMSE", "Blind RMSE (gray levels)", "blind_rmse", 4),
    ("Blind_PSNR_dB", "Blind PSNR (dB)", "blind_psnr", 4),
    ("Blind_OR5_pct", "Blind OR@5 (%)", "blind_operable_rate_5", 2),
    ("Blind_OR10_pct", "Blind OR@10 (%)", "blind_operable_rate_10", 2),
    ("Blind_OR20_pct", "Blind OR@20 (%)", "blind_operable_rate_20", 2),
]
cols01 = [col("Method", "Method", "Method", "text")] + [
    col(k, m, k, "float", d) for k, m, _, d in field_map_general
]
general_rows_spec = [
    ("general_input", "Input", gen_nodes["input"]["values"]),
    ("general_spatial_res", "Spatial Res", gen_nodes["spatial_res"]["values"]),
    ("general_aux_q", "MTRC-Net (General AUX-Q)", gen_nodes["full"]["values"]),
]
for spec, label in EXT_GENERAL:
    tg = rj(PF / "external_eval" / spec / "general/summary.json", f"{spec} General summary", "01")
    general_rows_spec.append((spec, label, tg["values"]))
for mid, label, vals in general_rows_spec:
    r = {"Method": label}
    for k, _, key, _ in field_map_general:
        r[k] = vals.get(key)
    rows01.append(r)
ids01 = [MODEL_IDENTITIES[m] for m, _, _ in general_rows_spec]
sources01 = []
for node in ("input", "spatial_res", "full"):
    for p in (GEN_EVAL / "general" / node / "summary.json", GEN_EVAL / "general" / node / "per_image_metrics.csv",
              GEN_EVAL / "general" / node / "per_sequence_metrics.csv"):
        sources01.append(use_source(p, f"General {node} evaluation", "01"))
for p in (GEN_EVAL / "general/target.json", GEN_EVAL / "report.json", GEN_EVAL / "tables_general.json",
          GEN_MANIFEST):
    sources01.append(use_source(p, "General provenance/manifest", "01"))
for spec, _ in EXT_GENERAL:
    for p in (PF / "external_eval" / spec / "summary.json",
              PF / "external_eval" / spec / "general/summary.json",
              PF / "external_eval" / spec / "general/per_image_metrics.csv",
              PF / "external_eval" / spec / "general/per_sequence_metrics.csv"):
        sources01.append(use_source(p, f"{spec} General evaluation", "01"))
meta01 = make_table_metadata(
    "01_general_all_methods",
    "General dataset: all unified methods and eight evaluation metrics",
    "General 461-center formal test results under explicit FP32/TF32-off; PSNR/SSIM are per-image averages, blind metrics are pooled over blind pixels.",
    ids01, GENERAL_PROTOCOL, GENERAL_CALIBER, sources01,
    notes=[
        "General AUX-Q minus Spatial Res: Full PSNR -0.000268 dB, Blind PSNR -0.000137 dB; no gain, preserved as a negative result.",
        "All external General-only methods were re-evaluated under the unified FP32/TF32-off protocol using locked checkpoints; no weak/old versions substituted.",
        "Old paper General MTRC 42.806 dB and Spatial Res 41.967 dB cannot be verified (weights/outputs/logs missing) and are excluded from this formal table.",
        "Input baseline is the degraded center frame; Spatial Res row is the frozen spatial restoration output from the General AUX-Q E18 run.",
    ],
    extra={"manifest_sha256": gen_target.get("manifest_sha256"),
           "ids_sha256": gen_target.get("ids_sha256"), "centers": gen_target.get("centers")},
)
emit_table("01_general_all_methods", "01_general_all_methods", "01_general_all_methods",
           "General Dataset: All Unified Methods and Eight Metrics",
           "General 461 centers, unified explicit FP32/TF32-off evaluation; per-image mean PSNR/SSIM and pooled blind metrics.",
           cols01, rows01, meta01)

# ---------------------------------------------------------------------------
# Assemble Block-v1 unified Q30 / four-tier data
# ---------------------------------------------------------------------------
block_q30_all: dict[str, dict[str, float]] = OrderedDict()
block_full: dict[str, dict[str, float]] = OrderedDict()
for m, _ in SEALED_METHODS:
    block_q30_all[m] = {r: eval_summary["pooled"]["Q30"][m][r]["psnr"] for r in REGIONS}
    block_full[m] = {sev: eval_summary["pooled"][sev][m]["full"]["psnr"] for sev in SEVS}
for arm, _ in CONTROLS:
    vals = {r["region"]: float(r["psnr"]) for r in controls_meta[arm]["pooled"]}
    block_q30_all[arm] = {r: vals[r] for r in REGIONS}
    block_full[arm] = {"Q30": vals["full"]}
for spec, _ in EXT_BLOCK:
    block_q30_all[spec] = {}
    block_full[spec] = {}
    for sev in SEVS:
        tg = rj(PF / "external_eval" / spec / sev / "summary.json", f"{spec} {sev} summary", "02")
        block_q30_all[spec][sev] = None  # fill only Q30 below
        block_full[spec][sev] = tg["pooled"]["full"]["psnr"]
        if sev == "Q30":
            for r in REGIONS:
                block_q30_all[spec][r] = tg["pooled"][r]["psnr"]
for m in ("aligned_mean", "aligned_median"):
    vals = {r["region"]: float(r["psnr"]) for r in aligned_pooled[m]}
    # aligned is only used in Q30 tables, not in block_full four-tier
    block_q30_all[m] = {r: vals[r] for r in REGIONS}
# remove placeholder None sev keys from block_q30_all for external (we only need regions)
for spec, _ in EXT_BLOCK:
    block_q30_all[spec].pop("Q06", None)
    block_q30_all[spec].pop("Q12", None)
    block_q30_all[spec].pop("Q18", None)
    block_q30_all[spec].pop("Q30", None)

# Table 02 — four severity Full PSNR
cols02 = [col("Method", "Method", "Method", "text")] + [
    col(f"{sev}_Full_PSNR_dB", f"{sev} Full PSNR (dB)", f"{sev} Full PSNR (dB)", "float", 4) for sev in SEVS
]
rows02 = []
order02 = [m for m, _ in SEALED_METHODS] + [s for s, _ in EXT_BLOCK]
label_by_id = {m: l for m, l in SEALED_METHODS}
label_by_id.update({s: l for s, l in EXT_BLOCK})
for mid in order02:
    r = {"Method": label_by_id[mid]}
    for sev in SEVS:
        r[f"{sev}_Full_PSNR_dB"] = block_full[mid].get(sev)
    rows02.append(r)
sources02 = [use_source(SEALED / "evaluation/evaluation_summary.json", "sealed formal evaluation summary", "02"),
             use_source(SEALED / "evaluation/metrics/pooled_metrics.csv", "sealed pooled metrics", "02"),
             use_source(SEALED / "evaluation/reuse/exp07_archive_verification.json", "archived Exp07 reuse verification", "02")]
for spec, _ in EXT_BLOCK:
    for sev in SEVS:
        sources02.append(use_source(PF / "external_eval" / spec / sev / "summary.json", f"{spec} {sev} summary", "02"))
ids02 = [MODEL_IDENTITIES[m] for m in order02 if m in MODEL_IDENTITIES]
meta02 = make_table_metadata(
    "02_block_four_severity_full_psnr",
    "Block-v1 four-severity Full pooled PSNR",
    "Q06/Q12/Q18/Q30 (461 centers each) Full pooled PSNR under unified explicit FP32/TF32-off.",
    ids02, BLOCK_PROTOCOL, BLOCK_CALIBER, sources02,
    notes=[
        "Matched controls (Learned Direct / Point Sampling / Without Explicit Differences / Zero-Flow) were evaluated on Q30 only per authorization; they are reported in table 03/04/05 and are not imputed into Q06-Q18.",
        "BasicVSR++ Exp14 (Block-finetuned) is higher than AUX-Q at all four tiers (Q30 Full +0.856304 dB); retained unchanged.",
        "Sealed Spatial Res/Exp07/Exp15/Exp16-F/Exp16-AUX-SHUFFLE/Exp16-AUX-Q values come from sealed final_test; Exp07 archive reuse was verified with max diff <=1e-9.",
        "Old paper Q30 29.380 dB and old General results are unverified historical values and excluded from this formal table.",
    ],
    extra={"manifests": eval_summary.get("manifests")},
)
emit_table("02_block_four_severity_full_psnr", "02_block_four_severity_full_psnr", "02_block_four_severity_full_psnr",
           "Block-v1 Four-Severity Full Pooled PSNR",
           "Unified explicit FP32/TF32-off; pooled PSNR over all pixels of each Q06/Q12/Q18/Q30 461-center test set.",
           cols02, rows02, meta02)

# Table 03 — Q30 fusion strategies
cols03 = [col("Method", "Method", "Method", "text")] + [
    col(f"{r}_PSNR_dB", f"{REGION_LABELS[r]} PSNR (dB)", f"{REGION_LABELS[r]} PSNR (dB)", "float", 4)
    for r in ("full", "blind", "interior", "depth_ge6", "boundary", "non_blind")
] + [
    col("Delta_Full_vs_AUXQ_dB", "Delta Full vs AUX-Q (dB)", "Delta Full vs AUX-Q (dB)", "float", 4, signed=True)
]
fusion_ids = [m for m, _ in SEALED_METHODS] + [a for a, _ in CONTROLS] + ["aligned_mean", "aligned_median"]
fusion_labels = {m: l for m, l in SEALED_METHODS}
fusion_labels.update({a: l + " (matched)" for a, l in CONTROLS})
fusion_labels.update({"aligned_mean": "Aligned Mean Fusion (probe, alpha=0.5)",
                      "aligned_median": "Aligned Median Fusion (probe, alpha=0.5)"})
rows03 = []
for mid in fusion_ids:
    vals = block_q30_all[mid]
    r = {"Method": fusion_labels[mid]}
    for reg in ("full", "blind", "interior", "depth_ge6", "boundary", "non_blind"):
        r[f"{reg}_PSNR_dB"] = vals[reg]
    r["Delta_Full_vs_AUXQ_dB"] = vals["full"] - block_q30_all["exp16_aux_q"]["full"]
    rows03.append(r)
sources03 = [use_source(SEALED / "evaluation/evaluation_summary.json", "sealed formal evaluation summary", "03"),
             use_source(SEALED / "evaluation/metrics/pooled_metrics.csv", "sealed pooled metrics", "03")]
for arm, _ in CONTROLS:
    for p in (PF / "control_eval" / arm / "Q30/summary.json",
              PF / "control_eval" / arm / "Q30/pooled_metrics.csv"):
        sources03.append(use_source(p, f"{arm} Q30 evaluation", "03"))
for p in (PF / "aligned_fusion/selected_alpha.json", PF / "aligned_fusion/summary.json",
          PF / "aligned_fusion/validation_alpha_selection.csv"):
    sources03.append(use_source(p, "Aligned fusion selection/summary", "03"))
for m in ("spatial_res", "aligned_mean", "aligned_median"):
    sources03.append(use_source(PF / "aligned_fusion/Q30" / m / "pooled_metrics.csv", f"Aligned {m} pooled metrics", "03"))
meta03 = make_table_metadata(
    "03_q30_fusion_strategies",
    "Q30 fusion strategy comparison",
    "Q30 unified pooled PSNR for residual/geometry/learned/direct/point/zero-flow and aligned mean/median fusion strategies (alpha=0.5 frozen on validation).",
    [MODEL_IDENTITIES[m] for m in fusion_ids], BLOCK_PROTOCOL, BLOCK_CALIBER, sources03,
    notes=[
        "Aligned Mean/Median: alpha=0.5 for both selected on 316 validation centers by max Interior PSNR, tie-break Full PSNR, then larger alpha; probe uses final AUX-Q motion field, skips learned soft Q/aux_proj and neighbor IBPD reliability branch; no valid-candidate fallback is Y_Res.",
        "Aligned Spatial Res probe predictions were verified elementwise equal to sealed archived Spatial Res on all 461 Q30 frames; it is not duplicated as a separate row (identical to Spatial Res).",
        "All strategies below AUX-Q Q30 Full PSNR (33.199657 dB); all negative/positive results retained.",
    ],
    extra={"selected_alpha": aligned_sel.get("selected"), "alpha_selection_rule": aligned_sel.get("selection_rule"),
           "aligned_val_manifest_sha256": aligned_sel.get("val_manifest_sha256")},
)
emit_table("03_q30_fusion_strategies", "03_q30_fusion_strategies", "03_q30_fusion_strategies",
           "Q30 Fusion Strategy Comparison",
           "Q30 461 centers, unified explicit FP32/TF32-off pooled PSNR across key regions.",
           cols03, rows03, meta03)

# Table 04 — Q30 all depth/regions PSNR for all methods
all_q30_ids = [m for m, _ in SEALED_METHODS] + [a for a, _ in CONTROLS] + [s for s, _ in EXT_BLOCK] + ["aligned_mean", "aligned_median"]
all_q30_labels = {m: l for m, l in SEALED_METHODS}
all_q30_labels.update({a: l + " (matched)" for a, l in CONTROLS})
all_q30_labels.update({s: l for s, l in EXT_BLOCK})
all_q30_labels.update({"aligned_mean": "Aligned Mean Fusion (probe, alpha=0.5)",
                       "aligned_median": "Aligned Median Fusion (probe, alpha=0.5)"})
cols04 = [col("Method", "Method", "Method", "text")] + [
    col(f"{r}_PSNR_dB", f"{REGION_LABELS[r]} PSNR (dB)", f"{REGION_LABELS[r]} PSNR (dB)", "float", 4) for r in REGIONS
]
rows04 = []
for mid in all_q30_ids:
    r = {"Method": all_q30_labels[mid]}
    for reg in REGIONS:
        r[f"{reg}_PSNR_dB"] = block_q30_all[mid][reg]
    rows04.append(r)
sources04 = [use_source(SEALED / "evaluation/evaluation_summary.json", "sealed formal evaluation summary", "04"),
             use_source(SEALED / "evaluation/metrics/pooled_metrics.csv", "sealed pooled metrics", "04")]
for arm, _ in CONTROLS:
    for p in (PF / "control_eval" / arm / "Q30/summary.json",
              PF / "control_eval" / arm / "Q30/pooled_metrics.csv"):
        sources04.append(use_source(p, f"{arm} Q30 evaluation", "04"))
for spec, _ in EXT_BLOCK:
    sources04.append(use_source(PF / "external_eval" / spec / "Q30/summary.json", f"{spec} Q30 summary", "04"))
for m in ("spatial_res", "aligned_mean", "aligned_median"):
    sources04.append(use_source(PF / "aligned_fusion/Q30" / m / "pooled_metrics.csv", f"Aligned {m} pooled metrics", "04"))
meta04 = make_table_metadata(
    "04_q30_depth_regions_psnr",
    "Q30 depth and region pooled PSNR (all unified methods)",
    "Q30 461 centers: Full, Blind, Interior, Depth 2-4, Depth 4-6, Depth >=6, Boundary and Non-blind pooled PSNR.",
    [MODEL_IDENTITIES[m] for m in all_q30_ids], BLOCK_PROTOCOL, BLOCK_CALIBER, sources04,
    notes=[
        "Region definitions are applied to GT blind mask after inference and are exactly the sealed Block-v1 mask definitions.",
        "External Block models are included as unified re-evaluations; BasicVSR++ Exp14 leads Full/Blind/Interior/Depth>=6 and is retained.",
        "Aligned probes use final AUX-Q motion field with hard center-IBPD validity and alpha=0.5; non-exact one-variable baselines.",
    ],
    extra={"region_pixels": {r["region"]: int(r["pixels"]) for r in rc(SEALED / "evaluation/metrics/pooled_metrics.csv",
                                                                       "sealed pooled metrics pixels", "04") if r["severity"] == "Q30" and r["method"] == "spatial_res"}},
)
emit_table("04_q30_depth_regions_psnr", "04_q30_depth_regions_psnr", "04_q30_depth_regions_psnr",
           "Q30 Depth and Region Pooled PSNR",
           "All unified methods; Q30 461 centers; eight region definitions from sealed Block-v1 protocol.",
           cols04, rows04, meta04)

# 04b region pixels table
region_pixels = {}
for r in rc(SEALED / "evaluation/metrics/pooled_metrics.csv", "sealed pooled metrics region pixels", "04"):
    if r["severity"] == "Q30" and r["method"] == "spatial_res":
        region_pixels[r["region"]] = int(r["pixels"])
region_defs = {
    "full": "All 512x640 pixels.",
    "blind": "GT blind pixels (static blind coords plus flash coords if present; GT used only offline).",
    "interior": "Blind connected components with area >= 21 and distanceTransform L2 depth >= 2 (8-connectivity, mask size 5).",
    "depth_2_4": "Blind pixels with 2 <= depth < 4.",
    "depth_4_6": "Blind pixels with 4 <= depth < 6.",
    "depth_ge6": "Blind pixels with depth >= 6.",
    "boundary": "Blind pixels not in Interior.",
    "non_blind": "Pixels outside GT blind mask.",
}
cols04b = [col("Region", "Region", "Region", "text"), col("Pixels", "Pixels", "Pixels", "int"),
           col("Pct_of_Full", "Percent of Full (%)", "Percent of Full (%)", "float", 4),
           col("Definition", "Definition", "Definition", "text")]
rows04b = [{"Region": REGION_LABELS[r], "Pixels": region_pixels[r],
            "Pct_of_Full": 100.0 * region_pixels[r] / region_pixels["full"],
            "Definition": region_defs[r]} for r in REGIONS]
meta04b = make_table_metadata(
    "04b_q30_region_pixels",
    "Q30 region pixel counts and definitions",
    "Pixel counts of the eight evaluation regions on the Q30 461-center 512x640 test set.",
    [MODEL_IDENTITIES["exp16_aux_q"]], BLOCK_PROTOCOL, BLOCK_CALIBER,
    [use_source(SEALED / "evaluation/metrics/pooled_metrics.csv", "sealed pooled metrics region pixels", "04b")],
    notes=["Pixel counts are identical across all methods evaluated on the common Q30 canonical manifest.",
           "Interior requires component area >=21 and depth >=2; Boundary = Blind & ~Interior; depth bands sum to Blind; Full = Blind + Non-blind."],
)
emit_table("04b_q30_region_pixels", "04_q30_depth_regions_psnr", "04b_q30_region_pixels",
           "Q30 Region Pixel Counts and Definitions",
           "Region pixel counts and mask definitions used by Block-v1 Q30 evaluation.",
           cols04b, rows04b, meta04b)

# Table 05 — core component ablation
core_ids = ["spatial_res", "exp16_aux_q"] + [a for a, _ in CONTROLS]
core_labels = {"spatial_res": "Spatial Res", "exp16_aux_q": "Exp16-AUX-Q (final)"}
core_labels.update({a: l + " (matched)" for a, l in CONTROLS})
cols05 = [col("Method", "Method", "Method", "text")] + [
    col(f"{r}_PSNR_dB", f"{REGION_LABELS[r]} PSNR (dB)", f"{REGION_LABELS[r]} PSNR (dB)", "float", 4) for r in REGIONS
] + [
    col("Delta_Full_vs_AUXQ_dB", "Delta Full vs AUX-Q (dB)", "Delta Full vs AUX-Q (dB)", "float", 4, signed=True),
    col("Delta_Blind_vs_AUXQ_dB", "Delta Blind vs AUX-Q (dB)", "Delta Blind vs AUX-Q (dB)", "float", 4, signed=True),
]
rows05 = []
for mid in core_ids:
    vals = block_q30_all[mid]
    r = {"Method": core_labels[mid]}
    for reg in REGIONS:
        r[f"{reg}_PSNR_dB"] = vals[reg]
    r["Delta_Full_vs_AUXQ_dB"] = vals["full"] - block_q30_all["exp16_aux_q"]["full"]
    r["Delta_Blind_vs_AUXQ_dB"] = vals["blind"] - block_q30_all["exp16_aux_q"]["blind"]
    rows05.append(r)
sources05 = [use_source(SEALED / "evaluation/evaluation_summary.json", "sealed final AUX-Q/Spatial Res summary", "05")]
for arm, _ in CONTROLS:
    for p in (PF / "controls" / f"{arm}-20261226T024857Z/selected.json",
              PF / "controls" / f"{arm}-20261226T024857Z/config_snapshot.json",
              PF / "control_eval" / arm / "Q30/summary.json",
              PF / "control_eval" / arm / "Q30/pooled_metrics.csv"):
        sources05.append(use_source(p, f"{arm} training/evaluation identity", "05"))
control_notes = {
    "exp16_learned_direct": "Learned Direct Reconstruction: same D/V/Q inputs, 72+36 head capacity and center M_b constraint; output sigmoid absolute intensity with direct loss (lambda0=0.2). H0 sigmoid(0)=0.5 is not identity to Y_Res (inherent parameterization difference).",
    "exp16_point_sampling_1x1": "Point Sampling (1x1): same 72+36 layout and parameter count; only 4 center candidates retained, other 32 Q slots exactly zero; aux_proj remains 36->32 bias-free.",
    "exp16_without_explicit_differences": "Without Explicit Differences: V*C replaces V*(C-Y_raw); V, Q and residual target unchanged; same head/aux_proj/init/protocol.",
    "exp16_zero_flow_sampling": "Zero-Flow Sampling: final sampling flow channels 0:2 zeroed once and shared by image candidates, geometry validity and neighbor IBPD probability warp; photometric channels and internal features retained.",
}
meta05 = make_table_metadata(
    "05_core_component_ablation",
    "Final AUX-Q core component ablation and matched controls (Q30)",
    "Strict matched controls trained from common Block H0 with identical budget/protocol, selected on validation only and evaluated once on Q30 461 centers.",
    [MODEL_IDENTITIES[m] for m in core_ids], BLOCK_PROTOCOL, BLOCK_CALIBER, sources05,
    notes=[
        "Common matched protocol: H0 stage3_init.pt SHA 1aa7bae23c7577ee7699dad84f4b7b1f7b1054145b317781fdf7354fff870b28; 1,057 train windows / 316 val centers; batch 4, patch 224, center supervision 128x128; 10 epochs x 264 = 2,640 updates; seed 1234; Adam lr 5e-5; MultiStepLR[10]x0.2 (E1-E10 lr 5e-5); separate mgdf and trc_head norm-0.5 gradient clips; BF16; FP32 paper_l1 lambda0=0.2; validation E1/E5/E10 by strict minimum validation loss (tie earlier); one Q30 test.",
        *[control_notes[a] for a, _ in CONTROLS],
        "All four matched controls have lower Q30 Full PSNR than final AUX-Q; single seed; all negative results retained.",
        "Historical Exp05/06/07 geometry models and missing old Without Motion 28.684 assets are NOT used as final AUX-Q component rows.",
    ],
    extra={"control_flags": {a: {k: controls_meta[a]["snapshot"].get(k) for k in
                                 ("sampling_mode", "explicit_differences", "reconstruction_mode", "zero_motion_flow", "loss_name")}
                             for a, _ in CONTROLS}},
)
emit_table("05_core_component_ablation", "05_core_component_ablation", "05_core_component_ablation",
           "Final AUX-Q Core Component Ablation (Q30)",
           "Strict matched controls vs final AUX-Q and Spatial Res; Q30 pooled PSNR across all eight regions.",
           cols05, rows05, meta05)

# ---------------------------------------------------------------------------
# Table 06 — reliability mechanism ablation (sealed reuse)
# ---------------------------------------------------------------------------
# Build key comparisons
pair_label = {("exp16_aux_q", "exp07"): "Exp16-AUX-Q - Exp07 Geometry",
              ("exp16_aux_q", "exp15"): "Exp16-AUX-Q - Exp15",
              ("exp16_aux_q", "exp16_f"): "Exp16-AUX-Q - Exp16-F",
              ("exp16_aux_q", "exp16_aux_shuffle"): "Exp16-AUX-Q - Exp16-AUX-SHUFFLE",
              ("exp16_aux_shuffle", "exp07"): "Exp16-AUX-SHUFFLE - Exp07 Geometry",
              ("exp16_aux_shuffle", "exp16_f"): "Exp16-AUX-SHUFFLE - Exp16-F",
              ("exp15", "exp07"): "Exp15 - Exp07 Geometry",
              ("exp16_f", "exp07"): "Exp16-F - Exp07 Geometry",
              ("spatial_res", "exp07"): "Spatial Res - Exp07 Geometry",
              ("exp16_aux_shuffle", "exp16_aux_q"): "Exp16-AUX-SHUFFLE - Exp16-AUX-Q"}
rel_lookup = {}
for r in rel_rows:
    rel_lookup[(r["severity"], r["a_method"], r["b_method"], r["region"])] = float(r["gain_a_minus_b_db"])

def rel_row(sev, a, b, label):
    row = {"Severity": sev, "Comparison": label}
    for reg in REGIONS:
        row[f"{reg}_gain_dB"] = rel_lookup.get((sev, a, b, reg))
    return row

key_pairs = [("exp16_aux_q", "exp07"), ("exp16_aux_q", "exp15"), ("exp16_aux_q", "exp16_f"),
             ("exp16_aux_q", "exp16_aux_shuffle"), ("exp16_aux_shuffle", "exp07")]
cols06 = [col("Comparison", "Comparison", "Comparison", "text")] + [
    col(f"{r}_gain_dB", f"{REGION_LABELS[r]} gain (dB)", f"{REGION_LABELS[r]} gain (dB)", "float", 4, signed=True) for r in REGIONS
]
rows06 = [rel_row("Q30", a, b, pair_label[(a, b)]) for a, b in key_pairs]
rel_model_ids = [MODEL_IDENTITIES[m] for m in ("spatial_res", "exp07", "exp15", "exp16_f", "exp16_aux_shuffle", "exp16_aux_q")]
sources06 = [use_source(SEALED / "analysis/reliability_ablation_pooled.csv", "sealed reliability ablation pooled CSV", "06"),
             use_source(SEALED / "analysis/reliability_ablation_summary.json", "sealed reliability ablation summary", "06"),
             use_source(SEALED / "analysis/RELIABILITY_ABLATION_TABLE.md", "sealed reliability ablation table markdown", "06"),
             use_source(SEALED / "evaluation/evaluation_summary.json", "sealed formal evaluation summary", "06")]
rel_protocol = ("Sealed formal four-tier Test (Q06/Q12/Q18/Q30, 461 centers each), explicit FP32/TF32-off, "
                "512x640 full-frame, batch 1, locked checkpoints; gains are Block-v1 pooled PSNR differences a - b (dB), positive means a better. "
                "All negative gains preserved; no Test-driven threshold/selection.")
rel_caliber = ("Block-v1 pooled PSNR gain: (PSNR_a - PSNR_b) computed from pooled float64 SSE over all pixels of each region; "
               "regions as defined in table 04b. This is not General per-image mean PSNR.")
meta06 = make_table_metadata(
    "06_reliability_ablation_Q30",
    "Reliability mechanism ablation — Q30 gain table",
    "Sealed reliability/geometry comparisons on Q30 461 centers; pooled PSNR gain a-b (dB).",
    rel_model_ids, rel_protocol, rel_caliber, sources06,
    notes=[
        "AUX-Q minus AUX-SHUFFLE is the controlled same-parameter/same-initialization/same-value-distribution spatial-correspondence contrast.",
        "AUX-SHUFFLE minus Exp07 still includes 10,368 zero-initialized aux_proj parameters, reliability branch computation and optimization randomness; it cannot be assigned purely to pollution information.",
        "AUX-V failed to train and is not a quantitative row; all negative gains (e.g. non-blind Q30 AUX-Q-Exp16-F -0.040979 dB) retained.",
        "Historical validation descriptive 69% disappeared fraction is TF32-on and not formal Test; not included as a formal number.",
    ],
)
emit_table("06_reliability_ablation_Q30", "06_reliability_ablation", "06_reliability_ablation_Q30",
           "Reliability Mechanism Ablation: Q30 Gain Table",
           "Sealed reliability ablation; Q30 pooled PSNR gains (a - b, dB) across all eight regions.",
           cols06, rows06, meta06)

# All comparisons table (10 pairs x 4 severities)
cols06b = [col("Severity", "Severity", "Severity", "text"), col("Comparison", "Comparison", "Comparison", "text")] + [
    col(f"{r}_gain_dB", f"{REGION_LABELS[r]} gain (dB)", f"{REGION_LABELS[r]} gain (dB)", "float", 4, signed=True) for r in REGIONS
]
all_pairs = sorted({(r["a_method"], r["b_method"]) for r in rel_rows})
rows06b = []
for sev in SEVS:
    for a, b in sorted(all_pairs):
        label = pair_label.get((a, b), f"{a} - {b}")
        rows06b.append(rel_row(sev, a, b, label))
meta06b = make_table_metadata(
    "06_reliability_ablation_all_comparisons",
    "Reliability mechanism ablation — all comparisons and severities",
    "Complete sealed reliability_ablation_pooled.csv exported as a table: all 10 method pairs x four severities x eight regions.",
    rel_model_ids, rel_protocol, rel_caliber, sources06,
    notes=["Complete numerical contents of the sealed reliability ablation source CSV; no values modified.",
           "All gains are a-b dB pooled PSNR; positive means a better."],
)
emit_table("06_reliability_ablation_all_comparisons", "06_reliability_ablation", "06_reliability_ablation_all_comparisons",
           "Reliability Mechanism Ablation: All Comparisons (Q06-Q30)",
           "Complete sealed reliability ablation gains for all comparison pairs, severities and regions.",
           cols06b, rows06b, meta06b)

# Descriptive decomposition Q30
comp_q30 = rel_summary["components"]
cols06c = [col("Region", "Region", "Region", "text"),
           col("AUXQ_minus_AUXSHUFFLE_dB", "AUX-Q - AUX-SHUFFLE (dB)", "AUX-Q - AUX-SHUFFLE (dB)", "float", 6, signed=True),
           col("AUXQ_minus_Exp07_dB", "AUX-Q - Exp07 (dB)", "AUX-Q - Exp07 (dB)", "float", 6, signed=True),
           col("AUXSHUFFLE_minus_Exp07_dB", "AUX-SHUFFLE - Exp07 (dB)", "AUX-SHUFFLE - Exp07 (dB)", "float", 6, signed=True),
           col("Descriptive_disappeared_fraction", "Descriptive disappeared fraction", "Descriptive disappeared fraction", "float", 6),
           col("Descriptive_retained_fraction", "Descriptive retained fraction", "Descriptive retained fraction", "float", 6)]
rows06c = []
for reg in REGIONS:
    d = comp_q30[reg]["Q30"]
    rows06c.append({
        "Region": REGION_LABELS[reg],
        "AUXQ_minus_AUXSHUFFLE_dB": d["aux_q_vs_aux_shuffle_gain_db"],
        "AUXQ_minus_Exp07_dB": d["aux_q_vs_exp07_gain_db"],
        "AUXSHUFFLE_minus_Exp07_dB": d["aux_shuffle_vs_exp07_gain_db"],
        "Descriptive_disappeared_fraction": d["descriptive_disappeared_fraction_of_Q_minus_Exp07"],
        "Descriptive_retained_fraction": d["descriptive_retained_fraction_of_Q_minus_Exp07"],
    })
meta06c = make_table_metadata(
    "06_reliability_descriptive_decomposition_Q30",
    "Reliability ablation — descriptive vanished/retained decomposition (Q30)",
    "Descriptive decomposition of AUX-Q minus Exp07 gain into AUX-Q vs AUX-SHUFFLE and AUX-SHUFFLE vs Exp07; not a strict causal attribution.",
    [MODEL_IDENTITIES[m] for m in ("exp07", "exp16_aux_shuffle", "exp16_aux_q")],
    rel_protocol, rel_caliber,
    [use_source(SEALED / "analysis/reliability_ablation_summary.json", "sealed reliability summary components", "06c")],
    notes=["These ratios are descriptive only; AUX-SHUFFLE includes 10,368 aux_proj parameters and optimization randomness.",
           "AUX-V failed to train; extra-parameterization control incomplete. Do not report as strict causal contribution."],
)
emit_table("06_reliability_descriptive_decomposition_Q30", "06_reliability_ablation", "06_reliability_descriptive_decomposition_Q30",
           "Reliability Ablation: Descriptive Decomposition (Q30)",
           "Descriptive decomposition of Q30 pooled PSNR gains; not a strict causal proportion.",
           cols06c, rows06c, meta06c)
# Copy raw reliability source CSV into table folder
src_copy06 = ROOT / "tables/06_reliability_ablation/06_reliability_ablation_source_full.csv"
shutil.copy2(SEALED / "analysis/reliability_ablation_pooled.csv", src_copy06)

# ---------------------------------------------------------------------------
# Table 07 — IBPD detection
# ---------------------------------------------------------------------------
ibpd_cols = [col("Target", "Target", "Target", "text"), col("Mode", "Mode", "Mode", "text"),
             col("TP", "TP", "TP", "int"), col("FP", "FP", "FP", "int"),
             col("FN", "FN", "FN", "int"), col("TN", "TN", "TN", "int"),
             col("Precision_pct", "Precision (%)", "Precision (%)", "float", 3),
             col("Recall_pct", "Recall (%)", "Recall (%)", "float", 3),
             col("F1_pct", "F1 (%)", "F1 (%)", "float", 3),
             col("IoU_pct", "IoU (%)", "IoU (%)", "float", 3),
             col("Specificity_pct", "Specificity (%)", "Specificity (%)", "float", 3),
             col("Accuracy_pct", "Accuracy (%)", "Accuracy (%)", "float", 3)]
rows07 = []
for target_label, s in (("General", ibpd_gen), ("Q30", ibpd_q30)):
    for mode_label, key in (("raw (B_pred>=0.5)", "pooled_raw"), ("fill (M_b)", "pooled_fill")):
        c = s[key]
        rows07.append({
            "Target": target_label, "Mode": mode_label,
            "TP": c["TP"], "FP": c["FP"], "FN": c["FN"], "TN": c["TN"],
            "Precision_pct": 100.0 * c["precision"], "Recall_pct": 100.0 * c["recall"],
            "F1_pct": 100.0 * c["f1"], "IoU_pct": 100.0 * c["iou"],
            "Specificity_pct": 100.0 * c["specificity"], "Accuracy_pct": 100.0 * c["accuracy"],
        })
ibpd_protocol = ("Final Block AUX-Q E10 checkpoint; center-frame Spatial Res + IBPD path only (no neighbor reliability branch); "
                 "512x640 full-frame, batch 1, explicit FP32/TF32-off deterministic; threshold 0.5; fill mode = fill_enclosed_holes(1[IBPD>=0.5]); "
                 "General 461 centers (canonical manifest SHA256 82dff3d81174b0267e595d4d058e7511b3e229dae3880b3e81bb1f571a6e1111) and "
                 "Q30 461 centers (canonical manifest SHA256 5efef08dff4de7e5dd46bef937634602da0b6badeee0f7089d36cb13c7c93e72); "
                 "full-model cross-check B_pred and M_b equal on all checked frames; GT masks used only for scoring.")
ibpd_caliber = ("Pixel-level confusion pooled over all 461 frames per dataset: TP/FP/FN/TN count pixels; "
                "Precision=TP/(TP+FP), Recall=TP/(TP+FN), F1=2PR/(P+R), IoU=TP/(TP+FP+FN), Specificity=TN/(TN+FP), Accuracy=(TP+TN)/total; "
                "display/CSV percentage columns are 100x fraction. Not per-image average.")
meta07 = make_table_metadata(
    "07_ibpd_detection",
    "IBPD detection performance on General and Q30 (461 centers each)",
    "Pixel-pooled detection metrics for raw B_pred and enclosed-hole-filled M_b on General and Q30.",
    [MODEL_IDENTITIES["exp16_aux_q"]], ibpd_protocol, ibpd_caliber,
    [use_source(ibpd_root / "summary.json", "IBPD combined summary", "07"),
     use_source(ibpd_root / "summary_general.json", "IBPD General summary", "07"),
     use_source(ibpd_root / "summary_q30.json", "IBPD Q30 summary", "07"),
     use_source(ibpd_root / "per_image_general.csv", "IBPD General per-image", "07"),
     use_source(ibpd_root / "per_image_q30.csv", "IBPD Q30 per-image", "07"),
     use_source(ibpd_root / "per_sequence_general_raw.csv", "IBPD General per-sequence raw", "07"),
     use_source(ibpd_root / "per_sequence_general_fill.csv", "IBPD General per-sequence fill", "07"),
     use_source(ibpd_root / "per_sequence_q30_raw.csv", "IBPD Q30 per-sequence raw", "07"),
     use_source(ibpd_root / "per_sequence_q30_fill.csv", "IBPD Q30 per-sequence fill", "07")],
    notes=["Threshold fixed at 0.5; no threshold search.",
           "Full-model cross-check all_full_model_B_pred_equal=true and all_full_model_M_b_equal=true for both General and Q30.",
           "Old 266-frame IBPD JSON has no provenance and is excluded from formal table."],
    extra={"general_crosscheck": {"B_pred_equal": ibpd_gen.get("all_full_model_B_pred_equal"),
                                  "M_b_equal": ibpd_gen.get("all_full_model_M_b_equal")},
           "q30_crosscheck": {"B_pred_equal": ibpd_q30.get("all_full_model_B_pred_equal"),
                              "M_b_equal": ibpd_q30.get("all_full_model_M_b_equal")},
           "mask_dir_general": str(ibpd_root / "masks/general"),
           "mask_dir_q30": str(ibpd_root / "masks/q30")},
)
emit_table("07_ibpd_detection", "07_ibpd_detection", "07_ibpd_detection",
           "IBPD Detection Performance (General and Q30)",
           "Pixel-pooled Precision, Recall, F1 and IoU for raw B_pred and filled M_b; General and Q30 461 centers.",
           ibpd_cols, rows07, meta07)

# ---------------------------------------------------------------------------
# Table 08 — unified complexity (new pair) + sealed reference
# ---------------------------------------------------------------------------
comp_label = {"exp14_basicvsrpp_block": "BasicVSR++ Exp14 (Block-finetuned)",
              "exp16_aux_q": "MTRC-Net Exp16-AUX-Q (final)"}
cols08 = [col("Method", "Method", "Method", "text"),
          col("Params", "Params", "Params", "int"),
          col("Supported_FLOPs_G", "Supported FLOPs (G)", "Supported FLOPs (G)", "float", 3),
          col("E2E_mean_ms", "E2E mean (ms)", "E2E mean (ms)", "float", 3),
          col("E2E_median_ms", "E2E median (ms)", "E2E median (ms)", "float", 3),
          col("E2E_P95_ms", "E2E P95 (ms)", "E2E P95 (ms)", "float", 3),
          col("Peak_allocated_MiB", "Peak allocated (MiB)", "Peak allocated (MiB)", "float", 3),
          col("Peak_reserved_MiB", "Peak reserved (MiB)", "Peak reserved (MiB)", "float", 3),
          col("Checkpoint_SHA256", "Checkpoint SHA256", "Checkpoint SHA256", "text")]
rows08 = []
for r in comp_pair["rows"]:
    rows08.append({
        "Method": comp_label[r["method"]],
        "Params": r["total_params"],
        "Supported_FLOPs_G": r["flops_supported_G"],
        "E2E_mean_ms": r["e2e_mean_ms"],
        "E2E_median_ms": r["e2e_median_ms"],
        "E2E_P95_ms": r["e2e_p95_ms"],
        "Peak_allocated_MiB": r["peak_allocated_mib"],
        "Peak_reserved_MiB": r["peak_reserved_mib"],
        "Checkpoint_SHA256": r["checkpoint_sha256"],
    })
comp_protocol = (
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPU0 exclusive, same session; FP32, TF32 disabled, cuDNN deterministic; "
    "30 fixed Q30 windows (5 per sequence), batch 1, 512x640 full frame, 5 frames; warmup 10, repeat 3 (90 timed iterations); "
    "synchronized end-to-end wall-clock from CPU input to GPU through full infer_window/paper_fill, clamp+uint8 quantization and CUDA sync; "
    "excludes disk I/O and scoring; not a per-module theoretical FLOPs count."
)
comp_caliber = ("Supported FLOPs from torch.utils.flop_counter.FlopCounterMode (2 FLOPs/MAC; conv/bmm only). "
                "BasicVSR++ Exp14 supported keys: [" + ", ".join(comp_pair.get("basicvsrpp_ops", [])) + "]; "
                "AUX-Q supported keys: [" + ", ".join(comp_pair.get("auxq_ops", [])) + "]. "
                "Uncovered operators are NOT counted: BasicVSR++ SPyNet optical flow, deformable conv/grid_sample or custom ops not exposed as conv/bmm; "
                "AUX-Q grid_sample, unfold, probability interpolation, normalization and elementwise ops. "
                "E2E includes all executed branches; supported FLOPs are not directly comparable as a complete theoretical cost. "
                "Both methods passed bitwise prediction consistency vs formal predictions (max_abs_diff=0) and unchanged identity hashes.")
meta08 = make_table_metadata(
    "08_unified_complexity",
    "Unified inference complexity: BasicVSR++ Exp14 vs AUX-Q",
    "New unified measurement under identical hardware/input/warmup/repeat/synchronization/timing scope.",
    [MODEL_IDENTITIES["basicvsrpp_block"], MODEL_IDENTITIES["exp16_aux_q"]],
    comp_protocol, comp_caliber,
    [use_source(PF / "complexity/complexity_pair.json", "unified complexity pair JSON", "08"),
     use_source(PF / "complexity/complexity_pair.csv", "unified complexity pair CSV", "08"),
     use_source(PF / "complexity/exp14_basicvsrpp_block.json", "BasicVSR++ complexity detail", "08"),
     use_source(PF / "complexity/exp16_aux_q.json", "AUX-Q complexity detail", "08"),
     use_source(PF / "complexity/timing_exp14_basicvsrpp_block.csv", "BasicVSR++ raw timing", "08"),
     use_source(PF / "complexity/timing_exp16_aux_q.csv", "AUX-Q raw timing", "08"),
     use_source(PF / "complexity/complexity_recovery.json", "complexity recovery metadata", "08")],
    notes=[
        "BasicVSR++ Exp14 has lower E2E time, lower peak memory and much lower supported conv/bmm FLOPs; AUX-Q is slower/heavier.",
        "BasicVSR++ supported FLOPs only include aten.convolution; AUX-Q includes aten.convolution + aten.bmm; grid_sample/unfold/SPyNet/deformable ops are not counted.",
        "Measurement script initially failed twice on script-only bugs; preserved evidence and recovery metadata; completed measurement JSON/CSV reused unchanged for aggregation.",
    ],
    extra={"protocol_detail": comp_pair.get("protocol"),
           "per_method_flops": {"exp14_basicvsrpp_block": comp_basic_detail.get("flops"),
                                 "exp16_aux_q": comp_aux_detail.get("flops")},
           "consistency": {"exp14_basicvsrpp_block": comp_basic_detail.get("consistency_vs_formal_prediction"),
                           "exp16_aux_q": comp_aux_detail.get("consistency_vs_formal_prediction")},
           "identity_start": {"exp14_basicvsrpp_block": comp_basic_detail.get("identity_start"),
                              "exp16_aux_q": comp_aux_detail.get("identity_start")},
           "identity_end": {"exp14_basicvsrpp_block": comp_basic_detail.get("identity_end"),
                            "exp16_aux_q": comp_aux_detail.get("identity_end")}},
)
emit_table("08_unified_complexity", "08_complexity", "08_unified_complexity",
           "Unified Inference Complexity: BasicVSR++ Exp14 vs AUX-Q",
           "Same GPU, input windows, warmup, repeats, precision and synchronization scope.",
           cols08, rows08, meta08)

# Sealed six-method complexity reference
cols08b = [col("Method", "Method", "Method", "text"),
           col("Params", "Params", "Params", "int"),
           col("Trainable", "Trainable", "Trainable", "int"),
           col("Supported_FLOPs_G", "Supported FLOPs (G)", "Supported FLOPs (G)", "float", 3),
           col("Effective_FLOPs_G", "Effective output-path FLOPs (G)", "Effective output-path FLOPs (G)", "float", 3),
           col("Neighbor_IBPD_extra_G", "Neighbor Res+IBPD extra (G)", "Neighbor Res+IBPD extra (G)", "float", 3),
           col("E2E_mean_ms", "E2E mean (ms)", "E2E mean (ms)", "float", 3),
           col("E2E_P95_ms", "E2E P95 (ms)", "E2E P95 (ms)", "float", 3),
           col("Peak_allocated_MiB", "Peak allocated (MiB)", "Peak allocated (MiB)", "float", 3),
           col("Checkpoint_SHA256", "Checkpoint SHA256", "Checkpoint SHA256", "text")]
sealed_comp_label = {r["method"]: r["label"] for r in sealed_complexity_rows}
rows08b = []
for r in sealed_complexity_rows:
    rows08b.append({
        "Method": r["label"], "Params": int(r["total_params"]), "Trainable": int(r["trainable_params"]),
        "Supported_FLOPs_G": float(r["flops_total_supported_G"]),
        "Effective_FLOPs_G": float(r["flops_effective_output_path_G"]),
        "Neighbor_IBPD_extra_G": float(r["neighbor_ibpd_extra_G"]),
        "E2E_mean_ms": float(r["e2e_mean_ms"]), "E2E_P95_ms": float(r["e2e_p95_ms"]),
        "Peak_allocated_MiB": float(r["peak_allocated_mib"]),
        "Checkpoint_SHA256": r.get("checkpoint_sha256", ""),
    })
meta08b = make_table_metadata(
    "08b_sealed_six_method_complexity_reference",
    "Sealed archived six-method FP32 complexity reference",
    "Archived same-protocol complexity measurements from sealed final_test (not re-measured this round); provided as reference only.",
    [MODEL_IDENTITIES[m] for m in ("spatial_res", "exp07", "exp15", "exp16_f", "exp16_aux_shuffle", "exp16_aux_q")],
    sealed_complexity.get("protocol", comp_protocol),
    "Sealed archived same-protocol complexity table: supported FLOPs, effective output-path estimate and neighbor-IBPD extra FLOPs are distinct columns; do not mix them. This is not the new unified pair table 08; AUX-Q mean 3702.564 ms here vs 3809.004 ms in new pair are separate measurement sessions.",
    [use_source(SEALED / "complexity/complexity_summary.json", "sealed complexity summary", "08b"),
     use_source(SEALED / "complexity/complexity_table.csv", "sealed complexity table", "08b")],
    notes=["Archived measurements use the same RTX PRO 6000 GPU0, 30 Q30 windows, warmup 10, repeat 3, FP32 TF32-off protocol.",
           "Checkpoint SHA is from sealed complexity row (spatial_res standalone 8f12935a..., separate from evaluation_summary mapping); exact identities preserved.",
           "Do not mix effective output-path FLOPs with as-executed supported FLOPs."],
)
emit_table("08b_sealed_six_method_complexity_reference", "08_complexity", "08b_sealed_six_method_complexity_reference",
           "Sealed Six-Method FP32 Complexity Reference",
           "Archived complexity measurements (same protocol) shown separately from the new unified pair.",
           cols08b, rows08b, meta08b)

# ---------------------------------------------------------------------------
# Table 09 — 60-frame observation availability
# ---------------------------------------------------------------------------
cols09 = [col("Region", "Region", "Region", "text"), col("Group", "Group", "Group", "text"),
          col("Pixels", "Pixels", "Pixels", "int"), col("Frames", "Frames", "Frames", "int"),
          col("mean_rho", "Mean rho", "Mean rho", "float", 4),
          col("mean_valid_candidates", "Mean valid candidates", "Mean valid candidates", "float", 3),
          col("Spatial_PSNR_dB", "Spatial Res PSNR (dB)", "Spatial Res PSNR (dB)", "float", 4),
          col("AUXQ_PSNR_dB", "AUX-Q PSNR (dB)", "AUX-Q PSNR (dB)", "float", 4),
          col("PSNR_gain_dB", "Gain AUX-Q - Spatial (dB)", "Gain AUX-Q - Spatial (dB)", "float", 4, signed=True),
          col("Spatial_MAE", "Spatial Res MAE", "Spatial Res MAE", "float", 4),
          col("AUXQ_MAE", "AUX-Q MAE", "AUX-Q MAE", "float", 4),
          col("MAE_improvement", "MAE improvement", "MAE improvement", "float", 4)]
rows09 = []
for r in obs_rows:
    rows09.append({
        "Region": r["region"], "Group": r["group"], "Pixels": int(r["n_pixels"]), "Frames": int(r["n_frames"]),
        "mean_rho": float(r["mean_rho"]), "mean_valid_candidates": float(r["mean_valid_candidates"]),
        "Spatial_PSNR_dB": float(r["spatial_psnr"]), "AUXQ_PSNR_dB": float(r["mtrc_psnr"]),
        "PSNR_gain_dB": float(r["psnr_gain"]), "Spatial_MAE": float(r["spatial_mae"]),
        "AUXQ_MAE": float(r["mtrc_mae"]), "MAE_improvement": float(r["mae_improvement"]),
    })
obs_protocol = ("Fixed original 60-frame Q30 sample manifest (SHA256 b0b1f666d6f06dd6ae271c521c645047e61a316c10f72c6ad2100aa45e246273; "
                "60 frames across 6 sequences) from EXP03 temporal robustness; final Block AUX-Q motion field and vgeo captured with probe; "
                "probe motion/vgeo elementwise equal to full AUX-Q forward (motion=True, vgeo=True; vgeo-vs-coord mismatch=0 on 24,042,600 checks). "
                "GT blind mask used only offline after model forward; 36 candidate slots (4 neighbor frames x 3x3 taps); "
                "prediction values from sealed final AUX-Q Q30 float predictions and archived Exp07 Spatial Res float predictions.")
obs_caliber = ("Validity: coordinate support inside frame AND no GT blind pixel in bilinear support (4 neighboring pixels). "
               "rho = N_valid_candidates / 36 per blind pixel; groups G0 rho=0, G1 0<rho<=0.25, G2 0.25<rho<=0.5, G3 0.5<rho<=1.0. "
               "Regions: all_blind, block_interior, depth_ge6. PSNR/MAE are pooled over pixels in each region x group across 60 frames "
               "(float32 prediction * 255 vs uint8 GT, float64 SSE; Block-v1 pooled style), not General per-image mean. "
               "Observational analysis only; not causal.")
meta09 = make_table_metadata(
    "09_observation_availability",
    "Effective temporal observation availability on original 60 Q30 frames",
    "Valid candidate ratio rho and AUX-Q/Spatial PSNR by region and availability group; observational, GT offline only.",
    [MODEL_IDENTITIES["exp16_aux_q"], MODEL_IDENTITIES["exp07"]],
    obs_protocol, obs_caliber,
    [use_source(obs_root / "observation_availability.csv", "observation availability summary CSV", "09"),
     use_source(obs_root / "summary.json", "observation summary", "09"),
     use_source(obs_root / "availability_diagnostics.json", "observation diagnostics", "09"),
     use_source(obs_root / "per_frame_availability.csv", "observation per-frame metrics", "10"),
     use_source(obs_root / "availability_per_sequence.csv", "observation per-sequence metrics", "10"),
     use_source(OBS60_MANIFEST, "original 60-frame manifest", "09"),
     use_source(Q_MANIFESTS["Q30"], "Q30 canonical 461-center manifest", "09")],
    notes=["GT blind mask is never an inference input; it is used only offline after forward for validity masks and region grouping.",
           "Probe equals full AUX-Q motion field/vgeo on fixed frame; full 60-frame analysis reuses sealed Q30 float predictions with matching checkpoint identity.",
           "All rho bins and regions have 60 frames; full 12-row table copied; per-frame/per-sequence CSVs mirrored in table 10 data index."],
    extra={"diagnostics": obs_diag},
)
emit_table("09_observation_availability", "09_observation_availability", "09_observation_availability",
           "Original 60-Frame Temporal Observation Availability",
           "Region x availability-group statistics for final AUX-Q and Spatial Res; rho definition and pooled PSNR/MAE.",
           cols09, rows09, meta09)

# ---------------------------------------------------------------------------
# Table 10 — per-image / per-sequence data mirror + visualization index
# ---------------------------------------------------------------------------
t10_dir = ROOT / "tables/10_per_image_per_sequence_and_visualization"
t10_data = t10_dir / "data"
t10_data.mkdir(parents=True, exist_ok=True)
mirror_entries = []
index_rows10 = []


def mirror_file(table_id, scope, method_id, method_label, granularity, src_path, local_rel,
                checkpoint_sha=None, notes=""):
    src_path = Path(src_path)
    use_source(src_path, f"per-image/per-sequence metric source ({scope}, {method_id}, {granularity})", table_id)
    dst = t10_data / local_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst)
    rows = rc(src_path, f"per-image/per-sequence metric source ({scope}, {method_id}, {granularity})", table_id)
    cols = list(rows[0].keys()) if rows else []
    entry = dict(
        scope=scope, method_id=method_id, method_label=method_label,
        granularity=granularity, source_path=str(src_path),
        source_sha256=sha256_file(src_path), local_copy=str(dst.relative_to(ROOT)),
        local_sha256=sha256_file(dst), rows=len(rows), columns=";".join(cols),
        checkpoint_sha256=checkpoint_sha or "", notes=notes,
    )
    index_rows10.append(entry)
    mirror_entries.append(entry)
    return entry


# Sealed 4-tier metrics
for rel in ("pooled_metrics.csv", "per_sequence_metrics.csv", "per_image_metrics.csv",
            "paired_gains_pooled.csv", "key_paired_gains_per_sequence.csv",
            "key_paired_gains_per_image.csv", "key_per_image_win_loss.csv"):
    src = SEALED / "evaluation/metrics" / rel
    gran = {"pooled_metrics.csv": "pooled_all_methods",
            "per_sequence_metrics.csv": "per_sequence_all_methods",
            "per_image_metrics.csv": "per_image_all_methods",
            "paired_gains_pooled.csv": "paired_gains_pooled",
            "key_paired_gains_per_sequence.csv": "key_paired_gains_per_sequence",
            "key_paired_gains_per_image.csv": "key_paired_gains_per_image",
            "key_per_image_win_loss.csv": "key_per_image_win_loss"}[rel]
    mirror_file("10_per_image_per_sequence_index", "Block-v1 Q06/Q12/Q18/Q30", "sealed_paired_metrics",
                "Sealed formal four-tier methods (Spatial Res/Exp07/Exp15/Exp16-F/AUX-SHUFFLE/AUX-Q)",
                gran, src, f"sealed_final_test/metrics/{rel}",
                checkpoint_sha=";".join(eval_summary["checkpoint_sha256"].get(m, "") for m, _ in SEALED_METHODS),
                notes="Sealed original per-image/per-sequence/pooled metrics; all methods/severities.")
# General eval nodes
for node in ("input", "spatial_res", "full"):
    for rel, gran in (("per_image_metrics.csv", "per_image"),
                      ("per_sequence_metrics.csv", "per_sequence")):
        mirror_file("10_per_image_per_sequence_index", "General", f"general_{node}",
                    gen_nodes[node].get("method", node), gran,
                    GEN_EVAL / "general" / node / rel,
                    f"general_aux_eval/general/{node}/{rel}",
                    checkpoint_sha=gen_target.get("checkpoint_sha256"),
                    notes="General evaluation: per-image mean PSNR/SSIM and pooled blind metrics.")
# External General
for spec, label in EXT_GENERAL:
    tg = PF / "external_eval" / spec / "general"
    for rel, gran in (("per_image_metrics.csv", "per_image"),
                      ("per_sequence_metrics.csv", "per_sequence"),
                      ("prediction_hashes.csv", "prediction_hashes")):
        mirror_file("10_per_image_per_sequence_index", "General", spec, label, gran,
                    tg / rel, f"external_general/{spec}/general/{rel}",
                    checkpoint_sha=";".join(ext_root[spec].get("checkpoint_sha256", [])),
                    notes="External General-only unified evaluation; per-image/per-sequence metrics.")
# Controls
for arm, label in CONTROLS:
    ev = PF / "control_eval" / arm / "Q30"
    for rel, gran in (("per_image_metrics.csv", "per_image_long"),
                      ("per_image_summary.csv", "per_image_summary"),
                      ("per_sequence_metrics.csv", "per_sequence"),
                      ("pooled_metrics.csv", "pooled"),
                      ("prediction_hashes.csv", "prediction_hashes")):
        mirror_file("10_per_image_per_sequence_index", "Block-v1 Q30", arm, label + " (matched)", gran,
                    ev / rel, f"controls/{arm}/Q30/{rel}",
                    checkpoint_sha=controls_meta[arm]["selected"].get("sha256"),
                    notes="Matched control Q30 per-image/per-sequence/pooled metrics.")
# External Block
for spec, label in EXT_BLOCK:
    for sev in SEVS:
        tg = PF / "external_eval" / spec / sev
        for rel, gran in (("per_image_metrics.csv", "per_image_long"),
                          ("per_image_summary.csv", "per_image_summary"),
                          ("per_sequence_metrics.csv", "per_sequence"),
                          ("pooled_metrics.csv", "pooled"),
                          ("prediction_hashes.csv", "prediction_hashes")):
            mirror_file("10_per_image_per_sequence_index", f"Block-v1 {sev}", spec, label, gran,
                        tg / rel, f"external_block/{spec}/{sev}/{rel}",
                        checkpoint_sha=";".join(ext_root[spec].get("checkpoint_sha256", [])),
                        notes="External Block-finetuned unified evaluation; per-image/per-sequence metrics.")
# Aligned
for m, label in (("spatial_res", "Aligned probe Spatial Res"),
                 ("aligned_mean", "Aligned Mean Fusion (probe, alpha=0.5)"),
                 ("aligned_median", "Aligned Median Fusion (probe, alpha=0.5)")):
    d = PF / "aligned_fusion/Q30" / m
    for rel, gran in (("per_image_metrics.csv", "per_image_long"),
                      ("per_image_summary.csv", "per_image_summary"),
                      ("per_sequence_metrics.csv", "per_sequence"),
                      ("pooled_metrics.csv", "pooled"),
                      ("prediction_hashes.csv", "prediction_hashes")):
        mirror_file("10_per_image_per_sequence_index", "Block-v1 Q30", m, label, gran,
                    d / rel, f"aligned_fusion/Q30/{m}/{rel}",
                    checkpoint_sha=aligned_summary.get("checkpoint_sha256"),
                    notes="Aligned probe fusion; alpha frozen on validation; not exact one-variable vs AUX-Q.")
# IBPD
for target_key, target_label in (("general", "General"), ("q30", "Q30")):
    mirror_file("10_per_image_per_sequence_index", f"IBPD {target_label}", "exp16_aux_q",
                "Final Block AUX-Q E10 IBPD", "per_image_confusion",
                ibpd_root / f"per_image_{target_key}.csv", f"ibpd/per_image_{target_key}.csv",
                checkpoint_sha=ibpd_gen.get("checkpoint_sha256") if target_key == "general" else ibpd_q30.get("checkpoint_sha256"),
                notes="Per-image TP/FP/FN/TN and metrics for raw and fill.")
    for mode in ("raw", "fill"):
        mirror_file("10_per_image_per_sequence_index", f"IBPD {target_label}", "exp16_aux_q",
                    "Final Block AUX-Q E10 IBPD", f"per_sequence_{mode}",
                    ibpd_root / f"per_sequence_{target_key}_{mode}.csv",
                    f"ibpd/per_sequence_{target_key}_{mode}.csv",
                    checkpoint_sha=ibpd_gen.get("checkpoint_sha256") if target_key == "general" else ibpd_q30.get("checkpoint_sha256"),
                    notes="Per-sequence confusion metrics.")
# Observation
for rel in ("observation_availability.csv", "per_frame_availability.csv", "availability_per_sequence.csv"):
    gran = {"observation_availability.csv": "availability_summary",
            "per_frame_availability.csv": "availability_per_frame",
            "availability_per_sequence.csv": "availability_per_sequence"}[rel]
    mirror_file("10_per_image_per_sequence_index", "Observation 60 Q30", "exp16_aux_q",
                "Final Block AUX-Q E10 / Spatial Res observation", gran,
                obs_root / rel, f"observation/{rel}",
                checkpoint_sha=obs_diag.get("checkpoint_sha256"),
                notes="60-frame availability; GT used offline only.")
# Reliability source CSV copy in table10 too? Already mirrored in table06; add index reference not duplicate data.
# Per-image/per-sequence index table (CSV + MD + TeX? index large 60+ rows; we'll emit CSV+metadata and a MD/TeX inventory? Requirement table; emit table with selected fields)
cols10 = [
    col("scope", "Scope", "Scope", "text"), col("method_id", "Method ID", "Method ID", "text"),
    col("method_label", "Method", "Method", "text"), col("granularity", "Granularity", "Granularity", "text"),
    col("rows", "Rows", "Rows", "int"), col("source_sha256", "Source SHA256", "Source SHA256", "text"),
    col("local_copy", "Local copy", "Local copy", "text"),
]
rows10_export = []
for r in index_rows10:
    rows10_export.append({
        "scope": r["scope"], "method_id": r["method_id"], "method_label": r["method_label"],
        "granularity": r["granularity"], "rows": r["rows"],
        "source_sha256": r["source_sha256"], "local_copy": r["local_copy"],
    })
meta10 = make_table_metadata(
    "10_per_image_per_sequence_index",
    "Per-image and per-sequence result data index",
    "Index of all copied per-image/per-sequence/pooled metric CSVs (self-contained inside PAPER_RESULTS_V02/tables/10_.../data).",
    [MODEL_IDENTITIES[m] for m in list(MODEL_IDENTITIES.keys()) if m != "general_input"],
    "Per-image/per-sequence metrics inherit the evaluation protocol of their source table: General metrics use General uint8 per-image PSNR/SSIM + pooled blind metrics; Block-v1/Q30 metrics use float32*255 vs uint8 GT float64 pooled PSNR/SSIM-free 8-region metrics; IBPD confusion is pixel-pooled; observation is pooled over 60 Q30 frames.",
    "Granularity per file is recorded; column lists are in each row's columns field and in the JSON metadata; CSV rows are full precision. No metric values modified.",
    [dict(path=s["source_path"], sha256=s["source_sha256"], role=f"source ({s['scope']}, {s['method_id']}, {s['granularity']})")
     for s in index_rows10],
    notes=["All source files were copied byte-for-byte; local_sha256 == source_sha256. Complete row/column metadata is in 10_per_image_per_sequence_index.metadata.json.",
           "Per-image/per-sequence metric files are also the basis for selecting representative/worst frames for visualization; prediction asset paths/hashes are in the separate visualization asset index."],
    extra={"full_index_csv": None, "index_rows": index_rows10},
)
emit_table("10_per_image_per_sequence_index", "10_per_image_per_sequence_and_visualization",
           "10_per_image_per_sequence_index",
           "Per-Image and Per-Sequence Result Data Index",
           "Index of per-image/per-sequence/pooled metric CSVs mirrored into PAPER_RESULTS_V02; metadata lists every source/local SHA256.",
           cols10, rows10_export, meta10)
# Also write full index CSV with all columns including columns/local_sha256
write_csv_raw(t10_dir / "10_per_image_per_sequence_full_index.csv", index_rows10)

# Visualization asset index
vis_rows = []
vis_manifest_sources = []


def vis_add(scope, method_id, method_label, output_node, checkpoint_sha, float_dir, png_dir,
            count, hash_manifest, manifest, notes):
    hm = Path(hash_manifest) if hash_manifest else None
    mf = Path(manifest) if manifest else None
    hm_sha = sha256_file(hm) if hm and hm.is_file() else ""
    mf_sha = sha256_file(mf) if mf and mf.is_file() else ""
    if hm and hm.is_file():
        vis_manifest_sources.append(use_source(hm, f"prediction hash manifest ({scope},{method_id},{output_node})", "10_vis"))
    if mf and mf.is_file():
        vis_manifest_sources.append(use_source(mf, f"center manifest ({scope},{method_id})", "10_vis"))
    float_count = len(list(Path(float_dir).glob("**/*.npy"))) if float_dir and Path(float_dir).is_dir() else (1 if float_dir and Path(float_dir).is_file() else 0)
    png_count = len(list(Path(png_dir).glob("**/*.png"))) if png_dir and Path(png_dir).is_dir() else (1 if png_dir and Path(png_dir).is_file() else 0)
    vis_rows.append(dict(
        scope=scope, method_id=method_id, method_label=method_label, output_node=output_node,
        checkpoint_sha256=(";".join(checkpoint_sha) if isinstance(checkpoint_sha, (list, tuple)) else (checkpoint_sha or "")),
        float_dir=str(float_dir) if float_dir else "", float_count=float_count,
        png_dir=str(png_dir) if png_dir else "", png_count=png_count,
        frame_count=count, prediction_hash_manifest=str(hm) if hm else "", prediction_hash_manifest_sha256=hm_sha,
        center_manifest=str(mf) if mf else "", center_manifest_sha256=mf_sha, notes=notes,
    ))


# General AUX-Q evaluation assets
for node, lab in (("input", "Input"), ("spatial_res", "Spatial Res"), ("full", "MTRC-Net General AUX-Q")):
    vis_add("General", f"general_{node}", lab, node, gen_target.get("checkpoint_sha256"),
            GEN_EVAL / "general" / node / "float", GEN_EVAL / "general" / node / "predictions", 461,
            GEN_EVAL / "general/predictions_sha256.csv", GEN_EVAL / "general/manifest.csv",
            "General evaluation outputs; float npy and uint8 PNG; prediction hashes in shared predictions_sha256.csv.")
# External General assets
for spec, label in EXT_GENERAL:
    tg = rj(PF / "external_eval" / spec / "general/summary.json", f"{spec} General summary", "10_vis")
    vis_add("General", spec, label, "full", ext_root[spec].get("checkpoint_sha256"),
            PF / "external_eval" / spec / "general/float", PF / "external_eval" / spec / "general/predictions",
            461, PF / "external_eval" / spec / "general/prediction_hashes.csv", tg.get("manifest"),
            "External General-only unified evaluation outputs; float npy and PNG.")
# Archived Exp07/Spatial Res/Input assets
for sev in SEVS:
    arch_dir = Path(exp07_verify["levels"][sev]["archive_dir"])
    pred_json = arch_dir / "predicted.json"
    manifest = arch_dir / "manifest.csv"
    for node, mid, label, ck in (
        ("input", "general_input_arch", "Input (archived Exp07 common inputs)", None),
        ("spatial_res", "spatial_res", "Spatial Res", exp07_verify.get("expected_checkpoint_sha256")),
        ("full", "exp07", "Exp07 Geometry", exp07_verify.get("expected_checkpoint_sha256")),
    ):
        vis_add(f"Block-v1 {sev}", mid, label, node, ck,
                arch_dir / node / "float", arch_dir / node / "predictions", 461,
                pred_json, manifest,
                f"Archived Exp07 predictions, verified within 1e-9 vs TF32-off; SHA256 hashes in predicted.json.")
# Sealed Exp15/Exp16-F/AUX-SHUFFLE/AUX-Q full predictions
for method in ("exp15", "exp16_f", "exp16_aux_shuffle", "exp16_aux_q"):
    for sev in SEVS:
        src = rj(SEALED / "evaluation/predictions" / method / sev / "source.json", f"sealed {method} {sev} source", "10_vis")
        vis_add(f"Block-v1 {sev}", method, dict(SEALED_METHODS)[method], "full",
                src.get("checkpoint_sha256"),
                SEALED / "evaluation/predictions" / method / sev / "float", None, 461,
                SEALED / "evaluation/predictions" / method / sev / "prediction_hashes.json",
                src.get("manifest"),
                "Sealed final-test float32 predictions only (no PNG saved); render PNG as uint8=round(clip(raw,0,1)*255).")
# Controls
for arm, label in CONTROLS:
    ev = PF / "control_eval" / arm / "Q30"
    vis_add("Block-v1 Q30", arm, label + " (matched)", "full", controls_meta[arm]["selected"].get("sha256"),
            ev / "float", ev / "predictions", 461, ev / "prediction_hashes.csv", Q_MANIFESTS["Q30"],
            "Matched control Q30 float npy and PNG outputs.")
# External Block
for spec, label in EXT_BLOCK:
    for sev in SEVS:
        tg = rj(PF / "external_eval" / spec / sev / "summary.json", f"{spec} {sev} summary", "10_vis")
        vis_add(f"Block-v1 {sev}", spec, label, "full", ext_root[spec].get("checkpoint_sha256"),
                PF / "external_eval" / spec / sev / "float", PF / "external_eval" / spec / sev / "predictions",
                461, PF / "external_eval" / spec / sev / "prediction_hashes.csv", tg.get("manifest"),
                "External Block-finetuned unified evaluation outputs; float npy and PNG.")
# Aligned
for m, label in (("spatial_res", "Aligned probe Spatial Res"),
                 ("aligned_mean", "Aligned Mean Fusion (probe, alpha=0.5)"),
                 ("aligned_median", "Aligned Median Fusion (probe, alpha=0.5)")):
    ev = PF / "aligned_fusion/Q30" / m
    vis_add("Block-v1 Q30", m, label, "full", aligned_summary.get("checkpoint_sha256"),
            ev / "float", ev / "predictions", 461, ev / "prediction_hashes.csv", Q_MANIFESTS["Q30"],
            "Aligned probe fusion Q30 outputs; alpha frozen on validation; float npy and PNG.")
# IBPD masks
for target_key, target_label in (("general", "General"), ("q30", "Q30")):
    mask_dir = ibpd_root / "masks" / target_key
    files = sorted(mask_dir.glob("**/*.npz"))
    hash_csv = t10_dir / f"10_ibpd_mask_sha256_{target_key}.csv"
    write_csv_raw(hash_csv, [dict(file=str(p.relative_to(mask_dir)), sha256=sha256_file(p), bytes=p.stat().st_size) for p in files])
    vis_add(f"IBPD {target_label}", "exp16_aux_q", "Final Block AUX-Q E10 IBPD masks", "B_pred+M_b+GT",
            ibpd_gen.get("checkpoint_sha256") if target_key == "general" else ibpd_q30.get("checkpoint_sha256"),
            None, None, len(files), hash_csv, GEN_MANIFEST if target_key == "general" else Q_MANIFESTS["Q30"],
            "Compressed npz masks per frame with B_pred/M_b/GT arrays; hash list exported alongside.")
# Observation (reuses sealed Q30 prediction assets)
vis_add("Observation 60 Q30", "exp16_aux_q", "Final AUX-Q observations (reuse sealed Q30 predictions)", "full",
        obs_diag.get("checkpoint_sha256"), SEALED / "evaluation/predictions/exp16_aux_q/Q30/float", None, 60,
        SEALED / "evaluation/predictions/exp16_aux_q/Q30/prediction_hashes.json", OBS60_MANIFEST,
        "60-frame observation analysis reuses sealed AUX-Q Q30 float predictions; Spatial Res from archived Exp07 asset index; metrics in observation CSV.")
vis_cols = [col("scope", "Scope", "Scope", "text"), col("method_id", "Method ID", "Method ID", "text"),
            col("method_label", "Method", "Method", "text"), col("output_node", "Output", "Output", "text"),
            col("frame_count", "Frames", "Frames", "int"),
            col("float_count", "Float files", "Float files", "int"),
            col("png_count", "PNG files", "PNG files", "int"),
            col("float_dir", "Float dir", "Float dir", "text"),
            col("png_dir", "PNG dir", "PNG dir", "text"),
            col("prediction_hash_manifest", "Hash manifest", "Hash manifest", "text"),
            col("prediction_hash_manifest_sha256", "Hash manifest SHA256", "Hash manifest SHA256", "text"),
            col("center_manifest", "Center manifest", "Center manifest", "text"),
            col("center_manifest_sha256", "Center manifest SHA256", "Center manifest SHA256", "text"),
            col("checkpoint_sha256", "Checkpoint SHA256", "Checkpoint SHA256", "text"),
            col("notes", "Notes", "Notes", "text")]
rows10_vis = [dict(r) for r in vis_rows]
vis_sources = list({(s["path"]): s for s in vis_manifest_sources}.values())
meta10_vis = make_table_metadata(
    "10_visualization_asset_index",
    "Visualization asset index (predictions, PNGs, hash manifests, center manifests)",
    "Per-scope/per-method asset index for visualization and qualitative panels; paths point to immutable sealed/new results; SHA256 of hash manifests and center manifests recorded.",
    [MODEL_IDENTITIES[m] for m in MODEL_IDENTITIES],
    "All visualizations must use immutable stored prediction floats/PNGs and center manifests; sealed final_test float-only predictions can be rendered as PNG with uint8=round(clip(raw,0,1)*255) which is the exact scoring quantization. No model inference is performed by export.",
    "Paths and counts only; per-pixel metrics and per-image/per-sequence metric CSVs are in the data mirror and index table. Center manifests contain input/GT/mask/flash paths for each of 461 (or 60) centers; GT masks are never model inputs.",
    vis_sources,
    notes=["Sealed final_test Exp15/Exp16-F/AUX-SHUFFLE/AUX-Q prediction assets contain float32 .npy only (no PNG).",
           "Archived Exp07/Spatial Res/Input assets contain float32 .npy and PNG for all four severities; bitwise reuse verified.",
           "General and new control/external/aligned outputs include both float32 .npy and uint8 PNG.",
           "IBPD masks: 922 compressed npz files total (461 General + 461 Q30); per-file SHA256 lists exported."],
)
# Emit visualization index table with fewer columns for readable md/tex? Keep core cols; metadata has full rows.
vis_cols_export = [
    col("scope", "Scope", "Scope", "text"), col("method_id", "Method ID", "Method ID", "text"),
    col("method_label", "Method", "Method", "text"), col("output_node", "Output", "Output", "text"),
    col("frame_count", "Frames", "Frames", "int"),
    col("float_count", "Float files", "Float files", "int"),
    col("png_count", "PNG files", "PNG files", "int"),
    col("float_dir", "Float dir", "Float dir", "text"),
    col("png_dir", "PNG dir", "PNG dir", "text"),
    col("prediction_hash_manifest", "Hash manifest", "Hash manifest", "text"),
    col("prediction_hash_manifest_sha256", "Hash manifest SHA256", "Hash manifest SHA256", "text"),
]
rows10_vis_export = [{c["key"]: r.get(c["key"]) for c in vis_cols_export} for r in vis_rows]
meta10_vis["full_index_rows"] = vis_rows
emit_table("10_visualization_asset_index", "10_per_image_per_sequence_and_visualization",
           "10_visualization_asset_index",
           "Visualization Asset Index",
           "Immutable prediction/PNG directories, hash manifests and center manifests for all tables and qualitative panels.",
           vis_cols_export, rows10_vis_export, meta10_vis)
write_csv_raw(t10_dir / "10_visualization_asset_full_index.csv", vis_rows)

# Center manifest inventory (all canonical manifests)
center_rows = []
for scope, mf_path in [("General", GEN_MANIFEST)] + [(sev, Q_MANIFESTS[sev]) for sev in SEVS]:
    use_source(mf_path, f"{scope} canonical center manifest", "10_vis")
    rows = rc(mf_path, f"{scope} canonical center manifest", "10_vis")
    for r in rows:
        center_rows.append(dict(scope=scope, **{k: r.get(k, "") for k in (
            "sequence", "image", "center_frame", "severity", "input_path", "gt_path", "mask_path",
            "flash_path", "previous_2", "previous_1", "next_1", "next_2", "sequence_sha256")},
            manifest_path=str(mf_path), manifest_sha256=sha256_file(mf_path)))
write_csv_raw(t10_dir / "10_center_manifest_inventory.csv", center_rows)

# Table 10 README (index metadata in markdown)
t10_md = [
    "# Table 10 — Per-image / per-sequence results and visualization data index",
    "",
    "This directory mirrors all per-image/per-sequence/pooled metric CSVs used by the formal tables and provides",
    "visualization asset lookups. Every copied CSV is byte-identical to its sealed/new source; hashes are in",
    "`10_per_image_per_sequence_index.metadata.json` and `10_per_image_per_sequence_full_index.csv`.",
    "",
    "## Index files",
    "",
    "- `10_per_image_per_sequence_index.csv/.md/.tex/.metadata.json`: index of mirrored metric CSV files",
    "- `10_per_image_per_sequence_full_index.csv`: full machine-readable index including columns/local hash",
    "- `10_visualization_asset_index.csv/.md/.tex/.metadata.json`: prediction/PNG dirs, counts, hash manifests, center manifests",
    "- `10_visualization_asset_full_index.csv`: full visualization index including notes/checkpoint SHA",
    "- `10_center_manifest_inventory.csv`: union of General + Q06/Q12/Q18/Q30 canonical 461-center manifests (2,305 rows)",
    "- `10_ibpd_mask_sha256_general.csv`, `10_ibpd_mask_sha256_q30.csv`: per-frame compressed mask SHA256 lists",
    "- `data/`: byte-identical copies of per-image/per-sequence/pooled metrics, IBPD confusion CSVs, observation CSVs",
    "",
    "## Statistical caliber reminder",
    "",
    "- General CSV metrics: per-image mean PSNR/SSIM; blind metrics pooled over blind pixels (uint8 predictions).",
    "- Block-v1/Q30 CSV metrics: pooled PSNR over pixels using float32 prediction * 255 vs uint8 GT (no prediction rounding).",
    "- IBPD CSV metrics: pixel-pooled confusion counts/rates; raw B_pred and filled M_b.",
    "- Observation CSV metrics: pooled over 60 Q30 frames per region/group, GT only offline.",
    "",
    "## Visualization usage",
    "",
    "- Sealed final_test predictions for Exp15/Exp16-F/AUX-SHUFFLE/AUX-Q are float32 `.npy` only; convert with `uint8 = round(clip(raw,0,1)*255)` for display.",
    "- Archived Exp07 and new General/control/external/aligned evaluations include both `.npy` and PNG.",
    "- Center manifests supply input_path, gt_path, mask_path and flash_path; GT masks are never model inputs.",
    "",
]
(t10_dir / "README.md").write_text("\n".join(t10_md) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# Top-level metadata, README, exclusions, calibers, source manifest, seal
# ---------------------------------------------------------------------------
meta_dir = ROOT / "metadata"
meta_dir.mkdir(parents=True, exist_ok=True)
# Model identities CSV/JSON
mid_rows = []
for m in MODEL_IDENTITIES.values():
    ck = m.get("checkpoint_sha256")
    if isinstance(ck, (list, tuple)):
        ck_str = ";".join(str(x) for x in ck)
        ck_json = list(ck)
    else:
        ck_str = "" if ck is None else str(ck)
        ck_json = ck
    mid_rows.append(dict(
        method_id=m["method_id"], label=m["label"], kind=m["kind"],
        checkpoint_sha256=ck_str, training_dataset=m.get("training_dataset", ""),
        adaptation=m.get("adaptation", ""), run_dir=m.get("run_dir", ""),
        selection=json.dumps(m.get("selection"), ensure_ascii=False) if m.get("selection") is not None else "",
        identity_notes=m.get("identity_notes", ""),
    ))
    m["checkpoint_sha256_json"] = ck_json
write_csv_raw(meta_dir / "model_identities.csv", mid_rows)
(meta_dir / "model_identities.json").write_text(json.dumps(list(MODEL_IDENTITIES.values()), indent=2, ensure_ascii=False) + "\n")

# Table index CSV/JSON/MD
table_index_rows = []
for t in TABLES:
    table_index_rows.append(dict(
        table_id=t["table_id"], title=t["title"], rows=t["rows"],
        csv=t["csv"], csv_sha256=t["csv_sha256"],
        markdown=t["markdown"], markdown_sha256=t["markdown_sha256"],
        latex=t["latex"], latex_sha256=t["latex_sha256"],
        metadata_json=t["metadata_json"], metadata_sha256=t["metadata_sha256"],
    ))
write_csv_raw(meta_dir / "table_index.csv", table_index_rows)
(meta_dir / "table_index.json").write_text(json.dumps(table_index_rows, indent=2, ensure_ascii=False) + "\n")
md_idx = ["# PAPER_RESULTS_V02 Table Index", "", "| Table ID | Title | Rows | CSV | Markdown | LaTeX | Metadata | CSV SHA256 |", "|---|---|---:|---|---|---|---|---|"]
for t in TABLES:
    md_idx.append(f"| `{t['table_id']}` | {md_escape(t['title'])} | {t['rows']} | `{t['csv']}` | `{t['markdown']}` | `{t['latex']}` | `{t['metadata_json']}` | `{t['csv_sha256']}` |")
(ROOT / "TABLE_INDEX.md").write_text("\n".join(md_idx) + "\n", encoding="utf-8")

# Exclusions / missing assets document
excl = """# Excluded, Unverified and Missing Assets

This file records assets that are deliberately **not** placed in formal numerical tables (or are marked MISSING).

## Unverified historical numbers (excluded from formal tables)
- Old paper General MTRC PSNR 42.806 dB and Spatial Res 41.967 dB: no matching weights/outputs/logs; not reproduced, not re-labeled, not used.
- Old paper Q30 29.380 dB (and any other historical Q30 value without current sealed prediction provenance): excluded.
- Old "Without Motion Alignment 28.684 dB": weights/config/outputs/logs missing; excluded; cannot be used as final AUX-Q component ablation.
- Old Learned Direct formal implementation/per-image assets (if any): missing; the new matched Learned Direct run is the only formal row.
- Old Exp05/Exp06/Exp07 geometry models: only valid as historical geometry context; not final AUX-Q ablation rows. Exp07 Geometry appears only as the sealed reliability/geometry reference with its own checkpoint identity.
- Old 266-frame IBPD JSON: no provenance/checkpoint mapping; excluded from formal IBPD table; new General/Q30 461-center IBPD is formal.
- Old EXP-06C `fast_mixed`/C3 numbers (old model `cddb34...`): historical model only; not re-labeled as AUX-Q mixed precision.

## External comparison methods marked MISSING (cannot be verified under unified protocol)
| Method | Status | Reason / required asset |
|---|---|---|
| SwinIR | MISSING | No verified locked checkpoint/adaptation under the unified 461-center protocol; cannot be included as a formal row. |
| AACNet / AACNet-like | MISSING | No verified locked checkpoint/adaptation; excluded. |
| LaMa | MISSING | No verified locked checkpoint/adaptation; excluded. |
| MPRNet | MISSING | No verified locked checkpoint/adaptation; excluded. |
| NAFNet | MISSING | No verified locked checkpoint/adaptation; excluded. |
| Gu / Threshold-Median (traditional IR baselines, if intended) | MISSING | Deterministic baseline implementation/parameters not locked and verified on the unified manifests; excluded. |
| Other old paper baselines without checkpoint/config/protocol provenance | MISSING | Cannot verify model identity, input information, or evaluation protocol; excluded until author supplies assets. |

## Local real-infrared data not used as formal final-AUX-Q results
- Local `real_01/real_02/real_03` and `LWIR_test` fixtures do not constitute the original 128-frame raw sequence plus historical evaluator; no formal real-infrared table is generated. See `REAL_DATA_REQUIRED_ASSETS.md`.
"""
(meta_dir / "EXCLUSIONS_AND_MISSING_ASSETS.md").write_text(excl)

# Missing external CSV
missing_rows = [
    dict(method="SwinIR", category="external_model", status="MISSING",
         reason="No verified locked checkpoint/adaptation under unified 461-center protocol"),
    dict(method="AACNet", category="external_model", status="MISSING",
         reason="No verified locked checkpoint/adaptation"),
    dict(method="LaMa", category="external_model", status="MISSING",
         reason="No verified locked checkpoint/adaptation"),
    dict(method="MPRNet", category="external_model", status="MISSING",
         reason="No verified locked checkpoint/adaptation"),
    dict(method="NAFNet", category="external_model", status="MISSING",
         reason="No verified locked checkpoint/adaptation"),
    dict(method="Gu / Threshold-Median", category="traditional_baseline", status="MISSING",
         reason="Implementation/parameters not locked and verified on unified manifests"),
    dict(method="Old General MTRC 42.806 / Spatial Res 41.967", category="historical_result", status="EXCLUDED_UNVERIFIED",
         reason="Weights/outputs/logs missing; cannot reproduce or re-label"),
    dict(method="Old Q30 29.380", category="historical_result", status="EXCLUDED_UNVERIFIED",
         reason="No matching sealed prediction provenance"),
    dict(method="Old Without Motion 28.684", category="historical_ablation", status="EXCLUDED_MISSING_ASSETS",
         reason="Weights/config/outputs missing"),
    dict(method="Old IBD 266-frame JSON", category="ibpd_historical", status="EXCLUDED_UNPROVENANCED",
         reason="No provenance/checkpoint mapping"),
    dict(method="Old EXP-06C fast_mixed", category="mixed_precision_historical", status="HISTORICAL_ONLY",
         reason="Old model checkpoint cddb34...; not applicable to AUX-Q"),
]
write_csv_raw(meta_dir / "MISSING_OR_EXCLUDED_ASSETS.csv", missing_rows)

# Statistical calibers document
cal_doc = f"""# Statistical Calibers and Evaluation Protocols (PAPER_RESULTS_V02)

## 1. General dataset (table 01 and General per-image/per-sequence)
- Protocol: {GENERAL_PROTOCOL}
- Caliber: {GENERAL_CALIBER}
- Manifest: General 461 centers; file SHA256 {gen_target.get('manifest_sha256')}; IDs SHA256 {gen_target.get('ids_sha256')}.
- Display precision: CSV full precision; Markdown/LaTeX rounded.

## 2. Block-v1 Q06/Q12/Q18/Q30 (tables 02-06 and Block per-image/per-sequence)
- Protocol: {BLOCK_PROTOCOL}
- Caliber: {BLOCK_CALIBER}
- Canonical manifests:
""" + "\n".join(f"  - {sev}: file `{Q_MANIFESTS[sev]}` SHA256 `{eval_summary['manifests'][sev]['file_sha256']}`, digest `{eval_summary['manifests'][sev]['digest']}`"
                for sev in SEVS) + f"""

## 3. IBPD detection (table 07)
- Protocol: {ibpd_protocol}
- Caliber: {ibpd_caliber}

## 4. Observation availability (table 09)
- Protocol: {obs_protocol}
- Caliber: {obs_caliber}

## 5. Complexity (table 08 and 08b)
- Protocol: {comp_protocol}
- Caliber: {comp_caliber}

## 6. Cross-protocol warning
Do **not** compare or merge General per-image mean PSNR with Block-v1 pooled PSNR as if identical. Always pair a number with its table/protocol identifier.
"""
(meta_dir / "STATISTICAL_CALIBERS.md").write_text(cal_doc)

# Source assets manifest
src_rows = []
for s in SOURCES.values():
    src_rows.append(dict(path=s["path"], sha256=s["sha256"], roles=";".join(s["roles"]), tables=";".join(s["tables"])))
write_csv_raw(meta_dir / "SOURCE_ASSETS_SHA256.csv", src_rows)
(meta_dir / "SOURCE_ASSETS_SHA256.json").write_text(json.dumps(list(SOURCES.values()), indent=2, ensure_ascii=False) + "\n")

# README
readme = f"""# PAPER_RESULTS_V02 — MTRC-IPT V0.2 unified paper result export

- Generated (UTC): {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
- Independent export root: `{ROOT}`
- Source sealed root: `{SEALED}` (original manifest SHA256 `{SEALED_MANIFEST_SHA}`, verified={SEALED_ORIGINAL_VERIFIED})
- Source paper-finalization root: `{PF}`
- Generator: `scripts/export_paper_results_v02.py` (copy archived under `reproducibility/`)
- All sealed results are read-only; this export creates only new files under `PAPER_RESULTS_V02`.

## Contents

- `TABLE_INDEX.md` / `metadata/table_index.csv|json`: every exported table with CSV/MD/LaTeX/metadata paths and hashes.
- `tables/01_general_all_methods/`: General all methods and all eight metrics.
- `tables/02_block_four_severity_full_psnr/`: Q06/Q12/Q18/Q30 Full pooled PSNR.
- `tables/03_q30_fusion_strategies/`: Q30 fusion strategy comparison.
- `tables/04_q30_depth_regions_psnr/`: Q30 all eight regions (plus region pixel definitions).
- `tables/05_core_component_ablation/`: final AUX-Q core ablation and strict matched controls.
- `tables/06_reliability_ablation/`: reliability mechanism ablation (Q30, all comparisons, descriptive decomposition, source copy).
- `tables/07_ibpd_detection/`: General/Q30 IBPD Precision/Recall/F1/IoU.
- `tables/08_complexity/`: unified BasicVSR++ Exp14 vs AUX-Q complexity and sealed six-method reference.
- `tables/09_observation_availability/`: original 60-frame temporal observation availability.
- `tables/10_per_image_per_sequence_and_visualization/`: mirrored per-image/per-sequence metrics and visualization asset index.
- `metadata/model_identities.csv|json`: model identity and checkpoint SHA256 registry.
- `metadata/SOURCE_ASSETS_SHA256.csv|json`: all source assets read with SHA256.
- `metadata/STATISTICAL_CALIBERS.md`: exact General vs Block vs IBPD/observation/complexity calibers.
- `metadata/EXCLUSIONS_AND_MISSING_ASSETS.md` and `metadata/MISSING_OR_EXCLUDED_ASSETS.csv`: excluded historical values and MISSING external methods.
- `task2_mixed_precision/`: mixed precision source audit, candidate policies, validation samples and budget (design only; no new GPU forward).
- `REAL_DATA_REQUIRED_ASSETS.md`: author-provided real-infrared asset checklist.
- `reproducibility/`: recovery records for the two prior script anomalies and reproducibility notes.

## Per-table metadata requirement

Every table has four files: `.csv` (full precision numeric values), `.md` (formatted table + model identity + protocol + statistical caliber + sources/SHA256 + notes), `.tex` (LaTeX table with metadata comments), and `.metadata.json` (structured wording, source paths and SHA256, output file SHA256). The Markdown and TeX files carry identity/protocol/caliber/source summaries; the JSON is authoritative.

## Headline reminders preserved (positive and negative)

- General AUX-Q: Full PSNR 42.919241 dB vs Spatial Res 42.919509 dB (-0.000268 dB); no gain, retained.
- Block Q30 Full PSNR: final AUX-Q 33.199657 dB; matched controls all lower: Learned Direct 33.024313, Point Sampling 32.450650, Without Explicit Differences 31.892207, Zero-Flow 32.784318.
- BasicVSR++ Exp14 Block-finetuned Q30 Full 34.055961 dB > AUX-Q by +0.856304 dB; retained.
- Aligned Mean/Median Q30 Full 27.798957 / 27.739330 dB (alpha=0.5), below AUX-Q.
- All historical ununified results and missing external methods are excluded/MISSING; see metadata/EXCLUSIONS_AND_MISSING_ASSETS.md.
"""
(ROOT / "README.md").write_text(readme)

# Final SHA manifest for PAPER_RESULTS_V02 (exclude manifest and seal)
manifest_path = ROOT / "SHA256SUMS.txt"
entries = []
for p in sorted(ROOT.rglob("*")):
    if p.is_file() and p != manifest_path and p.name != "SEAL.json" and not p.name.endswith(".tmp"):
        entries.append(f"{sha256_file(p)}  {p}")
manifest_path.write_text("\n".join(entries) + "\n", encoding="utf-8")
seal = dict(
    generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    root=str(ROOT),
    table_count=len(TABLES),
    tables=[t["table_id"] for t in TABLES],
    table_index_sha256=sha256_file(meta_dir / "table_index.json"),
    manifest=str(manifest_path),
    manifest_sha256=sha256_file(manifest_path),
    manifest_entries=len(entries),
    source_sealed_manifest_sha256=SEALED_MANIFEST_SHA,
    source_sealed_original_verified=SEALED_ORIGINAL_VERIFIED,
    source_paper_finalization_report_sha256=sha256_file(PF / "PAPER_FINALIZATION_EXECUTION_REPORT.md") if (PF / "PAPER_FINALIZATION_EXECUTION_REPORT.md").is_file() else None,
)
(ROOT / "SEAL.json").write_text(json.dumps(seal, indent=2, ensure_ascii=False) + "\n")
print("EXPORT_OK", ROOT, "tables", len(TABLES), "manifest_sha256", seal["manifest_sha256"], "sealed_ok", SEALED_ORIGINAL_VERIFIED)
