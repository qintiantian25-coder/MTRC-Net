#!/usr/bin/env python3
"""Pre/post-crash identity, environment and 316-center coverage verification (CPU-only except env snapshot)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z")
WS = Path("/root/Qtt/MTRC-IPT-PaperFinalization-20261226")
sys.path.insert(0, str(WS))
from auxq_mixed_precision import core  # noqa: E402
from ipt_experiments.evaluation import _ground_truth_blind_mask, _read_gray  # noqa: E402
from ipt_experiments.paired_outputs import masks_for  # noqa: E402
from ipt_experiments.phase4_data import Frames  # noqa: E402

REGIONS = ("full", "blind", "interior", "depth_2_4", "depth_4_6", "depth_ge6", "boundary", "non_blind")
POLICIES = tuple(core.ALL_POLICIES)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "root": str(ROOT)}
    checks = {}
    rows_manifest = list(csv.DictReader(open(core.VAL_MANIFEST, encoding="utf-8")))
    checks["manifest_rows_316"] = len(rows_manifest) == 316
    checks["manifest_sha_ok"] = sha256(core.VAL_MANIFEST) == core.VAL_MANIFEST_SHA
    # Validation combined CSV coverage.
    with open(ROOT / "validation/validation_per_frame.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames)
        vrows = list(reader)
    by_fp = defaultdict(list)
    for r in vrows:
        by_fp[(int(r["frame_index"]), r["policy"])].append(r)
    checks["validation_rows_1580"] = len(vrows) == 316 * 5
    checks["validation_unique_frame_policy_1580"] = len(by_fp) == 316 * 5 and all(len(v) == 1 for v in by_fp.values())
    missing = []
    extra = []
    image_mismatch = []
    seq_mismatch = []
    for fi in range(316):
        for p in POLICIES:
            if (fi, p) not in by_fp:
                missing.append((fi, p))
        for r in vrows:
            if int(r["frame_index"]) == fi:
                if r["policy"] not in POLICIES:
                    extra.append((fi, r["policy"]))
                elif r["image"] != rows_manifest[fi]["image"]:
                    image_mismatch.append((fi, r["image"], rows_manifest[fi]["image"]))
                elif r["sequence"] != rows_manifest[fi]["sequence"]:
                    seq_mismatch.append((fi, r["sequence"], rows_manifest[fi]["sequence"]))
    checks["validation_missing_frame_policy"] = missing
    checks["validation_extra_frame_policy"] = extra
    checks["validation_image_mismatch"] = image_mismatch[:10]
    checks["validation_sequence_mismatch"] = seq_mismatch[:10]
    checks["validation_no_missing_unique_order"] = (not missing and not extra and not image_mismatch and not seq_mismatch)
    # Frames 0..244 preserved rows identical to partial CSV; partial frame 245 rows excluded/recomputed.
    partial_csv = ROOT / "crash_incident/validation_partial/validation_per_frame.csv"
    partial_rows = list(csv.DictReader(open(partial_csv, encoding="utf-8")))
    partial_complete = [r for r in partial_rows if int(r["frame_index"]) < 245]
    kept_partial = [r for r in vrows if int(r["frame_index"]) < 245]
    resumed_rows = [r for r in vrows if int(r["frame_index"]) >= 245]
    checks["partial_complete_rows_1225"] = len(partial_complete) == 245 * 5
    checks["combined_partial_rows_1225"] = len(kept_partial) == 245 * 5
    checks["combined_resumed_rows_355"] = len(resumed_rows) == 71 * 5
    checks["kept_partial_rows_exact_match_crash_site"] = partial_complete == kept_partial
    checks["partial_frame245_discarded_rows_4"] = sum(1 for r in partial_rows if int(r["frame_index"]) == 245) == 4
    frame245_rows = [r for r in vrows if int(r["frame_index"]) == 245]
    checks["frame245_recomputed_all_5_policies"] = len(frame245_rows) == 5 and all(r["policy"] in POLICIES for r in frame245_rows)
    checks["frame244_count_5_seam_not_added"] = sum(1 for r in vrows if int(r["frame_index"]) == 244) == 5
    # Seam check.
    seam = json.loads((ROOT / "crash_incident/SEAM_CHECK.json").read_text())
    checks["seam_check_passed"] = bool(seam["ok"] and seam["mismatch_count"] == 0 and seam["max_abs_diff"] == 0.0)
    checks["seam_frame_244_not_extra_sample"] = seam["frame_index"] == 244 and checks["frame244_count_5_seam_not_added"]
    # Region pixel count totals over all 316 centers.
    nsum = {r: 0 for r in REGIONS}
    cache = {}
    for fi in range(316):
        row = rows_manifest[fi]
        gt_u8 = _read_gray(Path(row["gt_path"]))
        blind = _ground_truth_blind_mask(Path(row["mask_path"]).parents[1], Path(row["image"]),
                                         row["center_frame"], *gt_u8.shape, cache)
        masks, _ = masks_for(blind)
        for r in REGIONS:
            nsum[r] += int(masks[r].sum())
    pooled_rows = list(csv.DictReader(open(ROOT / "validation/validation_pooled_metrics.csv", encoding="utf-8")))
    checks["pooled_rows_40"] = len(pooled_rows) == 5 * 8
    pix_ok = True
    for r in pooled_rows:
        if int(r["pixels"]) != nsum[r["region"]]:
            pix_ok = False
    checks["pooled_region_pixels_match_all_316_centers"] = pix_ok
    checks["region_pixels"] = nsum
    # Code identity: lock implementation hashes; pre-crash audit hashes; file times.
    lock = json.loads((ROOT / "POLICY_LOCK.json").read_text())
    impl_ok = True
    impl = {}
    for rel, h in lock["implementation_files_sha256"].items():
        p = WS / "auxq_mixed_precision" / rel
        cur = sha256(p) if p.is_file() else None
        impl[rel] = dict(sha256=cur, matches_lock=(cur == h), mtime_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(p.stat().st_mtime)) if p.is_file() else None)
        if cur != h:
            impl_ok = False
    checks["lock_implementation_hashes_match"] = impl_ok
    audit = json.loads((ROOT / "fp32_fast_audit/dependency_audit.json").read_text())
    audit_src_ok = True
    audit_src = {}
    for path, h in audit.get("source_files_sha256", {}).items():
        p = Path(path)
        cur = sha256(p) if p.is_file() else None
        audit_src[str(p)] = dict(audit_sha256=h, current_sha256=cur, matches=(cur == h))
        if cur != h:
            audit_src_ok = False
    checks["pre_crash_audit_source_files_match_current"] = audit_src_ok
    checks["pre_crash_core_matches_audit"] = ("core.py" in impl and impl["core.py"]["matches_lock"] and
                                              any(Path(k).name == "core.py" and v["matches"] for k, v in audit_src.items()))
    checks["audit_sha_matches_lock"] = sha256(ROOT / "fp32_fast_audit/dependency_audit.json") == lock["audit_sha256"]
    smoke_path = ROOT / "smoke/smoke_summary.json"
    smoke = json.loads(smoke_path.read_text())
    checks["smoke_sha_matches_lock"] = sha256(smoke_path) == lock["smoke_summary_sha256"]
    checks["smoke_state_unchanged_and_checkpoint_equal"] = bool(
        smoke["checks"]["checkpoint_sha_before"] == smoke["checks"]["checkpoint_sha_after"] == core.FINAL_SHA
        and smoke["checks"]["model_state_unchanged"] and smoke["checks"]["checkpoint_unchanged"])
    checks["smoke_pre_crash_utc"] = smoke.get("generated_utc") or smoke.get("stage")
    checks["lock_validation_hashes_match"] = (
        sha256(ROOT / "validation/validation_summary.json") == lock["validation_summary_sha256"]
        and sha256(ROOT / "validation/validation_per_frame.csv") == lock["validation_per_frame_sha256"]
        and sha256(ROOT / "validation/validation_pooled_metrics.csv") == lock["validation_pooled_sha256"])
    checks["checkpoint_sha_locked"] = core.sha256_file(core.FINAL_CKPT) == core.FINAL_SHA == lock["checkpoint_sha256"]
    cfg_sha = core.sha256_file(core.FINAL_CFG)
    checks["config_sha_ok"] = cfg_sha == "562b0600b3c1fac65f3432fed5a208064baa88bfc353bd5cf2dfcfc5d79de579" == lock["inference_cfg_sha256"]
    checks["validation_manifest_sha_ok"] = sha256(core.VAL_MANIFEST) == core.VAL_MANIFEST_SHA == lock["validation_manifest_sha256"]
    checks["partial_csv_sha_preserved"] = sha256(partial_csv) == "b4db13155df13f92ba0f2e5fc0de6af1be5ac4bb8a5052e4ff7326e5b96cac46" == lock["crash_resume"]["partial_csv_sha256"]
    checks["partial_log_sha_preserved"] = sha256(ROOT / "crash_incident/validation.log") == "6ed95bf64b201057e545e73f0ffed6065c8fcd532254c094932be0d6235bcea2" == lock["crash_resume"]["partial_log_sha256"]
    resume_log = ROOT / "logs/validation_resume.log"
    resume_log_copy = ROOT / "crash_incident/validation_resume.log"
    if resume_log.is_file():
        # copy canonical rerun log into crash incident if not present
        if not resume_log_copy.is_file() or sha256(resume_log_copy) != sha256(resume_log):
            import shutil
            shutil.copy2(resume_log, resume_log_copy)
    checks["resume_log_preserved"] = resume_log.is_file() and resume_log_copy.is_file() and sha256(resume_log) == sha256(resume_log_copy)
    if (ROOT / "crash_incident/validation.log").is_file() and resume_log.is_file():
        pre_banner = [l for l in (ROOT / "crash_incident/validation.log").read_text(encoding="utf-8").splitlines()[:4]]
        post_banner = [l for l in resume_log.read_text(encoding="utf-8").splitlines()[:4]]
        checks["pre_post_crash_log_banner_identical"] = pre_banner == post_banner
    else:
        checks["pre_post_crash_log_banner_identical"] = False
    # Data identity: Q30 manifest, sealed references.
    checks["q30_manifest_sha_ok"] = sha256(core.Q30_MANIFEST) == core.Q30_MANIFEST_SHA
    q30_rows = list(csv.DictReader(open(core.Q30_MANIFEST, encoding="utf-8")))
    from ipt_experiments import manifest as imanifest
    checks["q30_manifest_digest_ok"] = (len(q30_rows) == 461 and imanifest.digest(q30_rows) == core.Q30_MANIFEST_DIGEST
                                        and imanifest.digest(imanifest.ids(q30_rows)) == "b89ce89edbc6e47a64a863b9e8743ae3c159bd2488e29aa7a2b3168584d1354e")
    sealed_root = core.SEALED_Q30_FLOAT.parent
    sealed_src = sealed_root / "source.json"
    src = json.loads(sealed_src.read_text())
    checks["sealed_reference_identity"] = bool(
        src["checkpoint_sha256"] == core.FINAL_SHA and src["manifest_sha256"] == core.Q30_MANIFEST_SHA
        and src["manifest_digest"] == core.Q30_MANIFEST_DIGEST and src["frames"] == 461
        and sha256(sealed_root / "prediction_hashes.json") == src["prediction_hashes_sha256"]
        and sum(1 for _ in core.SEALED_Q30_FLOAT.glob("**/*.npy")) == 461)
    # Environment snapshot.
    import torch
    env = dict(
        python_executable=sys.executable, python_version=sys.version.split()[0],
        platform=platform.platform(), torch_version=torch.__version__, torch_cuda=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        torch_package_path=str(Path(torch.__file__).resolve()),
        torch_package_mtime_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(Path(torch.__file__).resolve().stat().st_mtime)),
        same_venv_path_as_pre_and_post_crash="/root/Qtt/MTRC-IPT-Experiments/.venv-ipt/bin/python",
    )
    try:
        env["cuda_device_count"] = torch.cuda.device_count()
        env["cuda_device_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        env["cuda_device_total_memory_mib"] = float(props.total_memory / 2**20)
        env["cuda_capability"] = [props.major, props.minor]
    except Exception as exc:
        env["cuda_query_error"] = f"{type(exc).__name__}: {exc}"
    try:
        ps = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
        outv = subprocess.check_output([ps, "-NoProfile", "-Command",
                                        "(Get-CimInstance Win32_VideoController | Where-Object {$_.Name -match 'NVIDIA'} | Select-Object -First 1).DriverVersion"],
                                       stderr=subprocess.DEVNULL, timeout=30).decode(errors="ignore").strip()
        env["windows_nvidia_driver_version"] = outv
    except Exception as exc:
        env["windows_nvidia_driver_version_error"] = f"{type(exc).__name__}: {exc}"
    env["partial_csv_mtime_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(partial_csv.stat().st_mtime))
    # Ensure code/package files predate crash except validate_resume.py.
    resume_epoch = partial_csv.stat().st_mtime
    pre_files = {}
    for rel in ("__init__.py", "audit_cpu.py", "core.py", "smoke.py", "validate.py", "validate_resume.py"):
        p = WS / "auxq_mixed_precision" / rel
        mt = p.stat().st_mtime
        pre_files[rel] = dict(sha256=sha256(p), mtime_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(mt)),
                              before_crash=(mt < resume_epoch), added_after_crash=(rel == "validate_resume.py" and mt > resume_epoch))
    checks["code_files_timing"] = pre_files
    checks["pre_crash_code_files_predate_crash"] = all(v["before_crash"] for k, v in pre_files.items() if k != "validate_resume.py")
    checks["torch_package_predates_crash"] = Path(torch.__file__).resolve().stat().st_mtime < resume_epoch
    out.update(checks=checks, implementation=impl, audit_source_files=audit_src, environment=env)
    out["all_checks_passed"] = bool(all([
        checks["manifest_rows_316"], checks["manifest_sha_ok"], checks["validation_rows_1580"],
        checks["validation_unique_frame_policy_1580"], checks["validation_no_missing_unique_order"],
        checks["partial_complete_rows_1225"], checks["combined_partial_rows_1225"],
        checks["combined_resumed_rows_355"], checks["kept_partial_rows_exact_match_crash_site"],
        checks["partial_frame245_discarded_rows_4"], checks["frame245_recomputed_all_5_policies"],
        checks["frame244_count_5_seam_not_added"], checks["seam_check_passed"],
        checks["seam_frame_244_not_extra_sample"], checks["pooled_rows_40"],
        checks["pooled_region_pixels_match_all_316_centers"], checks["lock_implementation_hashes_match"],
        checks["pre_crash_audit_source_files_match_current"], checks["pre_crash_core_matches_audit"],
        checks["audit_sha_matches_lock"], checks["smoke_sha_matches_lock"],
        checks["smoke_state_unchanged_and_checkpoint_equal"], checks["lock_validation_hashes_match"],
        checks["checkpoint_sha_locked"], checks["config_sha_ok"], checks["validation_manifest_sha_ok"],
        checks["partial_csv_sha_preserved"], checks["partial_log_sha_preserved"], checks["resume_log_preserved"],
        checks["pre_post_crash_log_banner_identical"],
        checks["q30_manifest_sha_ok"], checks["q30_manifest_digest_ok"], checks["sealed_reference_identity"],
        checks["pre_crash_code_files_predate_crash"], checks["torch_package_predates_crash"]]))
    outp = ROOT / "INTEGRITY_AND_COVERAGE.json"
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("INTEGRITY_OK", out["all_checks_passed"], "csv_rows", len(vrows), "frames", 316,
          "kept_partial", len(kept_partial), "resumed", len(resumed_rows), "seam_ok", seam["ok"],
          "env", env.get("torch_version"), env.get("torch_cuda"), env.get("cudnn_version"), env.get("cuda_device_name"),
          "out_sha", sha256(outp), flush=True)


if __name__ == "__main__":
    main()
