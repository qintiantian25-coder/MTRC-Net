#!/usr/bin/env python3
"""Recompute the final SHA256 manifest and FINAL_SEAL after all outputs are static.

Used once after the final report and its build log are complete so that the
manifest itself does not hash a log file that is still being written by the
report process. Does not modify the report or any result file.
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
SEALED = Path("/root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64")
WS = Path("/root/Qtt/MTRC-IPT-PaperFinalization-20261226")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    report_path = PF / "PAPER_FINALIZATION_EXECUTION_REPORT.md"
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
    sealed_check = subprocess.run(
        ["sha256sum", "-c", str(SEALED / "logs/EXP16_FINAL_RESULTS_SHA256SUMS.txt")],
        cwd=SEALED, text=True, capture_output=True)
    sealed_ok = sealed_check.returncode == 0
    status = json.loads((PF / "task_status.json").read_text())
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
    print("SEAL_OK", "report", seal["report_sha256"], "manifest", seal["sha256_manifest_sha256"],
          "entries", len(entries), "sealed_original_ok", sealed_ok, flush=True)


if __name__ == "__main__":
    main()
