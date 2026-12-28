#!/usr/bin/env python3
"""Evaluation-only recovery for General AUX-Q after a metadata-dict TypeError.

The tracked training/evaluation modules and all checkpoints remain untouched.
The original `evaluate_general` called:
    dict(**context, ..., frozen_sha256=..., validation_precision=...)
where `context` already contained both keys -> TypeError before any test
inference.  This wrapper keeps every check and output calculation identical
and only merges the duplicate metadata keys correctly, in memory.
"""
import argparse
import json
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ipt_experiments import general_aux_q as gaq  # noqa: E402
from ipt_experiments import general_aux_evaluation as gae  # noqa: E402
from ipt_experiments import manifest  # noqa: E402
from ipt_experiments.phase4_init import require, METRIC, frozen, check_state  # noqa: E402
from ipt_experiments.training import _atomic_json, sha256  # noqa: E402


def evaluate_general_fixed(root, out, cfg, model, device, audit, meta, rows, context, peaks, exclusive=None):
    from training.train_general_aux_q import load_state

    selected = meta["winners"][METRIC]
    require(
        meta["early_stopping"]["stop_reason"]
        and sha256(root / "best_val_blind_psnr.pt") == selected["sha256"],
        "No verified final winner",
    )
    require(
        manifest.digest(manifest.ids(rows)) == gaq.GENERAL_IDS_SHA,
        "General test IDs digest mismatch",
    )
    state = load_state(root, meta, METRIC)
    model.load_state_dict(state["model"], strict=True)
    check_state(model, audit["tensors"])
    del state
    require(sha256(root / "best_val_blind_psnr.pt") == selected["sha256"], "Winner changed")
    base = {k: v for k, v in context.items() if k not in ("frozen_sha256", "validation_precision")}
    info = dict(
        **base,
        training_dataset="general",
        adaptation="none",
        severity="general",
        test_dataset="general",
        checkpoint_sha256=selected["sha256"],
        epoch=selected["epoch"],
        selection_metric=METRIC,
        ids_sha256=manifest.digest(manifest.ids(rows)),
        frozen_sha256=audit["frozen_sha256"],
        variant="full",
        precision="explicit FP32/TF32-off/deterministic - original_fp32",
        validation_precision=context.get("validation_precision"),
    )
    require(
        info["frozen_sha256"] == context["frozen_sha256"]
        and info["validation_precision"] == context["validation_precision"],
        "Metadata merge changed frozen/validation precision",
    )
    with peaks.measure("inference"):
        gae.target_scores(model, cfg, rows, "general", device, out / "general", info)
    require(frozen(model) == audit["frozen_sha256"], "Frozen state drift")
    gae.tables_general(out, selected["sha256"], sha256(out / "general" / "manifest.csv"))
    return out / "general"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="general-auxq-20261226T024857Z")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    run = gaq.BASE / "runs" / args.run_id
    snap = json.loads((run / "snapshot.json").read_text())
    rev = gaq.revision()
    require(rev == snap["revision"], "Workspace revision differs from training snapshot; refusing recovery")
    require(sha256(Path(__file__).resolve()) == sha256(WS / "scripts/general_eval_recovery.py"), "Script path identity")
    gaq.evaluate_general = evaluate_general_fixed
    t0 = time.time()
    gaq.main(["evaluate", "--run-id", args.run_id, "--gpu", str(args.gpu)])
    status = json.loads((run / "status.json").read_text())
    require(status.get("state") == "completed", "General evaluation did not complete")
    meta = {
        "recovery_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": time.time() - t0,
        "initial_failure": "TypeError: dict() got multiple values for keyword argument 'frozen_sha256' "
                           "in ipt_experiments/general_aux_evaluation.py:319 (evaluation metadata only; "
                           "occurred before any test inference; training/selection already completed and sealed)",
        "fix": "Evaluation-only in-memory metadata merge: remove duplicate frozen_sha256/validation_precision "
               "from **context, then supply the same values explicitly; all original checks and scoring "
               "functions unchanged; no tracked source file, checkpoint, data, or protocol modified.",
        "workspace_revision": rev,
        "snapshot_digest": manifest.digest(snap),
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "evaluation_status": status,
        "sealed": json.loads((run / "sealed.json").read_text()),
        "best_checkpoint_sha256": sha256(run / "best_val_blind_psnr.pt"),
    }
    _atomic_json(run.parents[1] / "general_aux_q" / "evaluation_recovery.json", meta)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
