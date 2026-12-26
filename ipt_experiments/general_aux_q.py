"""General-only AUX-Q formal training / evaluation lifecycle.

Protocol is copied item-by-item from Exp10 General-only
(ipt_experiments/config/phase4.toml) and only replaces the model with the final
AUX-Q architecture (aux_proj added, zero-initialized).  The initialization is
the sealed exp10_general_init.pt; no Block-v1 AUX-Q weights are imported.
"""

import argparse
import configparser
import csv
import fcntl
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path

import cv2
import torch

from common.determinism import set_global_determinism
from models.mtrc_net import build_mtrc_net
from training.train_general_aux_q import (
    ALIASES,
    METRIC,
    TRC,
    fit,
    load_state,
    policy,
    verified,
)
from . import gpu, manifest, phase4_data as data, phase4_init as p4i, provenance
from .general_aux_metrics import validate
from .general_aux_evaluation import evaluate_general
from .phase4_data import GENERAL
from .phase4_init import require, read, frozen, check_state, tensor_hash, protocol
from .settings import WORKSPACE_ROOT
from .training import _atomic_json, _utc_now, sha256

ID = "general_aux_q"
RESULTS = Path("/root/Qtt/MTRC-IPT-Results")
PF_ROOT = RESULTS / "paper_finalization" / "20261226T024857Z"
BASE = PF_ROOT / "general_aux_q"
INIT_DIR = RESULTS / "phase4/initializations/general-20261223T103035Z-9a01cf4"
INIT_SHA = "33f38334aa1ac981b3a6b4a2b99b3f1aa8e8d6c86491b5b1516b65398fe030be"
PROV_SHA = "595b92b90a05306493fd36d86bdcce3a1d6a47616386c70b01bcf833e801d7d6"
CFG_SHA = "d241fe6fde1be03874905b8032fdbcf15e138cee52ef21fbe0af12ae8922e65f"
H0_FROZEN_SHA = "67e679402779286211981b425420f24874c782fc8ebc8e7bf2f0f4e29993cc4b"
GENERAL_CANONICAL_MANIFEST = RESULTS / "manifests/general/9eead46b7d37a17c9c791244925491cba38638a7f4b780be83fb9c36caca0e1c.csv"
GENERAL_IDS_SHA = "b89ce89edbc6e47a64a863b9e8743ae3c159bd2488e29aa7a2b3168584d1354e"
TOTAL_PARAMS = 9958678
TRAINABLE_PARAMS = 3546187
HEAD_PARAMS = 35905
AUX_PARAMS = 10368


def revision():
    try:
        rev = provenance.revision()
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"Cannot compute workspace provenance: {exc}")
    files = [
        "ipt_experiments/general_aux_q.py",
        "ipt_experiments/general_aux_metrics.py",
        "ipt_experiments/general_aux_evaluation.py",
        "training/train_general_aux_q.py",
        "common/config.py",
        "models/stage3_trcm.py",
        "models/candidate_reliability.py",
        "models/mtrc_net.py",
        "models/stage2_spatial.py",
        "scripts/general_aux_q.py",
    ]
    return dict(
        **rev,
        phase4_sha256=sha256(p4i.CONFIG),
        script_hashes={f: sha256(WORKSPACE_ROOT / f) for f in files},
    )


def make_aux_config(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    p = protocol()
    p4i.make_config(path, p)
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(path)
    if not cp.has_section("exp16"):
        cp.add_section("exp16")
    cp["exp16"]["candidate_reliability"] = "aux_q"
    cp["exp16"]["initialization"] = "recipe_E10"
    with path.open("w") as f:
        cp.write(f)
    return path


def check_aux_config(cfg):
    require(
        (
            cfg.candidate_reliability,
            cfg.reconstruction_mode,
            cfg.trcm_sampling_mode,
            bool(cfg.trcm_explicit_differences),
            bool(cfg.trcm_zero_motion_flow),
            cfg.s2_trc_loss_mode,
            cfg.s2_trc_region_mode,
            float(cfg.s2_trc_lambda0),
            float(cfg.s2_trc_loss_weight),
            int(cfg.s2_blockv1_central_size),
            cfg.s2_mtrc_fusion_mode,
            float(cfg.s2_mtrc_detect_threshold),
            cfg.detect_mode,
            int(cfg.num_seq),
            int(cfg.us_kernel_size),
            float(cfg.grad_clip_norm),
            bool(cfg.use_amp),
            str(cfg.amp_dtype).lower(),
        )
        == (
            "aux_q", "residual", "dense", True, False,
            "paper_l1", "blind", 0.2, 1.0, 0,
            "paper_fill", 0.5, "detect", 5, 3, 0.5, True, "bf16",
        ),
        "General AUX-Q model config drift",
    )
    p = protocol()
    require(
        (cfg.seed, cfg.num_epochs, float(cfg.lr), cfg.patch_size, cfg.batch_size,
         cfg.nThreads, int(cfg.val_period), cfg.test_checkpoint_strategy)
        == (p["seed"], p["epochs"], p["learning_rate"], p["patch_size"],
            p["batch_size"], p["workers"], 1, "blindpsnr"),
        "General AUX-Q training config drift",
    )


def load_init(cfg_path):
    require(INIT_DIR.is_dir(), f"Missing init folder {INIT_DIR}")
    require(sha256(INIT_DIR / "exp10_general_init.pt") == INIT_SHA, "Changed General H0 init")
    require(sha256(INIT_DIR / "provenance.json") == PROV_SHA, "Changed provenance.json")
    require(sha256(INIT_DIR / "model.cfg") == CFG_SHA, "Changed General H0 model.cfg")
    prov = read(INIT_DIR / "provenance.json")
    require(prov["init_sha256"] == INIT_SHA, "Provenance init hash mismatch")
    require(prov["experiment"] == p4i.ID, "Wrong provenance experiment")
    require(prov["protocol_sha256"] == sha256(p4i.CONFIG), "Phase4 protocol changed")

    # Verify the sealed H0 geometry model and its source whitelist.
    _, geom, geom_audit = p4i.load_init(INIT_DIR)
    frozen_geom = frozen(geom)
    require(frozen_geom == H0_FROZEN_SHA and prov["frozen_sha256"] == H0_FROZEN_SHA,
            "General H0 frozen hash mismatch")
    del geom

    require(cfg_path.is_file(), f"Missing aux config {cfg_path}")
    cfg, model = build_mtrc_net(str(cfg_path), verbose=False)
    check_aux_config(cfg)
    rn = model.restoration_network
    head = rn.trc_head
    require(rn.candidate_reliability == "aux_q" and head.aux_proj is not None
            and head.aux_proj.bias is None and head.aux_proj.in_channels == 36
            and head.net[0].bias is not None, "Invalid General AUX-Q head")
    require(sum(p.numel() for p in model.parameters()) == TOTAL_PARAMS
            and sum(p.numel() for p in model.parameters() if p.requires_grad) == TRAINABLE_PARAMS
            and sum(p.numel() for p in head.parameters()) == HEAD_PARAMS
            and sum(p.numel() for p in head.aux_proj.parameters()) == AUX_PARAMS,
            "General AUX-Q parameter count mismatch")

    ckpt = torch.load(INIT_DIR / "exp10_general_init.pt", map_location="cpu", weights_only=True)
    require(set(ckpt) == {"model"}, "Inherited training state in General init")
    state = ckpt["model"]
    require(len(state) == 1323, "Unexpected H0 tensor count")
    res = model.load_state_dict(state, strict=False)
    require(set(res.missing_keys) == {"restoration_network.trc_head.aux_proj.weight"}
            and not res.unexpected_keys,
            f"H0 partial load keys mismatch: missing={res.missing_keys}, unexpected={res.unexpected_keys}")
    for k, v in model.state_dict().items():
        if k == "restoration_network.trc_head.aux_proj.weight":
            require(torch.count_nonzero(v) == 0, "aux_proj is not zero-initialized")
            continue
        require(k in state and torch.equal(v, state[k]) and torch.isfinite(v).all(),
                f"Changed H0 tensor: {k}")
    require(torch.count_nonzero(head.aux_proj.weight) == 0, "aux_proj non-zero")
    actual_frozen = frozen(model)
    require(actual_frozen == frozen_geom == H0_FROZEN_SHA, "Actual frozen hash mismatch")

    # Augment the 1323-tensor geometry audit with the zero aux_proj tensor.
    tensors = dict(geom_audit["tensors"])
    aux_name = "restoration_network.trc_head.aux_proj.weight"
    zero = torch.zeros_like(head.aux_proj.weight)
    tensors[aux_name] = dict(
        group="trc_head.aux_proj", source="native_zero", shape=list(zero.shape),
        dtype=str(zero.dtype), elements=zero.numel(), buffer=False, trainable=True,
        before=tensor_hash(zero), after=tensor_hash(zero), changed=False,
    )
    require(len(tensors) == 1324, "Aux audit tensor count")
    audit = dict(
        tensors=tensors,
        frozen_sha256=actual_frozen,
        init_sha256=INIT_SHA,
        provenance_sha256=PROV_SHA,
        model_cfg_sha256=CFG_SHA,
        aux_config_sha256=sha256(cfg_path),
        modules=geom_audit.get("modules", {}),
        sources=prov.get("sources", {}),
        params=dict(total=TOTAL_PARAMS, trainable=TRAINABLE_PARAMS,
                    head=HEAD_PARAMS, aux_proj=AUX_PARAMS, frozen=6412491),
        trainable_tensors=477,
        frozen_tensors=847,
        head_raw_tensors=6,
    )
    return cfg, model.eval(), audit


def check_state_initial(model, audit):
    check_state(model, audit["tensors"], initial=True)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def exclusive(index):
    def query(kind, fields):
        return subprocess.check_output(
            ["nvidia-smi", "-i", str(index), "--query-" + kind + "=" + fields,
             "--format=csv,noheader,nounits"],
            text=True,
        ).strip()

    others = {p for p in query("compute-apps", "pid").split() if p} - {str(os.getpid())}
    require(not others, f"Physical GPU {index} in use by {others}")
    free = int(query("gpu", "memory.free"))
    require(free >= 25000, f"Insufficient GPU memory {free} MiB")
    return free


def precision_state():
    return dict(
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
        deterministic_warn_only=bool(torch.is_deterministic_algorithms_warn_only_enabled()),
    )


def enforce_general_precision():
    st = precision_state()
    require(not st["cudnn_allow_tf32"] and not st["cuda_matmul_allow_tf32"]
            and st["float32_matmul_precision"] == "highest",
            "General validation/evaluation requires explicit TF32-off FP32")
    return st


def preflight():
    BASE.mkdir(parents=True, exist_ok=True)
    cfg_path = BASE / "aux_model.cfg"
    make_aux_config(cfg_path)
    cfg, model, audit = load_init(cfg_path)
    rows, files = data.audit_general(GENERAL)
    p = protocol()
    dataset = data.training_set(GENERAL, rows["train"], p["patch_size"])
    require(len(dataset) // p["batch_size"] == 264 and len(rows["val"]) == 316,
            "General training budget mismatch")
    require(len(rows["train"]) == 1057, "General train center count mismatch")
    snapshot = dict(
        experiment_id=ID,
        config=p,
        init_dir=str(INIT_DIR),
        init_sha256=INIT_SHA,
        provenance_sha256=PROV_SHA,
        model_cfg_sha256=CFG_SHA,
        aux_config_sha256=sha256(cfg_path),
        frozen_sha256=audit["frozen_sha256"],
        data_root=str(GENERAL),
        data_hashes={k: manifest.digest(f) for k, f in files.items()},
        centers={k: dict(count=len(v), ids_sha256=manifest.digest(manifest.ids(v)))
                 for k, v in rows.items()},
        steps=264,
        selection_metric=METRIC,
        targets=["general"],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        opencv=cv2.__version__,
        python=platform.python_version(),
        loss_name="val_L_TRC",
        revision=revision(),
    )
    return snapshot, cfg, model, audit, dataset, rows, files


def _snapshot_base(snapshot):
    return dict(snapshot)


def smoke(root, cfg, model, audit, device, train, rows, p, snap, peaks, guard):
    val = [next(r for r in rows["val"] if r["sequence"] == s) for s in ("001", "002")]
    fit(root, cfg, model, train, val, p, device, snap, audit["frozen_sha256"], peaks,
        steps=1, pause_after=1, exclusive=guard)
    require(read(root / "status.json")["state"] == "controlled_pause", "Missing controlled pause")
    cfg2, restored, audit2 = load_init(BASE / "aux_model.cfg")
    restored.to(device)
    fit(root, cfg2, restored, train, val, p, device, snap, audit2["frozen_sha256"], peaks,
        steps=1, resume=True, pause_after=2, exclusive=guard)
    info = verified(root, p, snap, complete=False)
    require(info["last"]["epoch"] == 2 and info["history"][-1]["global_step"] == 2,
            "Smoke updates mismatch")
    for metric, file in ALIASES.items():
        source = info["last"] if metric == "last" else info["winners"][metric]
        require(sha256(root / file) == source["sha256"], "Smoke publication failed")
    winner = load_state(root, info, METRIC)
    restored.load_state_dict(winner["model"], strict=True)
    check_state(restored, audit2["tensors"])
    with peaks.measure("inference"):
        measured, _ = validate(restored, cfg2, val, device, root / "reloaded")
    require(measured[METRIC] == info["winners"][METRIC]["value"], "Reloaded validation mismatch")
    initial_metrics = read(root / "initial" / "metrics.json")
    initial_diag = read(root / "initial" / "diagnostic.json")
    require(initial_diag.get("delta_abs", 1.0) == 0.0, "Initial delta_T is not zero")
    hist = read(root / "selection.json")["history"]
    aux_proj_smoke = dict(
        epoch1_delta_l2=hist[0].get("aux_proj_delta_l2") if hist else None,
        epoch1_grad_nonzero_steps=hist[0].get("aux_proj_grad_nonzero_steps") if hist else None,
        epoch2_delta_l2=hist[-1].get("aux_proj_delta_l2") if hist else None,
        epoch2_grad_nonzero_steps=hist[-1].get("aux_proj_grad_nonzero_steps") if hist else None,
        epoch2_first_nonzero_step=hist[-1].get("aux_proj_first_nonzero_step") if hist else None,
        rule="H0 zero last layer allows step-1 zero aux_proj gradient; nonzero finite gradient and "
             "update required by end of E1 in formal 264-step training (verified by smoke over two updates)",
    )
    _atomic_json(
        root / "smoke_pass.json",
        dict(
            snapshot=snap,
            selection_sha256=sha256(root / "selection.json"),
            updates=2,
            restored=True,
            validation_images=2,
            metric=measured[METRIC],
            initial_identity=dict(
                delta_abs=initial_diag.get("delta_abs"),
                frozen_outputs=initial_diag.get("frozen_outputs"),
            ),
            aux_proj_smoke=aux_proj_smoke,
            precision_state=precision_state(),
        ),
    )
    _atomic_json(root / "status.json", dict(state="smoke_passed", updates=2))


def verify_smoke(smoke_root, base_snapshot, p):
    snap = read(smoke_root / "snapshot.json")
    require(snap.get("mode") == "production-smoke" and snap.get("run_id") == smoke_root.name,
            "Wrong smoke snapshot mode/id")
    a = {k: v for k, v in snap.items() if k not in ("mode", "run_id", "hardware", "determinism")}
    b = dict(base_snapshot)
    require(a == b, "Smoke and formal preflight provenance differ")
    check = read(smoke_root / "smoke_pass.json")
    key = manifest.digest(snap)
    aux_chk = check.get("aux_proj_smoke", {})
    require(
        check["snapshot"] == key
        and check["selection_sha256"] == sha256(smoke_root / "selection.json")
        and check["updates"] == 2
        and check["restored"]
        and aux_chk.get("epoch2_grad_nonzero_steps", 0) > 0
        and (aux_chk.get("epoch2_delta_l2") or 0.0) > 0,
        "Missing or incompatible production smoke",
    )
    verified(smoke_root, p, key, complete=False)
    return snap, key


def collapse_rows(history):
    fields = [
        "epoch", "global_step", "lr", "train_loss", "val_blind_psnr", "val_L_TRC",
        "val_full_psnr", "full_gain_db", "blind_gain_db",
        "region_full_gain_db", "region_blind_gain_db",
        "region_interior_gain_db", "region_depth_ge6_gain_db",
        "relu1_zero_frac", "relu1_active_channels",
        "relu2_zero_frac", "relu2_fully_zero_channels", "relu2_active_channels",
        "delta_T_mean", "delta_T_std", "delta_T_abs_mean", "delta_T_abs_max",
        "last_conv_bias_share", "last_conv_content_abs_mean", "last_conv_z_abs_mean",
        "aux_proj_grad_nonzero_steps", "aux_proj_first_nonzero_step",
        "aux_proj_grad_norm_mean", "aux_proj_grad_norm_max", "aux_proj_delta_l2",
        "delta_scale_mean", "delta_scale_std", "delta_scale_min", "delta_scale_max",
        "single_exp_max_abs_diff", "epoch_seconds",
    ]
    return [{k: row.get(k) for k in fields} for row in history]


def seal_winner(root, meta, snap_key):
    selected = meta["winners"][METRIC]
    require(meta["early_stopping"]["stop_reason"] is not None, "No finished stop reason")
    require(sha256(root / "best_val_blind_psnr.pt") == selected["sha256"], "Winner changed")
    seal = dict(
        **selected,
        metric=METRIC,
        snapshot=snap_key,
        selection_sha256=sha256(root / "selection.json"),
    )
    if (root / "sealed.json").exists():
        require(read(root / "sealed.json") == seal, "Sealed winner changed")
    else:
        _atomic_json(root / "sealed.json", seal)
    return seal


def final_evaluate(root, cfg, model, device, audit, meta, files, snap, p, peaks, guard):
    seal = seal_winner(root, meta, meta["snapshot"])
    _atomic_json(root / "status.json", dict(state="evaluating", winner=seal))
    require(revision() == snap["revision"], "Source changed during General training")
    require(sha256(root / "best_val_blind_psnr.pt") == seal["sha256"], "Winner changed")
    # Test manifest is touched only after selection and seal are committed.
    test_rows = manifest.build(
        GENERAL / "test_blur", GENERAL / "test_sharp", GENERAL / "test_mask", "general", 461)
    require(len(test_rows) == 461 and {r["sequence"] for r in test_rows} == {f"{i:03d}" for i in range(1, 7)},
            "General test manifest count/sequence mismatch")
    canonical = list(csv.DictReader(GENERAL_CANONICAL_MANIFEST.open()))
    require(test_rows == canonical, "General test manifest differs from canonical 461")
    require(manifest.digest(manifest.ids(test_rows)) == GENERAL_IDS_SHA, "General test ID digest mismatch")
    # Verify no train/val image content is reused by test.
    train_hashes = {h for split in files.values() for f, h in split.items() if f.endswith(".png")}
    for row in test_rows:
        for key in ("input_path", "gt_path"):
            require(sha256(Path(row[key])) not in train_hashes, f"Test leaks train/val file: {row[key]}")
    out = root / "evaluation" / uuid.uuid4().hex
    context = dict(
        run_id=root.name,
        experiment_id=ID,
        training_revision=snap["revision"],
        evaluation_revision=revision(),
        init_sha256=audit["init_sha256"],
        frozen_sha256=audit["frozen_sha256"],
        validation_precision=snap.get("validation_precision"),
    )
    with peaks.measure("test_manifest"):
        pass
    evaluate_general(root, out, cfg, model, device, audit, meta, test_rows,
                     context, peaks, guard)
    require(sha256(root / "selection.json") == seal["selection_sha256"]
            and sha256(root / "best_val_blind_psnr.pt") == seal["sha256"],
            "Checkpoint changed during evaluation")
    report = dict(
        **context,
        selected=seal,
        history=meta["history"],
        early_stopping=meta["early_stopping"],
        winners=meta["winners"],
        gpu=read(root / "gpu.json"),
        tables_sha256=sha256(out / "tables_general.json"),
        finished=_utc_now(),
    )
    _atomic_json(out / "report.json", report)
    _atomic_json(
        root / "status.json",
        dict(state="completed", directory=str(out), report_sha256=sha256(out / "report.json")),
    )
    return out


def lifecycle(action, root, base_snapshot, state, device, peaks, smoke_root=None):
    cfg, model, audit, train, rows, files = state
    p = protocol()
    base_snapshot = dict(base_snapshot)
    base_snapshot.setdefault("validation_precision", None)
    if action == "production-smoke":
        snap = dict(base_snapshot, mode="production-smoke", run_id=root.name,
                    hardware=gpu_describe(device), determinism=precision_state())
        key = manifest.digest(snap)
        _atomic_json(root / "snapshot.json", snap)
        for split in rows:
            _atomic_json(root / f"{split}_manifest.json", files[split])
            _atomic_json(root / f"{split}_centers.json", rows[split])
        model.to(device)
        guard = lambda: exclusive(0)
        smoke(root, cfg, model, audit, device, train, rows, p, key, peaks, guard)
        return None
    if action == "run":
        smoke_snap, smoke_key = verify_smoke(smoke_root, base_snapshot, p)
        snap = dict(base_snapshot, mode="formal", run_id=root.name, smoke_id=smoke_key,
                    hardware=gpu_describe(device), determinism=precision_state())
        key = manifest.digest(snap)
        _atomic_json(root / "snapshot.json", snap)
        for split in rows:
            _atomic_json(root / f"{split}_manifest.json", files[split])
            _atomic_json(root / f"{split}_centers.json", rows[split])
        model.to(device)
        guard = lambda: exclusive(0)
        meta = fit(root, cfg, model, train, rows["val"], p, device, key,
                   audit["frozen_sha256"], peaks, resume=False, exclusive=guard)
        _atomic_json(root / "collapse_monitor.json", collapse_rows(meta["history"]))
        with open(root / "collapse_monitor.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(collapse_rows(meta["history"])[0]))
            w.writeheader(); w.writerows(collapse_rows(meta["history"]))
        out = final_evaluate(root, cfg, model, device, audit, meta, files, snap, p, peaks, guard)
        print("Completed", out, flush=True)
        return meta
    if action == "resume":
        snap = read(root / "snapshot.json")
        key = manifest.digest(snap)
        model.to(device)
        guard = lambda: exclusive(0)
        meta = fit(root, cfg, model, train, rows["val"], p, device, key,
                   audit["frozen_sha256"], peaks, resume=True, exclusive=guard)
        _atomic_json(root / "collapse_monitor.json", collapse_rows(meta["history"]))
        with open(root / "collapse_monitor.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(collapse_rows(meta["history"])[0]))
            w.writeheader(); w.writerows(collapse_rows(meta["history"]))
        out = final_evaluate(root, cfg, model, device, audit, meta, files, snap, p, peaks, guard)
        print("Completed", out, flush=True)
        return meta
    if action == "evaluate":
        snap = read(root / "snapshot.json")
        key = manifest.digest(snap)
        meta = verified(root, p, key)
        model.to(device)
        guard = lambda: exclusive(0)
        out = final_evaluate(root, cfg, model, device, audit, meta, files, snap, p, peaks, guard)
        print("Completed", out, flush=True)
        return meta
    raise ValueError(action)


def gpu_describe(device):
    from . import gpu as gmod
    return gmod.describe(device)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("preflight", "production-smoke", "run", "resume",
                                       "evaluate", "monitor", "verify-best"))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--smoke-id", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--init-id", default=None, help="Unused; fixed sealed init")
    args = ap.parse_args(argv)
    require(args.init_id is None, "General AUX-Q init is fixed to exp10_general_init.pt")
    if args.action == "monitor":
        root = BASE / "runs" / args.run_id if args.run_id else None
        if not root or not root.is_dir():
            raise ValueError("Unknown run")
        while True:
            print(json.dumps(dict(
                status=read(root / "status.json") if (root / "status.json").exists() else {},
                last=read(root / "selection.json")["last"] if (root / "selection.json").exists() else None,
            ), indent=2), flush=True)
            if (root / "status.json").exists() and read(root / "status.json").get("state") in ("completed", "failed"):
                return
            time.sleep(60)
    if args.action != "preflight":
        set_global_determinism(protocol()["seed"])
    det = set_global_determinism(protocol()["seed"])
    snap_base, cfg, model, audit, train, rows, files = preflight()
    snap_base["validation_precision"] = dict(
        inference="original_fp32 (autocast disabled, FP32 model weights)",
        **enforce_general_precision(),
        note="Matches Exp10 selection protocol: set_global_determinism(1234) disables TF32; "
             "final formal evaluation uses same explicit FP32/TF32-off.",
    )
    if args.action == "preflight":
        print(json.dumps(snap_base, indent=2), flush=True)
        return
    device = gpu.resolve(args.gpu)
    require(gpu_describe(device)["bf16"], "Expected native BF16")
    torch.cuda.set_device(device)
    smoke_root = None
    if args.action == "production-smoke":
        require(args.smoke_id, "Specify --smoke-id")
        root = BASE / "smoke" / args.smoke_id
        require(not root.exists(), "Smoke dir exists")
        root.mkdir(parents=True)
    elif args.action == "run":
        require(args.run_id and args.smoke_id, "Specify --run-id and --smoke-id")
        root = BASE / "runs" / args.run_id
        smoke_root = BASE / "smoke" / args.smoke_id
        require(smoke_root.is_dir(), "Missing smoke dir")
        require(not root.exists(), "Run dir exists")
        root.mkdir(parents=True)
    elif args.action in ("resume", "evaluate", "verify-best"):
        require(args.run_id, "Specify --run-id")
        root = BASE / "runs" / args.run_id
        require(root.is_dir(), "Missing run")
        smoke_root = None
    else:
        raise ValueError(args.action)
    with lock(BASE / f".gpu{args.gpu}.lock"), lock(BASE / (".run-" + root.name)):
        if args.action in ("production-smoke", "run", "resume", "evaluate"):
            exclusive(args.gpu)
        peaks = gpu.Peaks(root, device)
        if args.action == "verify-best":
            snap = read(root / "snapshot.json")
            meta = verified(root, protocol(), manifest.digest(snap))
            require(sha256(root / "best_val_blind_psnr.pt") == meta["winners"][METRIC]["sha256"],
                    "Best winner hash mismatch")
            print(json.dumps(meta["winners"], indent=2), flush=True)
            return
        try:
            lifecycle(args.action, root, snap_base, (cfg, model, audit, train, rows, files),
                      device, peaks, smoke_root=smoke_root)
        except BaseException:
            _atomic_json(root / "status.json", dict(state="failed", traceback=traceback.format_exc(),
                                                    time=_utc_now()))
            raise
    print("DONE", args.action, root, flush=True)


if __name__ == "__main__":
    main()
