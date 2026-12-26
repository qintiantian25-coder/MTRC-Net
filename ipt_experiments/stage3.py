"""Opt-in bookkeeping for IPT runs of the official Trainer_BlockV1."""

import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from models.stage3_trcm import TRCM_TRAINABLE_TOP

from .gpu import Peaks
from .settings import FULL
from .training import (
    _append_epoch_csv,
    _atomic_json,
    _load_checkpoint,
    _save_checkpoint,
    _set_status,
    sha256,
)

RELIABILITY_MODES = ("predicted_soft", "aux_q", "aux_v", "f_decoupled")

MODES = {
    "full": ("dense", True),
    "point_sampling": ("point_sampling", True),
    "without_explicit_differences": ("dense", False),
}

# Four pre-registered matched controls built on the final AUX-Q H0/recipe.
# Each differs from AUX-Q by exactly one mechanism flag.
MATCHED_CONTROLS = {
    "exp16_learned_direct": dict(
        sampling="dense", explicit=True, reconstruction="direct", zero_flow=False),
    "exp16_point_sampling_1x1": dict(
        sampling="point_sampling", explicit=True, reconstruction="residual", zero_flow=False),
    "exp16_without_explicit_differences": dict(
        sampling="dense", explicit=False, reconstruction="residual", zero_flow=False),
    "exp16_zero_flow_sampling": dict(
        sampling="dense", explicit=True, reconstruction="residual", zero_flow=True),
}


def check_files(root):
    recorded = json.loads((root / "stage3_hashes.json").read_text())
    if sha256(root / "inference.cfg") != recorded["inference.cfg"]:
        raise ValueError("Changed Exp07 inference configuration")
    for name in ("latest.pt", "model_best_blockv1_trc.pt"):
        if sha256(root / "model_stage2" / name) != recorded[name]:
            raise ValueError(f"Changed Exp07 checkpoint: {name}")


def res_hash(model):
    digest = hashlib.sha256()
    keys = {"feature_extractor", "SRB_blocks", "res_conv1", "res_conv2", "upsample"}
    seen = set()
    for name, param in model.restoration_network.named_parameters():
        group = name.split(".")[0]
        if group in keys:
            seen.add(group)
            digest.update(name.encode())
            digest.update(param.detach().cpu().numpy().tobytes())
    if not (keys - {"upsample"}) <= seen:
        raise ValueError(f"Incomplete Spatial Res: {seen}")
    return digest.hexdigest()


def verify(model, config, variant):
    ctrl = str(getattr(config, "matched_control", "") or "")
    if ctrl:
        if ctrl not in MATCHED_CONTROLS or variant != "full":
            raise RuntimeError(f"Unknown matched control {ctrl!r} / variant {variant!r}")
        spec = MATCHED_CONTROLS[ctrl]
        expected = (spec["sampling"], spec["explicit"], spec["reconstruction"], spec["zero_flow"])
        if (
            getattr(config, "candidate_reliability", "geometry_only") != "aux_q"
            or (config.seed, config.s2_blockv1_central_size, config.val_period) != (1234, 128, 5)
            or not config.use_amp or config.amp_dtype != "bf16"
            or config.grad_clip_norm != 0.5 or config.lr != 5e-5
            or (config.trcm_sampling_mode, config.trcm_explicit_differences,
                getattr(config, "reconstruction_mode", "residual"),
                getattr(config, "trcm_zero_motion_flow", False)) != expected
        ):
            raise RuntimeError(f"Invalid matched-control configuration: {ctrl}")
    else:
        expected = (*MODES.get(variant, (None, None)), "residual", False)
        if (variant == "full" or getattr(config, "ipt_experiment_id", "") == FULL) and (
            variant != "full"
            or getattr(config, "ipt_experiment_id", "") != FULL
            or (config.seed, config.s2_blockv1_central_size, config.val_period) != (1234, 128, 5)
            or not config.use_amp
            or config.amp_dtype != "bf16"
            or config.grad_clip_norm != 0.5
            or config.lr != 5e-5
            or (config.trcm_sampling_mode, config.trcm_explicit_differences,
                getattr(config, "reconstruction_mode", "residual"),
                getattr(config, "trcm_zero_motion_flow", False)) != expected
        ):
            raise RuntimeError("Invalid Exp07 configuration")
    trcm = model.restoration_network.trcm_module
    rn = model.restoration_network
    if (
        type(model).__name__ != "MTRCNet"
        or config.ablation_mode != variant
        or (trcm.sampling_mode, trcm.explicit_differences,
            getattr(trcm, "reconstruction_mode", "residual"),
            getattr(rn, "trcm_zero_motion_flow", False)) != expected
        or (trcm.num_seq, trcm.ks, trcm.head.net[0].in_channels) != (5, 3, 72)
        or getattr(trcm.head, "reconstruction_mode", "residual") != expected[2]
        or model.mtrc_fusion_mode != "paper_fill"
        or config.s2_trc_loss_mode != "paper_l1"
        or config.s2_trc_lambda0 != 0.2
        or config.s2_trc_loss_weight != 1
        or config.s2_trc_region_mode != "blind"
        or config.test_checkpoint_strategy != "blockv1_trc"
    ):
        raise RuntimeError(f"Stage-3 protocol mismatch for {variant}")
    if ctrl:
        head = trcm.head
        if (head.aux_proj is None or head.aux_proj.bias is not None
                or head.aux_in_ch != 36 or head.net[0].bias is None):
            raise RuntimeError(f"Matched control head mismatch for {ctrl}")


def audit(trainer):
    covered = {}
    for key in ("R", "D", "detect"):
        for group in getattr(trainer, f"optimizer_{key}").param_groups:
            for param in group["params"]:
                if id(param) in covered:
                    raise RuntimeError("Duplicate optimizer parameter")
                covered[id(param)] = key
    rows, groups = {}, {}
    hashes = {True: hashlib.sha256(), False: hashlib.sha256()}
    for name, p in trainer.model.named_parameters():
        module, top, *_ = name.split(".")
        trainable = module == "restoration_network" and top in TRCM_TRAINABLE_TOP
        optimizer = covered.pop(id(p), None)
        if p.requires_grad != trainable or (optimizer == "R") != trainable:
            raise RuntimeError(f"Unexpected Stage-3 trainable/optimizer coverage: {name}")
        if trainable:
            groups[top] = groups.get(top, 0) + p.numel()
        rows[name] = dict(count=p.numel(), requires_grad=p.requires_grad, optimizer=optimizer)
        hashes[trainable].update(name.encode())
        hashes[trainable].update(p.detach().cpu().numpy().tobytes())
    if set(groups) != set(TRCM_TRAINABLE_TOP) or covered:
        raise RuntimeError(f"Wrong TRCM parameter groups: {groups}")
    return dict(
        parameters=rows,
        res_sha256=res_hash(trainer.model),
        trainable_groups=groups,
        trainable_sha256=hashes[True].hexdigest(),
        frozen_sha256=hashes[False].hexdigest(),
    )


def checkpoint_meta(trainer):
    rng = np.random.get_state()
    if trainer.config.ablation_mode == "full":
        rng = (rng[0], rng[1].tolist(), *rng[2:])
    metadata = dict(
        variant=trainer.config.ablation_mode,
        best_blockv1_trc=trainer.best_blockv1_trc,
        best_blockv1_trc_epoch=trainer.best_blockv1_trc_epoch,
        python_rng=random.getstate(),
        numpy_rng=rng,
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(),
    )
    reliability = getattr(trainer.config, "candidate_reliability", "geometry_only")
    if reliability != "geometry_only":
        metadata["candidate_reliability"] = reliability
    return metadata


def fit(trainer, train_loader, val_loader, train_log, val_log, start):
    from training.train_blockv1 import Trainer_BlockV1

    config = trainer.config
    reliability = getattr(config, "candidate_reliability", "geometry_only")
    if reliability != getattr(trainer.model.restoration_network, "candidate_reliability", "geometry_only"):
        raise ValueError("Candidate reliability mode mismatch")
    verify(trainer.model, config, config.ablation_mode)
    if type(trainer) is not Trainer_BlockV1 or not trainer.freeze_iman or not trainer.freeze_detector:
        raise RuntimeError("Expected frozen Stage-3 Trainer_BlockV1")
    if not len(train_loader) or not len(val_loader):
        raise ValueError("Empty Stage-3 train or validation loader (check drop_last)")
    root = Path(config.save_dir)
    full = config.ablation_mode == "full"
    formal = full and not json.loads((root / "config_snapshot.json").read_text())["verification_only"]
    if formal and (
        (len(train_loader.dataset), len(train_loader), len(val_loader.dataset)) != (1057, 264, 316)
        or not train_loader.drop_last
        or (train_loader.batch_size, config.patch_size, config.num_epochs) != (4, 224, 10)
    ):
        raise ValueError("Exp07 Stage-3 budget or window mismatch")
    peaks = Peaks(root, torch.device("cuda", torch.cuda.current_device()))
    if (
        peaks.info["physical_gpu"] != int(os.environ["MTRC_IPT_PHYSICAL_GPU"])
        or peaks.info["logical_gpu"] != 0
    ):
        raise RuntimeError(f"Stage-3 GPU binding mismatch: {peaks.info}")
    _atomic_json(
        root / "model.json",
        dict(
            model=type(trainer.model).__name__,
            trainer=type(trainer).__name__,
            batch_size=train_loader.batch_size,
            patch_size=config.patch_size,
            workers=train_loader.num_workers,
            persistent_workers=train_loader.persistent_workers,
            variant=config.ablation_mode,
            learning_rate=config.lr,
            precision="original_fp32",
            **(
                dict(
                    seed=config.seed,
                    sampling=config.trcm_sampling_mode,
                    explicit_differences=config.trcm_explicit_differences,
                    central_supervision=config.s2_blockv1_central_size,
                    loss=config.s2_trc_loss_mode,
                    fusion=trainer.model.mtrc_fusion_mode,
                    lambda0=config.s2_trc_lambda0,
                    amp=config.amp_dtype,
                    grad_clip=config.grad_clip_norm,
                    train_windows=len(train_loader.dataset),
                    steps_per_epoch=len(train_loader),
                    drop_last=train_loader.drop_last,
                    validation_centers=len(val_loader.dataset),
                )
                if full
                else {}
            ),
        ),
    )
    folder = Path(trainer.checkpoint_path)
    best = folder / "model_best_blockv1_trc.pt"
    if config.resume_mode == "resume":
        state = (
            torch.load(config.resume_from, map_location="cpu", weights_only=True)
            if full
            else _load_checkpoint(Path(config.resume_from), torch.device("cpu"))
        )
        if (
            not trainer.resume_state_restored
            or state.get("candidate_reliability", "geometry_only") != reliability
            or state["variant"] != config.ablation_mode
            or not state["optimizer_R_state_dict"]["state"]
            or not state["scheduler_R_state_dict"]
            or not best.is_file()
        ):
            raise RuntimeError("Incomplete or mismatched Stage-3 resume state")
        trainer.best_blockv1_trc = state["best_blockv1_trc"]
        trainer.best_blockv1_trc_epoch = state["best_blockv1_trc_epoch"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    else:
        trainer.global_step = 0
    before = audit(trainer)
    if reliability in RELIABILITY_MODES:
        snapshot = json.loads((root / "config_snapshot.json").read_text())
        expected = snapshot["archive"].get("initial")
        if expected:
            if reliability in ("aux_q", "aux_v"):
                # aux_proj is a new zero-initialized parameter absent from H0;
                # frozen/res/buffers and all original core parameters are checked
                # by the runner via core identity.
                keys = ("frozen_sha256", "res_sha256")
            elif start:
                keys = ("frozen_sha256", "res_sha256")
            else:
                keys = ("frozen_sha256", "res_sha256", "trainable_sha256")
            if any(before[k] != expected[k] for k in keys):
                raise RuntimeError("Stage-3 initial weights differ from Exp07/H0")
    if full and start:
        initial = json.loads((root / "parameters_start_0.json").read_text())
        if any(before[k] != initial[k] for k in ("res_sha256", "frozen_sha256")):
            raise RuntimeError("Frozen parameters changed across resume")
    _atomic_json(root / f"parameters_start_{start}.json", before)
    print(f"IPT Trainer_BlockV1 MTRCNet {config.ablation_mode} start={start} paper_l1 paper_fill")
    for epoch in range(start, config.num_epochs):
        meter = None
        if reliability in RELIABILITY_MODES:
            from .exp15_training import EpochMeter

            meter = EpochMeter(trainer, epoch + 1)
        _set_status(
            root / "status.json",
            epoch=epoch + 1,
            total_epochs=config.num_epochs,
            global_step=trainer.global_step,
            stage="training",
        )
        t0 = time.monotonic()
        step = trainer.global_step
        trainer.ipt_losses = []
        with peaks.measure("training"), meter.measure("training") if meter else nullcontext():
            trainer.global_step = trainer.train(train_loader, train_log, step)
        if not trainer.ipt_losses or trainer.global_step <= step:
            raise RuntimeError("No finite Stage-3 updates")
        after = audit(trainer)
        if formal and trainer.global_step != (epoch + 1) * 264:
            raise RuntimeError("Exp07 expected exactly 264 updates per epoch")
        if before["frozen_sha256"] != after["frozen_sha256"] or before["res_sha256"] != after["res_sha256"]:
            raise RuntimeError("Frozen parameters changed")
        if before["trainable_sha256"] == after["trainable_sha256"]:
            raise RuntimeError("No TRCM parameters updated")
        before = after
        _atomic_json(root / "parameters_end.json", after)
        record = dict(
            epoch=epoch + 1,
            total_epochs=config.num_epochs,
            global_step=trainer.global_step,
            train_loss=float(np.mean(trainer.ipt_losses)),
            val_psnr=None,
            val_trc=None,
            val_loss_name=('val_L_direct'
                           if getattr(config, 'reconstruction_mode', 'residual') == 'direct'
                           else 'val_L_TRC'),
        )
        if epoch == 0 or (epoch + 1) % config.val_period == 0 or epoch + 1 == config.num_epochs:
            with peaks.measure("validation"), meter.measure("validation") if meter else nullcontext():
                result = trainer.validate(val_loader, val_log, epoch)
            record.update(val_psnr=result["val_psnr"], val_trc=result["blockv1_val_trc"])
            if not all(math.isfinite(record[k]) for k in ("val_psnr", "val_trc")):
                raise FloatingPointError("Non-finite Stage-3 validation")
        if not best.is_file():
            raise FileNotFoundError(best)
        state = trainer._build_checkpoint_dict(epoch)
        state.update(checkpoint_meta(trainer))
        _save_checkpoint(folder / "latest.pt", state)
        if full:
            _atomic_json(
                root / "stage3_hashes.json",
                {f.name: sha256(f) for f in (folder / "latest.pt", best, root / "inference.cfg")},
            )
        record["epoch_seconds"] = time.monotonic() - t0
        _append_epoch_csv(root / "epochs.csv", record)
        _set_status(
            root / "status.json",
            **{k: v for k, v in record.items() if v is not None},
            best_checkpoint=str(best),
            last_checkpoint=str(folder / "latest.pt"),
            best_val_trc=trainer.best_blockv1_trc,
            best_val_trc_epoch=trainer.best_blockv1_trc_epoch + 1,
            skipped_non_finite=trainer.skipped_non_finite,
        )
        print(record, flush=True)
        from .training import pause_for_test

        pause_for_test("training", epoch)
