"""Opt-in bookkeeping for IPT runs of the official Trainer_BlockV1."""

import hashlib
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from models.stage3_trcm import TRCM_TRAINABLE_TOP

from .gpu import Peaks
from .training import (
    _append_epoch_csv,
    _atomic_json,
    _load_checkpoint,
    _save_checkpoint,
    _set_status,
)

MODES = {
    "point_sampling": ("point_sampling", True),
    "without_explicit_differences": ("dense", False),
}


def verify(model, config, variant):
    trcm = model.restoration_network.trcm_module
    if (
        type(model).__name__ != "MTRCNet"
        or config.ablation_mode != variant
        or (trcm.sampling_mode, trcm.explicit_differences) != MODES[variant]
        or (trcm.num_seq, trcm.ks, trcm.head.net[0].in_channels) != (5, 3, 72)
        or model.mtrc_fusion_mode != "paper_fill"
        or config.s2_trc_loss_mode != "paper_l1"
        or config.s2_trc_lambda0 != 0.2
        or config.s2_trc_loss_weight != 1
        or config.s2_trc_region_mode != "blind"
        or config.test_checkpoint_strategy != "blockv1_trc"
    ):
        raise RuntimeError(f"Stage-3 protocol mismatch for {variant}")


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
        trainable_groups=groups,
        trainable_sha256=hashes[True].hexdigest(),
        frozen_sha256=hashes[False].hexdigest(),
    )


def checkpoint_meta(trainer):
    return dict(
        variant=trainer.config.ablation_mode,
        best_blockv1_trc=trainer.best_blockv1_trc,
        best_blockv1_trc_epoch=trainer.best_blockv1_trc_epoch,
        python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(),
    )


def fit(trainer, train_loader, val_loader, train_log, val_log, start):
    from training.train_blockv1 import Trainer_BlockV1

    config = trainer.config
    verify(trainer.model, config, config.ablation_mode)
    if type(trainer) is not Trainer_BlockV1 or not trainer.freeze_iman or not trainer.freeze_detector:
        raise RuntimeError("Expected frozen Stage-3 Trainer_BlockV1")
    if not len(train_loader) or not len(val_loader):
        raise ValueError("Empty Stage-3 train or validation loader (check drop_last)")
    root = Path(config.save_dir)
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
        ),
    )
    folder = Path(trainer.checkpoint_path)
    best = folder / "model_best_blockv1_trc.pt"
    if config.resume_mode == "resume":
        state = _load_checkpoint(Path(config.resume_from), torch.device("cpu"))
        if (
            not trainer.resume_state_restored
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
    _atomic_json(root / f"parameters_start_{start}.json", before)
    print(f"IPT Trainer_BlockV1 MTRCNet {config.ablation_mode} start={start} paper_l1 paper_fill")
    for epoch in range(start, config.num_epochs):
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
        with peaks.measure("training"):
            trainer.global_step = trainer.train(train_loader, train_log, step)
        if not trainer.ipt_losses or trainer.global_step <= step:
            raise RuntimeError("No finite Stage-3 updates")
        after = audit(trainer)
        if before["frozen_sha256"] != after["frozen_sha256"]:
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
        )
        if epoch == 0 or (epoch + 1) % config.val_period == 0 or epoch + 1 == config.num_epochs:
            with peaks.measure("validation"):
                result = trainer.validate(val_loader, val_log, epoch)
            record.update(val_psnr=result["val_psnr"], val_trc=result["blockv1_val_trc"])
            if not all(math.isfinite(record[k]) for k in ("val_psnr", "val_trc")):
                raise FloatingPointError("Non-finite Stage-3 validation")
        if not best.is_file():
            raise FileNotFoundError(best)
        state = trainer._build_checkpoint_dict(epoch)
        state.update(checkpoint_meta(trainer))
        _save_checkpoint(folder / "latest.pt", state)
        record["epoch_seconds"] = time.monotonic() - t0
        _append_epoch_csv(root / "epochs.csv", record)
        _set_status(
            root / "status.json",
            **{k: v for k, v in record.items() if v is not None},
            best_checkpoint=str(best),
            last_checkpoint=str(folder / "latest.pt"),
            best_val_trc=trainer.best_blockv1_trc,
            skipped_non_finite=trainer.skipped_non_finite,
        )
        print(record, flush=True)
        from .training import pause_for_test

        pause_for_test("training", epoch)
