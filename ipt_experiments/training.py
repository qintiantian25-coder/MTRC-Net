from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import PairedFrameDataset
from . import gpu as hardware, selection
from .validation import ValidationFrames, validate
from .models import build_model, build_wbtsn_stage2, image_output
from .settings import Paths, load_experiment_config

_WAVELET_TRANSFORMS: dict[tuple[str, str], torch.nn.Module] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value: Any):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else "NaN"
    return value


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _model_state(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    for key in ("model_state_dict", "generator_state_dict", "state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value
    if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
        return checkpoint
    raise ValueError("Checkpoint does not contain model weights")


def _loader(dataset: PairedFrameDataset, batch_size: int, workers: int, shuffle: bool) -> DataLoader:
    if shuffle and load_experiment_config().get("verification_mode") == "production-smoke":
        if len(dataset) < batch_size:
            raise ValueError("Not enough training samples for a full production batch")
        dataset = torch.utils.data.Subset(dataset, range(batch_size))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        drop_last=shuffle and len(dataset) >= batch_size,
    )


def _loss_baseline(predictions, target, model_name: str, device: torch.device) -> torch.Tensor:
    if model_name in ("bpcnet", "wbtsn"):
        if (
            not isinstance(predictions, (tuple, list))
            or len(predictions) != 5
            or predictions[0].shape != target.shape
        ):
            raise ValueError(f"Expected image and four wavelet bands from {model_name}")
    else:
        if predictions.shape != target.shape:
            raise ValueError("Training dimensions differ")
        return F.l1_loss(predictions, target)

    image, low, high_hl, high_lh, high_hh = predictions
    if model_name == "bpcnet":
        from pytorch_wavelets import DWTForward

        key = ("bpcnet", str(device))
        if key not in _WAVELET_TRANSFORMS:
            _WAVELET_TRANSFORMS[key] = DWTForward(J=1, mode="zero", wave="haar").to(device)
        transform = _WAVELET_TRANSFORMS[key]
        target_low, target_high = transform(target)
        target_high_hl = target_high[0][:, :, 0]
        target_high_lh = target_high[0][:, :, 1]
        target_high_hh = target_high[0][:, :, 2]
        return (
            F.mse_loss(image, target)
            + F.mse_loss(low, target_low)
            + F.mse_loss(high_lh, target_high_lh)
            + F.mse_loss(high_hl, target_high_hl)
            + F.mse_loss(high_hh, target_high_hh)
        )
    target_low, target_high_hl, target_high_lh, target_high_hh = _wavelet_targets(target, device)
    return F.mse_loss(image, target) + 0.25 * (
        F.mse_loss(low, target_low)
        + F.mse_loss(high_lh, target_high_lh)
        + F.mse_loss(high_hl, target_high_hl)
        + F.mse_loss(high_hh, target_high_hh)
    )


def _wavelet_targets(target: torch.Tensor, device: torch.device):
    from .upstream import wbtsn

    key = ("wbtsn", str(device))
    if key not in _WAVELET_TRANSFORMS:
        _WAVELET_TRANSFORMS[key] = wbtsn().WT(in_ch=1).to(device)
    transform = _WAVELET_TRANSFORMS[key]
    return transform(target)


def _set_status(status_path: Path, **fields: Any) -> None:
    current: dict[str, Any] = {}
    if status_path.is_file():
        try:
            current = json.loads(status_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            current = {}
    current.update(fields)
    current["updated_at"] = _utc_now()
    _atomic_json(status_path, current)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _append_epoch_csv(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(record))
        if not exists:
            writer.writeheader()
        writer.writerow(record)


def _amp_context(device: torch.device, enabled: bool):
    if device.type != "cuda" or not enabled:
        return torch.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)


def _make_payload(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    step: int,
    best_mae: float,
    experiment_config: dict[str, Any],
    scheduler: Any = None,
) -> dict[str, Any]:
    return {
        "checkpoint_version": 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "experiment_config": experiment_config,
        "epoch": epoch,
        "global_step": step,
        "best_val_mae": best_mae,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def _restore_rng(checkpoint: dict[str, Any]) -> None:
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
        state = checkpoint["cuda_rng_state"]
        if isinstance(state, list):  # Earlier checkpoints saved the state for every visible device.
            state = state[torch.cuda.current_device()]
        torch.cuda.set_rng_state(state.cpu())


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pause_for_test(stage, epoch):
    if (
        epoch == 0
        and os.getenv("MTRC_IPT_TEST_INTERRUPT") == stage
        and load_experiment_config().get("verification_only")
    ):
        raise InterruptedError(f"Bounded verification interrupt after {stage} checkpoint")


def _check_grad(model):
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    if not norm:
        raise FloatingPointError("No nonzero gradient")
    return norm


def _train_wbtsn_stage2(
    experiment_id: str,
    experiment: dict[str, Any],
    paths: Paths,
    data_root: Path,
    run_dir: Path,
    device: torch.device,
    runtime: dict[str, Any],
    start_epoch: int = 0,
):
    stage1_best = run_dir / "stage1" / "best.pt"
    if not stage1_best.is_file():
        raise FileNotFoundError(f"WBTSN Stage I best checkpoint is required: {stage1_best}")

    stage1_hash = sha256(stage1_best)
    base_model = build_model("wbtsn", experiment, 5).to(device)
    snapshot_hash = sha256(run_dir / "config_snapshot.json")
    metric = experiment["selection_metric"]
    first_policy = selection.stage_policy(experiment, "stage1")
    stage1_selection, _ = selection.verify(run_dir / "stage1", metric, snapshot_hash, first_policy)
    if not selection.finished(stage1_selection, experiment["epochs_stage1"], first_policy):
        raise RuntimeError("Incomplete WBTSN Stage I")
    peaks = hardware.Peaks(run_dir, device)
    base_ckpt = _load_checkpoint(stage1_best, torch.device("cpu"))
    base_model.load_state_dict(_model_state(base_ckpt))
    del base_ckpt
    base_model.eval()
    print(f"WBTSN Stage I frozen: {stage1_hash}", flush=True)
    for parameter in base_model.parameters():
        parameter.requires_grad_(False)

    phase3 = bool(experiment.get("phase3_id"))
    if phase3:
        from .phase3 import frozen_hash, import_gan

        frozen = frozen_hash(base_model)

    generator, discriminator = build_wbtsn_stage2(experiment)
    generator, discriminator = generator.to(device), discriminator.to(device)
    train_set = PairedFrameDataset(data_root, "train", int(experiment["patch_size"]))
    val_set = ValidationFrames(data_root, False)
    train_loader = _loader(train_set, int(experiment["batch_size_stage2"]), int(runtime["workers"]), True)
    val_loader = _loader(val_set, 1, int(runtime["workers"]), False)

    g_optimizer = torch.optim.Adam(
        generator.parameters(),
        lr=float(experiment["learning_rate_stage2_generator"]),
        betas=(0.5, 0.999),
    )
    d_optimizer = torch.optim.Adam(
        discriminator.parameters(),
        lr=float(experiment["learning_rate_stage2_discriminator"]),
        betas=(0.5, 0.999),
    )
    _atomic_json(
        run_dir / "stage2_model.json",
        dict(
            workers=train_loader.num_workers,
            batch_size=train_loader.batch_size,
            stage1_sha256=stage1_hash,
            stage1_selected=stage1_selection["selected"],
            selection_metric=metric,
        ),
    )
    criterion = torch.nn.BCEWithLogitsLoss()
    discriminator_updates = int(experiment["discriminator_updates"])
    if discriminator_updates < 1:
        raise ValueError("WBTSN Stage II requires at least one discriminator update per generator update")
    last_path = run_dir / "stage2" / "last.pt"
    best_path = run_dir / "stage2" / "best.pt"
    status_path = run_dir / "status.json"
    best_mae = float("inf")
    global_step = 0

    winners, stop = {}, {}
    if runtime["resume"] and last_path.is_file():
        meta, _ = selection.verify(
            last_path.parent, metric, snapshot_hash, selection.stage_policy(experiment, "stage2")
        )
        winners, stop = meta["winners"], meta["early_stopping"]
        state = _load_checkpoint(last_path, torch.device("cpu"))
        if (
            state["early_stopping"] != stop
            or state["config_sha256"] != snapshot_hash
            or state["epoch"] + 1 != meta["last"]["epoch"]
        ):
            raise ValueError("WBTSN resume state mismatch")
        if state.get("experiment_config") != experiment:
            raise ValueError(f"WBTSN Stage II checkpoint configuration differs from {experiment_id}")
        if state["stage1_sha256"] != stage1_hash:
            raise ValueError("Stage I changed during Stage II")
        if phase3:
            from .phase3 import reconcile_history

            if state["stage1_frozen_sha256"] != frozen:
                raise ValueError("Frozen Stage I differs from the Stage II checkpoint")
            reconcile_history(run_dir, state, "stage2")
        generator.load_state_dict(state["generator_state_dict"])
        discriminator.load_state_dict(state["discriminator_state_dict"])
        g_optimizer.load_state_dict(state["g_optimizer_state_dict"])
        d_optimizer.load_state_dict(state["d_optimizer_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
        best_mae = float(state["best_val_mae"])
        _restore_rng(state)
        del state
    elif phase3:
        import_gan(experiment, last_path.parent, generator, discriminator)
    elif experiment.get("init_dir"):
        warm = _load_checkpoint(Path(experiment["init_dir"]) / "stage2/best.pt", torch.device("cpu"))
        generator.load_state_dict(warm["generator_state_dict"])
        discriminator.load_state_dict(warm["discriminator_state_dict"])

    if phase3:
        frozen_hash(base_model, frozen)

    def save_stage2(epoch: int, record):
        state = {
            "checkpoint_version": 1,
            "stage1_sha256": stage1_hash,
            "stage1_selected": stage1_selection["selected"],
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "g_optimizer_state_dict": g_optimizer.state_dict(),
            "d_optimizer_state_dict": d_optimizer.state_dict(),
            "scheduler_state_dict": None,
            "experiment_config": experiment,
            "epoch": epoch,
            "global_step": global_step,
            "best_val_mae": best_mae,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        }
        if phase3:
            state["stage1_frozen_sha256"] = frozen
        selection.save(last_path.parent, state, record, winners, metric, snapshot_hash, stop)

    for epoch in range(start_epoch, int(experiment["epochs_stage2"])):
        if stop.get("stopped"):
            break
        started = time.monotonic()
        with peaks.measure("training"):
            generator.train()
            discriminator.train()
            losses = []
            for inputs, target, _ in train_loader:
                inputs, target = inputs.to(device), target.to(device)
                with torch.no_grad():
                    smooth = image_output(base_model(inputs))
                prediction_residual = generator(smooth, inputs)
                restored = smooth + prediction_residual
                true_residual = target - smooth

                discriminator.requires_grad_(False)
                real_logits = discriminator(target).detach()
                fake_logits = discriminator(restored)
                g_loss = (
                    float(experiment["lambda_l1_residual"]) * F.l1_loss(prediction_residual, true_residual)
                    + float(experiment["lambda_l1_final"]) * F.l1_loss(restored, target)
                    + float(experiment["lambda_adversarial"])
                    * criterion(fake_logits - real_logits.mean(), torch.ones_like(fake_logits))
                )
                g_optimizer.zero_grad(set_to_none=True)
                if not torch.isfinite(g_loss):
                    raise FloatingPointError(f"Non-finite WBTSN generator loss at step {global_step}")
                g_loss.backward()
                _check_grad(generator)
                g_optimizer.step()
                discriminator.requires_grad_(True)

                discriminator_losses = []
                for _ in range(discriminator_updates):
                    d_optimizer.zero_grad(set_to_none=True)
                    real_logits = discriminator(target)
                    fake_logits = discriminator(restored.detach())
                    d_loss = 0.5 * (
                        criterion(real_logits - fake_logits.mean(), torch.ones_like(real_logits))
                        + criterion(fake_logits - real_logits.mean(), torch.zeros_like(fake_logits))
                    )
                    if not torch.isfinite(d_loss):
                        raise FloatingPointError(
                            f"WBTSN Stage II encountered non-finite discriminator loss at step {global_step}"
                        )
                    d_loss.backward()
                    _check_grad(discriminator)
                    d_optimizer.step()
                    discriminator_losses.append(float(d_loss.detach().item()))
                global_step += 1
                losses.append(float(g_loss.detach().item()))
                if not math.isfinite(losses[-1]) or not all(
                    math.isfinite(loss) for loss in discriminator_losses
                ):
                    raise FloatingPointError(
                        f"WBTSN Stage II encountered non-finite loss at step {global_step}"
                    )
                status_every = int(runtime.get("status_every_steps", 20))
                if status_every > 0 and global_step % status_every == 0:
                    _set_status(
                        status_path,
                        experiment_id=experiment_id,
                        name=experiment["name"],
                        stage="stage2",
                        state="running",
                        epoch=epoch + 1,
                        total_epochs=int(experiment["epochs_stage2"]),
                        global_step=global_step,
                        train_loss=float(np.mean(losses)),
                        best_checkpoint=str(best_path),
                        last_checkpoint=str(last_path),
                        error=None,
                    )

        training_seconds = time.monotonic() - started
        if any(p.requires_grad or p.grad is not None for p in base_model.parameters()):
            raise RuntimeError("WBTSN Stage I was not frozen")
        with peaks.measure("validation"):
            val_metrics = validate(base_model, val_loader, device, paths.training_dataset, generator)
        record = {
            "epoch": epoch + 1,
            "total_epochs": int(experiment["epochs_stage2"]),
            "global_step": global_step,
            "train_loss": float(np.mean(losses)),
            **val_metrics,
            "selection_metric": metric,
            "epoch_seconds": time.monotonic() - started,
        }
        record["learning_rate"] = g_optimizer.param_groups[0]["lr"]
        record["stage"] = "stage2"
        if phase3:
            record.update(
                training_seconds=training_seconds,
                steps_per_epoch=len(train_loader),
                optimizer_updates=global_step,
                discriminator_updates=global_step * discriminator_updates,
                discriminator_lr=d_optimizer.param_groups[0]["lr"],
                stage1_frozen_sha256=frozen_hash(base_model, frozen),
            )
        best_mae = min(best_mae, record["val_full_mae"])
        save_stage2(epoch, record)
        print(record, flush=True)
        _append_epoch_csv(run_dir / "epochs.csv", record)
        pause_for_test("stage2", epoch)
        _set_status(
            status_path,
            experiment_id=experiment_id,
            name=experiment["name"],
            state="running",
            best_val_mae=best_mae,
            **record,
            best_checkpoint=str(best_path),
            last_checkpoint=str(last_path),
            error=None,
        )

    return global_step, best_mae


def run_baseline(
    experiment_id: str,
    experiment: dict[str, Any],
    paths: Paths,
    gpu: str | None = None,
) -> Path:
    config = json.loads(json.dumps(experiment))
    global_config = load_experiment_config()
    runtime = global_config["runtime"]
    _seed_everything(int(runtime["seed"]))
    device_spec = gpu or runtime["device"]
    device = hardware.resolve(device_spec)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")

    data_root = paths.dataset_root
    run_dir = paths.run(config)
    primary = run_dir / "stage1" if config["model"] == "wbtsn" else run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    model_name = str(config["model"])
    sequence = model_name in {"edvr", "basicvsrpp"}
    balanced = config.get("loss") == "region_balanced_l1"
    phase3 = bool(config.get("phase3_id"))
    diagnose = sequence and config.get("diagnostics", False) and (balanced or phase3)
    if diagnose:
        from . import video_diagnostics
    if balanced:
        from .balanced import region_balanced_l1, epoch_metrics
    frame_count = int(global_config["frame_count"])

    try:
        train_set = PairedFrameDataset(
            data_root,
            "train",
            int(config["patch_size"]),
            frame_count,
            sequence=sequence,
            training_mask=balanced,
            minimum_frame_size=256 if model_name == "basicvsrpp" else 1,
        )
        val_set = ValidationFrames(data_root, sequence)
        if (balanced or phase3) and not global_config.get("verification_only") and len(val_set) != 316:
            raise ValueError("Expected 316 validation centers")
        train_loader = _loader(
            train_set,
            int(config["batch_size_stage1" if model_name == "wbtsn" else "batch_size"]),
            int(runtime["workers"]),
            True,
        )
        val_loader = _loader(val_set, 1, int(runtime["workers"]), False)
        model = build_model(model_name, config, frame_count).to(device)
        learning_rate = float(
            config["learning_rate"] if "learning_rate" in config else config["learning_rate_stage1"]
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        epochs = int(config["epochs_stage1" if model_name == "wbtsn" else "epochs"])
        schedule_steps = epochs * len(train_loader)
        if not phase3 or global_config.get("verification_only"):
            schedule_steps = global_config.get("schedule_steps", {}).get(model_name, schedule_steps)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, schedule_steps, eta_min=1e-6)
            if not sequence
            else None
        )
        amp = bool(runtime["amp"]) and not sequence and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp and not torch.cuda.is_bf16_supported())
        actual = dict(
            model=model_name,
            parameters=sum(p.numel() for p in model.parameters()),
            learning_rate=learning_rate,
            validation_workers=val_loader.num_workers,
            schedule_steps=scheduler.T_max if scheduler else None,
            workers=train_loader.num_workers,
            batch_size=train_loader.batch_size,
            patch_size=config["patch_size"],
            selection_metric=config["selection_metric"],
            validation_centers=len(val_set),
            variant=config.get("variant", "default"),
        )
        if model_name == "basicvsrpp":
            actual.update(
                spynet=dict(initialization="full_exp09_checkpoint", source_sha256=config["hashes"][0])
                if phase3
                else model.model.spynet_audit,
                dcn_backend=config["dcn_backend"],
                spynet_trainable=all(p.requires_grad for p in model.model.spynet.parameters()),
            )
        _atomic_json(run_dir / "model.json", actual)
        print(actual, flush=True)
        last_path, best_path = primary / "last.pt", primary / "best.pt"
        best_mae, start_epoch, global_step = float("inf"), 0, 0

        peaks = hardware.Peaks(run_dir, device)
        snapshot_hash = sha256(run_dir / "config_snapshot.json")
        metric = config["selection_metric"]
        winners, stop = {}, {}
        if runtime["resume"] and last_path.is_file():
            stage = "stage1" if model_name == "wbtsn" else "training"
            meta, _ = selection.verify(primary, metric, snapshot_hash, selection.stage_policy(config, stage))
            winners, stop = meta["winners"], meta["early_stopping"]
            state = _load_checkpoint(last_path, torch.device("cpu"))
            if (
                state["early_stopping"] != stop
                or state["config_sha256"] != snapshot_hash
                or state["epoch"] + 1 != meta["last"]["epoch"]
            ):
                raise ValueError("Resume state mismatch")
            if state.get("experiment_config") != config:
                raise ValueError(f"Checkpoint configuration differs from {experiment_id}")
            if phase3:
                from .phase3 import reconcile_history

                reconcile_history(run_dir, state, stage)
            scheduler_state = state.get("scheduler_state_dict")
            if scheduler is not None:
                scheduler.load_state_dict(scheduler_state)
            model.load_state_dict(_model_state(state))
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scaler.load_state_dict(state.get("scaler_state_dict", {}))
            start_epoch = int(state["epoch"]) + 1
            global_step = int(state["global_step"])
            best_mae = float(state["best_val_mae"])
            _restore_rng(state)
            del state
            if not best_path.exists():
                raise FileNotFoundError(best_path)
        elif phase3:
            from .phase3 import import_weights

            import_weights(config, primary, model, optimizer, scheduler)
        elif config.get("init_dir"):
            warm = Path(config["init_dir"]) / primary.relative_to(run_dir) / "best.pt"
            model.load_state_dict(_model_state(_load_checkpoint(warm, torch.device("cpu"))))
        print(f"Training {primary} from epoch index {start_epoch}", flush=True)
        _set_status(
            status_path,
            experiment_id=experiment_id,
            name=config["name"],
            model=model_name,
            state="running",
            stage="training",
            epoch=start_epoch,
            total_epochs=epochs,
            global_step=global_step,
            best_checkpoint=str(best_path),
            last_checkpoint=str(last_path),
            device=str(device),
            error=None,
        )

        for epoch in range(start_epoch, epochs):
            if stop.get("stopped"):
                break
            epoch_started = time.monotonic()
            with peaks.measure("training"):
                model.train()
                train_losses = []
                regions = []
                for inputs, target, _, *masks in train_loader:
                    inputs, target = (
                        inputs.to(device, non_blocking=True),
                        target.to(device, non_blocking=True),
                    )
                    optimizer.zero_grad(set_to_none=True)
                    with _amp_context(device, amp):
                        predictions = model(inputs)
                        if balanced:
                            loss, region = region_balanced_l1(
                                predictions, target, masks[0].to(device), config["lambda_normal"]
                            )
                        else:
                            loss = _loss_baseline(predictions, target, model_name, device)
                    try:
                        if not torch.isfinite(loss):
                            raise FloatingPointError(
                                f"Non-finite loss at epoch {epoch + 1}, step {global_step}"
                            )
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        norm = _check_grad(model)
                    except (FloatingPointError, RuntimeError) as exc:
                        if balanced or phase3:
                            _atomic_json(
                                run_dir / "diagnostics" / "failure.json",
                                dict(
                                    epoch=epoch + 1,
                                    global_step=global_step,
                                    reason=str(exc),
                                    nonfinite=not torch.isfinite(loss).item()
                                    or "non-finite" in str(exc).lower(),
                                    abnormal_gradient=True,
                                ),
                            )
                        raise
                    if balanced or diagnose:
                        regions.append(dict(region if balanced else {}, gradient_norm=float(norm)))
                    scaler.step(optimizer)
                    scaler.update()
                    if scheduler is not None:
                        scheduler.step()
                    global_step += 1
                    train_losses.append(float(loss.detach().item()))

                    status_every = int(runtime.get("status_every_steps", 20))
                    if status_every > 0 and global_step % status_every == 0:
                        _set_status(
                            status_path,
                            experiment_id=experiment_id,
                            name=config["name"],
                            model=model_name,
                            state="running",
                            stage="training",
                            epoch=epoch + 1,
                            total_epochs=epochs,
                            global_step=global_step,
                            train_loss=float(np.mean(train_losses)),
                            best_checkpoint=str(best_path),
                            last_checkpoint=str(last_path),
                            device=str(device),
                            error=None,
                        )

            training_seconds = time.monotonic() - epoch_started
            with peaks.measure("validation"):
                diagnostic = {} if diagnose and video_diagnostics.scheduled(epoch + 1) else None
                if diagnostic is None:
                    val_metrics = validate(model, val_loader, device, paths.training_dataset)
                else:
                    val_metrics = validate(
                        model, val_loader, device, paths.training_dataset, diagnostic=diagnostic
                    )
                    if phase3:
                        from .phase3 import checked_source

                        initial = checked_source(config, 0)["model_state_dict"]
                        diagnostic["parameter_delta_from_general_l2"] = math.sqrt(
                            sum(
                                (p.detach().cpu().double() - initial[k]).square().sum().item()
                                for k, p in model.named_parameters()
                            )
                        )
                        del initial
                    video_diagnostics.record(run_dir, epoch + 1, model, diagnostic, regions)
            epoch_seconds = time.monotonic() - epoch_started
            record = {
                "epoch": epoch + 1,
                "total_epochs": epochs,
                "global_step": global_step,
                "train_loss": float(np.mean(train_losses)),
                **val_metrics,
                "selection_metric": metric,
                "epoch_seconds": epoch_seconds,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
            if balanced:
                record.update(epoch_metrics(regions))
            record["stage"] = "stage1" if model_name == "wbtsn" else "training"
            if phase3:
                record.update(
                    training_seconds=training_seconds,
                    steps_per_epoch=len(train_loader),
                    optimizer_updates=global_step,
                    discriminator_updates=0,
                    discriminator_lr=None,
                    stage1_frozen_sha256=None,
                )
            best_mae = min(best_mae, record["val_full_mae"])
            payload = _make_payload(model, optimizer, scaler, epoch, global_step, best_mae, config, scheduler)
            selection.save(primary, payload, record, winners, metric, snapshot_hash, stop)
            del payload
            print(record, flush=True)
            _append_epoch_csv(run_dir / "epochs.csv", record)
            pause_for_test(record["stage"], epoch)
            _set_status(
                status_path,
                experiment_id=experiment_id,
                name=config["name"],
                model=model_name,
                state="running",
                **record,
                best_val_mae=best_mae,
                best_checkpoint=str(best_path),
                last_checkpoint=str(last_path),
                device=str(device),
                error=None,
            )

        if model_name == "wbtsn":
            del model, optimizer, scheduler
            global_step, best_mae = _train_wbtsn_stage2(
                experiment_id, config, paths, data_root, run_dir, device, runtime
            )
            best_path = run_dir / "stage2" / "best.pt"
            last_path = run_dir / "stage2" / "last.pt"

        final = json.loads((last_path.parent / "selection.json").read_text())
        total_epochs = int(
            config["epochs_stage2"]
            if model_name == "wbtsn"
            else (config["epochs"] if "epochs" in config else config["epochs_stage1"])
        )
        _set_status(
            status_path,
            experiment_id=experiment_id,
            name=config["name"],
            model=model_name,
            state="checking",
            stage="complete",
            epoch=final["last"]["epoch"],
            early_stopped=final["early_stopping"]["stopped"],
            **final["early_stopping"],
            total_epochs=total_epochs,
            global_step=global_step,
            best_val_mae=best_mae,
            best_checkpoint=str(best_path),
            last_checkpoint=str(last_path),
            device=str(device),
            error=None,
        )
        if phase3:
            from .phase3 import training_report

            _atomic_json(run_dir / "training_summary.json", training_report(run_dir, config))
        return best_path
    except BaseException as exc:
        _set_status(
            status_path,
            experiment_id=experiment_id,
            name=config["name"],
            model=model_name,
            state="failed",
            stage="failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            failed_at=_utc_now(),
        )
        raise
