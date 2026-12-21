from __future__ import annotations

import csv
import json
import math
import os
import random
import shutil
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
from .metrics import reconstruction_metrics
from .models import build_model, build_wbtsn_stage2, image_output
from .settings import Paths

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
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        drop_last=shuffle and len(dataset) >= batch_size,
    )


def _loss_baseline(predictions, target, model_name: str, device: torch.device) -> torch.Tensor:
    if not isinstance(predictions, (tuple, list)):
        return F.l1_loss(predictions, target)

    image, low, high_lh, high_hl, high_hh = predictions
    if model_name == "bpcnet":
        from pytorch_wavelets import DWTForward

        key = ("bpcnet", str(device))
        if key not in _WAVELET_TRANSFORMS:
            _WAVELET_TRANSFORMS[key] = DWTForward(J=1, mode="zero", wave="haar").to(device)
        transform = _WAVELET_TRANSFORMS[key]
        target_low, target_high = transform(target)
        target_high_lh = target_high[0][:, :, 0]
        target_high_hl = target_high[0][:, :, 1]
        target_high_hh = target_high[0][:, :, 2]
        return (
            F.mse_loss(image, target)
            + F.mse_loss(low, target_low)
            + F.mse_loss(high_lh, target_high_lh)
            + F.mse_loss(high_hl, target_high_hl)
            + F.mse_loss(high_hh, target_high_hh)
        )
    target_low, target_high_lh, target_high_hl, target_high_hh = _wavelet_targets(target, device)
    return F.mse_loss(image, target) + 0.25 * (
        F.mse_loss(low, target_low)
        + F.mse_loss(high_lh, target_high_lh)
        + F.mse_loss(high_hl, target_high_hl)
        + F.mse_loss(high_hh, target_high_hh)
    )


def _wavelet_targets(target: torch.Tensor, device: torch.device):
    root = Path(__file__).resolve().parents[1] / "third_party" / "wbtsn"
    if str(root) not in os.sys.path:
        os.sys.path.insert(0, str(root))
    from model import WT

    key = ("wbtsn", str(device))
    if key not in _WAVELET_TRANSFORMS:
        _WAVELET_TRANSFORMS[key] = WT(in_ch=1).to(device)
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


def _validate(model: torch.nn.Module, loader: DataLoader, device: torch.device, sequence: bool = False):
    model.eval()
    mae_values, psnr_values = [], []
    with torch.inference_mode():
        for inputs, target, _ in loader:
            inputs = inputs.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            prediction = image_output(model(inputs))
            values = reconstruction_metrics(prediction, target)
            mae_values.append(values["mae"])
            psnr_values.append(values["psnr"])
    if not mae_values:
        raise ValueError("Validation set contains no batches")
    return {
        "val_mae": float(np.mean(mae_values)),
        "val_psnr": float(np.mean(psnr_values)),
    }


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
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(checkpoint: dict[str, Any]) -> None:
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"])
    if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])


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

    base_model = build_model("wbtsn", experiment, int(runtime["frame_count"])).to(device)
    base_ckpt = _load_checkpoint(stage1_best, device)
    base_model.load_state_dict(_model_state(base_ckpt))
    base_model.eval()
    for parameter in base_model.parameters():
        parameter.requires_grad_(False)

    generator, discriminator = build_wbtsn_stage2(experiment)
    generator, discriminator = generator.to(device), discriminator.to(device)
    train_set = PairedFrameDataset(data_root, "train", int(experiment["patch_size"]))
    val_set = PairedFrameDataset(data_root, "val")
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
    criterion = torch.nn.BCEWithLogitsLoss()
    discriminator_updates = int(experiment["discriminator_updates"])
    if discriminator_updates < 1:
        raise ValueError("WBTSN Stage II requires at least one discriminator update per generator update")
    last_path = run_dir / "stage2" / "last.pt"
    best_path = run_dir / "stage2" / "best.pt"
    status_path = run_dir / "status.json"
    best_mae = float("inf")
    global_step = 0

    if runtime["resume"] and last_path.is_file():
        state = _load_checkpoint(last_path, device)
        if state.get("experiment_config") not in (None, experiment):
            raise ValueError(f"WBTSN Stage II checkpoint configuration differs from {experiment_id}")
        generator.load_state_dict(state["generator_state_dict"])
        discriminator.load_state_dict(state["discriminator_state_dict"])
        g_optimizer.load_state_dict(state["g_optimizer_state_dict"])
        d_optimizer.load_state_dict(state["d_optimizer_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
        best_mae = float(state["best_val_mae"])
        _restore_rng(state)

    def save_stage2(epoch: int):
        state = {
            "checkpoint_version": 1,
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
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        _save_checkpoint(last_path, state)

    for epoch in range(start_epoch, int(experiment["epochs_stage2"])):
        started = time.monotonic()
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
            fake_logits = discriminator(restored)
            real_logits = discriminator(target)
            g_loss = (
                float(experiment["lambda_l1_residual"])
                * F.l1_loss(prediction_residual, true_residual)
                + float(experiment["lambda_l1_final"]) * F.l1_loss(restored, target)
                + float(experiment["lambda_adversarial"])
                * criterion(fake_logits - real_logits.mean(), torch.ones_like(fake_logits))
            )
            g_optimizer.zero_grad(set_to_none=True)
            g_loss.backward()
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
                d_optimizer.step()
                discriminator_losses.append(float(d_loss.detach().item()))
            if not torch.isfinite(g_loss):
                raise FloatingPointError(f"WBTSN Stage II encountered non-finite generator loss at step {global_step}")
            global_step += 1
            losses.append(float(g_loss.detach().item()))
            if not math.isfinite(losses[-1]) or not all(
                math.isfinite(loss) for loss in discriminator_losses
            ):
                raise FloatingPointError(f"WBTSN Stage II encountered non-finite loss at step {global_step}")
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

        generator.eval()
        mae_values, psnr_values = [], []
        with torch.inference_mode():
            for inputs, target, _ in val_loader:
                inputs, target = inputs.to(device), target.to(device)
                smooth = image_output(base_model(inputs))
                restored = smooth + generator(smooth, inputs)
                metrics = reconstruction_metrics(restored, target)
                mae_values.append(metrics["mae"])
                psnr_values.append(metrics["psnr"])
        if not mae_values:
            raise ValueError("WBTSN validation set contains no batches")
        val_mae, val_psnr = float(np.mean(mae_values)), float(np.mean(psnr_values))
        record = {
            "stage": "stage2",
            "epoch": epoch + 1,
            "total_epochs": int(experiment["epochs_stage2"]),
            "global_step": global_step,
            "train_loss": float(np.mean(losses)),
            "val_mae": val_mae,
            "val_psnr": val_psnr,
            "epoch_seconds": time.monotonic() - started,
        }
        _append_epoch_csv(run_dir / "stage2" / "epochs.csv", record)
        is_best = val_mae < best_mae
        if is_best:
            best_mae = val_mae
        save_stage2(epoch)
        if is_best:
            _save_checkpoint(best_path, _load_checkpoint(last_path, device))
        _set_status(
            status_path,
            experiment_id=experiment_id,
            name=experiment["name"],
            stage="stage2",
            state="running",
            **record,
            best_checkpoint=str(best_path),
            last_checkpoint=str(last_path),
            error=None,
        )


def run_baseline(
    experiment_id: str,
    experiment: dict[str, Any],
    paths: Paths,
    gpu: str | None = None,
) -> Path:
    config = json.loads(json.dumps(experiment))
    global_config = __import__("ipt_experiments.settings", fromlist=["load_experiment_config"]).load_experiment_config()
    runtime = global_config["runtime"]
    _seed_everything(int(runtime["seed"]))
    device_spec = gpu or runtime["device"]
    if device_spec == "auto":
        device_spec = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_spec)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")

    data_root = paths.dataset_root
    run_dir = paths.results_root / experiment_id
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    model_name = str(config["model"])
    sequence = model_name in {"edvr", "basicvsrpp"}
    frame_count = int(global_config["frame_count"])

    try:
        train_set = PairedFrameDataset(
            data_root,
            "train",
            int(config["patch_size"]),
            frame_count,
            sequence=sequence,
            minimum_frame_size=256 if model_name == "basicvsrpp" else 1,
        )
        val_set = PairedFrameDataset(
            data_root,
            "val",
            frame_count=frame_count,
            sequence=sequence,
            minimum_frame_size=256 if model_name == "basicvsrpp" else 1,
        )
        train_loader = _loader(train_set, int(config["batch_size"]), int(runtime["workers"]), True)
        val_loader = _loader(val_set, 1, int(runtime["workers"]), False)
        model = build_model(model_name, config, frame_count).to(device)
        learning_rate = float(
            config["learning_rate"] if "learning_rate" in config else config["learning_rate_stage1"]
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
        best_mae, start_epoch, global_step = float("inf"), 0, 0

        if runtime["resume"] and last_path.is_file():
            state = _load_checkpoint(last_path, device)
            if state.get("experiment_config") not in (None, config):
                raise ValueError(f"Checkpoint configuration differs from {experiment_id}")
            scheduler_state = state.get("scheduler_state_dict")
            if scheduler_state is not None:
                raise ValueError(
                    f"{experiment_id} checkpoint has a scheduler but this experiment has none configured"
                )
            model.load_state_dict(_model_state(state))
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scaler.load_state_dict(state.get("scaler_state_dict", {}))
            start_epoch = int(state["epoch"]) + 1
            global_step = int(state["global_step"])
            best_mae = float(state["best_val_mae"])
            _restore_rng(state)

        epochs = int(config["epochs"] if "epochs" in config else config["epochs_stage1"])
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
            epoch_started = time.monotonic()
            model.train()
            train_losses = []
            for inputs, target, _ in train_loader:
                inputs, target = inputs.to(device, non_blocking=True), target.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with _amp_context(device, bool(runtime["amp"])):
                    predictions = model(inputs) if sequence else model(inputs)
                    loss = _loss_baseline(predictions, target, model_name, device)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, step {global_step}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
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

            val_metrics = _validate(model, val_loader, device, sequence=sequence)
            epoch_seconds = time.monotonic() - epoch_started
            record = {
                "epoch": epoch + 1,
                "total_epochs": epochs,
                "global_step": global_step,
                "train_loss": float(np.mean(train_losses)),
                **val_metrics,
                "epoch_seconds": epoch_seconds,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
            _append_epoch_csv(run_dir / "epochs.csv", record)
            is_best = val_metrics["val_mae"] < best_mae
            if is_best:
                best_mae = val_metrics["val_mae"]
            payload = _make_payload(
                model, optimizer, scaler, epoch, global_step, best_mae, config
            )
            _save_checkpoint(last_path, payload)
            if is_best:
                _save_checkpoint(best_path, payload)
            _set_status(
                status_path,
                experiment_id=experiment_id,
                name=config["name"],
                model=model_name,
                state="running",
                stage="training",
                **record,
                best_val_mae=best_mae,
                best_checkpoint=str(best_path),
                last_checkpoint=str(last_path),
                device=str(device),
                error=None,
            )

        if model_name == "wbtsn":
            _train_wbtsn_stage2(experiment_id, config, paths, data_root, run_dir, device, runtime)
            best_path = run_dir / "stage2" / "best.pt"
            last_path = run_dir / "stage2" / "last.pt"
            stage2_status = json.loads(status_path.read_text(encoding="utf-8"))
            best_mae = float(stage2_status.get("best_val_mae", best_mae))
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
            state="completed",
            stage="complete",
            epoch=total_epochs,
            total_epochs=total_epochs,
            global_step=global_step,
            best_val_mae=best_mae,
            best_checkpoint=str(best_path),
            last_checkpoint=str(last_path),
            device=str(device),
            error=None,
        )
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
