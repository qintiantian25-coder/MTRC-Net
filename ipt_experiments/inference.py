from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PairedFrameDataset
from .models import build_model, build_wbtsn_stage2, image_output
from .settings import Paths, load_experiment_config
from .training import _load_checkpoint, _model_state


def _write_prediction(path: Path, prediction: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = prediction.detach().float().squeeze().clamp(0, 1).cpu().numpy()
    image_u8 = np.rint(image * 255.0).astype(np.uint8)
    if not cv2.imwrite(str(path), image_u8):
        raise OSError(f"Could not write prediction image: {path}")


def predict_baseline(
    experiment_id: str,
    experiment: dict,
    paths: Paths,
    checkpoint_path: Path | None = None,
    split: str = "test",
    device_name: str | None = None,
    dataset_root: Path | None = None,
    severity: str = "general",
    checkpoint_id: str | None = None,
) -> Path:
    runtime = load_experiment_config()["runtime"]
    device_name = device_name or runtime["device"]
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")

    dataset_root = Path(dataset_root or paths.dataset_root)
    run_dir = paths.results_root / experiment_id
    if experiment["model"] == "wbtsn":
        checkpoint_path = checkpoint_path or run_dir / "stage2" / "best.pt"
        stage1_path = run_dir / "best.pt"
        if not checkpoint_path.is_file() or not stage1_path.is_file():
            raise FileNotFoundError(f"WBTSN requires Stage I and Stage II checkpoints in {run_dir}")
        model = build_model("wbtsn", experiment, int(load_experiment_config()["frame_count"])).to(device)
        model.load_state_dict(_model_state(_load_checkpoint(stage1_path, device)))
        generator, _ = build_wbtsn_stage2(experiment)
        generator.to(device)
        stage2 = _load_checkpoint(checkpoint_path, device)
        generator.load_state_dict(stage2["generator_state_dict"])
        model.eval()
        generator.eval()
    else:
        checkpoint_path = checkpoint_path or run_dir / "best.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Best checkpoint is missing: {checkpoint_path}")
        sequence = experiment["model"] in {"edvr", "basicvsrpp"}
        model = build_model(experiment["model"], experiment, int(load_experiment_config()["frame_count"])).to(device)
        model.load_state_dict(_model_state(_load_checkpoint(checkpoint_path, device)))
        model.eval()

    from .evaluation import checkpoint_fingerprint, dataset_namespace

    if checkpoint_id is None:
        checkpoint_id = checkpoint_fingerprint([checkpoint_path])
    output_root = (
        paths.results_root / "predictions" / dataset_namespace(dataset_root) / severity
        / experiment_id / checkpoint_id / split
    )
    dataset = PairedFrameDataset(
        dataset_root,
        split,
        frame_count=int(load_experiment_config()["frame_count"]),
        sequence=experiment["model"] in {"edvr", "basicvsrpp"},
        minimum_frame_size=256 if experiment["model"] == "basicvsrpp" else 1,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for inputs, _, relative_paths in loader:
            inputs = inputs.to(device)
            if experiment["model"] == "wbtsn":
                smooth = image_output(model(inputs))
                prediction = smooth + generator(smooth, inputs)
            else:
                prediction = image_output(model(inputs))
            prediction = prediction[0]
            relative = Path(relative_paths[0])
            _write_prediction(output_root / relative, prediction)
    return output_root


def predict_trcm(
    experiment_id: str,
    paths: Paths,
    config_path: Path,
    checkpoint_path: Path,
    split: str = "test",
    device_name: str | None = None,
    dataset_root: Path | None = None,
    severity: str = "general",
    checkpoint_id: str | None = None,
) -> Path:
    from inference.mtrc_inference import load_formal_model

    runtime = load_experiment_config()["runtime"]
    device_name = device_name or runtime["device"]
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    dataset_root = Path(dataset_root or paths.dataset_root)
    from .evaluation import checkpoint_fingerprint, dataset_namespace

    if checkpoint_id is None:
        checkpoint_id = checkpoint_fingerprint(
            [paths.resolve(paths.stage1_checkpoint), checkpoint_path]
        )
    config, model = load_formal_model(
        str(config_path),
        str(checkpoint_path),
        expect_sha=None,
        device=str(device),
    )
    dataset = PairedFrameDataset(
        dataset_root,
        split,
        frame_count=int(load_experiment_config()["frame_count"]),
        sequence=True,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    output_root = (
        paths.results_root / "predictions" / dataset_namespace(dataset_root) / severity
        / experiment_id / checkpoint_id / split
    )
    with torch.inference_mode():
        for frames, _, relative_paths in loader:
            model_input = frames.transpose(1, 2).to(device)
            output = model(model_input)
            if isinstance(output, dict):
                prediction = output.get("Y_final", output.get("output"))
                if prediction is None:
                    raise ValueError(f"MTRC inference returned no final image: {sorted(output)}")
            else:
                prediction = output[0] if isinstance(output, (tuple, list)) else output
            _write_prediction(output_root / Path(relative_paths[0]), prediction[0])
    return output_root
