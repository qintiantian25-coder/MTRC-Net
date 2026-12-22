"""Predict exactly one image per manifest row using verified best checkpoints."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import gpu as hardware
from .data import _read_gray, _to_tensor
from .models import build_model, build_wbtsn_stage2, image_output
from .training import _load_checkpoint, _model_state, sha256


def full_outputs(model, frames, cfg):
    """Collect the two existing output nodes from exactly one original forward."""
    from inference.mtrc_inference import infer_window

    out = infer_window(model, frames.transpose(1, 2), "original_fp32", cfg)
    spatial = out["Y_Res"]
    if not torch.equal(spatial, out["res"].clamp(0, 1)):
        raise ValueError("Spatial Res clamp mismatch")
    if not torch.equal(out["Y_final"], (spatial + out["M_b"] * out["delta_T"]).clamp(0, 1)):
        raise ValueError("Full paper_fill mismatch")
    return dict(spatial_res=spatial, full=out["Y_final"], input=frames[:, 2])


def load_predictor(exp, root, files, device):
    name = exp["model"]
    if device.type == "cuda":
        torch.cuda.set_device(device)
    cpu = torch.device("cpu")
    if name == "trcm":
        from inference.mtrc_inference import infer_window, load_formal_model

        from .stage3 import verify

        full = exp["variant"] == "full"
        state = (
            torch.load(files[-1], map_location=cpu, weights_only=True)
            if full
            else _load_checkpoint(files[-1], cpu)
        )
        if state.get("variant") != exp["variant"]:
            raise ValueError("TRCM checkpoint variant mismatch")
        del state
        cfg, model = load_formal_model(
            str(root / "inference.cfg"), str(files[-1]), expect_sha=sha256(files[-1]), device=str(device)
        )
        verify(model, cfg, exp["variant"])
        if full:
            from .stage3 import res_hash

            if res_hash(model) != json.loads((root / "parameters_start_0.json").read_text())["res_sha256"]:
                raise ValueError("Spatial Res changed after best checkpoint reload")
            return lambda frames: full_outputs(model, frames, cfg)

        def predict(frames):
            out = infer_window(model, frames.transpose(1, 2), "original_fp32", cfg)
            if not torch.equal(out["Y_final"], (out["Y_Res"] + out["M_b"] * out["delta_T"]).clamp(0, 1)):
                raise RuntimeError("Stage-3 fusion mismatch")
            return out["Y_final"]

        return predict

    model = build_model(name, exp, 5).to(device)
    model.load_state_dict(_model_state(_load_checkpoint(files[0], cpu)))
    model.eval()
    if name == "wbtsn":
        generator, _ = build_wbtsn_stage2(exp)
        generator.load_state_dict(_load_checkpoint(files[-1], cpu)["generator_state_dict"])
        generator.to(device).eval()

        def corrected(inputs):
            base = image_output(model(inputs))
            return base + generator(base, inputs)

        return corrected
    return lambda inputs: image_output(model(inputs))


@torch.inference_mode()
def predict(exp, root, files, rows, out, device_name):
    device = hardware.resolve(device_name)
    with hardware.Peaks(out, device).measure("inference"):
        return _predict(exp, root, files, rows, out, device)


def _predict(exp, root, files, rows, out, device):
    predictor = load_predictor(exp, root, files, device)
    temporal = exp["model"] in ("edvr", "basicvsrpp", "trcm")
    for row in rows:

        def read(key):
            return _to_tensor(_read_gray(Path(row[key])))

        if temporal:
            frames = torch.stack(
                [read(key) for key in ("previous_2", "previous_1", "input_path", "next_1", "next_2")]
            )
        else:
            frames = read("input_path")
        prediction = predictor(frames.unsqueeze(0).to(device))
        nodes = prediction if isinstance(prediction, dict) else {"": prediction}
        for node, tensor in nodes.items():
            if tensor.shape != (1, 1, *frames.shape[-2:]) or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid prediction {tensor.shape} for {row['image']}")
            if node and tensor.dtype != torch.float32:
                raise ValueError("Exp07 requires original_fp32")
            image = tensor[0, 0].float().clamp(0, 1).cpu().numpy()
            path = out / node / "predictions" / row["image"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), np.rint(image * 255).astype(np.uint8)):
                raise OSError(path)
            if row["severity"].startswith("Q"):
                raw = out / node / "float" / (row["image"] + ".npy")
                raw.parent.mkdir(parents=True, exist_ok=True)
                np.save(raw, image)
    return out / "predictions"
