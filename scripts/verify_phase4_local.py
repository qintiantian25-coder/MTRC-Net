"""Isolated laptop integration check on two 96x96 validation crops. No test CLI."""

import argparse
import gc
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.determinism import set_global_determinism
from ipt_experiments import gpu, manifest, phase4, phase4_data
from ipt_experiments.phase4_init import protocol, read, load_init, require
from ipt_experiments.phase4_metrics import uint8
from ipt_experiments.settings import WORKSPACE_ROOT
from ipt_experiments.training import _atomic_json
from training.train_trcm_general import fit


def crops(folder, rows):
    for seq in ("001", "002"):
        row = next(r for r in rows if r["sequence"] == seq)
        x, y, mask, _ = phase4_data.Frames([row])[0]
        for kind in ("blur", "sharp", "mask"):
            dest = folder / ("val_" + kind) / seq
            dest.mkdir(parents=True)
            roi = np.s_[208:304, 272:368]
            if kind == "mask":
                yy, xx = np.where(mask[0].numpy()[roi])
                (dest / "blind_pixel_coords.csv").write_text(
                    "x,y\n" + "".join(f"{i},{j}\n" for i, j in zip(xx, yy))
                )
            else:
                for i in range(5):
                    a = x[0, i] if kind == "blur" else y[0]
                    require(
                        cv2.imwrite(str(dest / f"{i + 1}.png"), uint8(a.numpy()[roi])), "Crop write failed"
                    )
    return manifest.build(*(folder / ("val_" + part) for part in ("blur", "sharp", "mask")), "val", 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--init-id", type=phase4.identifier, default="general-v1")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    root = args.local_root.resolve()
    require(
        root.is_relative_to(WORKSPACE_ROOT / "results")
        and not any(k.startswith("MTRC_IPT_") for k in os.environ),
        "Requires isolated local assets",
    )
    device = gpu.resolve(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    require(gpu.describe(device)["bf16"], "BF16 required")
    init = root / args.init_id
    rows, _ = phase4_data.audit_general(root / "data")
    p = dict(protocol(), batch_size=1, patch_size=96, workers=0)
    output = Path(tempfile.mkdtemp(prefix="local-only-", dir=root))
    print("LOCAL ONLY", output)
    val = crops(output, rows["val"])
    train = phase4_data.training_set(root / "data", rows["train"], 96)
    set_global_determinism(p["seed"])
    cfg, model, audit = load_init(init)
    resumed = output / "resume"
    peaks = gpu.Peaks(resumed, device)
    phase4.smoke(
        resumed,
        init,
        model.to(device),
        cfg,
        audit,
        device,
        train,
        {"val": val},
        p,
        "local",
        peaks,
        lambda: None,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    set_global_determinism(p["seed"])
    cfg, model, _ = load_init(init)
    continuous = output / "continuous"
    fit(
        continuous,
        cfg,
        model.to(device),
        train,
        val,
        p,
        device,
        "local",
        audit["frozen_sha256"],
        gpu.Peaks(continuous, device),
        steps=1,
        pause_after=2,
    )
    a, b = [
        torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
        for folder in (resumed, continuous)
    ]
    require(
        a["scheduler"] == b["scheduler"] and a["early_stopping"] == b["early_stopping"],
        "Resume control mismatch",
    )
    deltas = {k: float((t - b["model"][k]).abs().max()) for k, t in a["model"].items()}
    report = dict(
        local_only=True,
        batch=1,
        size=96,
        updates=a["global_step"],
        state_tensors=len(deltas),
        exact=sum(v == 0 for v in deltas.values()),
        max_delta=max(deltas.values()),
        gpu=read(resumed / "gpu.json"),
        initial=read(resumed / "initial/diagnostic.json"),
        smoke=read(resumed / "smoke_pass.json"),
    )
    _atomic_json(output / "local.json", report)
    require(
        report["max_delta"] == 0, "Non-bitwise replay. Inspect local.json and CUDA deterministic warnings."
    )
    print("Local replay passed", output / "local.json")


if __name__ == "__main__":
    main()
