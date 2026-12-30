#!/usr/bin/env python3
"""MTRC-Net AUX-Q v2.0.0 official inference entry.

Default inference policy: C1_FP16_TRUNK (locked final Block AUX-Q E10 policy).
Requires the final checkpoint (see README/CHECKPOINT_SHA256SUMS.txt) and the
exact locked inference config snapshot.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auxq_mixed_precision import core  # noqa: E402
from ipt_experiments.data import _read_gray, _to_tensor  # noqa: E402

FINAL_CFG_SHA = "ea5e2360e578b988874b528e6b8f785ca212f8af49352596f533e7872da7ec9d"
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "mtrc_net_aux_q_e10_v2.0.0.pt"
DEFAULT_CONFIG = ROOT / "configs" / "final_block_aux_q_inference.cfg"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="MTRC-Net AUX-Q v2.0.0 inference (default policy: C1_FP16_TRUNK).")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                    help="Final Block AUX-Q E10 checkpoint (.pt); SHA256 must match 10559b2c...")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                    help="Exact inference config snapshot (SHA256 must match ea5e2360...)")
    ap.add_argument("--inputs", nargs=5, required=True,
                    metavar=("T-2", "T-1", "T0", "T+1", "T+2"),
                    help="Five grayscale PNG inputs in temporal order; T0 is the center frame.")
    ap.add_argument("--output", type=Path, required=True,
                    help="Output path (.npy for float32 [0,1], otherwise uint8 PNG).")
    ap.add_argument("--policy", choices=[core.ORIGINAL, core.FP32_FAST, core.C1], default=core.C1,
                    help="Inference policy; default C1_FP16_TRUNK (locked final policy; rejected C2/C3 are not exposed).")
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    ckpt = args.checkpoint.expanduser().resolve()
    cfg_p = args.config.expanduser().resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt}. Download mtrc_net_aux_q_e10_v2.0.0.pt from GitHub Release v2.0.0 "
            "and place it under checkpoints/ or pass --checkpoint.")
    if not cfg_p.is_file():
        raise FileNotFoundError(f"Config not found: {cfg_p}")
    got_ckpt = sha256(ckpt)
    if got_ckpt != core.FINAL_SHA:
        raise ValueError(f"Checkpoint SHA256 mismatch: {got_ckpt} != {core.FINAL_SHA}")
    got_cfg = sha256(cfg_p)
    if got_cfg != FINAL_CFG_SHA:
        raise ValueError(f"Config SHA256 mismatch: {got_cfg} != {FINAL_CFG_SHA}")
    input_paths = [Path(p).expanduser().resolve() for p in args.inputs]
    for p in input_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Input frame not found: {p}")
    # Override author-side sealed paths with user-provided exact-identity files.
    core.FINAL_CFG = cfg_p
    core.FINAL_CKPT = ckpt
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    with contextlib.redirect_stdout(sys.stderr):
        cfg, model, st, ident = core.load_final_model(device)
    frames = [_to_tensor(_read_gray(p)) for p in input_paths]
    x = torch.stack(frames, dim=1)  # [1, 5, H, W]
    if x.shape[2:] != (512, 640):
        print(f"[infer_auxq] warning: input size {tuple(x.shape[2:])} differs from validated 512x640", file=sys.stderr)
    xg = x.unsqueeze(0).to(device)  # [1, 1, 5, H, W]
    with torch.inference_mode():
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = core.infer_policy(model, xg, cfg, args.policy)
        y = out["Y_final"].float().clamp(0.0, 1.0)
        arr = y[0, 0].detach().cpu().numpy().astype(np.float32)
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite Y_final output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".npy":
        np.save(args.output, np.ascontiguousarray(arr), allow_pickle=False)
    else:
        u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        if not cv2.imwrite(str(args.output), u8):
            raise OSError(f"Failed to write {args.output}")
    summary = dict(
        version=(ROOT / "VERSION").read_text().strip() if (ROOT / "VERSION").is_file() else "2.0.0",
        policy=args.policy, checkpoint=str(ckpt), checkpoint_sha256=got_ckpt,
        config=str(cfg_p), config_sha256=got_cfg,
        inputs=[str(p) for p in input_paths], output=str(args.output.resolve()),
        output_shape=list(arr.shape), output_min=float(arr.min()), output_max=float(arr.max()),
        output_mean=float(arr.mean()), finite=True, elapsed_ms=float(ms),
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
