#!/usr/bin/env python3
"""CLI for one formal Q30 evaluation of a locked matched-control run."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ipt_experiments.control_eval import evaluate_control  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    summary = evaluate_control(args.run, args.arm, args.out, device, args.gpu)
    print("CONTROL_EVAL_OK", summary["pooled"]["full"]["psnr"], args.out)


if __name__ == "__main__":
    main()
