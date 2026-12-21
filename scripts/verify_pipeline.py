"""Bounded software test in an isolated directory, never paper results."""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ipt_experiments.settings import EXPERIMENTS_CONFIG, load_toml  # noqa: E402


def synthetic(folder):
    rng = np.random.default_rng(65)
    root = folder / "block"
    for split in ("train", "val", "test"):
        for i in range(5):
            gt = rng.integers(0, 256, (256, 256), dtype=np.uint8)
            noisy = gt.copy()
            for y in range(8, 256, 48):
                for x in range(8, 256, 48):
                    noisy[y : y + 16, x : x + 16] = 0
            for suffix, image in (("blur", noisy), ("sharp", gt)):
                path = root / f"{split}_{suffix}" / "seq" / f"frame{i:04}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(path), image)
        mask = root / f"{split}_mask" / "seq"
        mask.mkdir(parents=True)
        with (mask / "blind_pixel_coords.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(("x", "y"))
            writer.writerows(
                (x, y) for y in range(256) for x in range(256) if 8 <= x % 48 < 24 and 8 <= y % 48 < 24
            )
    for level in ("Q06", "Q12", "Q18", "Q30"):
        for part in ("test_blur", "test_mask"):
            path = root / "test_severity" / level / part
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(root / part, target_is_directory=True)
    shutil.copytree(root, folder / "general", ignore=shutil.ignore_patterns("test_severity"))


def block_subset(folder, batch):
    """Copy one batch per epoch and one validation/test window, preserving the source trees."""
    from ipt_experiments.data import _image_files
    from ipt_experiments.settings import load_paths

    paths = load_paths()
    for split, count in (("train", batch + 4), ("val", 5), ("test", 5)):
        src = paths.severity_root / "Q30" if split == "test" else paths.block_v1_root
        dst = folder / "block"
        noisy = dst / "test_severity/Q30" if split == "test" else dst
        frames = _image_files(src / f"{split}_blur")[:count]
        if len(frames) != count or len({p.parent for p in frames}) != 1:
            raise ValueError(f"First {split} sequence must have at least {count} frames")
        seq = frames[0].parent.name
        for part, source, destination in (
            ("blur", src, noisy),
            ("sharp", paths.block_v1_root, dst),
        ):
            base = Path(f"{split}_{part}") / seq
            (destination / base).mkdir(parents=True)
            for frame in frames:
                shutil.copyfile(source / base / frame.name, destination / base / frame.name)
        base = Path(f"{split}_mask") / seq
        (noisy / base).mkdir(parents=True)
        shutil.copyfile(
            src / base / "blind_pixel_coords.csv",
            noisy / base / "blind_pixel_coords.csv",
        )
        flash = base / "flash_pixel_coords.csv"
        if (src / flash).is_file():
            with (
                (src / flash).open(encoding="utf-8-sig") as original,
                (noisy / flash).open("w") as copy,
            ):
                reader = csv.DictReader(original)
                writer = csv.DictWriter(copy, fieldnames=reader.fieldnames)
                writer.writeheader()
                names = {p.name for p in frames}
                writer.writerows(r for r in reader if r["frame_name"] in names)


def fixtures(folder, real_init=False, stage3_subset=None):
    root = folder / "block"
    if stage3_subset:
        block_subset(folder, stage3_subset)
        real_init = True
    else:
        synthetic(folder)
    if not real_init:
        from models.mtrc_net import build_mtrc_net

        torch.manual_seed(1)
        _, model = build_mtrc_net(ROOT / "stage3.cfg", verbose=False)
        state = dict(model_D_state_dict=model.degradation_learning_network.state_dict())
        torch.save(state, folder / "stage1_model.pt")
        state["model_R_state_dict"] = model.restoration_network.state_dict()
        torch.save(state, folder / "stage3_init.pt")
    cfg = EXPERIMENTS_CONFIG.read_text()
    cfg = re.sub(r"(?m)^(epochs\w*) = \d+", r"\1 = 2", cfg)
    cfg = re.sub(r"(?m)^(batch_size\w*) = \d+", rf"\1 = {stage3_subset or 1}", cfg)
    chunks = cfg.split("[experiments.")
    for i in range(1, len(chunks)):
        if not stage3_subset and not chunks[i].startswith("exp04_"):
            chunks[i] = re.sub(r"(?m)^patch_size = \d+", "patch_size = 64", chunks[i])
    cfg = "[experiments.".join(chunks)
    cfg = cfg.replace("workers = 4", "workers = 0").replace("poll_seconds = 60", "poll_seconds = 1")
    config = folder / "verify.toml"
    config.write_text("verification_only = true\n" + cfg)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MTRC_IPT_")}
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        MTRC_IPT_CONFIG=str(config),
        MKL_THREADING_LAYER="GNU",
        MTRC_IPT_GENERAL_ROOT=str(folder / "general"),
        MTRC_IPT_BLOCK_V1_ROOT=str(root),
        MTRC_IPT_RESULTS_ROOT=str(folder / "results"),
        OMP_NUM_THREADS="2",
    )
    for key, value in os.environ.items():
        if key.startswith("MTRC_IPT_") and (key.endswith("_PYTHON") or key == "MTRC_IPT_CAPACITY"):
            env[key] = value
    if real_init:
        from ipt_experiments.settings import load_paths

        paths = load_paths()
        env.update(
            MTRC_IPT_STAGE1_CHECKPOINT=str(paths.stage1_checkpoint),
            MTRC_IPT_TRCM_INIT_CHECKPOINT=str(paths.trcm_init_checkpoint),
        )
    else:
        env.update(MTRC_IPT_CHECKPOINT_ROOT=str(folder))
    return env


def verify(args):
    folder = args.folder.absolute() if args.folder else Path(tempfile.mkdtemp(prefix="ipt-verify-"))
    if args.folder:
        folder.mkdir(parents=True, exist_ok=False)
    print("VERIFICATION ONLY", folder, flush=True)
    env = fixtures(folder, args.real_init, args.stage3_subset)
    results = folder / "results"
    cfg = load_toml(folder / "verify.toml")
    assert cfg["verification_only"] and all(
        v == 2 for exp in cfg["experiments"].values() for k, v in exp.items() if k.startswith("epochs")
    )
    keys = args.experiments or list(cfg["experiments"])
    if args.stage3_subset:
        keys = args.experiments or [k for k, v in cfg["experiments"].items() if v["model"] == "trcm"]
        if any(cfg["experiments"][key]["model"] != "trcm" for key in keys):
            raise ValueError("--stage3-subset is for Exp05 and Exp06 only")

    def cli(*command, interrupt=None, exe=sys.executable):
        extra = {"MTRC_IPT_TEST_INTERRUPT": interrupt} if interrupt else {}
        with (folder / "verification.log").open("a") as log:
            print(command, flush=True)
            process = subprocess.run(
                [exe, "-Bu", "-m", "ipt_experiments.cli", *command],
                cwd=ROOT,
                env=dict(env, **extra),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if interrupt:
            if not process.returncode:
                raise RuntimeError("Expected bounded interruption")
        else:
            process.check_returncode()

    cli("dry-run", "--strict", "--experiments", *keys)
    for key in keys:
        exp = cfg["experiments"][key]
        python = env.get("MTRC_IPT_" + exp["model"].upper() + "_PYTHON", sys.executable)
        for stage in ["stage1", "stage2"] if exp["model"] == "wbtsn" else ["training"]:
            cli(
                "run",
                "--experiment",
                key,
                "--dataset",
                "block_v1",
                "--gpu",
                args.gpu,
                interrupt=stage,
                exe=python,
            )
            records = [json.loads(f.read_text()) for f in (results / "runs").rglob("status.json")]
            state = next(r for r in records if r["experiment_id"] == key)
            assert state["state"] == "failed" and "Bounded verification interrupt" in state["error"], state

    cli("launch", "--gpu", args.gpu, "--strict", "--experiments", *keys)
    cli("monitor")
    cli("tables")
    cli("infer", "--experiment", keys[0], "--target", "Q30", "--gpu", args.gpu)
    cli("score", "--experiment", keys[0], "--target", "Q30")
    for status in (results / "runs").rglob("status.json"):
        root = status.parent
        info = json.loads(status.read_text())
        assert info["state"] == info["evaluation_state"] == "completed", info
        assert info["epoch"] == 2
        for name in (
            "epochs.csv",
            "config_snapshot.json",
            "training.log",
            "git_revision.txt",
            "environment.json",
        ):
            assert (root / name).stat().st_size > 0
        with (root / "epochs.csv").open() as stream:
            history = list(csv.DictReader(stream))
        assert [int(r["epoch"]) for r in history] == (
            [1, 2, 1, 2] if "wbtsn" in info["experiment_id"] else [1, 2]
        )
        assert all(np.isfinite(float(r["train_loss"])) for r in history)
        if "trcm" in info["experiment_id"]:
            before, after = [
                json.loads((root / f"parameters_{name}.json").read_text()) for name in ("start_0", "end")
            ]
            assert before["frozen_sha256"] == after["frozen_sha256"]
            assert before["trainable_sha256"] != after["trainable_sha256"]
            assert "start=1 paper_l1 paper_fill" in (root / "training.log").read_text()
    summaries = list((results / "evaluation").rglob("summary.json"))
    expected = sum(1 if cfg["experiments"][key]["model"] == "trcm" else 5 for key in keys)
    assert len(summaries) == expected
    for file in summaries:
        data = json.loads(file.read_text())
        assert data["verification_only"] and data["images"] == 1
        assert Path(data["metrics"]).exists() and Path(data["pooled"]).exists()
    if len(keys) == 6:
        for name in ("I", "II", "IV", "V"):
            for ext in ("csv", "md"):
                assert list((results / "tables").rglob(f"Table_{name}.{ext}"))
    print("PASS", keys, "verification evaluations", len(summaries), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--real-init", action="store_true")
    parser.add_argument(
        "--stage3-subset",
        type=int,
        choices=(1, 4),
        help="Use Block-v1 files and real initialization, one batch of size 1 or 4",
    )
    parser.add_argument("--gpu", default="cuda:0")
    parser.add_argument("--experiments", nargs="+")
    verify(parser.parse_args())
