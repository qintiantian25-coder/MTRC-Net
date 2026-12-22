"""Bounded software test in an isolated directory, never paper results."""

import argparse
import csv
import json
import os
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
from ipt_experiments.settings import FULL, PHASE2, EXPERIMENTS_CONFIG, load_experiment_config, load_paths  # noqa: E402


def synthetic(folder, small_val=False):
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
    shutil.copytree(root, folder / "general", ignore=shutil.ignore_patterns("test_severity"))
    for split in ("train", "val", "test"):
        (folder / "general" / f"{split}_mask/seq/flash_pixel_coords.csv").write_text("frame_name,x,y\n")
    if small_val:
        # Only the Block-v1 quick validation fixture is reduced on small GPUs.
        for path in root.glob("val_*/*/*.png"):
            assert cv2.imwrite(str(path), cv2.imread(str(path), 0)[:128, :128])
        coords = root / "val_mask/seq/blind_pixel_coords.csv"
        with coords.open() as stream:
            rows = list(csv.reader(stream))
        with coords.open("w") as stream:
            csv.writer(stream).writerows([rows[0], *[r for r in rows[1:] if max(map(int, r)) < 128]])
    for level in ("Q06", "Q12", "Q18", "Q30"):
        for part in ("test_blur", "test_mask"):
            path = root / "test_severity" / level / part
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(root / part, target_is_directory=True)


def copy_window(src, sharp, dst, out_sharp, split, count, full_size=True):
    from ipt_experiments.data import _image_files
    from ipt_experiments.manifest import continuous

    frames = _image_files(src / f"{split}_blur")[:count]
    if len(frames) != count or len({p.parent for p in frames}) != 1:
        raise ValueError(f"First {split} sequence must have at least {count} frames")
    continuous(frames)
    seq = frames[0].parent.name
    for part, source, destination in (("blur", src, dst), ("sharp", sharp, out_sharp)):
        base = Path(f"{split}_{part}") / seq
        (destination / base).mkdir(parents=True, exist_ok=True)
        for frame in frames:
            target = destination / base / frame.name
            if not target.exists():
                shutil.copyfile(source / base / frame.name, target)
            if full_size and split != "train" and cv2.imread(str(target), 0).shape != (512, 640):
                raise ValueError(f"Expected original 512x640 frame: {target}")
    base = Path(f"{split}_mask") / seq
    (dst / base).mkdir(parents=True)
    shutil.copyfile(src / base / "blind_pixel_coords.csv", dst / base / "blind_pixel_coords.csv")
    flash = base / "flash_pixel_coords.csv"
    if (src / flash).is_file():
        with (src / flash).open(encoding="utf-8-sig") as original, (dst / flash).open("w") as copy:
            reader = csv.DictReader(original)
            writer = csv.DictWriter(copy, fieldnames=reader.fieldnames)
            writer.writeheader()
            names = {p.name for p in frames}
            writer.writerows(r for r in reader if Path(r["frame_name"]).name in names)


def block_subset(
    folder, batch, *, external=False, full_size=False, stage3=True, all_levels=False, general_batch=None
):
    paths = load_paths()
    dst = folder / "block"
    if stage3:
        for split, count in (("train", batch + 4), ("val", 5)):
            copy_window(paths.block_v1_root, paths.block_v1_root, dst, dst, split, count, full_size)
    for level in ("Q06", "Q12", "Q18", "Q30") if external or all_levels else ("Q30",):
        copy_window(
            paths.severity_root / level,
            paths.block_v1_root,
            dst / "test_severity" / level,
            dst,
            "test",
            5,
            full_size,
        )
    if external:
        dst = folder / "general"
        for split in ("train", "val", "test"):
            copy_window(
                paths.general_root,
                paths.general_root,
                dst,
                dst,
                split,
                (general_batch or batch) + 4 if split == "train" else 5,
            )


def fixtures(folder, real_init=False, stage3_subset=None, mode="quick", keys=None):
    root = folder / "block"
    original = load_experiment_config()
    if original.get("verification_only"):
        raise ValueError("Start verification from the actual experiment configuration")
    keys = keys or [k for k in original["experiments"] if k not in PHASE2]
    schedules = {}
    if mode == "production-smoke":
        if stage3_subset:
            raise ValueError("--stage3-subset is a quick-mode option")
        chosen = [original["experiments"][k] for k in (keys or original["experiments"])]
        batch = max(v for exp in chosen for k, v in exp.items() if k.startswith("batch_size"))
        block_subset(
            folder,
            batch,
            external=any(exp["model"] != "trcm" for exp in chosen),
            general_batch=max(
                (
                    v
                    for exp in chosen
                    if exp["model"] != "trcm"
                    for k, v in exp.items()
                    if k.startswith("batch_size")
                ),
                default=None,
            ),
            full_size=True,
            all_levels=FULL in keys,
            stage3=any(exp["model"] == "trcm" for exp in chosen),
        )
        # Retain the original cosine period even for the two-update check.
        from ipt_experiments.data import _image_files

        for exp in chosen:
            if exp["model"] in ("bpcnet", "wbtsn"):
                count = len(_image_files(load_paths().general_root / "train_blur"))
                schedules[exp["model"]] = exp.get("epochs", exp.get("epochs_stage1")) * max(
                    1, count // exp.get("batch_size", exp.get("batch_size_stage1"))
                )
        real_init = True
    elif stage3_subset:
        block_subset(folder, stage3_subset, all_levels=FULL in keys)
        real_init = True
    else:
        synthetic(folder, small_val=FULL in keys)
    if not real_init:
        from models.mtrc_net import build_mtrc_net

        torch.manual_seed(1)
        _, model = build_mtrc_net(ROOT / "stage3.cfg", verbose=False)
        state = dict(model_D_state_dict=model.degradation_learning_network.state_dict())
        torch.save(state, folder / "stage1_model.pt")
        state["model_R_state_dict"] = model.restoration_network.state_dict()
        torch.save(state, folder / "stage3_init.pt")
    cfg = Path(os.environ.get("MTRC_IPT_CONFIG", EXPERIMENTS_CONFIG)).read_text()
    config = folder / "verify.toml"
    header = f'verification_only = true\nverification_mode = "{mode}"\n'
    if stage3_subset:
        header += f"stage3_subset = {stage3_subset}\n"
    if schedules:
        header += "schedule_steps = {" + ", ".join(f"{k} = {v}" for k, v in schedules.items()) + "}\n"
    config.write_text(header + cfg)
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
        if key.startswith("MTRC_IPT_") and (
            key.endswith("_PYTHON") or key in ("MTRC_IPT_CAPACITY", "MTRC_IPT_SPYNET")
        ):
            env[key] = value
    if real_init:
        paths = load_paths()
        env.update(
            MTRC_IPT_STAGE1_CHECKPOINT=str(paths.stage1_checkpoint),
            MTRC_IPT_TRCM_INIT_CHECKPOINT=str(paths.trcm_init_checkpoint),
        )
    else:
        env.update(MTRC_IPT_CHECKPOINT_ROOT=str(folder))
    effective = load_experiment_config(env)
    for key, exp in original["experiments"].items():
        for field, value in exp.items():
            if field.startswith("epochs") or (
                mode == "quick" and field.startswith(("batch_size", "patch_size"))
            ):
                continue
            if effective["experiments"][key][field] != value:
                raise RuntimeError(f"Verification altered {key}/{field}")
    (folder / "effective.json").write_text(json.dumps(effective, indent=2))
    return env


def verify(args):
    folder = args.folder.absolute() if args.folder else Path(tempfile.mkdtemp(prefix="ipt-verify-"))
    if args.folder:
        folder.mkdir(parents=True, exist_ok=False)
    print("VERIFICATION ONLY", folder, flush=True)
    env = fixtures(folder, args.real_init, args.stage3_subset, args.mode, args.experiments)
    results = folder / "results"
    cfg = load_experiment_config(env)
    assert cfg["verification_only"] and all(
        v == 2 for exp in cfg["experiments"].values() for k, v in exp.items() if k.startswith("epochs")
    )
    keys = args.experiments or [k for k in cfg["experiments"] if k not in PHASE2]
    if args.stage3_subset:
        keys = args.experiments or [
            k for k, v in cfg["experiments"].items() if v["model"] == "trcm" and k not in PHASE2
        ]
        if any(cfg["experiments"][key]["model"] != "trcm" for key in keys):
            raise ValueError("--stage3-subset requires Stage-3 experiments")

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
                exp["training_dataset"],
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
    if any(k not in PHASE2 for k in keys):
        cli("tables")
    cli("infer", "--experiment", keys[0], "--target", "Q30", "--gpu", args.gpu)
    cli("score", "--experiment", keys[0], "--target", "Q30")
    statuses = list((results / "runs").rglob("status.json"))
    assert len(statuses) == len(keys)
    for status in statuses:
        root = status.parent
        info = json.loads(status.read_text())
        assert info["state"] == info["evaluation_state"] == "completed", info
        assert info["epoch"] == 2
        exp = cfg["experiments"][info["experiment_id"]]
        actual = json.loads((root / "model.json").read_text())
        snapshot = json.loads((root / "config_snapshot.json").read_text())
        assert actual["patch_size"] == exp["patch_size"]
        assert actual["batch_size"] == exp.get("batch_size", exp.get("batch_size_stage1"))
        assert actual["variant"] == exp.get("variant", "default")
        assert all(snapshot["experiment"][k] == v for k, v in exp.items())
        if exp["model"] == "trcm":
            if args.mode == "production-smoke":
                import configparser

                formal = configparser.ConfigParser()
                formal.read(ROOT / exp["formal_config"])
                assert actual["workers"] == formal["training"].getint("nThreads")
                assert actual["persistent_workers"] == formal["training"].getboolean("persistent_workers")
                assert (actual["batch_size"], actual["patch_size"]) == (4, 224)
        else:
            assert actual["workers"] == cfg["runtime"]["workers"]
            assert actual["validation_centers"] == 1
            assert actual["validation_workers"] == cfg["runtime"]["workers"]
            assert actual["learning_rate"] == exp.get("learning_rate", exp.get("learning_rate_stage1"))
            if args.mode == "production-smoke" and exp["model"] in ("bpcnet", "wbtsn"):
                assert actual["schedule_steps"] == cfg["schedule_steps"][exp["model"]]
            assert actual["selection_metric"] == cfg["selection"][snapshot["training_dataset"]]
            if exp["model"] == "wbtsn":
                second = json.loads((root / "stage2_model.json").read_text())
                assert second["workers"] == cfg["runtime"]["workers"]
                assert second["selection_metric"] == actual["selection_metric"]
                assert second["batch_size"] == exp["batch_size_stage2"]
                assert second["stage1_sha256"] == info["sha256"][str(root / "stage1/best.pt")]
            if exp["model"] == "basicvsrpp":
                assert actual["dcn_backend"] == exp["dcn_backend"]
                assert actual["spynet_trainable"]
                if exp["spynet_pretrained"]:
                    assert actual["spynet"]["sha256"] == snapshot["init_sha256"][exp["spynet_pretrained"]]
                else:
                    assert actual["spynet"]["initialization"] == "random"
        assert {"training", "validation"} <= json.loads((root / "gpu.json").read_text()).keys()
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
        if args.mode == "production-smoke":
            assert all(int(r["global_step"]) == int(r["epoch"]) for r in history)
        if exp.get("loss") == "region_balanced_l1":
            assert (root / "diagnostics/E001.json").is_file() == exp["diagnostics"]
            assert all(
                float(r["gradient_norm"]) > 0 and float(r["loss_total"]) == float(r["train_loss"])
                for r in history
            )
        if "trcm" in info["experiment_id"]:
            before, after = [
                json.loads((root / f"parameters_{name}.json").read_text()) for name in ("start_0", "end")
            ]
            assert before["frozen_sha256"] == after["frozen_sha256"]
            assert before["res_sha256"] == after["res_sha256"]
            assert before["trainable_sha256"] != after["trainable_sha256"]
            assert "start=1 paper_l1 paper_fill" in (root / "training.log").read_text()
    summaries = list((results / "evaluation").rglob("summary.json"))
    expected = sum(
        12 if key == FULL else 1 if cfg["experiments"][key]["model"] == "trcm" else 5 for key in keys
    )
    assert len(summaries) == expected
    seen, checkpoints = {}, {}
    for file in summaries:
        data = json.loads(file.read_text())
        assert data["verification_only"] and data["images"] == 1
        key = data["experiment_id"]
        assert data["training_dataset"] == cfg["experiments"][key]["training_dataset"]
        assert data["adaptation"] == "none"
        assert data["test_dataset"] == ("general" if data["severity"] == "general" else "block_v1")
        assert data["checkpoint_sha256"] in data["checkpoint"].values()
        assert checkpoints.setdefault(key, data["checkpoint"]) == data["checkpoint"]
        seen.setdefault(key, set()).add(data["severity"])
        assert data["training_revision"] == data["evaluation_revision"] == data["inference_revision"]
        assert data["selection"] and "inference" in data["inference_gpu"]
        if args.mode == "production-smoke":
            prediction = next((file.parent / "predictions").rglob("*.png"))
            assert cv2.imread(str(prediction), 0).shape == (512, 640)
        assert Path(data["metrics"]).exists() and Path(data["pooled"]).exists()
    for key in keys:
        assert seen[key] == (
            {"Q06", "Q12", "Q18", "Q30"}
            if key == FULL
            else {"Q30"}
            if cfg["experiments"][key]["model"] == "trcm"
            else {"general", "Q06", "Q12", "Q18", "Q30"}
        )
    if FULL in keys:
        paired = [json.loads(p.read_text()) for p in summaries if FULL in p.parts]
        assert len({d["ids_sha256"] for d in paired}) == 1
        assert len({(d["output"], d["severity"]) for d in paired}) == 12
        assert all(Path(d["per_sequence"]).is_file() for d in paired)
    if len(keys) == 6 and not set(keys).intersection(PHASE2):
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
    parser.add_argument("--mode", choices=("quick", "production-smoke"), default="quick")
    parser.add_argument("--gpu", default="cuda:0")
    parser.add_argument("--experiments", nargs="+")
    verify(parser.parse_args())
