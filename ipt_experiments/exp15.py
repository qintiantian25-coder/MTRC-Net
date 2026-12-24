"""Exp15 uses the Exp07 engine. Only the candidate weights differ."""

import configparser
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import torch

from models.mtrc_net import build_mtrc_net
from . import gpu, manifest, provenance, stage3
from .exp15_training import buffers_sha
from .settings import EXPERIMENTS_CONFIG, FULL, STAGE3_SHA256, WORKSPACE_ROOT
from .training import _atomic_json, sha256

EXPERIMENT = "exp15_reliability_trcm"
OVERLAY = EXPERIMENTS_CONFIG.with_name("exp15.cfg")
ARCHIVE_RUN = "ipt-phase2-20261222T041033Z-6cf760e"
BEST = "model_best_blockv1_trc.pt"
SOFT = "predicted_soft"
BASE = "geometry_only"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def parser(path):
    cfg = configparser.ConfigParser(interpolation=None)
    with path.open() as f:
        cfg.read_file(f)
    return cfg


def render(cfg):
    out = io.StringIO()
    cfg.write(out)
    return out.getvalue()


def base_config(block, s1, h0, root):
    cfg = parser(WORKSPACE_ROOT / "stage3.cfg")
    cfg["training"].update(
        dataset_path=str(block),
        save_dir=str(root),
        stage1_pretrained_checkpoint=str(s1),
        stage1_pretrained_dir=str(s1.parent),
        resume_from=str(h0),
        trcm_sampling_mode="dense",
        trcm_explicit_differences="True",
        ipt_experiment_id=FULL,
        ablation_mode="full",
        lr=str(5e-5),
    )
    for section in ("inference", "evaluation"):
        cfg[section]["checkpoint"] = str(root / "model_stage2" / BEST)
        cfg[section]["precision_mode"] = "original_fp32"
    return cfg


def identity(model):
    digests = {True: hashlib.sha256(), False: hashlib.sha256()}
    for name, p in model.named_parameters():
        digest = digests[p.requires_grad]
        digest.update(name.encode())
        digest.update(p.detach().cpu().numpy().tobytes())
    return dict(
        frozen_sha256=digests[False].hexdigest(),
        trainable_sha256=digests[True].hexdigest(),
        res_sha256=stage3.res_hash(model),
        buffers_sha256=buffers_sha(model),
    )


def load(cfg_path, weights, expected, mode):
    require(sha256(weights) == expected, f"Changed weights {weights}")
    cfg, model = build_mtrc_net(str(cfg_path), verbose=False)
    stage3.verify(model, cfg, "full")
    require(
        model.restoration_network.candidate_reliability == mode
        and cfg.detect_mode == "detect"
        and model.mtrc_detect_threshold == 0.5,
        "Wrong mode",
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if expected == STAGE3_SHA256:
        require((state["epoch"], state["global_step"]) == (9, 2640), "Wrong recipe_E10")
    else:
        require(
            state.get("candidate_reliability", BASE) == mode and state["variant"] == "full",
            "Wrong checkpoint",
        )
    for key, part in (("D", model.degradation_learning_network), ("R", model.restoration_network)):
        source = state[f"model_{key}_state_dict"]
        for old in ("FRMA_blocks", "FMAR_blocks"):
            source = {
                k.replace(old, "MMAR_blocks", 1) if k.startswith(old) else k: v for k, v in source.items()
            }
        part.load_state_dict(source, strict=True)
        for k, v in part.state_dict().items():
            require(
                v.dtype == source[k].dtype and torch.equal(v, source[k]) and torch.isfinite(v).all(),
                f"Bad tensor {k}",
            )
    return cfg, model.eval()


def verify_selection(root, epochs, steps, mode, partial=False):
    stage3.check_files(root)
    with (root / "epochs.csv").open() as f:
        history = list(csv.DictReader(f))
    require(
        [(int(r["epoch"]), int(r["global_step"])) for r in history]
        == [(i, i * steps) for i in range(1, epochs + 1)],
        "Incomplete epoch history",
    )
    scores = {int(r["epoch"]): float(r["val_trc"]) for r in history if r["val_trc"]}
    require(
        list(scores)
        == [e for e in range(1, epochs + 1) if e == 1 or (not partial and e == epochs) or e % 5 == 0]
        and all(math.isfinite(v) for v in scores.values()),
        "Invalid validation history",
    )
    chosen = min(scores, key=scores.get)
    for name, e in ((BEST, chosen), ("latest.pt", epochs)):
        state = torch.load(root / "model_stage2" / name, weights_only=True, map_location="cpu")
        require(
            state.get("candidate_reliability", BASE) == mode
            and state["variant"] == "full"
            and state["epoch"] + 1 == e
            and state["global_step"] == e * steps
            and state["best_blockv1_trc_epoch"] + 1 == chosen
            and state["best_blockv1_trc"] == scores[chosen]
            and state["optimizer_R_state_dict"]["state"]
            and state["scheduler_R_state_dict"],
            f"Invalid selection or resume state {name}",
        )
    return dict(epoch=chosen, val_L_TRC=scores[chosen], sha256=read(root / "stage3_hashes.json")[BEST])


def check_frozen(root, init, model):
    actual = identity(model)
    start = read(root / "parameters_start_0.json")
    end = read(root / "parameters_end.json")
    require(start["trainable_sha256"] == init["trainable_sha256"], "Different initial TRCM")
    for key in ("frozen_sha256", "res_sha256"):
        require(start[key] == end[key] == actual[key] == init[key], f"Different frozen weights {key}")
    require(init["buffers_sha256"] == actual["buffers_sha256"], "Changed buffers")


def split_rows(block, split, count):
    return manifest.build(*(block / f"{split}_{k}" for k in ("blur", "sharp", "mask")), split, count)


def preflight(archive):
    snap = read(archive / "config_snapshot.json")
    require(
        snap["experiment_id"] == FULL
        and snap["run_id"] == ARCHIVE_RUN
        and not snap["verification_only"]
        and snap["training_dataset"] == "block_v1"
        and snap["selection_metric"] == "blockv1_trc"
        and snap["training_revision"]["head"] == "6cf760ef74ea6fb498551193cd98500ebe61ee35",
        "Expected original Exp07 run",
    )
    selected = verify_selection(archive, 10, 264, BASE)
    require(
        snap["training_revision"]["submodules"] == provenance.revision()["submodules"],
        "Submodule pins differ from Exp07",
    )
    require(selected["epoch"] == 1, "Unexpected archived Exp07 selection")
    cfg_path = archive / "inference.cfg"
    cfg = parser(cfg_path)
    block, s1, h0 = (
        Path(cfg["training"][k]) for k in ("dataset_path", "stage1_pretrained_checkpoint", "resume_from")
    )
    require(all(p.is_absolute() for p in (block, s1, h0)), "Expected absolute paths")
    compare_configs(cfg, base_config(block, s1, h0, archive))
    require(
        sha256(h0) == snap["init_sha256"][str(h0)] == STAGE3_SHA256
        and sha256(s1) == snap["init_sha256"][str(s1)],
        "Wrong initial weights",
    )
    require(
        [v for k, v in snap["init_sha256"].items() if Path(k).name == "stage3.cfg"]
        == [sha256(WORKSPACE_ROOT / "stage3.cfg")],
        "Different Stage-3 recipe",
    )
    files = provenance.training_manifests(block)
    for split, count in (("train", 1057), ("val", 316)):
        require(
            manifest.digest(files[split]) == snap["data_manifests"][split]
            and files[split] == read(archive / f"{split}_manifest.json"),
            f"Changed {split}",
        )
        rows = split_rows(block, split, count)
        require(
            all(cv2.imread(row["gt_path"], 0).shape == (512, 640) for row in rows), "Wrong frame dimensions"
        )
    _, initial = load(cfg_path, h0, STAGE3_SHA256, BASE)
    init = identity(initial)
    _, model = load(cfg_path, archive / "model_stage2" / BEST, selected["sha256"], BASE)
    check_frozen(archive, init, model)
    proof = dict(
        exp07=str(archive),
        snapshot_sha256=sha256(archive / "config_snapshot.json"),
        hashes=read(archive / "stage3_hashes.json"),
        selection=selected,
        initial=init,
        data_manifests=snap["data_manifests"],
        init_sha256=snap["init_sha256"],
    )
    return block, s1, h0, proof


def compare_configs(actual, expected):
    for section in ("training", "experiment", "network", "validation", "fusion", "loss", "semantic_stage2"):
        for k in set(expected[section]) | set(actual[section]):
            a, b = actual[section][k], expected[section][k]
            if a != b:
                require(k == "lr" and float(a) == float(b), f"Protocol mismatch {section}.{k}")
    require(
        "exp15" not in actual and actual["inference"]["precision_mode"] == "original_fp32", "Wrong Exp07 mode"
    )


def smoke_data(block, out, small):
    # Real training and validation windows only. The four test labels in smoke
    # later exercise report routing on this same validation fixture.
    for split, n in (("train", 5 if small else 8), ("val", 5)):
        frames = sorted((block / f"{split}_blur" / "001").glob("*.png"), key=lambda p: int(p.stem))[:n]
        require(len(frames) == n, "Missing smoke frames")
        for kind in ("blur", "sharp", "mask"):
            folder = out / f"{split}_{kind}" / "001"
            folder.mkdir(parents=True)
            orig = block / f"{split}_{kind}" / "001"
            if kind != "mask":
                for p in frames:
                    img = cv2.imread(str(orig / p.name), 0)
                    if small:
                        img = img[304:400, 96:192]
                    require(cv2.imwrite(str(folder / p.name), img), "Fixture write failed")
                continue
            for name in ("blind_pixel_coords.csv", "flash_pixel_coords.csv"):
                if not (orig / name).exists():
                    require(name.startswith("flash"), "No real blind mask")
                    continue
                with (orig / name).open(encoding="utf-8-sig") as src, (folder / name).open("w") as dest:
                    rows = csv.DictReader(src)
                    writer = csv.DictWriter(dest, fieldnames=rows.fieldnames)
                    writer.writeheader()
                    for row in rows:
                        if "frame_name" in row and row["frame_name"] not in {p.name for p in frames}:
                            continue
                        if small:
                            row["x"], row["y"] = int(row["x"]) - 96, int(row["y"]) - 304
                        if not small or (0 <= row["x"] < 96 and 0 <= row["y"] < 96):
                            writer.writerow(row)


def configuration(root, block, s1, h0, proof, smoke=None):
    cfg = base_config(block, s1, h0, root)
    cfg.read(OVERLAY)
    require(
        dict(cfg["exp15"])
        == dict(experiment_id=EXPERIMENT, candidate_reliability=SOFT, initialization="recipe_E10"),
        "Unexpected Exp15 configuration",
    )
    if smoke:
        cfg["training"]["num_epochs"] = "2"
        if smoke == "local":
            cfg["training"].update(batch_size="1", patch_size="96", nthreads="0", persistent_workers="False")
    snapshot = dict(
        experiment_id=EXPERIMENT,
        run_id=root.name,
        verification_only=bool(smoke),
        smoke=smoke,
        engine=FULL,
        protocol=render(cfg),
        revision=provenance.revision(),
        cli_sha256=sha256(WORKSPACE_ROOT / "scripts/exp15.py"),
        archive=proof,
        init_sha256={str(s1): sha256(s1), str(h0): sha256(h0)},
    )
    require(snapshot["init_sha256"][str(h0)] == STAGE3_SHA256, "Wrong H0 SHA256")
    if proof:
        require(
            all(proof["init_sha256"][k] == v for k, v in snapshot["init_sha256"].items()),
            "Changed initialization",
        )
    return cfg, snapshot


def launch(root, cfg, physical, resume=False, interrupt=False):
    dev = gpu.devices()[physical]
    if resume:
        stage3.check_files(root)
        last = root / "model_stage2" / "latest.pt"
        state = torch.load(last, map_location="cpu", weights_only=True)
        n = state["epoch"] + 1
        require(n < int(cfg["training"]["num_epochs"]), "Run already complete")
        verify_selection(
            root,
            n,
            1 if read(root / "config_snapshot.json")["verification_only"] else 264,
            SOFT,
            partial=True,
        )
        cfg["training"].update(resume_from=str(last), resume_mode="resume")
        del state
    path = root / "training.cfg"
    path.write_text(render(cfg))
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=dev["uuid"],
        MTRC_IPT_PHYSICAL_GPU=str(physical),
        MKL_THREADING_LAYER="GNU",
        PYTHONPATH=str(WORKSPACE_ROOT),
    )
    for key in ("MTRC_IPT_CONFIG", "MTRC_IPT_TEST_INTERRUPT"):
        env.pop(key, None)
    if interrupt:
        require(read(root / "config_snapshot.json")["verification_only"], "Smoke only")
        test_cfg = root / "bounded.toml"
        test_cfg.write_text("verification_only = true\n" + EXPERIMENTS_CONFIG.read_text())
        env.update(MTRC_IPT_CONFIG=str(test_cfg), MTRC_IPT_TEST_INTERRUPT="training")
    log = root / "training.log"
    with log.open("a") as stream:
        code = subprocess.run(
            [sys.executable, "-u", "main.py", "--train", "--config_path", str(path)],
            env=env,
            cwd=WORKSPACE_ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
        ).returncode
    if interrupt:
        require(
            code and "Bounded verification interrupt after training checkpoint" in log.read_text(),
            f"Missing controlled stop, see {log}",
        )
    else:
        require(code == 0, f"Stage-3 exited {code}, see {log}")


def train(root, cfg, snapshot, physical, resume=False):
    if resume:
        check_snapshot(root, cfg, snapshot)
        if (root / "selected.json").exists():
            raise ValueError("Run already selected")
    else:
        _atomic_json(root / "config_snapshot.json", snapshot)
        (root / "inference.cfg").write_text(render(cfg))
    _, model = load(root / "inference.cfg", Path(cfg["training"]["resume_from"]), STAGE3_SHA256, SOFT)
    init = identity(model)
    if snapshot["archive"]:
        require(init == snapshot["archive"]["initial"], "Wrong initial model")
    if snapshot["verification_only"]:
        launch(root, cfg, physical, interrupt=True)
        resume = True
    # An interruption immediately after E10 may leave only the selection
    # receipt missing. Validate and seal this state without extra updates.
    if not resume or torch.load(root / "model_stage2/latest.pt", map_location="cpu", weights_only=True)[
        "epoch"
    ] + 1 != int(cfg["training"]["num_epochs"]):
        launch(root, cfg, physical, resume=resume)
    return complete(root, snapshot, init)


def check_snapshot(root, cfg, snapshot):
    require(
        read(root / "config_snapshot.json") == snapshot
        and (root / "inference.cfg").read_text() == render(cfg),
        "Run, protocol, assets or revision changed. Choose a new run directory.",
    )


def complete(root, snapshot, init):
    smoke = snapshot["verification_only"]
    epochs = 2 if smoke else 10
    chosen = verify_selection(root, epochs, 1 if smoke else 264, SOFT)
    _, model = load(root / "inference.cfg", root / "model_stage2" / BEST, chosen["sha256"], SOFT)
    check_frozen(root, init, model)
    for e in range(1, epochs + 1):
        data = read(root / "telemetry" / f"e{e:04}.json")
        require(
            len(data["trcm_step_grad_l2"]) == (1 if smoke else 264)
            and data["buffers_sha256"] == init["buffers_sha256"],
            "Invalid telemetry",
        )
    return chosen
