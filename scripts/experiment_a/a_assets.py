"""Pin the original Exp07 run and the validation split before any forward pass."""

import configparser
import csv
import hashlib
import json
import math
import subprocess
from dataclasses import replace
from collections import Counter
from pathlib import Path

import torch

from ipt_experiments import manifest, stage3
from ipt_experiments.settings import FULL, STAGE3_SHA256, WORKSPACE_ROOT, load_paths
from ipt_experiments.training import sha256
from models.stage3_trcm import TRCM_TRAINABLE_TOP

from a_metrics import check

CODE = "12a4f64521d31a0ffcb909996c9848c2cb12b0c0"
TRAINING = "6cf760ef74ea6fb498551193cd98500ebe61ee35"
RUN = "ipt-phase2-20261222T041033Z-6cf760e"
VAL_CONTENT = "2cacbb95f23751ada7a144d15f8dc1100079fb96bb547fadc3619fe2d6056714"
VAL_IDS = "0dd9588084f7e146dd2aea375323cb4a841e056b7dee585cf24db6951fb3914c"
BEST = "model_best_blockv1_trc.pt"
REG_COUNTS = dict(
    full=103546880,
    blind=3536142,
    interior=2749372,
    depth_2_4=1091374,
    depth_4_6=765576,
    depth_ge6=892422,
    boundary=786770,
    non_blind=100010738,
)
PACKAGE = Path(__file__).resolve().parent


def git(*args):
    return subprocess.check_output(["git", *args], cwd=WORKSPACE_ROOT, text=True).strip()


def code_identity():
    check(git("rev-parse", "HEAD") == CODE, "Expected experiment checkout " + CODE)
    check(git("branch", "--show-current") == "ipt-supplementary-experiments", "Wrong worktree")
    check(
        not git(
            "diff",
            "--name-only",
            "HEAD",
            "--",
            "common",
            "models",
            "training",
            "inference",
            "evaluation",
            "ipt_experiments",
            "stage3.cfg",
            "third_party",
            "main.py",
        ),
        "Tracked sources modified",
    )
    files = list(PACKAGE.glob("*.py"))
    return dict(head=CODE, package={p.name: sha256(p) for p in sorted(files)})


def safe(path):
    path = Path(path).resolve()
    check(
        not any(
            c.lower().startswith("test") or c.lower() in ("evaluation", "q06", "q12", "q18", "q30")
            for c in path.parts
        ),
        f"Refusing non-validation path {path}",
    )
    return path


def read(path):
    return json.loads(safe(path).read_text())


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def table(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def val_files(root):
    # Exactly the 'val' side of provenance.training_manifests. Never enumerate siblings.
    files = {}
    for key in ("val_blur", "val_sharp", "val_mask"):
        base = root / key
        check(safe(base) == base and base.is_dir(), f"Missing or redirected split {base}")
        for f in sorted(base.rglob("*")):
            check(not f.is_symlink(), f"Unverified link {f}")
            if f.is_file() and f.suffix.lower() in {".png", ".csv", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}:
                files[f.relative_to(root).as_posix()] = sha256(f)
    return files


def validation(root, expected=None):
    root = safe(root)
    files = val_files(root)
    if expected is not None:
        check(files == expected, "Validation content differs from the recorded Exp07 val_manifest")
    rows = manifest.build(root / "val_blur", root / "val_sharp", root / "val_mask", "val", 316)
    ids = manifest.ids(rows)
    check(len(set(ids)) == 316 and manifest.digest(ids) == VAL_IDS, "Wrong 316 centers or order")
    check(Counter(r["sequence"] for r in rows) == {"001": 266, "002": 50}, "Wrong validation sequences")
    return rows, dict(
        ids_sha256=VAL_IDS,
        manifest_sha256=manifest.digest(rows),
        val_sha256=manifest.digest(files),
        matches_local_copy=manifest.digest(files) == VAL_CONTENT,
        centers=316,
        split="val",
        root=str(root),
    )


def history(root):
    with safe(root / "epochs.csv").open() as f:
        rows = list(csv.DictReader(f))
    check(
        [(int(r["epoch"]), int(r["global_step"])) for r in rows] == [(i, i * 264) for i in range(1, 11)],
        "Missing or wrong Exp07 epoch history",
    )
    vals = {int(r["epoch"]): float(r["val_trc"]) for r in rows if r["val_trc"]}
    check(
        list(vals) == [1, 5, 10]
        and all(math.isfinite(v) for v in vals.values())
        and min(vals, key=vals.get) == 1,
        "Exp07 history does not identify E1",
    )
    return vals


def checkpoint(path, digest, epoch, history_trc):
    path = safe(path)
    check(path.is_file() and sha256(path) == digest, f"Checkpoint SHA256 mismatch or missing file {path}")
    state = torch.load(path, weights_only=True, map_location="cpu")
    check(state.get("model_D_state_dict") and state.get("model_R_state_dict"), "Incomplete model")
    actual = state["epoch"] + 1
    if epoch == 0:
        check(
            digest == STAGE3_SHA256 and actual == 10 and state["global_step"] == 2640,
            "Wrong historical recipe_E10 initialization",
        )
    else:
        check(
            actual == epoch
            and state.get("variant") == "full"
            and state["global_step"] == epoch * 264
            and state.get("optimizer_R_state_dict", {}).get("state"),
            f"Wrong variant/epoch/step for {path}",
        )
        check(
            state["best_blockv1_trc_epoch"] == 0 and state["best_blockv1_trc"] == history_trc[1],
            f"Invalid selection history for {path}",
        )
    return dict(
        path=str(path),
        sha256=digest,
        epoch=epoch,
        internal_epoch=state["epoch"],
        source_epoch=actual,
        source_step=state["global_step"],
        d_tensors=len(state["model_D_state_dict"]),
        r_tensors=len(state["model_R_state_dict"]),
    )


def inventory(root, e5, proof):
    root = safe(root)
    snap = read(root / "config_snapshot.json")
    check(
        snap["experiment_id"] == FULL
        and snap["run_id"] == RUN
        and not snap["verification_only"]
        and snap["training_dataset"] == "block_v1"
        and snap["training_revision"]["head"] == TRAINING
        and snap["experiment"]["variant"] == "full"
        and snap["selection_metric"] == "blockv1_trc",
        "Expected the original completed Exp07 full run",
    )
    files = read(root / "val_manifest.json")
    check(manifest.digest(files) == snap["data_manifests"]["val"], "Changed recorded validation manifest")
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(safe(root / "inference.cfg"))
    sec = cfg["training"]
    check(
        sec["ipt_experiment_id"] == FULL
        and sec["ablation_mode"] == "full"
        and not sec.getboolean("allow_restoration_partial_load", False)
        and cfg["inference"]["precision_mode"] == "original_fp32",
        "Invalid formal config",
    )
    s1 = Path(sec["stage1_pretrained_checkpoint"])
    h0 = Path(sec["resume_from"])
    check(s1.is_absolute() and h0.is_absolute(), "Expected absolute training paths")
    expected = snap["init_sha256"]
    check(
        expected[str(h0)] == STAGE3_SHA256 and sha256(safe(s1)) == expected[str(s1)],
        "Wrong Stage-1/H0 identity",
    )
    for rel in ("model_stage2/latest.pt", "model_stage2/" + BEST, "stage3_hashes.json"):
        safe(root / rel)
    stage3.check_files(root)
    hashes = read(root / "stage3_hashes.json")
    saved = root / "model_stage2"
    vals = history(root)
    entries = {
        "H0": checkpoint(h0, STAGE3_SHA256, 0, vals),
        "E1": checkpoint(saved / BEST, hashes[BEST], 1, vals),
    }
    extra = sorted(str(x) for x in saved.glob("*.pt") if x.name not in {BEST, "latest.pt"})
    note = dict(
        included=False, other_checkpoints=extra, reason="未提供独立可信的 E5 权重及摘要，仅保留旧验证日志。"
    )
    if e5 or proof:
        check(e5 and proof, "E5 requires both an independent file and a pre-existing SHA256 record")
        e5, proof = safe(e5), safe(proof)
        check(e5.suffix == ".pt" and proof.is_file(), "Invalid E5 file or proof")
        matches = [
            r[0]
            for line in proof.read_text().splitlines()
            if len(r := line.split(maxsplit=1)) == 2
            and (r[1].lstrip("*") in (e5.name, str(e5)) or (proof.parent / r[1].lstrip("*")).resolve() == e5)
        ]
        check(len(matches) == 1, "Need exactly one E5 digest in original sha256sum manifest")
        entries["E5"] = checkpoint(e5, matches[0], 5, vals)
        note = dict(included=True, proof=str(proof), proof_sha256=sha256(proof))
    entries["E10"] = checkpoint(saved / "latest.pt", hashes["latest.pt"], 10, vals)
    check(len(set(e["sha256"] for e in entries.values())) == len(entries), "Duplicate checkpoint identity")
    initial = read(root / "parameters_start_0.json")
    end = read(root / "parameters_end.json")
    frozen = {k: initial[k] for k in ("res_sha256", "frozen_sha256")}
    check(frozen.items() <= end.items(), "Exp07 frozen parameters changed")
    archive = {}
    evidence = [
        "config_snapshot.json",
        "stage3_hashes.json",
        "inference.cfg",
        "epochs.csv",
        "val_manifest.json",
        "parameters_start_0.json",
        "parameters_end.json",
    ]
    for epoch, score in vals.items():
        name = f"bv1_val_e{epoch:04d}.json"
        if (root / name).exists():
            a = read(root / name)
            check(a["val_trc"] == score, "Historical val_trc differs from epochs.csv")
            evidence.append(name)
            archive[f"E{epoch}"] = dict(val_trc=score, regions=a["regions"])
    return (
        cfg,
        snap,
        files,
        dict(
            checkpoints=entries,
            stage1=dict(path=str(safe(s1)), sha256=expected[str(s1)]),
            source_dir=str(root),
            run_id=RUN,
            training_head=TRAINING,
            frozen=frozen,
            e5=note,
            history_trc={f"E{k}": v for k, v in vals.items()},
            historical_validation=archive,
            evidence_sha256={name: sha256(root / name) for name in evidence},
        ),
    )


def locate(results):
    paths = load_paths("server").bind("block_v1", RUN)
    return replace(paths, results_root=safe(results)).run(dict(phase2_id=FULL, model="trcm", variant="full"))


def frozen_hash(model):
    h = hashlib.sha256()
    for n, p in model.named_parameters():
        branch, group, *_ = n.split(".")
        if branch == "restoration_network" and group in TRCM_TRAINABLE_TOP:
            continue
        h.update(n.encode())
        h.update(p.detach().cpu().numpy().tobytes())
    return dict(res_sha256=stage3.res_hash(model), frozen_sha256=h.hexdigest())


def load_checked(file, entry, device, frozen):
    from inference.mtrc_inference import load_formal_model

    if device.type == "cpu":
        # Trainer.__init__ calls .cuda() unconditionally. Preflight must work on a busy server.
        from models.mtrc_net import build_from_cfg_blockv1

        check(sha256(Path(entry["path"])) == entry["sha256"], "Changed weights before CPU load")
        cfg, model = build_from_cfg_blockv1(str(file), verbose=False)
        model.eval()
    else:
        cfg, model = load_formal_model(
            str(file), entry["path"], expect_sha=entry["sha256"], device=str(device)
        )
    check(Path(cfg.save_dir).resolve() == file.parent / "model_runtime", "Unexpected save directory")
    check(all(p.device == device for p in model.parameters()), "Wrong model device")
    stage3.verify(model, cfg, "full")
    check(
        not model.training and cfg.detect_mode == "detect" and model.mtrc_detect_threshold == 0.5,
        "Invalid evaluation mode",
    )
    state = torch.load(entry["path"], map_location="cpu", weights_only=True)
    for kind, module in (("D", model.degradation_learning_network), ("R", model.restoration_network)):
        actual = module.state_dict()
        original = state[f"model_{kind}_state_dict"]
        for old in ("FRMA_blocks", "FMAR_blocks"):
            if any(k.startswith(old) for k in original):
                original = {k.replace(old, "MMAR_blocks", 1): v for k, v in original.items()}
        check(set(actual) == set(original), f"{kind}: missing or unexpected keys")
        if device.type == "cpu":
            module.load_state_dict(original, strict=True)
        for name, tensor in actual.items():
            src = original[name]
            check(
                src.dtype == tensor.dtype and torch.isfinite(src).all() and torch.equal(tensor.cpu(), src),
                f"Loaded tensor mismatch {kind}/{name}",
            )
    check(frozen_hash(model) == frozen, "Different Res or frozen parameters after load")
    return cfg, model
