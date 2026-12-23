"""Opt-in Block-v1 adaptations and model-only imports from pinned General runs."""

import csv
import hashlib
import math
import json
from dataclasses import replace
from pathlib import Path

import torch

from .settings import PACKAGE_ROOT, load_experiment_config, load_toml

MATRIX = load_toml(PACKAGE_ROOT / "config/phase3.toml")
BPC, WB, EDVR, BASIC = MATRIX
ORDER = (BASIC, EDVR, BPC, WB)
METRIC = "val_blind_psnr"
ARCH = (
    "model",
    "variant",
    "num_features",
    "deformable_groups",
    "num_blocks",
    "num_extract_blocks",
    "num_reconstruct_blocks",
    "dcn_backend",
    "generator_base_channels",
    "generator_residual_blocks",
    "lambda_l1_residual",
    "lambda_l1_final",
    "lambda_adversarial",
    "discriminator_updates",
    "loss",
    "lambda_normal",
)


def register(config):
    entries = config["experiments"]
    if set(MATRIX).intersection(entries) or not all(
        m["source_experiment"] in entries for m in MATRIX.values()
    ):
        raise ValueError("Phase 3 requires the calibrated Phase 2 configuration, without duplicate IDs")
    smoke = config.get("phase3_smoke")
    if bool(config.get("verification_only")) != bool(smoke) or (
        smoke and config.get("verification_mode") != "production-smoke"
    ):
        raise ValueError("Use the isolated Phase 3 smoke command")
    if not config["runtime"]["resume"]:
        raise ValueError("Phase 3 requires runtime.resume=true")
    for key, spec in MATRIX.items():
        source = entries[spec["source_experiment"]]
        exp = dict(source, **spec)
        exp.pop("phase2_id", None)
        exp.pop("inherits", None)
        if source["model"] != {BPC: "bpcnet", WB: "wbtsn", EDVR: "edvr", BASIC: "basicvsrpp"}[key]:
            raise ValueError("Unexpected source model")
        if key == BASIC:
            if (exp["dcn_backend"], exp.get("loss"), exp.get("lambda_normal")) != (
                "torchvision",
                "region_balanced_l1",
                1.0,
            ):
                raise ValueError("Exp14 requires the calibrated Exp09 architecture and loss")
            # The complete model state contains the trained SPyNet, including its buffers.
            exp["spynet_pretrained"] = None
        if key == EDVR and exp.get("loss"):
            raise ValueError("Exp13 requires the original Exp03 loss")
        if key in (BASIC, EDVR) and exp["variant"] != "standard":
            raise ValueError("Phase 3 requires standard capacity")
        exp.update(
            phase3_id=key,
            name=f"{key[:5].title()} {spec['method']} Block-v1",
            enabled=True,
            training_dataset="block_v1",
            adaptation="block_v1_finetune",
            selection_metric=METRIC,
            selection_mode="max",
            early_stopping=dict(config["early_stopping"], monitor=METRIC, mode="max", fixed_budget=True),
        )
        for suffix in ("_stage1", "_stage2") if key == WB else ("",):
            budget = 2 if smoke else spec["epochs" + suffix]
            exp["epochs" + suffix] = exp["min_epochs" + suffix] = budget
        if smoke and smoke.get("fixture_weights"):
            exp["source_run"] = "fixture-general"
            exp["hashes"] = smoke["hashes"][key]
            exp.pop("source_epoch", None)
            exp.pop("source_blind_psnr", None)
        exp["finetune"] = dict(from_general_run=exp["source_run"], source_experiment=exp["source_experiment"])
        entries[key] = exp


def source_dir(paths, exp, config):
    source = config["experiments"][exp["source_experiment"]]
    general = paths.bind("general", exp["source_run"])
    if config.get("verification_only"):
        smoke = config["phase3_smoke"]
        folder = Path(smoke["folder"]).resolve()
        if (
            paths.results_root.resolve() != folder / "results"
            or paths.block_v1_root.resolve() != folder / "block"
        ):
            raise ValueError("Smoke data and results must stay isolated")
        origin = Path(smoke["source_root"]).resolve()
        if smoke.get("fixture_weights") and origin != folder / "fixtures":
            raise ValueError("Test checkpoints must be isolated")
        general = replace(general, results_root=origin)
    return general.run(source)


def files(exp):
    root = Path(exp["init_dir"])
    if exp["model"] == "wbtsn":
        return [root / "stage1/best.pt", root / "stage2/best.pt"]
    return [root / "best.pt"]


def read(path):
    return json.loads(path.read_text())


def checked_source(exp, index):
    from .training import sha256, _load_checkpoint

    path = files(exp)[index]
    if sha256(path) != exp["hashes"][index]:
        raise ValueError(f"General best SHA256 mismatch: {path}")
    # Only deserialize verified local checkpoints. Historical files include NumPy RNG state.
    return _load_checkpoint(path, torch.device("cpu"))


def verify_source(exp):
    from .training import sha256

    root = Path(exp["init_dir"])
    snapshot = root / "config_snapshot.json"
    original = read(snapshot)
    status = read(root / "status.json")
    fixture = bool(load_experiment_config().get("phase3_smoke", {}).get("fixture_weights"))
    source = original["experiment"]
    if (
        original["experiment_id"] != exp["source_experiment"]
        or original["run_id"] != exp["source_run"]
        or original["training_dataset"] != "general"
        or original.get("adaptation", "none") != "none"
        or original["verification_only"] != fixture
        or status["state"] != "completed"
        or source.get("selection_metric") != METRIC
        or any(source.get(k) != exp.get(k) for k in ARCH)
    ):
        raise ValueError(f"Incompatible General experiment: {root}")
    records = []
    for index, path in enumerate(files(exp)):
        state = checked_source(exp, index)
        info = read(path.parent / "selection.json")
        chosen = info["selected"]
        if (
            state["experiment_config"] != source
            or state["config_sha256"] != sha256(snapshot)
            or info["config_sha256"] != sha256(snapshot)
            or info["metric"] != METRIC
            or chosen != info["winners"][METRIC]
            or state["selection_metric"] != METRIC
            or chosen["sha256"] != exp["hashes"][index]
            or status["sha256"][str(path)] != chosen["sha256"]
            or state["epoch"] + 1 != chosen["epoch"]
            or state["validation"][METRIC] != chosen["value"]
            or exp.get("source_epoch", chosen["epoch"]) != chosen["epoch"]
            or not math.isclose(
                exp.get("source_blind_psnr", chosen["value"]), chosen["value"], rel_tol=0, abs_tol=1e-9
            )
        ):
            raise ValueError(f"Invalid General validation winner: {path}")
        if index and (
            state["stage1_sha256"] != exp["hashes"][0]
            or not state["generator_state_dict"]
            or not state["discriminator_state_dict"]
        ):
            raise ValueError("WBTSN General Stage II does not match Stage I")
        if not index and not state["model_state_dict"]:
            raise ValueError("Empty General model")
        records.append(dict(path=str(path), **chosen))
        del state
    return dict(
        experiment_id=exp["source_experiment"],
        run_id=exp["source_run"],
        selection=records,
        config_sha256=sha256(snapshot),
        fixture_weights=fixture,
    )


def tensor_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        data = tensor.detach().cpu().contiguous()
        h.update(str((name, str(data.dtype), tuple(data.shape))).encode())
        h.update(data.numpy().tobytes())
    return h.hexdigest()


def load_state(module, state):
    expected = tensor_hash(state)
    module.load_state_dict(state, strict=True)
    if tensor_hash(module.state_dict()) != expected:
        raise ValueError("Model state differs after strict import")
    return expected


def import_weights(exp, root, model, optimizer, scheduler):
    from .training import _atomic_json

    state = checked_source(exp, 0)["model_state_dict"]
    digest = load_state(model, state)
    if optimizer.state or (scheduler is not None and scheduler.last_epoch != 0):
        raise ValueError("Fine-tuning must start with a fresh optimizer and schedule")
    audit = dict(
        model_sha256=digest,
        source_sha256=exp["hashes"][0],
        start_epoch=0,
        global_step=0,
        optimizer_entries=0,
        lr=optimizer.param_groups[0]["lr"],
        schedule_steps=scheduler.T_max if scheduler else None,
    )
    if exp["model"] == "basicvsrpp":
        prefix = "model.spynet."
        flow = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        digest = tensor_hash(model.model.spynet.state_dict())
        if not flow or tensor_hash(flow) != digest:
            raise ValueError("SPyNet differs from Exp09")
        audit.update(spynet_sha256=digest, spynet_tensors=len(flow))
    _atomic_json(root / "initialization.json", audit)


def import_gan(exp, root, generator, discriminator):
    from .training import _atomic_json

    state = checked_source(exp, 1)
    _atomic_json(
        root / "initialization.json",
        dict(
            source_sha256=exp["hashes"][1],
            start_epoch=0,
            global_step=0,
            generator_sha256=load_state(generator, state["generator_state_dict"]),
            discriminator_sha256=load_state(discriminator, state["discriminator_state_dict"]),
        ),
    )


def frozen_hash(model, expected=None):
    digest = tensor_hash(model.state_dict())
    if (
        model.training
        or any(p.requires_grad or p.grad is not None for p in model.parameters())
        or (expected and digest != expected)
    ):
        raise RuntimeError("WBTSN Stage I is no longer frozen")
    return digest


def reconcile_history(root, state, stage):
    """Recover the last CSV row if checkpoint publication preceded an interruption."""
    from .training import _append_epoch_csv

    path = root / "epochs.csv"
    rows = []
    if path.exists():
        with path.open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["stage"] == stage]
    record = state["validation"]
    epoch = state["epoch"] + 1
    if (
        record["epoch"] != epoch
        or record["stage"] != stage
        or state["global_step"] != record["optimizer_updates"]
    ):
        raise ValueError("Inconsistent stage or optimizer progress")
    if [int(r["epoch"]) for r in rows] == list(range(1, epoch)):
        _append_epoch_csv(path, record)
    elif [int(r["epoch"]) for r in rows] != list(range(1, epoch + 1)) or rows[-1] != {
        k: "" if v is None else str(v) for k, v in record.items()
    }:
        raise ValueError("Epoch history and resume state disagree")


def training_report(root, exp):
    from .selection import report, stage_policy, finished

    with (root / "epochs.csv").open() as stream:
        history = list(csv.DictReader(stream))
    phases = {}
    for stage, meta in report(root, exp)[0].items():
        rows = [r for r in history if r["stage"] == stage]
        policy = stage_policy(exp, stage)
        budget = policy["max_epochs"]
        if not finished(meta, budget, policy) or [int(r["epoch"]) for r in rows] != list(
            range(1, budget + 1)
        ):
            raise ValueError(f"Missing fixed-budget training history for {stage}")
        if any(
            int(row["optimizer_updates"]) != int(row["epoch"]) * int(row["steps_per_epoch"]) for row in rows
        ):
            raise ValueError("Optimizer updates do not match the fixed budget")
        if stage == "stage2" and (
            not rows[0]["stage1_frozen_sha256"] or len({r["stage1_frozen_sha256"] for r in rows}) != 1
        ):
            raise ValueError("Frozen Stage I changed")
        phases[stage] = dict(
            actual_epochs=len(rows),
            optimizer_updates=int(rows[-1]["optimizer_updates"]),
            discriminator_updates=int(rows[-1]["discriminator_updates"]),
            epoch_seconds=sum(float(r["epoch_seconds"]) for r in rows),
            training_seconds=sum(float(r["training_seconds"]) for r in rows),
            learning_rates=[float(r["learning_rate"]) for r in rows],
            discriminator_lr=rows[-1]["discriminator_lr"] or None,
            steps_per_second=sum(int(r["steps_per_epoch"]) for r in rows)
            / sum(float(r["training_seconds"]) for r in rows),
            selected=meta["selected"],
            stop_reason=meta["early_stopping"]["stop_reason"],
        )
    return dict(
        stages=phases,
        actual_epochs=len(history),
        total_seconds=sum(p["epoch_seconds"] for p in phases.values()),
        optimizer_updates=sum(p["optimizer_updates"] + p["discriminator_updates"] for p in phases.values()),
    )
