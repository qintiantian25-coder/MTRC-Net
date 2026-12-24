"""Exp16-AUX-Q / Exp16-AUX-V / Exp16-F independent Stage-3 runner.

All three experiments start from the shared recipe_E10 H0 checkpoint and reuse
the Exp07/Exp15 Stage-3 protocol.  Only the TRCM head/candidate-input branch
differs.  No Exp07/Exp15/Exp16-PRE results are modified.
"""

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
from . import exp15 as ex15, gpu, manifest, provenance, stage3
from .exp15_training import buffers_sha
from .settings import EXPERIMENTS_CONFIG, WORKSPACE_ROOT
from .training import _atomic_json, sha256

BASE = "geometry_only"
BEST = "model_best_blockv1_trc.pt"
STAGE3_SHA256 = ex15.STAGE3_SHA256
ARCHIVE_RUN = ex15.ARCHIVE_RUN
RESULTS = Path("/root/Qtt/MTRC-IPT-Results")
ARCHIVE = RESULTS / "runs" / ex15.FULL / "trcm/block_v1/full" / ARCHIVE_RUN
SPECS = {
    "exp16_aux_q": dict(mode="aux_q", overlay="exp16_aux_q.cfg", aux_in_ch=36),
    "exp16_aux_v": dict(mode="aux_v", overlay="exp16_aux_v.cfg", aux_in_ch=36),
    "exp16_f": dict(mode="f_decoupled", overlay="exp16_f.cfg", aux_in_ch=0),
}
AUX_MODES = ("aux_q", "aux_v")
RELIABILITY_MODES = ("predicted_soft", "aux_q", "aux_v", "f_decoupled")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def parser(path):
    return ex15.parser(path)


def render(cfg):
    return ex15.render(cfg)


def identity(model):
    return ex15.identity(model)


def identity_core(model):
    """Identity excluding the new zero-initialized aux_proj parameter."""
    digests = {True: hashlib.sha256(), False: hashlib.sha256()}
    for name, p in model.named_parameters():
        if "trc_head.aux_proj." in name:
            continue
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
        require((state.get("epoch"), state.get("global_step")) == (9, 2640), "Wrong recipe_E10")
    else:
        require(
            state.get("candidate_reliability", BASE) == mode and state.get("variant") == "full",
            "Wrong checkpoint",
        )
    allow_missing_aux = expected == STAGE3_SHA256 and mode in AUX_MODES
    for key, part in (("D", model.degradation_learning_network), ("R", model.restoration_network)):
        source = state[f"model_{key}_state_dict"]
        for old in ("FRMA_blocks", "FMAR_blocks"):
            source = {
                k.replace(old, "MMAR_blocks", 1) if k.startswith(old) else k: v for k, v in source.items()
            }
        if allow_missing_aux and key == "R":
            res = part.load_state_dict(source, strict=False)
            require(
                set(res.missing_keys) == {"trc_head.aux_proj.weight"} and not res.unexpected_keys,
                f"Unexpected H0 partial load keys: missing={res.missing_keys}, unexpected={res.unexpected_keys}",
            )
        else:
            part.load_state_dict(source, strict=True)
        for k, v in part.state_dict().items():
            if k in source:
                require(
                    v.dtype == source[k].dtype and torch.equal(v, source[k]) and torch.isfinite(v).all(),
                    f"Bad tensor {k}",
                )
            else:
                require(
                    key == "R" and k == "trc_head.aux_proj.weight" and torch.count_nonzero(v) == 0,
                    f"Unexpected missing source tensor {k}",
                )
    if mode in AUX_MODES:
        require(
            model.restoration_network.trc_head.aux_proj is not None
            and model.restoration_network.trc_head.aux_proj.bias is None
            and model.restoration_network.trc_head.aux_in_ch == 36,
            "Bad AUX head",
        )
    else:
        require(model.restoration_network.trc_head.aux_proj is None, "Unexpected AUX head")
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
    return ex15.check_frozen(root, init, model)


def split_rows(block, split, count):
    return manifest.build(*(block / f"{split}_{k}" for k in ("blur", "sharp", "mask")), split, count)


def preflight(archive=ARCHIVE):
    return ex15.preflight(archive)


def smoke_data(block, out, small):
    return ex15.smoke_data(block, out, small)


def configuration(root, block, s1, h0, proof, experiment_key, smoke=None):
    spec = SPECS[experiment_key]
    cfg = ex15.base_config(block, s1, h0, root)
    overlay = EXPERIMENTS_CONFIG.with_name(spec["overlay"])
    cfg.read(overlay)
    require(
        dict(cfg["exp16"]) == dict(
            experiment_id=experiment_key,
            candidate_reliability=spec["mode"],
            initialization="recipe_E10",
        ),
        "Unexpected Exp16 configuration",
    )
    if spec["aux_in_ch"] > 0:
        cfg["training"]["allow_restoration_partial_load"] = "True"
        cfg["training"]["restoration_partial_load_allow"] = "trc_head.aux_proj."
    else:
        require(cfg["training"].get("allow_restoration_partial_load", "False") == "False",
                "Exp16-F must use strict full checkpoint loading")
    if smoke:
        cfg["training"]["num_epochs"] = "2"
        if smoke == "local":
            cfg["training"].update(batch_size="1", patch_size="96", nthreads="0", persistent_workers="False")
    snapshot = dict(
        experiment_id=experiment_key,
        candidate_reliability=spec["mode"],
        aux_in_ch=spec["aux_in_ch"],
        run_id=root.name,
        verification_only=bool(smoke),
        smoke=smoke,
        engine=ex15.FULL,
        protocol=render(cfg),
        revision=provenance.revision(),
        cli_sha256=sha256(WORKSPACE_ROOT / "scripts/exp16_aux.py"),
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


def launch(root, cfg, physical, mode, resume=False, interrupt=False):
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
            mode,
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


def check_snapshot(root, cfg, snapshot):
    require(
        read(root / "config_snapshot.json") == snapshot
        and (root / "inference.cfg").read_text() == render(cfg),
        "Run, protocol, assets or revision changed. Choose a new run directory.",
    )


def train(root, cfg, snapshot, physical, resume=False):
    key = snapshot["experiment_id"]
    mode = snapshot["candidate_reliability"]
    if resume:
        check_snapshot(root, cfg, snapshot)
        if (root / "selected.json").exists():
            raise ValueError("Run already selected")
    else:
        _atomic_json(root / "config_snapshot.json", snapshot)
        (root / "inference.cfg").write_text(render(cfg))
    _, model = load(root / "inference.cfg", Path(cfg["training"]["resume_from"]), STAGE3_SHA256, mode)
    init = identity(model)
    if snapshot["archive"]:
        core = identity_core(model)
        require(core == snapshot["archive"]["initial"], "Core initial model differs from H0")
        if mode in AUX_MODES:
            require(
                torch.count_nonzero(model.restoration_network.trc_head.aux_proj.weight) == 0,
                "Aux projection not zero-initialized",
            )
    if snapshot["verification_only"]:
        launch(root, cfg, physical, mode, interrupt=True)
        resume = True
    if not resume or torch.load(root / "model_stage2/latest.pt", map_location="cpu", weights_only=True)[
        "epoch"
    ] + 1 != int(cfg["training"]["num_epochs"]):
        launch(root, cfg, physical, mode, resume=resume)
    return complete(root, snapshot, init)


def complete(root, snapshot, init):
    key = snapshot["experiment_id"]
    mode = snapshot["candidate_reliability"]
    smoke = snapshot["verification_only"]
    epochs = 2 if smoke else 10
    chosen = verify_selection(root, epochs, 1 if smoke else 264, mode)
    _, model = load(root / "inference.cfg", root / "model_stage2" / BEST, chosen["sha256"], mode)
    check_frozen(root, init, model)
    for e in range(1, epochs + 1):
        data = read(root / "telemetry" / f"e{e:04}.json")
        require(
            len(data["trcm_step_grad_l2"]) == (1 if smoke else 264)
            and data["buffers_sha256"] == init["buffers_sha256"],
            "Invalid telemetry",
        )
    return chosen


def verify_best_reload(root, snapshot, device):
    """Best checkpoint reload check (for production-smoke and final seal)."""
    mode = snapshot["candidate_reliability"]
    chosen = read(root / "selected.json")
    cfg_path = root / "inference.cfg"
    _, model_a = load(cfg_path, root / "model_stage2" / BEST, chosen["sha256"], mode)
    _, model_b = load(cfg_path, root / "model_stage2" / BEST, chosen["sha256"], mode)
    model_a.to(device).eval()
    model_b.to(device).eval()
    # Choose one real validation window (no synthetic random data).
    block = Path(parser(cfg_path)["training"]["dataset_path"])
    rows = manifest.build(*(block / f"val_{k}" for k in ("blur", "sharp", "mask")), "val", None)
    from .phase4_data import Frames
    x, _, _, name = Frames([rows[0]])[0]
    x = x.unsqueeze(0).to(device)
    with torch.inference_mode():
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ya = model_a(x, detect_mode="detect")["Y_final"]
            yb = model_b(x, detect_mode="detect")["Y_final"]
    require(torch.equal(ya, yb) and ya.shape == (1, 1, 512, 640) and torch.isfinite(ya).all(),
            "Best weight reload mismatch")
    return dict(image=name, best_sha256=chosen["sha256"], output_equal=True,
                output_min=float(ya.min()), output_max=float(ya.max()))


if __name__ == "__main__":
    pass
