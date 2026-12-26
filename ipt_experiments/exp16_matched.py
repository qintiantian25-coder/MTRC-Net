"""Four strictly matched Block-v1 controls for the final AUX-Q mechanism.

All arms start from the same Block H0 (stage3_init.pt), share the EXP16-AUX-Q
architecture, frozen branches, optimizer, grouped gradient clipping, budget,
validation protocol and strict-min validation-loss selection.  Each arm flips
exactly one mechanism flag:

  exp16_learned_direct                  reconstruction_mode=direct (sigmoid)
  exp16_point_sampling_1x1              trcm_sampling_mode=point_sampling
  exp16_without_explicit_differences    trcm_explicit_differences=False
  exp16_zero_flow_sampling              trcm_zero_motion_flow=True

No final AUX-Q run, weight, config or sealed result is modified.
"""

import configparser
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch

from ipt_experiments import exp15 as ex15, exp16_aux as e16, gpu, manifest, provenance, stage3
from ipt_experiments.exp15_training import buffers_sha
from ipt_experiments.settings import EXPERIMENTS_CONFIG, WORKSPACE_ROOT
from ipt_experiments.training import _atomic_json, sha256

BASE = "geometry_only"
BEST = "model_best_blockv1_trc.pt"
STAGE3_SHA256 = e16.STAGE3_SHA256
ARCHIVE_RUN = e16.ARCHIVE_RUN
RESULTS = e16.RESULTS
ARCHIVE = e16.ARCHIVE
BLOCK_FROZEN_SHA256 = "17d062d2327ad65b9967d1587fbab7a387276a9c5d0d48f9dbd3284244e3f977"
BLOCK_RES_SHA256 = "d2cd64845f24687196cefed7debd5db7510123aeb388e88d5dd133c492f19dd8"
BLOCK_BUFFERS_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
HEAD_PARAMS = 35905
AUX_PROJ_PARAMS = 10368
TOTAL_PARAMS = 9958678
TRAINABLE_PARAMS = 3546187

SPECS = {
    "exp16_learned_direct": dict(
        overlay="exp16_learned_direct.cfg",
        reconstruction_mode="direct",
        sampling_mode="dense",
        explicit_differences=True,
        zero_motion_flow=False,
        loss_name="val_L_direct",
    ),
    "exp16_point_sampling_1x1": dict(
        overlay="exp16_point_sampling_1x1.cfg",
        reconstruction_mode="residual",
        sampling_mode="point_sampling",
        explicit_differences=True,
        zero_motion_flow=False,
        loss_name="val_L_TRC",
    ),
    "exp16_without_explicit_differences": dict(
        overlay="exp16_without_explicit_differences.cfg",
        reconstruction_mode="residual",
        sampling_mode="dense",
        explicit_differences=False,
        zero_motion_flow=False,
        loss_name="val_L_TRC",
    ),
    "exp16_zero_flow_sampling": dict(
        overlay="exp16_zero_flow_sampling.cfg",
        reconstruction_mode="residual",
        sampling_mode="dense",
        explicit_differences=True,
        zero_motion_flow=True,
        loss_name="val_L_TRC",
    ),
}
ARMS = tuple(SPECS)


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
    return e16.identity_core(model)


def precision_state():
    return dict(
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
    )


def check_model_flags(model, arm):
    spec = SPECS[arm]
    rn = model.restoration_network
    trcm = rn.trcm_module
    head = rn.trc_head
    require(rn.candidate_reliability == "aux_q", f"Wrong reliability mode for {arm}")
    require(trcm.sampling_mode == spec["sampling_mode"], f"Wrong sampling mode for {arm}")
    require(trcm.explicit_differences == spec["explicit_differences"],
            f"Wrong explicit_differences for {arm}")
    require(getattr(trcm, "reconstruction_mode", "residual") == spec["reconstruction_mode"],
            f"Wrong reconstruction_mode for {arm}")
    require(getattr(head, "reconstruction_mode", "residual") == spec["reconstruction_mode"],
            f"Wrong head reconstruction mode for {arm}")
    require(bool(getattr(rn, "trcm_zero_motion_flow", False)) == spec["zero_motion_flow"],
            f"Wrong zero-flow flag for {arm}")
    require(head.aux_proj is not None and head.aux_proj.bias is None,
            "aux_proj must exist and be bias-free")
    require(head.aux_in_ch == 36 and head.net[0].bias is not None,
            "Head bias/channel configuration mismatch")
    require(sum(p.numel() for p in head.parameters()) == HEAD_PARAMS, "Bad head parameter count")
    require(sum(p.numel() for p in head.aux_proj.parameters()) == AUX_PROJ_PARAMS,
            "Bad aux_proj parameter count")
    require(sum(p.numel() for p in model.parameters()) == TOTAL_PARAMS, "Bad total parameter count")
    require(sum(p.numel() for p in model.parameters() if p.requires_grad) == TRAINABLE_PARAMS,
            "Bad trainable parameter count")


def load(cfg_path, weights, expected, arm):
    require(arm in SPECS, f"Unknown arm {arm}")
    spec = SPECS[arm]
    # Delegate H0/checkpoint loading to the proven Exp16-AUX loader.
    cfg, model = e16.load(cfg_path, weights, expected, "aux_q")
    require(getattr(cfg, "matched_control", "") == arm, f"Config matched_control mismatch for {arm}")
    require(cfg.reconstruction_mode == spec["reconstruction_mode"], f"Config reconstruction mismatch {arm}")
    require(cfg.trcm_sampling_mode == spec["sampling_mode"], f"Config sampling mismatch {arm}")
    require(cfg.trcm_explicit_differences == spec["explicit_differences"],
            f"Config explicit_differences mismatch {arm}")
    require(bool(cfg.trcm_zero_motion_flow) == spec["zero_motion_flow"],
            f"Config zero-flow mismatch {arm}")
    check_model_flags(model, arm)
    ident = identity(model)
    require(ident["frozen_sha256"] == BLOCK_FROZEN_SHA256, "Block H0 frozen hash mismatch")
    require(ident["res_sha256"] == BLOCK_RES_SHA256, "Block H0 Res hash mismatch")
    require(ident["buffers_sha256"] == BLOCK_BUFFERS_SHA256, "Block H0 buffers mismatch")
    return cfg, model


def verify_selection(root, epochs, steps, arm, partial=False):
    base = e16.verify_selection(root, epochs, steps, "aux_q", partial=partial)
    snap = read(root / "config_snapshot.json")
    require(snap["experiment_id"] == arm and snap["loss_name"] == SPECS[arm]["loss_name"],
            "Selection arm or loss name mismatch")
    # Re-check every epoch CSV has the expected selection-loss label and finite values.
    with (root / "epochs.csv").open() as f:
        history = list(csv.DictReader(f))
    require(history, "Empty epoch history")
    for row in history:
        require(row.get("val_loss_name") == SPECS[arm]["loss_name"], "Loss-name column mismatch")
    return dict(
        epoch=base["epoch"],
        val_L_TRC=base["val_L_TRC"],
        val_loss=base["val_L_TRC"],
        loss_name=SPECS[arm]["loss_name"],
        sha256=base["sha256"],
        arm=arm,
    )


def configuration(root, block, s1, h0, proof, arm, smoke=None):
    require(arm in SPECS, f"Unknown arm {arm}")
    spec = SPECS[arm]
    cfg = ex15.base_config(block, s1, h0, root)
    overlay = EXPERIMENTS_CONFIG.with_name(spec["overlay"])
    cfg.read(overlay)
    require(
        dict(cfg["exp16"]) == dict(
            experiment_id=arm,
            candidate_reliability="aux_q",
            initialization="recipe_E10",
            matched_control=arm,
        ),
        "Unexpected matched-control overlay",
    )
    require(
        cfg.get("training", "reconstruction_mode", fallback="residual").strip().lower()
        == spec["reconstruction_mode"],
        "Overlay reconstruction_mode mismatch",
    )
    require(
        cfg.get("training", "trcm_sampling_mode", fallback="dense").strip().lower()
        == spec["sampling_mode"],
        "Overlay sampling mode mismatch",
    )
    require(
        cfg.getboolean("training", "trcm_explicit_differences", fallback=True)
        == spec["explicit_differences"],
        "Overlay explicit_differences mismatch",
    )
    require(
        cfg.getboolean("training", "trcm_zero_motion_flow", fallback=False)
        == spec["zero_motion_flow"],
        "Overlay zero-flow mismatch",
    )
    cfg["training"]["allow_restoration_partial_load"] = "True"
    cfg["training"]["restoration_partial_load_allow"] = "trc_head.aux_proj."
    if smoke:
        cfg["training"]["num_epochs"] = "2"
        if smoke == "local":
            cfg["training"].update(batch_size="1", patch_size="96", nthreads="0", persistent_workers="False")
    snapshot = dict(
        experiment_id=arm,
        arm=arm,
        candidate_reliability="aux_q",
        reconstruction_mode=spec["reconstruction_mode"],
        sampling_mode=spec["sampling_mode"],
        explicit_differences=spec["explicit_differences"],
        zero_motion_flow=spec["zero_motion_flow"],
        aux_in_ch=36,
        loss_name=spec["loss_name"],
        run_id=root.name,
        verification_only=bool(smoke),
        smoke=smoke,
        engine=ex15.FULL,
        protocol=render(cfg),
        revision=provenance.revision(),
        cli_sha256=sha256(WORKSPACE_ROOT / "scripts/exp16_matched.py"),
        archive=proof,
        init_sha256={str(s1): sha256(s1), str(h0): sha256(h0)},
        block_initial=dict(
            frozen_sha256=BLOCK_FROZEN_SHA256,
            res_sha256=BLOCK_RES_SHA256,
            buffers_sha256=BLOCK_BUFFERS_SHA256,
        ),
        training_precision=precision_state(),
        validation_precision=dict(
            inference="original_fp32 (autocast disabled, FP32 model weights)",
            tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
            tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),
            deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
            note="Preserves Stage-3 trainer default precision state; do not alter.",
        ),
        optimization=dict(
            optimizer="Adam(single param group over all 477 trainable restoration tensors)",
            lr=5e-5,
            scheduler="MultiStepLR(milestones=[10], gamma=0.2)",
            clip="Trainer_SemanticStage2._clip_gradients: separate norm-0.5 clips for "
                 "mgdf top-level trainable groups and trc_head group (incl. aux_proj)",
        ),
    )
    require(snapshot["init_sha256"][str(h0)] == STAGE3_SHA256, "Wrong Block H0 SHA256")
    if proof:
        require(
            all(proof["init_sha256"][k] == v for k, v in snapshot["init_sha256"].items()),
            "Changed initialization",
        )
    return cfg, snapshot


def launch(root, cfg, physical, arm, resume=False, interrupt=False):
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
            arm,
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
    arm = snapshot["experiment_id"]
    if resume:
        check_snapshot(root, cfg, snapshot)
        if (root / "selected.json").exists():
            raise ValueError("Run already selected")
    else:
        _atomic_json(root / "config_snapshot.json", snapshot)
        (root / "inference.cfg").write_text(render(cfg))
    _, model = load(root / "inference.cfg", Path(cfg["training"]["resume_from"]), STAGE3_SHA256, arm)
    init = identity(model)
    core = identity_core(model)
    if snapshot["archive"]:
        require(core == snapshot["archive"]["initial"], "Core initial model differs from H0")
        require(torch.count_nonzero(model.restoration_network.trc_head.aux_proj.weight) == 0,
                "Aux projection not zero-initialized")
    require(identity(model)["frozen_sha256"] == snapshot["block_initial"]["frozen_sha256"],
            "Initial frozen hash mismatch")
    if snapshot["verification_only"]:
        launch(root, cfg, physical, arm, interrupt=True)
        resume = True
    if not resume or torch.load(root / "model_stage2/latest.pt", map_location="cpu", weights_only=True)[
        "epoch"
    ] + 1 != int(cfg["training"]["num_epochs"]):
        launch(root, cfg, physical, arm, resume=resume)
    return complete(root, snapshot, init)


def complete(root, snapshot, init):
    arm = snapshot["experiment_id"]
    smoke = snapshot["verification_only"]
    epochs = 2 if smoke else 10
    chosen = verify_selection(root, epochs, 1 if smoke else 264, arm)
    _, model = load(root / "inference.cfg", root / "model_stage2" / BEST, chosen["sha256"], arm)
    check_frozen(root, init, model)
    for e in range(1, epochs + 1):
        data = read(root / "telemetry" / f"e{e:04}.json")
        require(
            len(data["trcm_step_grad_l2"]) == (1 if smoke else 264)
            and data["buffers_sha256"] == init["buffers_sha256"],
            "Invalid telemetry",
        )
    # Selected.json records the arm-specific loss name explicitly.
    _atomic_json(root / "selected.json", chosen)
    return chosen


def check_frozen(root, init, model):
    return ex15.check_frozen(root, init, model)


def verify_best_reload(root, snapshot, device):
    arm = snapshot["experiment_id"]
    chosen = read(root / "selected.json")
    cfg_path = root / "inference.cfg"
    _, model_a = load(cfg_path, root / "model_stage2" / BEST, chosen["sha256"], arm)
    _, model_b = load(cfg_path, root / "model_stage2" / BEST, chosen["sha256"], arm)
    model_a.to(device).eval()
    model_b.to(device).eval()
    cfg = parser(cfg_path)
    block = Path(cfg["training"]["dataset_path"])
    rows = manifest.build(*(block / f"val_{k}" for k in ("blur", "sharp", "mask")), "val", None)
    from .phase4_data import Frames
    x, _, _, name = Frames([rows[0]])[0]
    x = x.unsqueeze(0).to(device)
    with torch.inference_mode():
        with torch.amp.autocast(device_type="cuda", enabled=False):
            oa = model_a(x, detect_mode="detect")
            ob = model_b(x, detect_mode="detect")
            oua = model_a.mtrc_outputs()
            oub = model_b.mtrc_outputs()
            ya, yb = oua["Y_final"], oub["Y_final"]
            ma, mb = oua["M_b"], oub["M_b"]
            resa = oua["Y_Res"].clamp(0, 1)
    expected_shape = ((1, 1, x.shape[-2], x.shape[-1]) if snapshot.get("smoke") == "local"
                      else (1, 1, 512, 640))
    require(torch.equal(ya, yb) and tuple(ya.shape) == expected_shape
            and torch.isfinite(ya).all(), "Best weight reload mismatch")
    require(float(ya.min()) >= 0.0 and float(ya.max()) <= 1.0, "Best reload range failure")
    outside = mb <= 0.5
    outside_ok = bool(torch.equal(ya[outside], resa[outside])) if outside.any() else True
    require(outside_ok, "M_b outside must equal Y_Res")
    extra = {}
    rn = model_a.restoration_network
    if arm == "exp16_learned_direct":
        require(oua.get("Y_direct") is not None or rn.trcm_direct is not None,
                "Direct output missing")
        extra["outside_mask_exact_y_res"] = outside_ok
    if arm == "exp16_point_sampling_1x1":
        trcm = rn.trcm_module
        last = trcm.last
        p = last.get("aux_input")
        if p is not None:
            active = torch.count_nonzero(p, dim=1)
            extra["q_nonzero_per_pixel_max"] = int(active.max().item())
            extra["q_strictly_zero_channels"] = int(
                (p.amax(dim=(0, 2, 3)) == 0).sum().item())
            require(extra["q_strictly_zero_channels"] >= 32, "Point-sampling Q zero-slot failure")
    if arm == "exp16_zero_flow_sampling":
        fx_eff = rn.effective_fx
        require(fx_eff is not None and torch.count_nonzero(fx_eff[:, :2]) == 0,
                "Zero-flow effective fx is not zero")
        extra["effective_fx_zero_channels"] = [0, 1]
    return dict(
        image=name,
        best_sha256=chosen["sha256"],
        output_equal=True,
        output_min=float(ya.min()),
        output_max=float(ya.max()),
        outside_mask_exact_y_res=outside_ok,
        precision_state=precision_state(),
        arm_specific=extra,
    )


def preflight(archive=ARCHIVE):
    return e16.preflight(archive)


def smoke_data(block, out, small):
    return e16.smoke_data(block, out, small)
