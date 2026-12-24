#!/usr/bin/env python3
"""Stage-3 source/architecture/gradient acceptance tests for Exp16-AUX-Q/V/F."""
import argparse
import configparser
import csv
import gc
import hashlib
import json
import sys
from pathlib import Path

import torch

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))
from ipt_experiments import exp15 as e15, exp16_aux as e16, manifest
from ipt_experiments.phase4_data import Frames
from inference.mtrc_inference import infer_window
from models.mtrc_net import build_mtrc_net

H0 = Path("/root/Qtt/MTRC-Net_Research_Archive_20261217/results/stage3_init.pt")
S1 = Path("/root/Qtt/MTRC-Net_Research_Archive_20261217/results/stage1_model.pt")
BLOCK = Path("/root/Qtt/MTRC-Net_Research_Archive_20261217/data_block_v1")
VAL_MANIFEST = Path(
    "/root/Qtt/MTRC-IPT-Results/exp15/runs/20261224T041224Z-0027e64/evaluation/val/manifest.csv"
)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_cfg(path: Path, mode: str, allow_aux: bool):
    cfg = e15.base_config(BLOCK, S1, H0, path.parent / ("run_" + mode))
    if not cfg.has_section("exp16"):
        cfg.add_section("exp16")
    cfg["exp16"]["candidate_reliability"] = mode
    cfg["training"]["allow_restoration_partial_load"] = "True" if allow_aux else "False"
    cfg["training"]["restoration_partial_load_allow"] = "trc_head.aux_proj." if allow_aux else ""
    path.write_text(e15.render(cfg))
    return path


def load_model(label, cfg_path, mode):
    if label == "geometry":
        return e15.load(str(cfg_path), str(H0), e16.STAGE3_SHA256, "geometry_only")
    return e16.load(str(cfg_path), str(H0), e16.STAGE3_SHA256, mode)


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    root = args.root.resolve()
    out_dir = root / "acceptance"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = out_dir / "cfg"
    cfg_dir.mkdir(exist_ok=True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    result = {
        "h0_sha256": sha256_file(H0),
        "device": str(device),
        "source_hashes": {
            "models/stage3_trcm.py": sha256_file(WS / "models/stage3_trcm.py"),
            "common/config.py": sha256_file(WS / "common/config.py"),
            "ipt_experiments/stage3.py": sha256_file(WS / "ipt_experiments/stage3.py"),
            "ipt_experiments/exp15_training.py": sha256_file(WS / "ipt_experiments/exp15_training.py"),
            "ipt_experiments/exp16_aux.py": sha256_file(WS / "ipt_experiments/exp16_aux.py"),
        },
    }
    assert result["h0_sha256"] == e16.STAGE3_SHA256

    # 1. RNG preservation and original parameter equality on CPU construction
    torch.manual_seed(1234)
    state0 = torch.get_rng_state().clone()
    _, g0 = build_mtrc_net(str(write_cfg(cfg_dir / "rng_geo.cfg", "geometry_only", False)), verbose=False)
    rng_g = torch.get_rng_state().clone()
    gparams = {n: p.detach().clone() for n, p in g0.named_parameters()}
    torch.manual_seed(1234)
    _, q0 = build_mtrc_net(str(write_cfg(cfg_dir / "rng_q.cfg", "aux_q", True)), verbose=False)
    rng_q = torch.get_rng_state().clone()
    same_orig = all(
        torch.equal(p.detach(), gparams[n])
        for n, p in q0.named_parameters() if "aux_proj" not in n
    )
    result["rng_preserved"] = bool(torch.equal(rng_g, rng_q))
    result["original_params_unchanged_by_aux_build"] = bool(same_orig)
    del g0, q0
    gc.collect()

    # 2. Load H0 and raw configs for all four models
    models, cfgs = {}, {}
    for label, mode, aux in (("geometry", "geometry_only", False),
                             ("aux_q", "aux_q", True),
                             ("aux_v", "aux_v", True),
                             ("f", "f_decoupled", False)):
        cp = write_cfg(cfg_dir / f"{label}.cfg", mode, aux)
        cfg, model = load_model(label, cp, mode)
        cfgs[label] = cfg
        models[label] = model
    for label, model in models.items():
        model.eval()
        model.to(device)
    geom_ident = e15.identity(models["geometry"])
    core_geo = e16.identity_core(models["geometry"])

    # 3. Parameter / state identities
    param_info = {}
    for label, model in models.items():
        rn = model.restoration_network
        h = rn.trc_head
        param_info[label] = {
            "total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "head_params": sum(p.numel() for p in h.parameters()),
            "aux_proj_params": 0 if h.aux_proj is None else sum(p.numel() for p in h.aux_proj.parameters()),
            "aux_proj_bias": None if h.aux_proj is None else (h.aux_proj.bias is not None),
            "aux_proj_zero": True if h.aux_proj is None else bool(torch.count_nonzero(h.aux_proj.weight) == 0),
            "core_identity_matches_h0": e16.identity_core(model) == core_geo,
            "frozen_equals_h0": e15.identity(model)["frozen_sha256"] == geom_ident["frozen_sha256"],
            "res_equals_h0": e15.identity(model)["res_sha256"] == geom_ident["res_sha256"],
            "buffers_equal_h0": e15.identity(model)["buffers_sha256"] == geom_ident["buffers_sha256"],
            "trainable_sha256": e15.identity(model)["trainable_sha256"],
        }
    result["param_info"] = param_info
    assert param_info["aux_q"]["aux_proj_params"] == param_info["aux_v"]["aux_proj_params"] == 10368
    assert param_info["aux_q"]["head_params"] == param_info["aux_v"]["head_params"] == 35905
    assert param_info["aux_q"]["total_params"] == param_info["aux_v"]["total_params"] == 9958678
    assert param_info["aux_q"]["trainable_params"] == param_info["aux_v"]["trainable_params"] == 3546187
    assert param_info["geometry"]["total_params"] == param_info["f"]["total_params"] == 9948310
    assert param_info["aux_q"]["aux_proj_bias"] is False and param_info["aux_v"]["aux_proj_bias"] is False
    for label in ("geometry", "aux_q", "aux_v", "f"):
        assert param_info[label]["core_identity_matches_h0"]
        assert param_info[label]["frozen_equals_h0"]
        assert param_info[label]["res_equals_h0"]
        assert param_info[label]["buffers_equal_h0"]

    # 4. Real validation window: initial output equivalence + head/aux path checks
    with VAL_MANIFEST.open() as f:
        row0 = next(csv.DictReader(f))
    x_cpu, y_cpu, mask_cpu, image_name = Frames([row0])[0]
    x_gpu = x_cpu.unsqueeze(0).to(device)
    result["sample_image"] = image_name
    runs = {}
    for label in ("geometry", "aux_q", "aux_v", "f"):
        model = models[label]
        rn = model.restoration_network
        rn.trcm_module.capture_reliability = True
        captured = []

        def hook(mod, args, kwargs):
            aux = kwargs.get("aux", None)
            captured.append({
                "x": args[0].detach().clone(),
                "aux": None if aux is None else aux.detach().clone(),
            })

        h = rn.trc_head.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            with torch.inference_mode():
                with torch.amp.autocast("cuda", enabled=False):
                    out = infer_window(model, x_gpu, "original_fp32", cfgs[label])
        finally:
            h.remove()
        trace = rn.trcm_module.last.pop("reliability", None)
        aux_last = rn.trcm_module.last.get("aux_input", None)
        assert len(captured) == 1
        runs[label] = {
            "Y_final": out["Y_final"].detach().clone(),
            "Y_Res": out["Y_Res"].detach().clone(),
            "delta_T": out["delta_T"].detach().clone(),
            "M_b": out["M_b"].detach().clone(),
            "head_x": captured[0]["x"],
            "head_aux": captured[0]["aux"],
            "trace": None if trace is None else tuple(t.detach().clone() for t in trace),
            "aux_last": None if aux_last is None else aux_last.detach().clone(),
            "source_p": rn.trcm_module.last.get("fx"),
        }

    # 4a. initial output equivalence AUX-Q/AUX-V vs H0 geometry
    geo = runs["geometry"]
    result["initial_equivalence"] = {}
    for label in ("aux_q", "aux_v", "f"):
        r = runs[label]
        result["initial_equivalence"][label] = {
            "Y_final_equal": bool(torch.equal(r["Y_final"], geo["Y_final"])),
            "Y_final_max_abs_diff": maxdiff(r["Y_final"], geo["Y_final"]),
            "Y_Res_equal": bool(torch.equal(r["Y_Res"], geo["Y_Res"])),
            "Y_Res_max_abs_diff": maxdiff(r["Y_Res"], geo["Y_Res"]),
            "M_b_equal": bool(torch.equal(r["M_b"], geo["M_b"])),
            "delta_T_max_abs_diff": maxdiff(r["delta_T"], geo["delta_T"]),
        }
    assert result["initial_equivalence"]["aux_q"]["Y_final_max_abs_diff"] == 0.0
    assert result["initial_equivalence"]["aux_v"]["Y_final_max_abs_diff"] == 0.0
    assert result["initial_equivalence"]["aux_q"]["Y_Res_equal"]
    assert result["initial_equivalence"]["aux_v"]["Y_Res_equal"]

    # 4b. head input and aux input definitions
    geo_x = geo["head_x"]
    result["head_input_checks"] = {}
    for label in ("aux_q", "aux_v", "f"):
        r = runs[label]
        hp = {}
        if label in ("aux_q", "aux_v"):
            hp["x_matches_geometry"] = bool(torch.equal(r["head_x"], geo_x))
            hp["x_max_abs_diff_vs_geometry"] = maxdiff(r["head_x"], geo_x)
            assert r["head_aux"] is not None
            src, p, vgeo, reliability = r["trace"]
            if label == "aux_q":
                expected_aux = vgeo * p
            else:
                expected_aux = vgeo
            hp["aux_matches_definition"] = bool(torch.equal(r["head_aux"], expected_aux))
            hp["aux_max_abs_diff_vs_definition"] = maxdiff(r["head_aux"], expected_aux)
            hp["aux_shape"] = list(r["head_aux"].shape)
            hp["aux_last_matches"] = bool(torch.equal(r["aux_last"], r["head_aux"]))
        else:
            src, p, vgeo, reliability = r["trace"]
            hp["x_first36_matches_geometry"] = bool(torch.equal(r["head_x"][:, :36], geo_x[:, :36]))
            hp["x_first36_max_abs_diff"] = maxdiff(r["head_x"][:, :36], geo_x[:, :36])
            hp["x_second36_matches_V_times_1_minus_P"] = bool(torch.equal(r["head_x"][:, 36:], reliability))
            hp["x_second36_max_abs_diff"] = maxdiff(r["head_x"][:, 36:], reliability)
            hp["aux_proj_is_none"] = models["f"].restoration_network.trc_head.aux_proj is None
        result["head_input_checks"][label] = hp
        assert all(v for k, v in hp.items() if k.endswith("matches_geometry") or
                   k.endswith("matches_definition") or k.endswith("matches") or k.endswith("is_none"))
    result["head_input_checks"]["geometry"] = {
        "x_shape": list(geo_x.shape),
        "x_first36_equals_second36_when_V": bool(torch.equal(geo_x[:, :36], geo_x[:, 36:] * 1.0)),
    }
    # For geometry H0, x=[D,V], not equal; record actual non-equality only if relevant.
    result["head_input_checks"]["geometry"].pop("x_first36_equals_second36_when_V", None)

    # 5. Gradient / detach checks for AUX-Q, AUX-V, F on a 224x224 real crop
    x_crop = x_gpu[:, :, :, 128:352, 128:352].contiguous()
    grad_results = {}
    for label in ("aux_q", "aux_v", "f"):
        model = models[label]
        rn = model.restoration_network
        model.train()
        for p in model.parameters():
            p.grad = None
        rn.trcm_module.capture_reliability = True
        captured = []

        def hook(mod, args, kwargs):
            t = args[0]
            if t.requires_grad:
                t.retain_grad()
            captured.append(t)

        h = rn.trc_head.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            out = model(x_crop, detect_mode="detect")
            dT = rn.trcm_delta
            loss = dT.mean() + out["Y_final"].mean()
            loss.backward()
        finally:
            h.remove()
        trace = rn.trcm_module.last.pop("reliability", None)
        aux_last = rn.trcm_module.last.get("aux_input", None)
        hx = captured[0] if captured else None
        aux_grad = None
        if rn.trc_head.aux_proj is not None:
            g = rn.trc_head.aux_proj.weight.grad
            aux_grad = {
                "exists": g is not None,
                "finite": bool(g is not None and torch.isfinite(g).all()),
                "nonzero": bool(g is not None and torch.count_nonzero(g) > 0),
                "norm": float(g.detach().float().norm().item()) if g is not None else None,
                "max_abs": float(g.detach().abs().max().item()) if g is not None else None,
            }
        frozen_grads = [n for n, p in model.named_parameters()
                        if not p.requires_grad and p.grad is not None]
        train_grads = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad and p.grad is not None]
        bad_train = [n for n, g in train_grads if not torch.isfinite(g).all()]
        detach_ok = True
        tr = None
        if trace is not None:
            src, p, vgeo, rel = trace
            detach_ok = (not src.requires_grad and not p.requires_grad
                         and not vgeo.requires_grad and not rel.requires_grad
                         and (aux_last is None or not aux_last.requires_grad))
            tr = {"source_requires_grad": bool(src.requires_grad),
                  "p_requires_grad": bool(p.requires_grad),
                  "vgeo_requires_grad": bool(vgeo.requires_grad),
                  "reliability_requires_grad": bool(rel.requires_grad),
                  "aux_input_requires_grad": None if aux_last is None else bool(aux_last.requires_grad)}
        grad_results[label] = {
            "aux_proj_grad": aux_grad,
            "head_input_requires_grad": bool(hx is not None and hx.requires_grad),
            "head_input_grad_finite": bool(hx is not None and hx.grad is not None and torch.isfinite(hx.grad).all()),
            "head_input_grad_nonzero": bool(hx is not None and hx.grad is not None and torch.count_nonzero(hx.grad) > 0),
            "frozen_params_with_grad": frozen_grads,
            "trainable_params_with_grad": len(train_grads),
            "trainable_params_nonfinite_grad": bad_train,
            "detach_checks": tr,
            "detach_ok": detach_ok,
            "loss": float(loss.detach().item()),
        }
        assert not frozen_grads, frozen_grads
        assert not bad_train, bad_train
        assert grad_results[label]["head_input_requires_grad"]
        assert grad_results[label]["head_input_grad_finite"]
        assert grad_results[label]["head_input_grad_nonzero"]
        assert grad_results[label]["detach_ok"]
        if rn.trc_head.aux_proj is not None:
            assert aux_grad["exists"] and aux_grad["finite"] and aux_grad["nonzero"], aux_grad
        for p in model.parameters():
            p.grad = None
        model.eval()
        del out, dT, loss, trace, aux_last, hx, captured
        gc.collect()
        torch.cuda.empty_cache()
    result["gradient_checks"] = grad_results

    result["all_checks_passed"] = True
    (out_dir / "acceptance_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2)[:12000])
    print("ACCEPTANCE_OK")


if __name__ == "__main__":
    main()
