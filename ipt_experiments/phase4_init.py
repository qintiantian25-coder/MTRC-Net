"""Exp10. Only identified frozen tensors can cross the initialization boundary."""

import configparser
import hashlib
import json
from pathlib import Path

import torch

from models.mtrc_net import build_mtrc_net
from models.stage3_trcm import TRCM_TRAINABLE_TOP
from .manifest import digest
from .settings import WORKSPACE_ROOT, STAGE3_SHA256, load_toml
from .training import _atomic_json, _save_checkpoint, sha256

CONFIG = Path(__file__).parent / "config/phase4.toml"
ID = "exp10_mtrc_general"
SOURCES = {
    "stage1_model.pt": "ce64490e535d3409b1fe14a8e77dce98c5df861ff7a2ca410ee43964ebfbbec4",
    "stage2_model.pt": "8f12935ac6d544d8e31375bc0a5132fc4cf643d29b17a0a632412a140723daf7",
    "stage3_init.pt": STAGE3_SHA256,
}
D = "degradation_learning_network"
R = "restoration_network"
SPATIAL = {"feature_extractor", "SRB_blocks", "res_conv1", "res_conv2", "upsample"}
DETECT = {"blind_res_conv1", "detect_net"}
UNUSED = {
    "a_conv",
    "r_conv",
    "blind_gate_conv",
    "base_alpha_param",
    "base_beta_param",
    "blind_res_scale_param",
}
METRIC = "val_blind_psnr"
INIT = "exp10_general_init.pt"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def protocol():
    p = load_toml(CONFIG)
    require(
        (
            p["experiment_id"],
            p["training_dataset"],
            p["adaptation"],
            p["optimizer"],
            p["scheduler"],
            p["selection_metric"],
            p["selection_mode"],
            p["num_seq"],
            p["drop_last"],
            p["precision"],
        )
        == (ID, "general", "none", "Adam", "CosineAnnealingLR", METRIC, "max", 5, True, "bf16"),
        "Invalid Exp10 protocol",
    )
    return p


def make_config(path, p):
    config = configparser.ConfigParser(interpolation=None)
    config.read(WORKSPACE_ROOT / "stage3.cfg")
    config["training"].update(
        dataset_path="",
        save_dir=str(path.parent),
        stage1_pretrained_dir="",
        stage1_pretrained_checkpoint="",
        resume_from="",
        lr_drop_epoch="-1",
        lr_dynamic_after_drop="False",
        test_checkpoint_strategy="blindpsnr",
        trcm_sampling_mode="dense",
        trcm_explicit_differences="True",
        ablation_mode="full",
        ipt_experiment_id=ID,
        batch_size=str(p["batch_size"]),
        patch_size=str(p["patch_size"]),
        lr=str(p["learning_rate"]),
        grad_clip_norm=str(p["gradient_clip"]),
        num_epochs=str(p["epochs"]),
        nThreads=str(p["workers"]),
        amp_dtype=p["precision"],
        num_seq=str(p["num_seq"]),
    )
    config["experiment"]["seed"] = str(p["seed"])
    config["validation"]["val_period"] = "1"
    for section in ("test", "evaluation", "inference"):
        for k in config[section]:
            if k.endswith(("dir", "path", "root", "csv", "checkpoint")):
                config[section][k] = ""
    config["inference"]["precision_mode"] = "original_fp32"
    config["semantic_stage2"].update({k: str(v) for k, v in p["semantic_stage2"].items()})
    with path.open("x") as f:
        config.write(f)


def native(path):
    p = protocol()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(p["seed"])
        cfg, model = build_mtrc_net(str(path), verbose=False)
    tr = model.restoration_network.trcm_module
    require(
        (
            cfg.num_seq,
            cfg.s2_trc_loss_mode,
            cfg.s2_trc_region_mode,
            cfg.s2_trc_lambda0,
            cfg.s2_trc_loss_weight,
            cfg.s2_blockv1_central_size,
            model.mtrc_fusion_mode,
            model.mtrc_detect_threshold,
            cfg.detect_mode,
            tr.sampling_mode,
            tr.explicit_differences,
            tr.ks,
            tr.head.net[0].in_channels,
        )
        == (5, "paper_l1", "blind", 0.2, 1.0, 0, "paper_fill", 0.5, "detect", "dense", True, 3, 72),
        "Model protocol drift",
    )
    require(all(torch.count_nonzero(t) == 0 for t in tr.head.net[-1].parameters()), "Native head is not zero")
    return cfg, model


def category(key):
    branch, group, *_ = key.split(".")
    if branch == D:
        return "IMAN"
    if branch == R:
        if group in SPATIAL:
            return "Spatial Res"
        if group in DETECT:
            return group
        if group in TRCM_TRAINABLE_TOP or group in UNUSED:
            return group
    raise ValueError("Unclassified state: " + key)


def tensor_hash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def frozen(model):
    return digest(
        {k: tensor_hash(v) for k, v in model.state_dict().items() if category(k) not in TRCM_TRAINABLE_TOP}
    )


def assemble(model, iman, spatial, legacy):
    """No load of an old full model. Do not even index discarded legacy tensor values."""
    state = model.state_dict()
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    require(set(state) == set(params) | set(buffers), "Unexpected buffers/aliases")
    expected = {k.split(".", 1)[1] for k in state if category(k) == "Spatial Res"}
    require(set(iman) == set(model.degradation_learning_network.state_dict()), "IMAN keys")
    require(set(spatial) == expected, "Spatial Res keys")
    audit = {}
    modules = {}
    for k, base in state.items():
        group = category(k)
        local = k.split(".", 1)[1]
        train = group in TRCM_TRAINABLE_TOP and k in params
        if k in params:
            require(params[k].requires_grad == train, "Unexpected freeze: " + k)
        source, t = "native", base
        if group == "IMAN":
            source, t = "stage1_model.pt", iman[local]
        elif group == "Spatial Res":
            source, t = "stage2_model.pt", spatial[local]
        elif group in DETECT:
            source, t = "stage3_init.pt", legacy[local]
        require(base.shape == t.shape and base.dtype == t.dtype and torch.isfinite(t).all(), k)
        item = modules.setdefault(
            group, dict(source=source, parameters=0, parameter_tensors=0, buffers=0, buffer_elements=0)
        )
        item["parameters" if k in params else "buffer_elements"] += t.numel()
        item["parameter_tensors" if k in params else "buffers"] += 1
        audit[k] = dict(
            group=group,
            source=source,
            shape=list(t.shape),
            dtype=str(t.dtype),
            elements=t.numel(),
            buffer=k in buffers,
            trainable=train,
            before=tensor_hash(base),
            after=tensor_hash(t),
            changed=not torch.equal(base, t),
        )
        state[k] = t
    for key, n, total in (
        ("IMAN", 352, 2480879),
        ("Spatial Res", 468, 3713005),
        ("detect_net", 12, 83713),
        ("blind_res_conv1", 2, 57680),
    ):
        require((modules[key]["parameter_tensors"], modules[key]["parameters"]) == (n, total), key)
    require(
        sum(x["trainable"] for x in audit.values()) == 476
        and sum(x["elements"] for x in audit.values() if x["trainable"]) == 3535819,
        "TRCM size",
    )
    model.load_state_dict(state, strict=True)
    check_state(model, audit, initial=True)
    return dict(tensors=audit, modules=modules, frozen_sha256=frozen(model))


def check_state(model, audit, initial=False):
    state = model.state_dict()
    require(state.keys() == audit.keys(), "Unknown tensor")
    for k, t in state.items():
        a = audit[k]
        if initial or not a["trainable"]:
            require(tensor_hash(t) == a["after"], "Tensor changed: " + k)


def sources(folder):
    paths = {name: folder / name for name in SOURCES}
    for name, path in paths.items():
        require(path.is_file() and sha256(path) == SOURCES[name], f"Source missing or changed: {path}")
    return {n: dict(path=str(path.resolve()), sha256=SOURCES[n]) for n, path in paths.items()}


def build(folder, dest):
    source = sources(folder)
    dest.mkdir(parents=True, exist_ok=False)
    cfg = dest / "model.cfg"
    make_config(cfg, protocol())
    _, model = native(cfg)
    one, two, three = [torch.load(v["path"], map_location="cpu", weights_only=True) for v in source.values()]
    require(one["epoch"] == 64 and three["epoch"] == 9, "Wrong historical epochs")
    audit = assemble(model, one["model_D_state_dict"], two["model_R_state_dict"], three["model_R_state_dict"])
    _save_checkpoint(dest / INIT, dict(model=model.state_dict()))
    audit.update(
        sources=source,
        seed=protocol()["seed"],
        experiment=ID,
        config_sha256=sha256(cfg),
        protocol_sha256=sha256(CONFIG),
        init_sha256=sha256(dest / INIT),
        evidence=dict(
            iman="General Stage-1 E65",
            spatial="Extracted from stage3_model.pt. General E570 supported by historical records and freeze chain. Original complete E570 unavailable.",
            detector="General Stage-2 attribution via freeze chain. Only detect_net and its frozen blind_res_conv1 input were taken from Block-v1 recipe E10.",
            trcm="All seven groups native. No legacy training state. KR is ignored in TRCM.forward.",
        ),
    )
    _atomic_json(dest / "provenance.json", audit)
    print("Exp10 initialization", dest, audit["init_sha256"])
    return audit


def load_init(folder):
    a = read(folder / "provenance.json")
    require(
        a["experiment"] == ID
        and a["protocol_sha256"] == sha256(CONFIG)
        and a["config_sha256"] == sha256(folder / "model.cfg")
        and a["init_sha256"] == sha256(folder / INIT),
        "Initialization integrity failure",
    )
    cfg, model = native(folder / "model.cfg")
    # Reconstruct the allowlist from the pinned sources, even on a fresh server process.
    archived = []
    for name, h in SOURCES.items():
        src = a["sources"][name]
        require(src["sha256"] == h and sha256(src["path"]) == h, "Changed initialization source")
        archived.append(torch.load(src["path"], map_location="cpu", weights_only=True))
    evidence = assemble(
        model,
        archived[0]["model_D_state_dict"],
        archived[1]["model_R_state_dict"],
        archived[2]["model_R_state_dict"],
    )
    require(all(a[k] == v for k, v in evidence.items()), "Invalid whitelist or tensor provenance")
    ckpt = torch.load(folder / INIT, map_location="cpu", weights_only=True)
    require(set(ckpt) == {"model"}, "Inherited training state")
    model.load_state_dict(ckpt["model"], strict=True)
    check_state(model, a["tensors"], initial=True)
    return cfg, model, a
