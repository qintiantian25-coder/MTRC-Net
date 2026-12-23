"""Epoch-transactional General training. No legacy trainer optimizer or validation side effects."""

import math
import random
import time
import uuid
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.stage3_trcm import TRCM_TRAINABLE_TOP
from ipt_experiments import selection
from ipt_experiments.evaluation import write_csv
from ipt_experiments.phase4_init import category, frozen, METRIC, require, read
from ipt_experiments.phase4_metrics import PaperLoss, geometry, diagnostics, validate
from ipt_experiments.training import _atomic_json, _save_checkpoint, sha256, _utc_now

TRC = "val_L_TRC"
ALIASES = {METRIC: "best_val_blind_psnr.pt", TRC: "best_val_trc.pt", "last": "latest.pt"}


def policy(p):
    return dict(
        monitor=METRIC,
        mode=p["selection_mode"],
        min_epochs=p["min_epochs"],
        max_epochs=p["epochs"],
        min_delta=p["min_delta"],
        patience=p["patience"],
        recent_epochs=p["recent_epochs"],
    )


def advance(stop, winners, p, record):
    epoch = record["epoch"]
    selection.advance(stop, policy(p), METRIC, record[METRIC], epoch)
    for key, sign in ((METRIC, 1), (TRC, -1)):
        value = record[key]
        require(math.isfinite(value), key)
        if key not in winners or sign * value > sign * winners[key]["value"]:
            winners[key] = dict(epoch=epoch, value=value)


def groups(model):
    result = {g: [] for g in TRCM_TRAINABLE_TOP}
    for k, t in model.named_parameters():
        key = category(k)
        require(t.requires_grad == (key in result), "Unexpected trainable parameter " + k)
        if t.requires_grad:
            result[key].append(t)
    require(all(result.values()) and sum(map(len, result.values())) == 476, "TRCM coverage")
    return result


def optimizer(model, p):
    opt = torch.optim.Adam([dict(name=k, params=v) for k, v in groups(model).items()], lr=p["learning_rate"])
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=p["epochs"], eta_min=p["eta_min"])


def verify_groups(model, opt):
    expected = groups(model)
    require([g["name"] for g in opt.param_groups] == list(expected), "Optimizer group names")
    for g in opt.param_groups:
        require(list(map(id, g["params"])) == list(map(id, expected[g["name"]])), "Optimizer coverage")


def train_mode(model):
    model.eval()
    for name in TRCM_TRAINABLE_TOP:
        getattr(model.restoration_network, name).train()
    for name, module in model.named_modules():
        if module.training:
            require(category(name) in TRCM_TRAINABLE_TOP, "Frozen module in train mode: " + name)


def rng_state(device):
    rng = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(rng[0], rng[1].tolist(), *rng[2:]),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def train_epoch(model, cfg, loader, device, opt, p, steps, progress):
    train_mode(model)
    verify_groups(model, opt)
    loss_fn = PaperLoss(cfg)
    before = {k: t.detach().clone() for k, t in model.named_parameters() if t.requires_grad}
    head = model.restoration_network.trc_head.net[-1]
    stats = defaultdict(list)
    losses = []
    norms = []
    for i, (x, y, _, mask) in enumerate(loader, 1):
        x = x.transpose(1, 2).to(device)
        y, mask = y.to(device), mask.to(device)
        require(x.shape == (p["batch_size"], 1, 5, p["patch_size"], p["patch_size"]), "Wrong training shape")
        opt.zero_grad(set_to_none=True)
        with geometry(model) as cap, torch.autocast(device.type, dtype=torch.bfloat16):
            model(x, detect_mode="detect")
            out = model.mtrc_outputs()
        out["res"] = out["R_raw"]
        loss, parts = loss_fn(out, y, mask)
        require(torch.isfinite(loss) and torch.isfinite(out["Y_final"]).all(), "Non-finite training forward")
        if i == 1:
            with torch.no_grad():
                patch_diag = diagnostics(model, out, cap["valid"], y, mask)
        loss.backward()
        for g in opt.param_groups:
            grads = [t.grad for t in g["params"] if t.grad is not None]
            lengths = torch.stack(torch._foreach_norm(grads)) if grads else x.new_zeros(1)
            stats[g["name"]].append(torch.stack((lengths.norm(), lengths.count_nonzero())))
        norm = torch.nn.utils.clip_grad_norm_(
            list(t for t in model.parameters() if t.requires_grad),
            p["gradient_clip"],
            error_if_nonfinite=True,
        )
        norms.append(float(norm))
        losses.append(parts)
        opt.step()
        if i == 1 or i % 10 == 0 or i == steps:
            progress(i, float(loss.detach()))
        if i == steps:
            break
    require(len(losses) == steps, "Missing optimizer updates")
    require(
        any(
            not torch.equal(before[k], t)
            for k, t in model.named_parameters()
            if any(t is h for h in head.parameters())
        ),
        "No prediction head update",
    )
    changes = defaultdict(list)
    for k, t in model.named_parameters():
        if t.requires_grad:
            changes[category(k)].append((t.detach() - before[k]).norm())
    modules = {}
    for g, batch in stats.items():
        v = torch.stack(batch)
        change = torch.stack(changes[g]).norm()
        require(torch.isfinite(v).all() and torch.isfinite(change), "Non-finite update " + g)
        modules[g] = dict(
            delta_l2=float(change),
            grad_norm_mean=float(v[:, 0].mean()),
            grad_norm_max=float(v[:, 0].max()),
            first_nonzero=int(v[0, 1]),
            nonzero_tensor_steps=int(v[:, 1].sum()),
        )
    verify_groups(model, opt)
    for state in opt.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                require(torch.isfinite(value).all(), "Non-finite optimizer state")
    return dict(
        updates=steps,
        patch=patch_diag,
        modules=modules,
        grad_norm_max=max(norms),
        grad_norm_mean=math.fsum(norms) / steps,
        nonfinite=0,
        trcm_change_l2=math.sqrt(sum(m["delta_l2"] ** 2 for m in modules.values())),
        **{"train_" + k: math.fsum(x[k] for x in losses) / steps for k in losses[0]},
    )


def aliases(root, meta):
    for key, name in ALIASES.items():
        info = meta["last"] if key == "last" else meta["winners"][key]
        path = root / info["file"]
        require(sha256(path) == info["sha256"], "Damaged immutable epoch " + str(path))
        if not (root / name).is_file() or not (root / name).samefile(path):
            selection._publish(path, root / name)
    write_csv(root / "epochs.csv", meta["history"])


def verified(root, p, snapshot, complete=True):
    meta = read(root / "selection.json")
    require(meta["snapshot"] == snapshot and meta["metric"] == METRIC, "Snapshot or metric mismatch")
    stop, winners = {}, {}
    for r in meta["history"]:
        advance(stop, winners, p, r)
    require(
        stop == meta["early_stopping"] and len(meta["history"]) == meta["last"]["epoch"], "Invalid early stop"
    )
    for k, v in winners.items():
        require(v.items() <= meta["winners"][k].items(), "Incorrect winner")
    if complete:
        require(selection.finished(meta, p["epochs"], policy(p)), "Training not finished")
    for key, alias in ALIASES.items():
        info = meta["last"] if key == "last" else meta["winners"][key]
        path = root / info["file"]
        require(
            info["file"] == meta["history"][info["epoch"] - 1]["folder"] + "/checkpoint.pt"
            and path.resolve().is_relative_to(root.resolve() / "epochs")
            and sha256(path) == info["sha256"],
            "Checkpoint integrity failure " + key,
        )
        if complete:
            require(
                (root / alias).is_file() and sha256(root / alias) == info["sha256"],
                "Wrong published " + alias,
            )
    return meta


def load_state(root, meta, key):
    info = meta["last"] if key == "last" else meta["winners"][key]
    path = root / info["file"]
    require(sha256(path) == info["sha256"], "Checkpoint changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(
        state["snapshot"] == meta["snapshot"]
        and state["epoch"] == info["epoch"]
        and state["history"] == meta["history"][: info["epoch"]],
        "Checkpoint does not match selection",
    )
    if key == "last":
        require(
            state["early_stopping"] == meta["early_stopping"]
            and state["winners"]
            == {k: dict(epoch=v["epoch"], value=v["value"]) for k, v in meta["winners"].items()},
            "Resume state drift",
        )
    return state


def fit(
    root,
    cfg,
    model,
    dataset,
    rows,
    p,
    device,
    snapshot,
    expected_frozen,
    peaks,
    *,
    resume=False,
    steps=264,
    pause_after=None,
    exclusive=None,
):
    opt, sched = optimizer(model, p)
    stop, winners, history, files = {}, {}, [], {}
    total = 0
    if resume and (root / "selection.json").is_file():
        meta = verified(root, p, snapshot, complete=False)
        last = load_state(root, meta, "last")
        model.load_state_dict(last["model"], strict=True)
        opt.load_state_dict(last["optimizer"])
        sched.load_state_dict(last["scheduler"])
        total = last["global_step"]
        stop, winners, history = last["early_stopping"], last["winners"], last["history"]
        require(
            sched.last_epoch == len(history)
            and total == len(history) * steps
            and frozen(model) == expected_frozen
            and sched.T_max == p["epochs"],
            "Invalid restart state",
        )
        verify_groups(model, opt)
        aliases(root, meta)
        files = {v["epoch"]: dict(file=v["file"], sha256=v["sha256"]) for v in meta["winners"].values()}
        reference = last["reference"]
        restore_rng(last["rng"], device)
        del last
    else:
        require(not (root / "selection.json").exists(), "Explicit resume required")
        require(
            not any((root / f).exists() for f in (*ALIASES.values(), "epochs.csv", "sealed.json")),
            "Published state without selection.json. Refusing to restart over existing results.",
        )
        require(frozen(model) == expected_frozen, "Initial frozen weights changed")
        with peaks.measure("initial_validation"):
            _, initial = validate(model, cfg, rows[:1], device, root / "initial", initial=True)
        _atomic_json(root / "initial/diagnostic.json", initial)
        reference = initial["frozen_outputs"]
    for epoch in range(len(history) + 1, p["epochs"] + 1):
        if stop.get("stop_reason"):
            break
        if exclusive:
            exclusive()
        started = time.monotonic()
        lr = opt.param_groups[0]["lr"]
        expected_lr = (
            p["eta_min"]
            + (p["learning_rate"] - p["eta_min"]) * (1 + math.cos(math.pi * (epoch - 1) / p["epochs"])) / 2
        )
        require(
            all(math.isclose(g["lr"], expected_lr, rel_tol=1e-10) for g in opt.param_groups),
            "Scheduler drift",
        )
        # Worker seeds and the permutation are independent of prior loader lifetimes.
        loader = DataLoader(
            dataset,
            batch_size=p["batch_size"],
            num_workers=p["workers"],
            shuffle=True,
            drop_last=p["drop_last"],
            generator=torch.Generator().manual_seed(p["seed"] + epoch),
            pin_memory=device.type == "cuda",
        )
        require(len(loader) >= steps, "Insufficient batches")

        def progress(step, loss):
            _atomic_json(
                root / "status.json",
                dict(
                    state="training",
                    epoch=epoch,
                    step=step,
                    steps=steps,
                    global_step=total + step,
                    loss=loss,
                    lr=lr,
                    updated=_utc_now(),
                    early_stopping=stop,
                ),
            )

        with peaks.measure("training"):
            stats = train_epoch(model, cfg, loader, device, opt, p, steps, progress)
        total += stats["updates"]
        require(
            int(opt.state[model.restoration_network.trc_head.net[-1].weight]["step"]) == total,
            "Actual optimizer step mismatch",
        )
        sched.step()
        require(sched.last_epoch == epoch, "Duplicate scheduler step")
        require(frozen(model) == expected_frozen, "Training modified frozen state")
        if exclusive:
            exclusive()
        train_seconds = time.monotonic() - started
        folder = root / "epochs" / f"E{epoch:03d}-{uuid.uuid4().hex[:10]}"
        _atomic_json(
            root / "status.json", dict(state="validating", epoch=epoch, global_step=total, updated=_utc_now())
        )
        with peaks.measure("validation"):
            values, fixed = validate(model, cfg, rows, device, folder)
        require(
            fixed["frozen_outputs"] == reference and frozen(model) == expected_frozen,
            "Frozen validation drift",
        )
        record = dict(
            epoch=epoch,
            global_step=total,
            lr=lr,
            next_lr=sched.get_last_lr()[0],
            updates=stats["updates"],
            train_seconds=train_seconds,
            grad_norm_max=stats["grad_norm_max"],
            frozen_sha256=expected_frozen,
            trcm_change_l2=stats["trcm_change_l2"],
            train_loss=stats["train_val_L_TRC"],
            **values,
        )
        record["fixed_delta_abs"] = fixed["delta_abs"]
        record["near_zero_streak"] = (
            (history[-1]["near_zero_streak"] + 1 if history else 1) if fixed["delta_abs"] <= 1e-6 else 0
        )
        fixed["near_zero_warning"] = record["near_zero_streak"] >= 5
        fixed["all_invalid_warning"] = fixed["valid_fraction"] == 0
        advance(stop, winners, p, record)
        end = bool(stop["stop_reason"])
        _atomic_json(folder / "audit.json", dict(training=stats, validation=fixed, early_stopping=stop))
        if end or epoch in p["diagnostics"]:
            _atomic_json(
                root / "diagnostics" / f"E{epoch:03d}.json", dict(**record, training=stats, fixed=fixed)
            )
        record.update(epoch_seconds=time.monotonic() - started, folder=str(folder.relative_to(root)))
        history.append(record)
        file = folder / "checkpoint.pt"
        _save_checkpoint(
            file,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                epoch=epoch,
                global_step=total,
                rng=rng_state(device),
                snapshot=snapshot,
                reference=reference,
                history=history,
                winners=winners,
                early_stopping=stop,
            ),
        )
        files[epoch] = dict(file=str(file.relative_to(root)), sha256=sha256(file))
        meta = dict(
            snapshot=snapshot,
            metric=METRIC,
            history=history,
            early_stopping=stop,
            last=dict(epoch=epoch, **files[epoch]),
            winners={k: dict(**v, **files[v["epoch"]]) for k, v in winners.items()},
        )
        # Commit the immutable epoch before publishing convenience names. A restart can repair links.
        _atomic_json(root / "selection.json", meta)
        aliases(root, meta)
        print(
            f"E{epoch} updates={total} blind={values[METRIC]:.6f} best={stop['best_epoch']} bad={stop['bad_epochs']}",
            flush=True,
        )
        if pause_after == epoch and not end:
            _atomic_json(root / "status.json", dict(state="controlled_pause", epoch=epoch))
            return None
    meta = verified(root, p, snapshot)
    _atomic_json(
        root / "status.json", dict(state="selected", best=meta["winners"][METRIC], early_stopping=stop)
    )
    return meta
