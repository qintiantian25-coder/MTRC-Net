"""Opt-in Exp10 lifecycle. No shared experiment registry, legacy CLI or test scheduler."""

import argparse
import fcntl
import gc
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path

import cv2
import torch

from common.determinism import set_global_determinism
from training.train_trcm_general import fit, verified, load_state, ALIASES
from . import gpu, manifest, provenance
from .phase4_data import (
    GENERAL,
    BLOCK,
    RESULTS,
    ARCHIVE,
    TARGETS,
    audit_general,
    training_set,
    final_manifests,
)
from .phase4_init import ID, METRIC, CONFIG, load_init, check_state, read, require, protocol, build
from .phase4_metrics import validate
from .settings import WORKSPACE_ROOT
from .training import _atomic_json, _utc_now, sha256

INIT_ROOT = RESULTS / "initializations"
BRANCH = "ipt-supplementary-experiments"


def identifier(s):
    require(s and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", s), "Use a unique simple run id")
    return s


def preflight(init_folder, root=GENERAL):
    p = protocol()
    cfg, model, audit = load_init(init_folder)
    rows, files = audit_general(root)
    dataset = training_set(root, rows["train"], p["patch_size"])
    require(len(dataset) // p["batch_size"] == 264 and len(rows["val"]) == 316, "Training budget mismatch")
    snapshot = dict(
        experiment=ID,
        config=p,
        init_dir=str(init_folder),
        init_sha256=audit["init_sha256"],
        provenance_sha256=sha256(init_folder / "provenance.json"),
        frozen_sha256=audit["frozen_sha256"],
        data_root=str(root),
        data_hashes={k: manifest.digest(f) for k, f in files.items()},
        centers={k: dict(count=len(v), ids_sha256=manifest.digest(manifest.ids(v))) for k, v in rows.items()},
        steps=264,
        selection_metric=METRIC,
        targets=list(TARGETS),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        opencv=cv2.__version__,
        python=platform.python_version(),
    )
    return snapshot, cfg, model, audit, dataset, rows, files


def revision():
    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=WORKSPACE_ROOT, text=True).strip()

    require(git("branch", "--show-current") == BRANCH, "Wrong branch")
    require(
        not git(
            "diff",
            "--name-only",
            "HEAD",
            "--",
            "models",
            "training",
            "evaluation",
            "common",
            "inference",
            "stage3.cfg",
            "ipt_experiments",
            "scripts",
            "third_party",
        ),
        "Tracked sources changed",
    )
    rev = provenance.revision()
    for name, commit in rev["submodules"].items():
        require(git("rev-parse", "HEAD:third_party/" + name) == commit, "Submodule drift " + name)
    return dict(
        **rev,
        phase4_sha256=sha256(CONFIG),
        launcher={k: sha256(WORKSPACE_ROOT / "scripts" / k) for k in ("phase4.py", "launch_phase4.sh")},
    )


def exclusive(index, minimum=0):
    def query(kind, fields):
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(index),
                "--query-" + kind + "=" + fields,
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()

    others = set(query("compute-apps", "pid").split()) - {str(os.getpid())}
    require(not others, f"Physical GPU {index} in use by {others}")
    free = int(query("gpu", "memory.free"))
    require(free >= minimum, f"Insufficient GPU memory {free} MiB, need {minimum} MiB")
    return free


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def eta(records):
    if not records:
        return {}
    seconds = records[0]["epoch_seconds"]
    return dict(
        first_epoch_seconds=seconds,
        total_hours={str(n): seconds * n / 3600 for n in (10, 30, 50, 100)},
        remaining_to_cap_hours=sum(r["epoch_seconds"] for r in records)
        / len(records)
        * (100 - len(records))
        / 3600,
    )


def monitor(root):
    status = read(root / "status.json") if (root / "status.json").exists() else {}
    selection = read(root / "selection.json") if (root / "selection.json").exists() else {}
    print(
        json.dumps(
            dict(
                status=status,
                eta=eta(selection.get("history", [])),
                winners=selection.get("winners"),
                last=selection.get("last"),
            ),
            indent=2,
        ),
        flush=True,
    )


def smoke(root, init_folder, model, cfg, audit, device, train, rows, p, key, peaks, guard):
    # Same LR curve and training setup. Stop after two committed epoch boundaries.
    val = [next(r for r in rows["val"] if r["sequence"] == s) for s in ("001", "002")]
    fit(
        root,
        cfg,
        model,
        train,
        val,
        p,
        device,
        key,
        audit["frozen_sha256"],
        peaks,
        steps=1,
        pause_after=1,
        exclusive=guard,
    )
    require(read(root / "status.json")["state"] == "controlled_pause", "Missing controlled pause")
    cfg2, restored, _ = load_init(init_folder)
    restored.to(device)
    fit(
        root,
        cfg2,
        restored,
        train,
        val,
        p,
        device,
        key,
        audit["frozen_sha256"],
        peaks,
        steps=1,
        resume=True,
        pause_after=2,
        exclusive=guard,
    )
    info = verified(root, p, key, complete=False)
    require(info["last"]["epoch"] == 2 and info["history"][-1]["global_step"] == 2, "Smoke updates")
    for metric, file in ALIASES.items():
        source = info["last"] if metric == "last" else info["winners"][metric]
        require(sha256(root / file) == source["sha256"], "Smoke publication failed")
    winner = load_state(root, info, METRIC)
    restored.load_state_dict(winner["model"], strict=True)
    check_state(restored, audit["tensors"])
    with peaks.measure("inference"):
        measured, _ = validate(restored, cfg2, val, device, root / "reloaded")
    require(measured[METRIC] == info["winners"][METRIC]["value"], "Reloaded validation mismatch")
    _atomic_json(
        root / "smoke_pass.json",
        dict(
            snapshot=key,
            selection_sha256=sha256(root / "selection.json"),
            updates=2,
            restored=True,
            validation_images=2,
            metric=measured[METRIC],
        ),
    )
    _atomic_json(root / "status.json", dict(state="smoke_passed", updates=2))


def check_smoke(path, snapshot):
    check = read(path / "smoke_pass.json")
    expected = dict(snapshot, mode="production-smoke", run_id=path.name)
    require(
        read(path / "snapshot.json") == expected
        and check["snapshot"] == manifest.digest(expected)
        and check["selection_sha256"] == sha256(path / "selection.json")
        and check["updates"] == 2
        and check["restored"],
        "Missing or incompatible production smoke",
    )
    verified(path, snapshot["config"], check["snapshot"], complete=False)


def run_final(root, meta, cfg, model, device, audit, files, context, peaks, guard):
    # No test traversal above this line. Hash and seal one immutable winner first.
    from .phase4_evaluation import evaluate

    require(verified(root, protocol(), meta["snapshot"]) == meta, "Selection changed")
    selected = meta["winners"][METRIC]
    winner = load_state(root, meta, METRIC)
    model.load_state_dict(winner["model"], strict=True)
    check_state(model, audit["tensors"])
    del winner
    seal = dict(
        **selected, metric=METRIC, snapshot=meta["snapshot"], selection_sha256=sha256(root / "selection.json")
    )
    if (root / "sealed.json").exists():
        require(read(root / "sealed.json") == seal, "Sealed winner changed")
    else:
        _atomic_json(root / "sealed.json", seal)
    _atomic_json(root / "status.json", dict(state="evaluating", winner=seal))
    out = root / "evaluation" / uuid.uuid4().hex
    groups = final_manifests(GENERAL, BLOCK, files)
    evaluate(root, out, cfg, model, device, audit, meta, groups, context, peaks, guard)
    require(
        sha256(root / "selection.json") == seal["selection_sha256"]
        and sha256(root / ALIASES[METRIC]) == selected["sha256"],
        "Checkpoint changed during evaluation",
    )
    _atomic_json(
        out / "report.json",
        dict(
            **context,
            selected=seal,
            eta=eta(meta["history"]),
            history=meta["history"],
            early_stopping=meta["early_stopping"],
            gpu=read(root / "gpu.json"),
            winners=meta["winners"],
            tables_sha256=sha256(out / "tables.json"),
            finished=_utc_now(),
        ),
    )
    _atomic_json(
        root / "status.json",
        dict(state="completed", directory=str(out), report_sha256=sha256(out / "report.json")),
    )
    print("Completed", out)


def lifecycle(args, root, snapshot, state, device, peaks):
    cfg, model, audit, train, rows, files = state
    p = snapshot["config"]
    testing = args.action == "production-smoke"
    snapshot.update(run_id=root.name, mode="production-smoke" if testing else "formal")
    saved = root / "snapshot.json"
    key = manifest.digest(snapshot)
    if args.action in ("resume", "evaluate"):
        require(read(saved) == snapshot, "Training provenance changed. Use a new run ID.")
        for split in rows:
            require(read(root / (split + "_manifest.json")) == files[split], "Changed data manifest")
        require(
            not (root / "sealed.json").exists() or args.action == "evaluate", "Sealed. Use evaluate only."
        )
    else:
        _atomic_json(saved, snapshot)
        for split in rows:
            _atomic_json(root / (split + "_manifest.json"), files[split])
            _atomic_json(root / (split + "_centers.json"), rows[split])

    def guard():
        exclusive(args.gpu)

    model.to(device)
    if testing:
        smoke(root, INIT_ROOT / args.init_id, model, cfg, audit, device, train, rows, p, key, peaks, guard)
        return
    if args.action == "evaluate":
        meta = verified(root, p, key)
    else:
        meta = fit(
            root,
            cfg,
            model,
            train,
            rows["val"],
            p,
            device,
            key,
            audit["frozen_sha256"],
            peaks,
            resume=args.action == "resume",
            exclusive=guard,
        )
    gc.collect()
    torch.cuda.empty_cache()
    require(revision() == snapshot["revision"], "Source changed during training")
    require(provenance.training_manifests(GENERAL) == files, "Train or validation files changed")
    context = dict(
        run_id=root.name,
        experiment_id=ID,
        training_revision=snapshot["revision"],
        evaluation_revision=revision(),
        init_sha256=audit["init_sha256"],
    )
    run_final(root, meta, cfg, model, device, audit, files, context, peaks, guard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "init",
            "preflight",
            "dry-run",
            "production-smoke",
            "run",
            "resume",
            "evaluate",
            "monitor",
            "verify-best",
        ),
    )
    parser.add_argument("--init-id", default="general-v1", type=identifier)
    parser.add_argument("--weights", type=Path, default=ARCHIVE / "results")
    parser.add_argument("--run-id", type=identifier)
    parser.add_argument("--smoke-id", type=identifier)
    parser.add_argument("--gpu", type=int, default=0, help="physical nvidia-smi ID")
    parser.add_argument(
        "--local-root", type=Path, help="Local init and audits only. Expects data/ and weights at this root."
    )
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    init = INIT_ROOT / args.init_id
    if args.local_root:
        require(args.action in ("init", "preflight", "dry-run"), "Local overrides are not valid for GPU jobs")
        local = args.local_root.resolve()
        require(local.is_relative_to(WORKSPACE_ROOT / "results"), "Use an isolated results/ directory")
        init = local / args.init_id
    if args.action == "monitor":
        root = RESULTS / "runs" / identifier(args.run_id)
        require(root.is_dir(), "Unknown run")
        while True:
            monitor(root)
            if not args.watch or (
                (root / "status.json").exists()
                and read(root / "status.json").get("state") in ("completed", "failed")
            ):
                return
            time.sleep(60)
    require(
        not any(k.startswith("MTRC_IPT_") for k in os.environ),
        "Unset MTRC_IPT_* overrides for isolated Exp10",
    )
    rev = revision()
    require(init.resolve() == init and (args.local_root or RESULTS.resolve() == RESULTS), "Redirected output")
    if args.action == "init":
        build(local if args.local_root else args.weights, init)
        return
    require(args.action != "dry-run" or args.strict, "Use dry-run --strict")
    snapshot, *state = preflight(init, local / "data" if args.local_root else GENERAL)
    snapshot.update(revision=rev)
    if args.action in ("preflight", "dry-run"):
        snapshot.update(
            stage="preflight",
            hardware=list(gpu.devices().values()),
            revision=rev,
            evaluation_gate="sealed best_val_blind_psnr.pt only",
            local=bool(args.local_root),
        )
        print(json.dumps(snapshot, indent=2))
        return
    testing = args.action == "production-smoke"
    root = RESULTS / ("smoke" if testing else "runs") / identifier(args.run_id)
    require(root.resolve() == root, "Redirected run")
    if args.action == "verify-best":
        saved = read(root / "snapshot.json")
        require(
            saved
            == dict(
                snapshot,
                mode="formal",
                run_id=root.name,
                hardware=saved["hardware"],
                smoke_id=saved["smoke_id"],
            ),
            "Snapshot mismatch",
        )
        meta = verified(root, protocol(), manifest.digest(saved))
        _, model, audit, *_ = state
        winner_state = load_state(root, meta, METRIC)
        model.load_state_dict(winner_state["model"], strict=True)
        check_state(model, audit["tensors"])
        if (root / "sealed.json").exists():
            seal = read(root / "sealed.json")
            require(
                meta["winners"][METRIC].items() <= seal.items()
                and sha256(root / "selection.json") == seal["selection_sha256"],
                "Changed seal",
            )
        print(meta["winners"])
        return
    with lock(RESULTS / f".gpu{args.gpu}.lock"), lock(RESULTS / (".run-" + root.name)):
        free = exclusive(args.gpu, protocol()["min_free_mib"])
        device = gpu.resolve(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        info = gpu.describe(device)
        require(info["bf16"] and info["physical_gpu"] == args.gpu, "Unsupported device or precision")
        snapshot.update(hardware=info)
        if not testing:
            smoke_id = identifier(args.smoke_id)
            check_smoke(RESULTS / "smoke" / smoke_id, snapshot)
            snapshot["smoke_id"] = smoke_id
        if args.action in ("run", "production-smoke"):
            root.mkdir(parents=True, exist_ok=False)
        else:
            require(root.is_dir() and (root / "snapshot.json").is_file(), "Missing original run")
            require(
                read(root / "snapshot.json") == dict(snapshot, run_id=root.name, mode="formal"),
                "Run ID conflict",
            )
            if (root / "status.json").exists():
                require(read(root / "status.json").get("state") != "completed", "Completed run is immutable")
            require(
                not (root / "sealed.json").exists() or args.action == "evaluate", "Sealed. Use evaluate only."
            )
        set_global_determinism(protocol()["seed"])
        _atomic_json(
            root / "sessions" / (uuid.uuid4().hex + ".json"),
            dict(argv=sys.argv, started=_utc_now(), hardware=info, free_mib=free, revision=rev),
        )
        try:
            lifecycle(args, root, snapshot, state, device, gpu.Peaks(root, device))
        except BaseException:
            _atomic_json(
                root / "status.json", dict(state="failed", traceback=traceback.format_exc(), time=_utc_now())
            )
            raise
    monitor(root)
