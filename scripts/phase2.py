"""Read-only preflight, Spatial Res consistency checks, and second-phase reports."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ipt_experiments import gpu, manifest, provenance, runner, stage3  # noqa: E402
from ipt_experiments.data import _read_gray, _to_tensor  # noqa: E402
from ipt_experiments.paired_outputs import NODES  # noqa: E402
from ipt_experiments.scheduler import dry_run  # noqa: E402
from ipt_experiments.settings import (  # noqa: E402
    FULL,
    PHASE2,
    STAGE3_SHA256,
    load_experiment_config,
    load_paths,
    targets,
)
from ipt_experiments.spynet import official_state  # noqa: E402
from ipt_experiments.tables import _write_table  # noqa: E402
from ipt_experiments.training import sha256, _atomic_json  # noqa: E402

ABLATIONS = ("exp05_trcm_point_sampling", "exp06_trcm_without_explicit_differences")


def read(path):
    return json.loads(path.read_text())


def preflight(paths, expected_stage1):
    config = load_experiment_config()
    if config.get("verification_only"):
        raise ValueError("Use the extended production configuration")
    dry_run(paths, strict=True, ids=list(PHASE2))
    for path, expected in (
        (paths.stage1_checkpoint, expected_stage1),
        (paths.trcm_init_checkpoint, STAGE3_SHA256),
    ):
        if sha256(path) != expected:
            raise ValueError(f"Initialization mismatch for {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "model_D_state_dict" not in state or (
            path == paths.trcm_init_checkpoint and "model_R_state_dict" not in state
        ):
            raise ValueError(f"Incomplete Stage-3 initialization: {path}")
        print(path, expected)
    spynet = config["experiments"]["exp09_basicvsrpp_balanced"]["spynet_pretrained"]
    print("SPyNet", sha256(spynet), len(official_state(spynet)), "tensors")
    for dataset in ("general", "block_v1"):
        bound = paths.bind(dataset, paths.run_id)
        root = bound.dataset_root
        for split in ("train", "val"):
            expected = 316 if split == "val" else 1057 if dataset == "block_v1" else None
            rows = manifest.build(
                root / f"{split}_blur", root / f"{split}_sharp", root / f"{split}_mask", split, expected
            )
            if dataset == "general" and not all(r["flash_path"] for r in rows):
                raise FileNotFoundError(f"Missing General {split} flash_pixel_coords.csv")
            print(dataset, split, len(rows), manifest.digest(rows))
    centers = None
    for target in ("general", *manifest.SEVERITIES):
        rows = manifest.test_manifest(paths, target)
        ids = manifest.ids(rows)
        if (
            len(ids) != 461
            or len(set(ids)) != 461
            or any(_read_gray(Path(r["gt_path"])).shape != (512, 640) for r in rows)
        ):
            raise ValueError(f"Wrong test set for {target}")
        if target != "general":
            if centers is not None and ids != centers:
                raise ValueError("Block-v1 centers differ")
            centers = ids
        print(target, len(ids), manifest.digest(ids), manifest.digest(rows))


def frozen_evidence(paths, ids):
    evidence = {}
    for key, run_id in zip((*ABLATIONS, FULL), ids, strict=True):
        bound = paths.bind("block_v1", run_id)
        exp = runner.prepare(key, bound)
        root = bound.run(exp)
        snapshot = read(root / "config_snapshot.json")
        status = read(root / "status.json")
        if (
            snapshot["experiment_id"] != key
            or snapshot["run_id"] != run_id
            or status["state"] != "completed"
            or snapshot["verification_only"] != load_experiment_config().get("verification_only", False)
        ):
            raise ValueError(f"Wrong Stage-3 comparison run: {root}")
        init = [sha256(f) for f in (paths.stage1_checkpoint, paths.trcm_init_checkpoint)]
        if any(value not in snapshot["init_sha256"].values() for value in init):
            raise ValueError(f"Different Stage-3 initialization: {root}")
        before, after = (read(root / f"parameters_{name}.json") for name in ("start_0", "end"))
        if (
            before["frozen_sha256"] != after["frozen_sha256"]
            or before["trainable_sha256"] == after["trainable_sha256"]
        ):
            raise ValueError(f"Invalid frozen/trainable parameter audit: {root}")
        if before.get("res_sha256") != after.get("res_sha256"):
            raise ValueError(f"Spatial Res changed: {root}")
        evidence[key] = dict(
            run_id=run_id,
            frozen_sha256=before["frozen_sha256"],
            res_sha256=before.get("res_sha256"),
            initialization=init,
            revision=snapshot["training_revision"],
        )
    # Older Exp05/06 audits cover all frozen parameters, including the entire Res branch.
    if (
        len({item["frozen_sha256"] for item in evidence.values()}) != 1
        or not evidence[FULL]["res_sha256"]
        or any(item["res_sha256"] not in (None, evidence[FULL]["res_sha256"]) for item in evidence.values())
    ):
        raise ValueError("Different frozen spatial weights across Stage-3 runs")
    return evidence


def res_only(network, center):
    """Run only the frozen spatial branch, with no TRCM, detector or IMAN input."""
    first = features = network.feature_extractor(center.unsqueeze(2))
    state = None
    for block in network.SRB_blocks:
        features, state = block(features, state, first)
    hidden = network.relu(network.res_conv1(state))
    # Bypass the full network's forward hook on res_conv2.
    conv = network.res_conv2
    return torch.nn.functional.conv2d(
        network.upsample(hidden),
        conv.weight,
        conv.bias,
        conv.stride,
        conv.padding,
        conv.dilation,
        conv.groups,
    ).clamp(0, 1)


def completed(paths, key):
    exp = runner.prepare(key, paths)
    root = paths.run(exp)
    status = read(root / "status.json")
    if status["state"] != "completed" or runner.require_complete(paths, exp) != status["sha256"]:
        raise ValueError(f"Incomplete run or changed checkpoints: {root}")
    best = runner.weights(paths, exp)[0][-1]
    return exp, root, best, status["sha256"][str(best)]


def stage3_selection(root, digest, verification):
    with (root / "epochs.csv").open() as stream:
        history = list(csv.DictReader(stream))
    validation = [(float(row["val_trc"]), int(row["epoch"])) for row in history if row["val_trc"]]
    if [epoch for _, epoch in validation] != ([1, 2] if verification else [1, 5, 10]):
        raise ValueError("Unexpected validation epochs")
    if not verification and [int(r["global_step"]) for r in history] != [264 * i for i in range(1, 11)]:
        raise ValueError("Unexpected Stage-3 updates")
    value, epoch = min(validation)
    state = torch.load(root / "model_stage2/model_best_blockv1_trc.pt", map_location="cpu", weights_only=True)
    if (state["epoch"] + 1, state["best_blockv1_trc"]) != (epoch, value):
        raise ValueError("Stage-3 best checkpoint differs from validation history")
    return dict(metric="blockv1_trc", mode="min", sha256=digest, epoch=epoch, value=value)


def results(paths, key, exp, root, best_hash):
    base = paths.results_root / "evaluation" / root.relative_to(paths.results_root / "runs")
    config = load_experiment_config()
    snapshot = read(root / "config_snapshot.json")
    if key == FULL:
        selection = stage3_selection(root, best_hash, snapshot["verification_only"])
    else:
        winner = read(root / "selection.json")
        selection = dict(training=dict(metric="val_blind_psnr", **winner["selected"]))
    for target in targets(paths, exp):
        dataset = "general" if target == "general" else "block_v1"
        folders = list((base / dataset / target).glob("best-*/test/*"))
        if len(folders) != 1:
            raise ValueError(f"Missing or ambiguous {key}/{target} results")
        folder = folders[0]
        with (folder / "manifest.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        ids = manifest.ids(rows)
        if (
            len(ids) != (1 if config.get("verification_only") else 461)
            or len(ids) != len(set(ids))
            or manifest.digest(rows)[:16] != folder.name
        ):
            raise ValueError(f"Invalid evaluation manifest for {target}")
        if key == FULL:
            pair = read(folder / "paired.json")
            if pair["checkpoint_sha256"] != best_hash or pair["ids_sha256"] != manifest.digest(ids):
                raise ValueError("Different paired inputs or weights")
            for name, digest in pair["gains"].items():
                if sha256(folder / name) != digest:
                    raise ValueError("Modified gains")
        for node in NODES if key == FULL else ("",):
            path = folder / node / "summary.json"
            item = read(path)
            if node and (sha256(path) != pair["summaries"][node] or item["output"] != node):
                raise ValueError("Modified or swapped output summary")
            expected = dict(
                experiment_id=key,
                experiment=exp,
                run_id=paths.run_id,
                training_dataset=paths.training_dataset,
                test_dataset=dataset,
                severity=target,
                adaptation="none",
                split="test",
                images=len(ids),
                verification_only=config.get("verification_only", False),
                checkpoint_sha256=best_hash,
                selection=selection,
                training_revision=snapshot["training_revision"],
                ids_sha256=manifest.digest(ids),
                manifest_sha256=sha256(folder / "manifest.csv"),
            )
            if any(item[k] != value for k, value in expected.items()):
                raise ValueError(f"Invalid provenance: {path}")
            if node and item["method"] != NODES[node][0]:
                raise ValueError("Output name mismatch")
            for field in ("manifest", "metrics", "pooled", *(("per_sequence",) if node else ())):
                if sha256(item[field]) != item[field + "_sha256"]:
                    raise ValueError(f"Modified {field}: {path}")
            if target == "general":
                with (folder / "paper_format.csv").open() as stream:
                    average = list(csv.DictReader(stream))[-1]
                values = {
                    k: float(v) if v else None for k, v in average.items() if k not in ("images", "sequence")
                }
            else:
                with Path(item["pooled"]).open() as stream:
                    values = {
                        r["region"]: float(r["psnr" if node else "pooled_psnr"]) if int(r["pixels"]) else None
                        for r in csv.DictReader(stream)
                    }
            if values != item["values"]:
                raise ValueError(f"Summary values differ from statistics: {path}")
            yield path, item, rows


@torch.inference_mode()
def spatial(paths, args):
    from inference.mtrc_inference import load_formal_model

    evidence = frozen_evidence(paths, (args.exp05_run_id, args.exp06_run_id, paths.run_id))
    exp, root, best, digest = completed(paths, FULL)
    device = gpu.resolve(args.gpu)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    cfg, model = load_formal_model(
        str(root / "inference.cfg"), str(best), expect_sha=digest, device=str(device)
    )
    stage3.verify(model, cfg, "full")
    if stage3.res_hash(model) != evidence[FULL]["res_sha256"]:
        raise ValueError("Best checkpoint changed Spatial Res")
    checks = {}
    for path, item, rows in results(paths, FULL, exp, root, digest):
        if item["output"] != "spatial_res":
            continue
        marker = read(path.parent.parent / "predicted.json")
        maximum = 0.0
        for row in rows:
            raw = path.parent / "float" / (row["image"] + ".npy")
            if sha256(raw) != marker[row["image"]]["spatial_res"]["float"]:
                raise ValueError(f"Changed Spatial Res prediction: {raw}")
            saved = torch.from_numpy(np.load(raw, allow_pickle=False))
            center = _to_tensor(_read_gray(Path(row["input_path"]))).unsqueeze(0).to(device)
            independent = res_only(model.restoration_network, center)[0, 0].cpu()
            torch.testing.assert_close(saved, independent, rtol=0, atol=1e-6)
            maximum = max(maximum, float((saved - independent).abs().max()))
        checks[item["severity"]] = dict(
            ids_sha256=item["ids_sha256"],
            images=len(rows),
            max_abs_error=maximum,
            manifest_sha256=item["manifest_sha256"],
        )
    if len({c["ids_sha256"] for c in checks.values()}) != 1:
        raise ValueError("Different center lists across severities")
    report = dict(checkpoint_sha256=digest, evidence=evidence, checks=checks, revision=provenance.revision())
    _atomic_json(root / "spatial_audit.json", report)
    print(json.dumps(report, indent=2))


def tables(paths):
    sources, manifests, grouped = (
        {},
        {},
        {
            "General": [],
            "Block_v1": [],
            "Exp07_regions": [],
            "Exp07_sequence_regions": [],
            "Exp07_gains": [],
            "Exp07_sequence_gains": [],
        },
    )
    verification = load_experiment_config().get("verification_only", False)
    for key in PHASE2:
        bound = paths.bind("block_v1" if key == FULL else "general", paths.run_id)
        exp, root, best, digest = completed(bound, key)
        if key == FULL:
            audit = read(root / "spatial_audit.json")
            if audit["checkpoint_sha256"] != digest:
                raise ValueError("Spatial audit checkpoint differs")
            sources["spatial_audit"] = dict(
                path=str(root / "spatial_audit.json"), sha256=sha256(root / "spatial_audit.json")
            )
        for path, item, rows in results(bound, key, exp, root, digest):
            target = item["severity"]
            method = item["method"] if key == FULL else exp["name"]
            if manifests.setdefault(target, item["manifest_sha256"]) != item["manifest_sha256"]:
                raise ValueError(f"Different manifests: {target}")
            if (
                target != "general"
                and manifests.setdefault("block_ids", item["ids_sha256"]) != item["ids_sha256"]
            ):
                raise ValueError("Different Block-v1 centers")
            label = dict(method=method, severity=target)
            sources[f"{key}/{target}/{method}"] = dict(
                path=str(path),
                sha256=sha256(path),
                checkpoint_sha256=digest,
                selection=item["selection"],
                training_revision=item["training_revision"],
                inference_revision=item["inference_revision"],
                evaluation_revision=item["evaluation_revision"],
            )
            if target == "general":
                grouped["General"].append(dict(**label, **item["values"]))
            else:
                grouped["Block_v1"].append(
                    dict(
                        **label,
                        **{
                            k: item["values"][k]
                            for k in (
                                "full",
                                "blind",
                                "boundary",
                                "interior",
                                "depth_2_4",
                                "depth_4_6",
                                "depth_ge6",
                            )
                        },
                    )
                )
            if key == FULL:
                check = audit["checks"][target]
                if (
                    check["manifest_sha256"] != item["manifest_sha256"]
                    or check["ids_sha256"] != item["ids_sha256"]
                ):
                    raise ValueError("Spatial audit manifest differs")
                for field, table in (("pooled", "Exp07_regions"), ("per_sequence", "Exp07_sequence_regions")):
                    with Path(item[field]).open() as stream:
                        grouped[table].extend(dict(method=method, **r) for r in csv.DictReader(stream))
                if item["output"] == "full":
                    for name, table in (("pooled", "Exp07_gains"), ("per_sequence", "Exp07_sequence_gains")):
                        with (path.parent.parent / f"{name}_gains.csv").open() as stream:
                            grouped[table].extend(csv.DictReader(stream))
    out = paths.results_root / "tables" / paths.run_id / "phase2" / manifest.digest(sources)[:16]
    for name, records in grouped.items():
        _write_table(out / (name + ".csv"), records)
        if verification:
            doc = out / (name + ".md")
            doc.write_text("**SOFTWARE TEST ONLY**\n\n" + doc.read_text())
    _atomic_json(
        out / "report.json",
        dict(
            run_id=paths.run_id,
            verification_only=verification,
            sources=sources,
            manifests=manifests,
            rows={name: len(records) for name, records in grouped.items()},
        ),
    )
    print(out / "report.json")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("preflight")
    check.add_argument("--stage1-sha256", required=True)
    compare = commands.add_parser("spatial")
    compare.add_argument("--exp05-run-id", required=True)
    compare.add_argument("--exp06-run-id", required=True)
    compare.add_argument("--gpu", default="cuda:0")
    for sub in (compare, commands.add_parser("tables")):
        sub.add_argument("--run-id", required=True)
    args = parser.parse_args()
    paths = load_paths().bind("block_v1", getattr(args, "run_id", "preflight"))
    if args.command == "preflight":
        preflight(paths, args.stage1_sha256)
    elif args.command == "spatial":
        spatial(paths, args)
    else:
        tables(paths)


if __name__ == "__main__":
    main()
