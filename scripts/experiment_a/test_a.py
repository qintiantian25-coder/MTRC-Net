"""Unit tests with temporary data. No weights, dataset, GPU, or training required."""

import copy
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_assets as assets
import a_metrics as m
import a_report
import run
import verify


def sample(offset=0):
    gt = np.zeros((128, 128), np.uint8)
    gt[:] = 100
    blind = np.zeros_like(gt, bool)
    blind[20:80, 20:80] = True
    spatial = np.full_like(gt, 0.25, dtype=np.float32)
    gate = blind.copy()
    gate[:40] = False
    delta = np.full_like(spatial, 0.10 + offset)
    return m.frame(gt, blind, spatial, np.clip(spatial + gate * delta, 0, 1), delta, gate, gate)


def fake_pass(model, x, mode, cfg):
    assert mode == "original_fp32" and x.dtype == torch.float32 and x.shape == (1, 1, 5, 512, 640)
    assert not torch.is_grad_enabled()
    r = x[:, :, 2]
    b = torch.zeros_like(r)
    b[:, :, 90:200, :] = 1
    d = torch.full_like(r, model)
    return dict(res=r, Y_Res=r, M_b=b, B_pred=b, delta_T=d, Y_final=(r + b * d).clamp(0, 1))


class AuditTest(unittest.TestCase):
    def test_pool(self):
        a = sample()[0]
        b = sample(0.25)[0]
        combo = m.pooled([a, b])
        for key in m.REGIONS:
            r = combo[key]
            s = a[key]["net_sse"] + b[key]["net_sse"]
            self.assertAlmostEqual(r["net_psnr"], 10 * math.log10(255**2 * r["pixels"] / s))
            self.assertAlmostEqual(r["net_sse"], r["net_on_sse"] + r["net_off_sse"], places=6)
            self.assertEqual(r["net_off_sse"], r["res_off_sse"])
        self.assertAlmostEqual(combo["blind"]["coverage"], 2 / 3)
        self.assertNotAlmostEqual(
            combo["blind"]["net_psnr"], sum(m.pooled([x])["blind"]["net_psnr"] for x in (a, b)) / 2
        )

    def test_tail(self):
        e = np.array([0] * 99 + [9, 9, 9], float)
        gate = np.zeros(102, bool)
        gate[99] = True
        t = m.tail(e, 100.0, gate)
        self.assertEqual(t["top1_pixels"], 2)
        self.assertEqual(t["top1_on_sse"], 9)
        self.assertEqual(t["top1_off_sse"], 9)
        self.assertAlmostEqual(t["top1_deep_share"], 2 / 3)
        self.assertAlmostEqual(t["top1_full_share"], 0.18)
        self.assertAlmostEqual(t["fraction_for_half_sse"], 2 / 102)
        self.assertIsNone(m.tail(np.zeros(102), 0.0, gate)["top1_deep_share"])
        self.assertIsNone(m.tail(e[:0], 0.0, gate[:0])["median_abs_error"])

    def test_classes(self):
        for offset in (0.01, -0.25, 0.3, 1.2):
            primitive, d = sample(offset)
            stats = m.pooled([primitive])
            t = m.deep_stats(d, stats)
            parts = ["missed", "opposite", "short", "excess", "exact"]
            self.assertEqual(sum(t[k + "_pixels"] for k in parts), t["pixels"])
            self.assertAlmostEqual(sum(t[k + "_sse"] for k in parts), t["deep_sse"], places=6)
            self.assertEqual(t["missed_sse"], stats[m.DEEP]["net_off_sse"])

    def test_invalid_gate_and_precision(self):
        gt = np.zeros((128, 128), np.uint8)
        z = gt.astype(np.float32)
        off = gt.astype(bool)
        for s, f in [(z.astype(float), z), (z, z + 1)]:
            with self.assertRaises(ValueError):
                m.frame(gt, off, s, f, z, off, off)
        a, _ = m.frame(gt, off, z, z, z, off, off)
        self.assertIsNone(m.pooled([a])["blind"]["net_psnr"])

    def test_decision(self):
        data = dict(
            epoch=1,
            regions={
                s: {
                    k: dict(net_psnr=25.0, net_sse=10, net_off_sse=1, ideal_gain_ceiling_db=10.0)
                    for k in m.REGIONS
                }
                for s in ("all", "001", "002")
            },
        )
        b = copy.deepcopy(data)
        b["epoch"] = 10
        for k in m.RULE:
            b["regions"]["all"][k]["net_psnr"] += 0.1
        c = copy.deepcopy(b)
        c["epoch"] = 0
        self.assertEqual(m.decide(dict(E1=data, H0=c, E10=b))["selected"], "H0")
        b["regions"]["002"]["full"]["net_psnr"] -= 0.11
        self.assertIsNone(m.decide(dict(E1=data, E10=b))["selected"])
        data["regions"]["all"][m.DEEP]["ideal_gain_ceiling_db"] = 0.04
        self.assertEqual(m.decide(dict(E1=data))["ceiling_blocks"], [m.DEEP])
        data["regions"]["001"]["full"]["net_psnr"] = None
        with self.assertRaises(ValueError):
            m.decide(dict(E1=data))

    def test_no_other_split(self):
        for s in ("test_severity", "test_blur", "Q30", "evaluation", "test_mask"):
            with self.assertRaises(ValueError):
                assets.safe(Path("/tmp") / s / "abc")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "val_blur").symlink_to(root / "test_blur")
            with self.assertRaises(ValueError):
                assets.val_files(root)

    def test_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "candidate.pt"
            fake = {"weight": torch.zeros(1)}
            torch.save(
                dict(
                    epoch=4,
                    global_step=1320,
                    variant="full",
                    best_blockv1_trc_epoch=0,
                    best_blockv1_trc=0.5,
                    optimizer_R_state_dict={"state": {0: fake}},
                    model_D_state_dict=fake,
                    model_R_state_dict=fake,
                ),
                p,
            )
            h = assets.sha256(p)
            self.assertEqual(assets.checkpoint(p, h, 5, {1: 0.5})["source_epoch"], 5)
            for digest, epoch in [("a" * 64, 5), (h, 1), (h, 10), (h, 0)]:
                with self.assertRaises(ValueError):
                    assets.checkpoint(p, digest, epoch, {1: 0.5})
            assets.save(root / "guard.json", dict(x=1))
            with self.assertRaises(FileExistsError):
                assets.save(root / "guard.json", dict(x=2))

    def test_pipeline_and_report(self):
        # Two synthetic frames exercise the real FP32 wrapper, region code and original L_TRC.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cfg = SimpleNamespace(s2_blockv1_central_size=128, s2_trc_region_mode="blind", s2_trc_lambda0=0.2)
            gt = np.full((512, 640), 170, np.uint8)
            blind = np.zeros_like(gt, bool)
            blind[130:300, 150:400] = True
            rows = [
                dict(sequence=seq, image=seq + "/3.png", **{k: tmp for k in run.KEYS})
                for seq in ("001", "002")
            ]
            counts = {k: int(v.sum() * 2) for k, v in m.masks_for(blind)[0].items()}
            results, entries, shared = {}, {}, {}
            ref = []
            with (
                patch.object(run, "ground_truth", return_value=(gt, blind)),
                patch.object(run, "input_image", return_value=np.full_like(gt, 0.25, dtype=np.float32)),
                patch.object(run, "infer_window", side_effect=fake_pass) as call,
                patch.object(assets, "REG_COUNTS", counts),
            ):
                sizes = run.geometry(rows)
                for k, epoch, model in (("H0", 0, 0.09), ("E1", 1, 0.1), ("E10", 10, 0.07)):
                    folder = out / k
                    folder.mkdir()
                    result = run.collect(folder, k, model, cfg, rows, torch.device("cpu"), ref)
                    entries[k] = dict(
                        epoch=epoch,
                        source_epoch=epoch,
                        source_step=264 * epoch,
                        d_tensors=1,
                        r_tensors=1,
                        path=tmp,
                        sha256=k,
                    )
                    result.update(epoch=epoch, sha256=k, seconds=0.1, peak_reserved_mib=0)
                    assets.save(folder / "score.json", result)
                    assets.save(
                        folder / "loaded.json",
                        dict(**entries[k], strict_tensor_match=True, missing=[], unexpected=[]),
                    )
                    results[k] = verify.recheck(folder, entries[k], [r["image"] for r in rows], sizes, shared)
                self.assertEqual(call.call_count, 6)
                ref[0]["Y_Res"] = "different"
                with self.assertRaisesRegex(ValueError, "differs from H0"):
                    run.collect(out, "E1", 0.1, cfg, rows, torch.device("cpu"), ref)
            audit = dict(
                run_id="temporary",
                training_head="simulation",
                stage1=entries["H0"],
                checkpoints=entries,
                e5=dict(included=False, reason="E5 unavailable"),
                history_trc={},
                historical_validation={},
            )
            protocol = dict(
                run="temporary",
                priority=list(m.RULE),
                promotion_db=m.RULE,
                code=dict(head="simulation"),
                audit=audit,
                validation=dict(ids_sha256="temporary"),
            )
            text = a_report.report(protocol, results, m.decide(results))
            for word in ("E5 未复评", "Depth ≥6", "Spatial Res", "实验 B", "实验 C", "序列 001", "序列 002"):
                self.assertIn(word, text)
            run.seal(out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
