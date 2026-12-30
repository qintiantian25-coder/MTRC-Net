"""Passive training telemetry for the existing Stage-3 loop."""

import hashlib
import math
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from .training import _atomic_json


def buffers_sha(model):
    h = hashlib.sha256()
    for name, b in model.named_buffers():
        h.update(name.encode())
        h.update(b.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _param_group(name):
    parts = name.split(".")
    if "trc_head" in parts:
        idx = parts.index("trc_head")
        if idx + 1 < len(parts) and parts[idx + 1] == "aux_proj":
            return "trc_head.aux_proj"
        return "trc_head"
    if parts and parts[0] == "restoration_network" and len(parts) > 1:
        return parts[1]
    return parts[0] if parts else name


class EpochMeter:
    def __init__(self, trainer, epoch):
        self.trainer = trainer
        self.root = Path(trainer.config.save_dir)
        self.epoch = epoch
        named = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
        self.param_names = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.groups = [_param_group(n) for n in self.param_names]
        self.group_names = sorted(set(self.groups))
        self.report = dict(epoch=epoch)

    def _sample_outputs(self):
        rn = self.trainer.model.restoration_network
        last = getattr(rn.trcm_module, "last", {}) or {}
        out = {}
        with torch.no_grad():
            delta = last.get("delta_scale")
            sf = last.get("s_final")
            wc = last.get("warped_corr")
            res = getattr(rn, "_res_baseline", None)
            dt = getattr(rn, "_trc_delta", None)
            for key, t in (("delta", delta), ("sfinal", sf), ("warped_corr", wc),
                           ("res", res), ("delta_T", dt)):
                if t is None:
                    continue
                x = t.detach().float()
                out[f"out_{key}_mean"] = float(x.mean().item())
                out[f"out_{key}_std"] = float(x.std(unbiased=False).item()) if x.numel() > 1 else 0.0
                out[f"out_{key}_absmax"] = float(x.abs().max().item())
            if delta is not None:
                out["out_delta_gt1_frac"] = float((delta.detach() > 1).float().mean().item())
            if sf is not None:
                out["out_sfinal_gt1_frac"] = float((sf.detach() > 1).float().mean().item())
            if wc is not None:
                out["out_warped_corr_gt1_frac"] = float((wc.detach() > 1).float().mean().item())
        return out

    def observe(self, optimizer, args, kwargs):
        # optimizer_R is called after the trainer's own unscale and clipping.
        grads = [p.grad.detach() for p in self.params if p.grad is not None]
        self.norms.append(torch.stack([g.norm() for g in grads]).norm())
        # Group gradient norms (read-only, kept on device until epoch end).
        gsq = {g: [] for g in self.group_names}
        for name, p in zip(self.param_names, self.params, strict=True):
            if p.grad is not None:
                gsq[_param_group(name)].append(p.grad.detach().float().pow(2).sum())
        dev = self.params[0].device if self.params else torch.device("cpu")
        for g in self.group_names:
            vals = gsq[g]
            self.group_grads[g].append(torch.stack(vals).sum().sqrt() if vals else torch.zeros((), device=dev))
        step_idx = len(self.norms) - 1
        if step_idx % 10 == 0:
            try:
                sample = self._sample_outputs()
                sample["step_index"] = step_idx
                self.output_samples.append(sample)
            except Exception as exc:  # telemetry must never alter training behavior
                self.output_samples.append({"step_index": step_idx, "telemetry_error": str(exc)})

    @contextmanager
    def measure(self, phase):
        model = self.trainer.model
        train = phase == "training"
        if train:
            self.norms = []
            self.group_grads = {g: [] for g in self.group_names}
            self.output_samples = []
            self.initial = [p.detach().clone() for p in self.params]
            self.buffers = buffers_sha(model)
            handle = self.trainer.optimizer_R.register_step_pre_hook(self.observe)
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            if train:
                handle.remove()
        torch.cuda.synchronize()
        self.report[phase + "_seconds"] = time.perf_counter() - start
        if train:
            norms = torch.stack(self.norms)
            changes = [(p.detach() - q).norm() for p, q in zip(self.params, self.initial, strict=True)]
            change = torch.stack(changes).norm()
            if not torch.isfinite(norms).all() or not 0 < float(change) < float("inf"):
                raise FloatingPointError("Invalid Exp15 update")
            group_change = {g: 0.0 for g in self.group_names}
            for g, ch in zip(self.groups, changes, strict=True):
                group_change[g] += float(ch.item() ** 2)
            group_change = {g: math.sqrt(v) for g, v in group_change.items()}
            group_steps = {
                g: [float(v.item()) for v in vals] for g, vals in self.group_grads.items()
            }
            self.report.update(
                trcm_step_grad_l2=norms.tolist(),
                trcm_epoch_change_l2=float(change),
                trcm_param_group_names=self.group_names,
                trcm_param_group_change_l2=group_change,
                trcm_param_group_step_grad_l2=group_steps,
                trcm_param_group_grad_mean={
                    g: (sum(v) / len(v) if v else 0.0) for g, v in group_steps.items()
                },
                trcm_param_group_grad_max={
                    g: (max(v) if v else 0.0) for g, v in group_steps.items()
                },
                output_telemetry_samples=self.output_samples,
                trainable_param_count=sum(p.numel() for p in self.params if p.requires_grad),
            )
            del self.initial
        if buffers_sha(model) != self.buffers:
            raise RuntimeError("Unexpected buffer update")
        self.report["buffers_sha256"] = self.buffers
        _atomic_json(self.root / "telemetry" / f"e{self.epoch:04}.json", self.report)
