"""Passive measurements for the existing Stage-3 loop."""

import hashlib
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


class EpochMeter:
    def __init__(self, trainer, epoch):
        self.trainer = trainer
        self.root = Path(trainer.config.save_dir)
        self.epoch = epoch
        self.params = [p for p in trainer.model.parameters() if p.requires_grad]
        self.report = dict(epoch=epoch)

    def observe(self, optimizer, args, kwargs):
        # optimizer_R is called after the trainer's own unscale and clipping.
        grads = [p.grad.detach() for p in self.params if p.grad is not None]
        self.norms.append(torch.stack([g.norm() for g in grads]).norm())

    @contextmanager
    def measure(self, phase):
        model = self.trainer.model
        train = phase == "training"
        if train:
            self.norms = []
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
            change = torch.stack(
                [(p.detach() - q).norm() for p, q in zip(self.params, self.initial, strict=True)]
            ).norm()
            if not torch.isfinite(norms).all() or not 0 < float(change) < float("inf"):
                raise FloatingPointError("Invalid Exp15 update")
            self.report.update(trcm_step_grad_l2=norms.tolist(), trcm_epoch_change_l2=float(change))
            del self.initial
        if buffers_sha(model) != self.buffers:
            raise RuntimeError("Unexpected buffer update")
        self.report["buffers_sha256"] = self.buffers
        _atomic_json(self.root / "telemetry" / f"e{self.epoch:04}.json", self.report)
