"""Map CLI/nvidia-smi physical IDs to torch logical IDs by GPU UUID."""

import csv
import json
import os
import subprocess
from contextlib import contextmanager

import torch


def devices():
    if not torch.cuda.is_available():
        return {}
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    inventory = {uuid.strip().lower(): int(index) for index, uuid in csv.reader(raw.splitlines())}
    result = {}
    for logical in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(logical)
        uuid = "GPU-" + str(prop.uuid).lower().removeprefix("gpu-")
        physical = inventory.get(uuid.lower())
        if physical is None or physical in result:
            raise RuntimeError(f"Cannot match visible CUDA device {logical} ({uuid}) to nvidia-smi")
        result[physical] = dict(
            physical_gpu=physical,
            logical_gpu=logical,
            uuid=uuid,
            gpu_name=prop.name,
            cuda_version=torch.version.cuda,
        )
    return result


def resolve(request):
    if str(request) == "cpu":
        return torch.device("cpu")
    available = devices()
    if request in (None, "auto"):
        return torch.device("cuda:0" if available else "cpu")
    index = int(str(request).removeprefix("cuda:"))
    if index not in available:
        raise ValueError(f"Physical GPU {index} is not visible, available: {sorted(available)}")
    return torch.device("cuda", available[index]["logical_gpu"])


def describe(device):
    if device.type == "cpu":
        return dict(
            physical_gpu=None, logical_gpu=None, gpu_name="CPU", cuda_version=torch.version.cuda, bf16=False
        )
    item = next(item for item in devices().values() if item["logical_gpu"] == device.index)
    with torch.cuda.device(device):
        return dict(
            item,
            bf16=torch.cuda.is_bf16_supported(including_emulation=False),
            cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        )


class Peaks:
    def __init__(self, root, device):
        self.device = device
        self.path = root / "gpu.json"
        self.info = describe(device)

    @contextmanager
    def measure(self, phase):
        from .training import _atomic_json

        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        try:
            yield
        finally:
            record = json.loads(self.path.read_text()) if self.path.exists() else {}
            allocated = torch.cuda.max_memory_allocated(self.device) if cuda else 0
            reserved = torch.cuda.max_memory_reserved(self.device) if cuda else 0
            sample = dict(self.info, peak_allocated_mib=allocated / 2**20, peak_reserved_mib=reserved / 2**20)
            if phase not in record or allocated >= record[phase]["peak_allocated_mib"] * 2**20:
                record[phase] = sample
            record["last_device"] = self.info
            _atomic_json(self.path, record)
