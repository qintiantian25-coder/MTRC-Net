"""Source and strict compatibility checks for the pinned MMEditing SPyNet."""

import hashlib
from pathlib import Path

import torch

URL = "https://download.openmmlab.com/mmediting/restorers/basicvsr/spynet_20210409-c6c1bd09.pth"
SHA256 = "c6c1bd09b52d05ba17f3e701f549d6faf5e314aabce8ae462c1c171a8d6c4914"


def official_state(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing official SPyNet: {path}. Download {URL} or explicitly select random"
        )
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Official SPyNet SHA256 mismatch: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def verify_loaded(module, state):
    # MMEditing loads its parameters strictly before registering mean and std as buffers.
    params = dict(module.named_parameters())
    missing, unexpected = sorted(params.keys() - state.keys()), sorted(state.keys() - params.keys())
    if missing or unexpected:
        raise ValueError(f"SPyNet missing={missing} unexpected={unexpected}")
    for name, value in params.items():
        if not torch.equal(value.detach().cpu(), state[name]):
            raise ValueError(f"SPyNet parameter mismatch: {name}")
    return dict(
        url=URL,
        sha256=SHA256,
        tensors=len(params),
        parameters=sum(p.numel() for p in params.values()),
        missing=missing,
        unexpected=unexpected,
    )
