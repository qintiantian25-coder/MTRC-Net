import random

import numpy as np
import torch

from ipt_experiments.training import (
    _load_checkpoint,
    _make_payload,
    _model_state,
    _restore_rng,
    _save_checkpoint,
)


def test_baseline_checkpoint_restores_model_optimizer_progress_and_rng(tmp_path):
    model = torch.nn.Linear(3, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    optimizer.zero_grad()
    model(torch.ones(2, 3)).sum().backward()
    optimizer.step()

    experiment = {"model": "bpcnet", "learning_rate": 0.004}
    payload = _make_payload(
        model, optimizer, scaler, epoch=7, step=29, best_mae=1.25,
        experiment_config=experiment,
    )
    expected_rng = (random.random(), float(np.random.random()), torch.rand(1))
    path = tmp_path / "last.pt"
    _save_checkpoint(path, payload)

    restored_model = torch.nn.Linear(3, 1)
    restored_optimizer = torch.optim.Adam(restored_model.parameters(), lr=0.9)
    restored_scaler = torch.amp.GradScaler("cuda", enabled=False)
    state = _load_checkpoint(path, torch.device("cpu"))
    restored_model.load_state_dict(_model_state(state))
    restored_optimizer.load_state_dict(state["optimizer_state_dict"])
    restored_scaler.load_state_dict(state["scaler_state_dict"])
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    _restore_rng(state)
    actual_rng = (random.random(), float(np.random.random()), torch.rand(1))

    assert state["epoch"] == 7
    assert state["global_step"] == 29
    assert state["best_val_mae"] == 1.25
    assert state["experiment_config"] == experiment
    assert state["scheduler_state_dict"] is None
    assert restored_optimizer.param_groups[0]["lr"] == 0.004
    assert restored_optimizer.state
    for expected, actual in zip(expected_rng, actual_rng):
        if torch.is_tensor(expected):
            torch.testing.assert_close(expected, actual)
        else:
            assert expected == actual
    for expected, actual in zip(model.parameters(), restored_model.parameters()):
        torch.testing.assert_close(expected, actual)
