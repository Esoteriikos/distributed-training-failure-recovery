"""The tolerance of the job tests has to tell a correct recovery from a wrong one."""

import pytest
import torch

from agent import TOLERANCE
from dtfr.data import GlobalBatchSampler, encode, load_text
from dtfr.model import ModelConfig, build_model
from dtfr.sharding import ShardedAdam

STEPS, FAILURE = 14, 6  # as in test_recovery.py


def losses(after_failure=None, batch_shift=0):
    data = encode(load_text("sonnets"), 16)
    sampler = GlobalBatchSampler(data.n_windows, 12, seed=1)
    cpu = torch.device("cpu")
    model = build_model(ModelConfig(len(data.vocab), 16, 16, 2, 1), 1, cpu)
    opt = ShardedAdam(model, 0, 1, lr=0.003)
    out = []
    for step in range(STEPS):
        if step == FAILURE and after_failure:
            after_failure(opt)
        shift = batch_shift if step >= FAILURE else 0
        x, y = data.batch(sampler.global_indices(step + shift))
        opt.zero_grad()
        loss = model(x, y) / 12
        loss.backward()
        opt.step()
        out.append(loss.item())
    return torch.tensor(out)


def zero_moments(part):
    def change(opt):
        for i, s in opt.slots.items():
            if i % part == 0:
                opt.flat[s] = 0

    return change


@pytest.mark.parametrize("part", [1, 3])
def test_lost_moments_show(part):
    assert (losses() - losses(zero_moments(part))).abs().max() > 3 * TOLERANCE


def test_wrong_update_count_shows():
    def restart_count(opt):
        opt.updates = 0

    assert (losses() - losses(restart_count)).abs().max() > 3 * TOLERANCE


def test_skipped_batch_shows():
    assert (losses() - losses(batch_shift=1)).abs().max() > 3 * TOLERANCE
