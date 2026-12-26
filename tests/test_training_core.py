import random

import pytest
import torch

from dtfr.config import Fault, parse_fault
from dtfr.data import GlobalBatchSampler, encode, load_text
from dtfr.model import ModelConfig, build_model
from dtfr.sharding import ShardedAdam, ShardLayout, flatten, unflatten_into

CPU = torch.device("cpu")
MODEL = ModelConfig(vocab_size=20, context=8, d_model=16, n_heads=2, n_layers=1)


@pytest.mark.parametrize("world", [1, 2, 3, 5, 8])
def test_ranks_split_the_same_global_batch(world):
    sampler = GlobalBatchSampler(n_windows=100, global_batch=12, seed=3)
    for step in (0, 7, 8, 30):  # 8 steps per epoch
        whole = sampler.global_indices(step).tolist()
        parts = [sampler.rank_indices(step, r, world).tolist() for r in range(world)]
        assert sorted(sum(parts, [])) == sorted(whole)
        assert len(set(whole)) == 12


def test_sampler_visits_each_window_once_per_epoch():
    sampler = GlobalBatchSampler(n_windows=96, global_batch=12, seed=3)
    seen = torch.cat([sampler.global_indices(s) for s in range(8)])
    assert sorted(seen.tolist()) == list(range(96))
    assert sampler.global_indices(8).tolist() != sampler.global_indices(0).tolist()


def test_targets_are_inputs_shifted_by_one():
    data = encode(load_text("sonnets"), context=8)
    x, y = data.batch(torch.tensor([0, 5, data.n_windows - 1]))
    assert torch.equal(x[:, 1:], y[:, :-1])


@pytest.mark.parametrize("world", [1, 2, 3, 7, 40])
def test_layout_owns_every_parameter_once(world):
    sizes = [500, 3, 3, 120, 64, 64, 1, 900]
    layout = ShardLayout(sizes, world)
    owned = [i for r in range(world) for i in layout.slots(r)]
    assert sorted(owned) == list(range(len(sizes)))
    for r in range(world):
        slots = list(layout.slots(r).values())
        assert sum(s.stop - s.start for s in slots) == layout.shard_size(r)
        assert all(a.stop == b.start for a, b in zip(slots, slots[1:], strict=False))


def test_adam_matches_torch():
    """Both get the same gradients. With gradients from backward() the comparison would be
    about the key bias, whose true gradient is zero: Adam scales its rounding noise up."""
    ours, ref = (build_model(MODEL, 1, CPU) for _ in range(2))
    opt, ref_opt = ShardedAdam(ours, 0, 1, lr=1e-2), torch.optim.Adam(ref.parameters(), lr=1e-2)
    g = torch.Generator().manual_seed(0)
    for _ in range(5):
        for a, b in zip(ours.parameters(), ref.parameters(), strict=True):
            a.grad = torch.randn(a.shape, generator=g)
            b.grad = a.grad.clone()
        opt.step()
        ref_opt.step()
    for a, b in zip(ours.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_flatten_round_trip():
    a, b = build_model(MODEL, 1, CPU), build_model(MODEL, 2, CPU)
    unflatten_into(flatten(list(a.parameters())), list(b.parameters()))
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


def test_fault_syntax():
    rng = random.Random(0)
    assert parse_fault("kill@7:1", 20, 4, rng) == Fault("kill", 7, 1)
    assert parse_fault("slow@3:0:50", 20, 4, rng) == Fault("slow", 3, 0, 50)
    f = parse_fault("hang@*", 20, 4, rng)
    assert 2 <= f.step < 20 and 0 <= f.worker < 4
    assert parse_fault("hang@r2:3", 20, 4, rng) == Fault("hang", 0, 3, recovery=2)
    for bad in (
        "kill@r0:1",
        "kill@r1",
        "slow@r1:1",
        "kill",
        "burn@3",
        "kill@30",
        "kill@3:9",
        "kill@3:1:2:3",
    ):
        with pytest.raises(ValueError):
            parse_fault(bad, 20, 4, rng)
