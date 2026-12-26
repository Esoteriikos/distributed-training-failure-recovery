"""Snapshots, re-sharding and disk checkpoints, with every rank as a thread."""

import json
import queue
import threading

import pytest
import torch

from dtfr import checkpoint
from dtfr.comm import PeerLost
from dtfr.model import ModelConfig, build_model
from dtfr.sharding import ShardedAdam
from dtfr.snapshots import ShardLost, Snapshots, find_holders, move_shards

CPU = torch.device("cpu")
MODEL = ModelConfig(vocab_size=20, context=8, d_model=16, n_heads=2, n_layers=2)


class ThreadComm:
    """The Comm interface over queues. `broken` ranks fail in the exchange."""

    def __init__(self, members, rank, pipes, broken=False):
        self.members, self.rank, self.world = members, rank, len(members)
        self.pipes, self.broken, self.device = pipes, broken, CPU

    def exchange(self, sends, recvs):
        if self.broken:
            raise PeerLost("test")
        for t, peer in sends:
            self.pipes[self.rank, peer].put(t.clone())
        for t, peer in recvs:
            t.copy_(self.pipes[peer, self.rank].get(timeout=20))

    def sync(self):
        pass

    confirm = sync


def on_ranks(members, fn, broken=()):
    n = len(members)
    pipes = {(a, b): queue.Queue() for a in range(n) for b in range(n)}
    out, errors = {}, []

    def call(rank):
        try:
            comm = ThreadComm(members, rank, pipes, broken=members[rank] in broken)
            out[members[rank]] = fn(members[rank], comm)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=call, args=(r,)) for r in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return out


def moments(step):
    """The optimizer state the whole job should have after `step`: distinct per element."""
    gen = torch.Generator().manual_seed(step)
    model = build_model(MODEL, 0, CPU)
    return [torch.rand(2 * p.numel(), generator=gen) for p in model.parameters()]


def make_rank(rank, world, step=None):
    model = build_model(MODEL, step or 0, CPU)
    opt = ShardedAdam(model, rank, world, lr=1e-3)
    if step is not None:
        opt.updates = step
        whole = moments(step)
        for i, s in opt.slots.items():
            opt.flat[s] = whole[i]
    return model, opt


def assert_state(opt, step):
    whole = moments(step)
    assert opt.updates == step
    for i, s in opt.slots.items():
        assert torch.equal(opt.flat[s], whole[i])


def snapshot_all(world, steps):
    snaps = {w: Snapshots(CPU) for w in range(world)}
    for step in steps:

        def take(w, comm, step=step):
            snaps[w].take(step, *make_rank(comm.rank, comm.world, step), comm)

        on_ranks(list(range(world)), take)
    return snaps


@pytest.mark.parametrize("world,dead", [(2, [0]), (2, [1]), (4, [0]), (4, [3]), (5, [1, 3])])
def test_survivors_rebuild_all_optimizer_state(world, dead):
    snaps = snapshot_all(world, [5, 6])
    survivors = [w for w in range(world) if w not in dead]

    def restore(w, comm):
        _, opt = make_rank(comm.rank, comm.world)
        snap = snaps[w].roll_back(1)
        opt.updates = snap.updates
        move_shards(snap, opt, comm)
        assert_state(opt, 6)
        return list(opt.slots)

    owned = on_ranks(survivors, restore)
    assert sorted(sum(owned.values(), [])) == list(range(len(moments(0))))


def test_interrupted_exchange_keeps_the_previous_snapshot():
    """Rank 1 misses snapshot 2. The others roll back to the one that everybody has."""
    snaps = snapshot_all(3, [5, 6])

    def take(w, comm):
        try:
            snaps[w].take(7, *make_rank(comm.rank, comm.world, 7), comm)
        except PeerLost:
            pass

    # Rank 2 waits for a shard from rank 1 that never comes, so give it one by hand.
    pipes = {(a, b): queue.Queue() for a in range(3) for b in range(3)}
    pipes[1, 2].put(make_rank(1, 3, 7)[1].flat)
    pipes[1, 0].put(torch.empty(0))
    for w in (0, 2, 1):
        if w == 0:
            pipes[2, 0].put(make_rank(2, 3, 7)[1].flat)
        take(w, ThreadComm([0, 1, 2], w, pipes, broken=w == 1))
    newest = [snaps[w].newest.seq for w in range(3)]
    assert newest == [2, 1, 2]
    for w in range(3):
        assert snaps[w].roll_back(min(newest)).step == 6

    def restore(w, comm):
        _, opt = make_rank(comm.rank, comm.world)
        snap = snaps[w].newest
        opt.updates = snap.updates
        move_shards(snap, opt, comm)
        assert_state(opt, 6)

    on_ranks([0, 1], restore)


def test_neighbours_dying_together_lose_a_shard():
    assert find_holders([4, 5, 7], [4, 7]) == [0, 1, 1]
    assert find_holders([4, 5, 7], [4, 5]) == [0, 1, 0]
    with pytest.raises(ShardLost):
        find_holders([0, 1, 2, 3], [0, 3])


def write_all(root, world, step, gen=0):
    for rank in reversed(range(world)):
        writer = checkpoint.Checkpointer(root, gen, rank, world, CPU)
        writer.save(step, *make_rank(rank, world, step))
        writer.wait()


@pytest.mark.parametrize("before,after", [(4, 4), (4, 3), (2, 1), (3, 5)])
def test_checkpoint_loads_at_another_world_size(tmp_path, before, after):
    write_all(tmp_path, before, step=9)
    (found,) = checkpoint.list_complete(tmp_path)
    reference = build_model(MODEL, 9, CPU)
    for rank in range(after):
        model, opt = make_rank(rank, after)
        checkpoint.load(found, model, opt)
        assert_state(opt, 9)
        for a, b in zip(model.parameters(), reference.parameters(), strict=True):
            assert torch.equal(a, b)


def test_incomplete_checkpoints_are_ignored(tmp_path):
    write_all(tmp_path, 2, step=5)
    write_all(tmp_path, 2, step=10)
    (tmp_path / "step_00000010_gen000000" / "shard_1.pt").unlink()
    assert [c.step for c in checkpoint.list_complete(tmp_path)] == [5]


def test_later_generation_wins_and_old_checkpoints_go(tmp_path):
    write_all(tmp_path, 3, step=20, gen=0)
    write_all(tmp_path, 2, step=10, gen=1)
    assert [(c.gen, c.step) for c in checkpoint.list_complete(tmp_path)] == [(0, 20), (1, 10)]
    write_all(tmp_path, 2, step=20, gen=1)
    assert [(c.gen, c.step) for c in checkpoint.list_complete(tmp_path)] == [(1, 10), (1, 20)]
    meta = json.loads((tmp_path / "step_00000020_gen000001" / "meta.json").read_text())
    assert meta["world"] == 2
