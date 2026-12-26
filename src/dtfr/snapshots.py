"""In-memory snapshots with a copy of each optimizer shard on the next rank.

Every M steps each rank copies the model and its own shard to host memory and sends its
shard to the next rank in a ring. After a failure each shard is still held by its owner or
by the owner's right-hand neighbour, unless both died.

A rank can die in the middle of the exchange, which leaves some survivors with the new
snapshot and some without it. Each rank therefore keeps the last two, and the survivors
agree on the newest one they all have. Two are enough: nobody can start snapshot k+1
before the steps after snapshot k have completed, and those need every rank.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .comm import Comm
from .sharding import ShardedAdam, ShardLayout, flatten


class ShardLost(RuntimeError):
    """Some shard is on no survivor: its owner and the neighbour are both gone."""


@dataclass
class Snapshot:
    seq: int
    step: int
    updates: int
    members: list[int]  # worker ids in the rank order of `layout`
    layout: ShardLayout
    model: Tensor
    shards: dict[int, Tensor]  # rank in `members` -> flat shard


def host_buffer(size: int, device: torch.device) -> Tensor:
    return torch.empty(size, pin_memory=device.type == "cuda")


class Snapshots:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.kept: list[Snapshot] = []

    @property
    def newest(self) -> Snapshot:
        return self.kept[-1]

    @torch.no_grad()
    def take(self, step: int, model: nn.Module, opt: ShardedAdam, comm: Comm) -> None:
        seq = self.newest.seq + 1 if self.kept else 0
        spare = self.kept.pop(0) if len(self.kept) == 2 else None
        pool = [spare.model, *spare.shards.values()] if spare else []

        def to_host(t: Tensor) -> Tensor:
            fit = next((k for k, b in enumerate(pool) if b.numel() == t.numel()), None)
            buf = host_buffer(t.numel(), self.device) if fit is None else pool.pop(fit)
            return buf.copy_(t, non_blocking=True)

        shards = {comm.rank: to_host(opt.flat)}
        if comm.world > 1:
            left = (comm.rank - 1) % comm.world
            right = (comm.rank + 1) % comm.world
            incoming = torch.empty(opt.layout.shard_size(left), device=self.device)
            comm.exchange([(opt.flat, right)], [(incoming, left)])
            shards[left] = to_host(incoming)
        model_copy = to_host(flatten(list(model.parameters())))
        comm.sync()
        comm.confirm()
        self.kept.append(
            Snapshot(seq, step, opt.updates, list(comm.members), opt.layout, model_copy, shards)
        )

    def roll_back(self, seq: int) -> Snapshot:
        self.kept = [s for s in self.kept if s.seq <= seq]
        if not self.kept or self.newest.seq != seq:
            raise ShardLost(f"snapshot {seq} is not held here")
        return self.newest


def find_holders(old: list[int], new: list[int]) -> list[int]:
    """For each rank of `old`, the rank in `new` that holds its shard."""
    holders = []
    for rank, worker in enumerate(old):
        neighbour = old[(rank + 1) % len(old)]
        if worker in new:
            holders.append(new.index(worker))
        elif neighbour in new:
            holders.append(new.index(neighbour))
        else:
            raise ShardLost(f"workers {worker} and {neighbour} are both gone")
    return holders


def new_layout(snap: Snapshot, members: list[int]) -> ShardLayout:
    return snap.layout.after_loss([snap.members.index(w) for w in members])


def plan_moves(old: ShardLayout, holders: list[int], new: ShardLayout) -> list[tuple[int, int]]:
    """For each parameter, the rank that holds its state and the rank that will own it.
    `holders` is the outcome of `find_holders`; both ranks count in the new group."""
    return [(holders[a], b) for a, b in zip(old.owners, new.owners, strict=True)]


def move_shards(snap: Snapshot, opt: ShardedAdam, comm: Comm) -> int:
    """Fill `opt.flat` for the new world size from the shards the survivors hold. Returns
    the number of elements this rank sent."""
    old_slots = [snap.layout.slots(r) for r in range(snap.layout.world)]
    holders = find_holders(snap.members, comm.members)
    sends, recvs = [], []
    # Every rank walks the parameters in the same order, so the k-th send between a pair
    # of ranks always meets the k-th receive.
    for i, (src, dst) in enumerate(plan_moves(snap.layout, holders, opt.layout)):
        old_owner = snap.layout.owners[i]
        if comm.rank == src:
            piece = snap.shards[old_owner][old_slots[old_owner][i]]
            if src == dst:
                opt.flat[opt.slots[i]].copy_(piece, non_blocking=True)
            else:
                sends.append((piece.to(comm.device, non_blocking=True), dst))
        elif comm.rank == dst:
            recvs.append((opt.flat[opt.slots[i]], src))
    comm.exchange(sends, recvs)
    comm.sync()
    return sum(t.numel() for t, _ in sends)
