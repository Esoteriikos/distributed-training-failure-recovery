"""Who owns which parameter's optimizer state, and Adam over one rank's share.

Every rank holds the full model (DDP keeps it replicated) and the Adam moments of the
parameters it owns, as in ZeRO stage 1. Ownership is a pure function of the parameter
sizes and the world size, so every rank and every checkpoint reader agrees on it without
communication.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import cached_property

import torch
import torch.distributed as dist
from torch import Tensor, nn


class ShardLayout:
    """A shard is one flat tensor [m_a, v_a, m_b, v_b, ...] over the owned parameters."""

    def __init__(self, sizes: Sequence[int], world: int) -> None:
        self.sizes, self.world = list(sizes), world

    @cached_property
    def owners(self) -> list[int]:
        """Largest parameter first, each to the least loaded rank; ties go to the lower."""
        load = [0] * self.world
        owners = [0] * len(self.sizes)
        for i in sorted(range(len(self.sizes)), key=lambda i: (-self.sizes[i], i)):
            r = min(range(self.world), key=lambda r: (load[r], r))
            owners[i] = r
            load[r] += self.sizes[i]
        return owners

    def slots(self, rank: int) -> dict[int, slice]:
        """Parameter index -> its slice (both moments) in that rank's flat shard."""
        out, at = {}, 0
        for i, owner in enumerate(self.owners):
            if owner == rank:
                out[i] = slice(at, at + 2 * self.sizes[i])
                at += 2 * self.sizes[i]
        return out

    def shard_size(self, rank: int) -> int:
        return 2 * sum(n for n, o in zip(self.sizes, self.owners, strict=True) if o == rank)


def flatten(tensors: Sequence[Tensor]) -> Tensor:
    return torch.cat([t.detach().reshape(-1) for t in tensors])


@torch.no_grad()
def unflatten_into(flat: Tensor, tensors: Sequence[Tensor]) -> None:
    at = 0
    for t in tensors:
        t.copy_(flat[at : at + t.numel()].view_as(t), non_blocking=True)
        at += t.numel()


class ShardedAdam:
    def __init__(
        self,
        model: nn.Module,
        rank: int,
        world: int,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.params = list(model.parameters())
        self.rank, self.world = rank, world
        self.lr, self.betas, self.eps = lr, betas, eps
        self.layout = ShardLayout([p.numel() for p in self.params], world)
        self.updates = 0
        self.slots = self.layout.slots(rank)
        self.flat = torch.zeros(self.layout.shard_size(rank), device=self.params[0].device)
        self.m, self.v = [], []
        for i, s in self.slots.items():
            m, v = self.flat[s].chunk(2)
            self.m.append(m.view_as(self.params[i]))
            self.v.append(v.view_as(self.params[i]))

    @torch.no_grad()
    def step(self) -> None:
        """Update the owned parameters, then send every parameter from its owner."""
        self.updates += 1
        b1, b2 = self.betas
        if self.slots:
            owned = [self.params[i] for i in self.slots]
            grads = [p.grad for p in owned]
            torch._foreach_mul_(self.m, b1)
            torch._foreach_add_(self.m, grads, alpha=1 - b1)
            torch._foreach_mul_(self.v, b2)
            torch._foreach_addcmul_(self.v, grads, grads, value=1 - b2)
            denom = torch._foreach_sqrt(self.v)
            torch._foreach_div_(denom, math.sqrt(1 - b2**self.updates))
            torch._foreach_add_(denom, self.eps)
            step_size = self.lr / (1 - b1**self.updates)
            torch._foreach_addcdiv_(owned, self.m, denom, value=-step_size)
        if self.world > 1:
            self._share_params()

    def _share_params(self) -> None:
        groups: list[list[Tensor]] = [[] for _ in range(self.world)]
        for p, owner in zip(self.params, self.layout.owners, strict=True):
            groups[owner].append(p)
        sent = []
        for owner, group in enumerate(groups):
            if group:
                flat = flatten(group)
                sent.append((owner, group, flat, dist.broadcast(flat, src=owner, async_op=True)))
        for owner, group, flat, work in sent:
            work.wait()
            if owner != self.rank:
                unflatten_into(flat, group)

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None
