"""One process group per generation, and the ways a rank finds out that it is broken.

A CUDA collective whose peer died can block the device stream forever, or (when the
transport reports the error) finish early and leave garbage behind. Nothing here waits on
the device without a way out: `sync` polls an event and gives up when the generation has
been called off, and `confirm` checks that a collective really reached every rank.
"""

from __future__ import annotations

import threading
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import PrefixStore, Store


class PeerLost(RuntimeError):
    """A rank of this generation is gone, or the generation was called off."""


class Comm:
    def __init__(
        self,
        store: Store,
        gen: int,
        members: list[int],
        worker: int,
        device: torch.device,
        backend: str,
        timeout: float,
    ) -> None:
        self.gen, self.members = gen, list(members)
        self.rank, self.world = members.index(worker), len(members)
        self.device = device
        self.called_off = threading.Event()
        self._lock = threading.Lock()
        self._open = False
        dist.init_process_group(
            backend,
            store=PrefixStore(f"pg{gen}", store),
            rank=self.rank,
            world_size=self.world,
            timeout=timedelta(seconds=timeout),
        )
        self._open = True

    def call_off(self) -> str:
        """Called from the watcher thread. The flag is set before the abort, so a result
        released by the abort is never mistaken for a good one. Returns what happened."""
        self.called_off.set()
        return self._abort()

    def _abort(self) -> str:
        with self._lock:
            if not self._open:
                return "already closed"
            try:
                self.abort_backend()
            except (RuntimeError, AttributeError, ValueError) as e:
                return f"abort failed: {e!r}"  # the survivors then sit out the timeout
            return "aborted"

    def abort_backend(self) -> None:
        """Make the pending operations of this rank return."""
        dist.group.WORLD._get_backend(self.device).abort()

    def close(self, broken: bool = False) -> None:
        if broken:
            self._abort()
        with self._lock:
            self._open = False
        if dist.is_initialized():
            if broken and self.device.type == "cuda":
                # The regular teardown first waits for operations that will never finish.
                dist.distributed_c10d._abort_process_group()
            else:
                dist.destroy_process_group()
        # An init that failed half way leaves the group counter raised, and the counter is
        # part of the store key the next group meets under.
        dist.distributed_c10d._world.group_count = 0

    def check(self) -> None:
        if self.called_off.is_set():
            raise PeerLost(f"generation {self.gen} was called off")

    def sync(self) -> None:
        """Wait until the device has finished everything queued so far."""
        if self.device.type == "cuda":
            done = torch.cuda.Event()
            done.record()
            while not done.query():
                self.check()
                time.sleep(0.0001)
        self.check()

    def confirm(self) -> None:
        """All ranks got here with a working group; otherwise raise."""
        if self.world > 1:
            seen = torch.ones(1, device=self.device)
            dist.all_reduce(seen)
            self.sync()
            if int(seen.item()) != self.world:
                raise PeerLost(f"{int(seen.item())} of {self.world} ranks answered")
        self.check()

    def agree_min(self, value: int) -> int:
        t = torch.tensor([value], dtype=torch.int64, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        self.sync()
        return int(t.item())

    def exchange(self, sends: list[tuple[Tensor, int]], recvs: list[tuple[Tensor, int]]) -> None:
        """Point-to-point transfers as one batch: posted one by one, two ranks that both
        send first would block each other on the same stream."""
        ops = [dist.P2POp(dist.isend, t, peer) for t, peer in sends if t.numel()]
        ops += [dist.P2POp(dist.irecv, t, peer) for t, peer in recvs if t.numel()]
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()
