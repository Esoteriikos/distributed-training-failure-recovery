"""Sharded checkpoints on disk, written from a background thread.

Each rank copies its optimizer shard (rank 0 also the model) into host buffers and a
thread writes them out. On CUDA the copy is queued on the device stream, so the training
loop does not wait for it; the thread does. Files are renamed into place and the reader
only accepts a directory in which every file is present.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from .sharding import ShardedAdam, ShardLayout, flatten
from .snapshots import host_buffer

KEEP = 2


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    step: int
    gen: int
    world: int
    updates: int
    owners: list[int]


def list_complete(root: Path) -> list[Checkpoint]:
    """Oldest first."""
    found = []
    for meta in root.glob("step_*/meta.json"):
        info = json.loads(meta.read_text())
        names = ["model.pt", *(f"shard_{r}.pt" for r in range(info["world"]))]
        if all((meta.parent / n).exists() for n in names):
            found.append(Checkpoint(meta.parent, **info))
    return sorted(found, key=lambda c: (c.gen, c.step))


def _replace(path: Path, write) -> None:
    tmp = path.with_suffix(".tmp")
    write(tmp)
    os.replace(tmp, path)


class Checkpointer:
    def __init__(self, root: Path, gen: int, rank: int, world: int, device: torch.device) -> None:
        self.root, self.gen, self.rank, self.world = root, gen, rank, world
        self.device = device
        self.shard_buf: Tensor | None = None
        self.model_buf: Tensor | None = None
        self.thread: threading.Thread | None = None
        self.error: Exception | None = None

    def wait(self) -> None:
        """Block until the write in progress is on disk."""
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.error is not None:
            raise OSError("checkpoint write failed") from self.error

    @torch.no_grad()
    def save(self, step: int, model: nn.Module, opt: ShardedAdam) -> None:
        self.wait()  # the buffers are in use until the previous write is done
        if self.shard_buf is None:
            self.shard_buf = host_buffer(opt.flat.numel(), self.device)
        self.shard_buf.copy_(opt.flat, non_blocking=True)
        if self.rank == 0:
            flat = flatten(list(model.parameters()))
            if self.model_buf is None:
                self.model_buf = host_buffer(flat.numel(), self.device)
            self.model_buf.copy_(flat, non_blocking=True)
        copied = None
        if self.device.type == "cuda":
            copied = torch.cuda.Event()
            copied.record()
        shapes = [(n, p.shape) for n, p in model.named_parameters()]
        # The generation is in the name: after a rollback the same step is written again,
        # possibly by fewer ranks, and must not mix with what is already there.
        path = self.root / f"step_{step:08d}_gen{self.gen:06d}"
        meta = {"step": step, "gen": self.gen, "world": self.world}
        meta |= {"updates": opt.updates, "owners": opt.layout.owners}
        self.thread = threading.Thread(target=self._write, args=(path, meta, shapes, copied))
        self.thread.daemon = True
        self.thread.start()

    def _write(self, path: Path, meta: dict, shapes: list, copied) -> None:
        try:
            if copied is not None:
                copied.synchronize()
            path.mkdir(parents=True, exist_ok=True)
            _replace(path / f"shard_{self.rank}.pt", lambda p: torch.save(self.shard_buf, p))
            if self.rank == 0:
                state, at = {}, 0
                for name, shape in shapes:
                    state[name] = self.model_buf[at : at + shape.numel()].view(shape)
                    at += shape.numel()
                _replace(path / "model.pt", lambda p: torch.save(state, p))
                _replace(path / "meta.json", lambda p: p.write_text(json.dumps(meta)))
                for old in list_complete(self.root)[:-KEEP]:
                    shutil.rmtree(old.path, ignore_errors=True)
        except Exception as e:  # noqa: BLE001 - reported by the next wait()
            self.error = e


@torch.no_grad()
def load(ckpt: Checkpoint, model: nn.Module, opt: ShardedAdam) -> None:
    """Load at the current world size, whatever it was when the checkpoint was written."""
    model.load_state_dict(torch.load(ckpt.path / "model.pt", map_location="cpu"))
    written = ShardLayout(opt.layout.sizes, ckpt.world, ckpt.owners)
    for r in range(ckpt.world):
        wanted = {i: s for i, s in written.slots(r).items() if i in opt.slots}
        if wanted:
            shard = torch.load(ckpt.path / f"shard_{r}.pt", map_location="cpu", mmap=True)
            for i, s in wanted.items():
                opt.flat[opt.slots[i]].copy_(shard[s])
    opt.updates = ckpt.updates
