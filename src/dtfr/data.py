"""Text data and the global-batch sampler.

The global batch of a step is a fixed slice of a seeded permutation of all windows. Rank r
takes positions r, r+W, r+2W, ... of that slice. Which samples a step sees depends only on
the step and the seed, never on the world size.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def load_text(source: str, cache_dir: Path = Path("data")) -> str:
    """`tinyshakespeare` (downloaded once), `sonnets` (in the package), or a file path."""
    if source == "sonnets":
        return (Path(__file__).parent / "sonnets.txt").read_text(encoding="utf-8")
    if source == "tinyshakespeare":
        target = cache_dir / "tinyshakespeare.txt"
        if not target.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            # Every rank may get here at once: write a private file, then rename.
            tmp = cache_dir / f"tinyshakespeare.{os.getpid()}.tmp"
            with urllib.request.urlopen(TINYSHAKESPEARE_URL, timeout=60) as resp:
                tmp.write_bytes(resp.read())
            os.replace(tmp, target)
        return target.read_text(encoding="utf-8")
    return Path(source).read_text(encoding="utf-8")


@dataclass
class CharData:
    ids: Tensor
    vocab: list[str]
    context: int

    @property
    def n_windows(self) -> int:
        return self.ids.numel() - self.context

    def batch(self, starts: Tensor) -> tuple[Tensor, Tensor]:
        at = starts[:, None] + torch.arange(self.context)
        return self.ids[at], self.ids[at + 1]


def encode(text: str, context: int) -> CharData:
    vocab = sorted(set(text))
    table = {ch: i for i, ch in enumerate(vocab)}
    return CharData(torch.tensor([table[ch] for ch in text]), vocab, context)


class GlobalBatchSampler:
    def __init__(self, n_windows: int, global_batch: int, seed: int) -> None:
        if global_batch > n_windows:
            raise ValueError(f"global batch {global_batch} is larger than the data ({n_windows})")
        self.n_windows, self.global_batch, self.seed = n_windows, global_batch, seed
        self.steps_per_epoch = n_windows // global_batch
        self._epoch = -1
        self._perm = torch.empty(0)

    def global_indices(self, step: int) -> Tensor:
        """Window starts for `step`, counted from 0."""
        epoch, pos = divmod(step, self.steps_per_epoch)
        if epoch != self._epoch:
            g = torch.Generator().manual_seed(self.seed * 1_000_003 + epoch)
            self._perm = torch.randperm(self.n_windows, generator=g)
            self._epoch = epoch
        return self._perm[pos * self.global_batch : (pos + 1) * self.global_batch]

    def rank_indices(self, step: int, rank: int, world: int) -> Tensor:
        return self.global_indices(step)[rank::world]
