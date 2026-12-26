"""Run configuration, shared by the supervisor, the trainer and the sweep."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

KINDS = ("kill", "term", "hang", "slow")
MODES = ("full", "elastic", "peer")


@dataclass(frozen=True)
class Fault:
    kind: str
    step: int
    worker: int
    ms: int = 200  # slow only: added to every step from `step` on
    recovery: int = 0  # if set: during the n-th recovery instead of in a step


@dataclass
class Config:
    run_dir: str = "runs/run"
    mode: str = "peer"
    steps: int = 500
    global_batch: int = 256
    micro_batch: int = 64
    seed: int = 1
    data: str = "tinyshakespeare"
    context: int = 256
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    lr: float = 3e-4
    ckpt_every: int = 50
    ckpt_write: str = "auto"
    peer_every: int = 1
    peer_copies: int = 1
    faults: list[Fault] = field(default_factory=list)
    hang_timeout: float = 10.0
    warmup_timeout: float = 180.0
    collective_timeout: float = 60.0
    max_relaunch: int = 20
    log_every: int = 10

    @property
    def blocking_write(self) -> bool:
        return self.ckpt_write == "sync"

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> Config:
        raw = json.loads(path.read_text())
        raw["faults"] = [Fault(**f) for f in raw["faults"]]
        return cls(**raw)


def parse_fault(text: str, steps: int, world: int, rng: random.Random) -> Fault:
    """kind@step[:worker[:ms]]; `*` picks the step or the worker at random, and rN in place
    of the step means the N-th recovery."""
    kind, _, rest = text.partition("@")
    parts = rest.split(":")
    if kind not in KINDS or not parts[0] or len(parts) > 3:
        raise ValueError(f"bad fault {text!r}: want kind@step[:worker[:ms]], kind in {KINDS}")
    if parts[0].startswith("r"):
        if kind == "slow":
            raise ValueError("a slow worker is slow in steps, not in a recovery")
        nth = int(parts[0][1:])
        if nth < 1 or len(parts) != 2 or not 0 <= int(parts[1]) < world:
            raise ValueError(f"bad fault {text!r}: want {kind}@rN:WORKER with N from 1")
        return Fault(kind, 0, int(parts[1]), recovery=nth)
    step = rng.randint(2, max(2, steps - 1)) if parts[0] == "*" else int(parts[0])
    worker = parts[1] if len(parts) > 1 else "*"
    worker = rng.randrange(world) if worker == "*" else int(worker)
    if not 1 <= step <= steps or not 0 <= worker < world:
        raise ValueError(f"fault {text!r} is outside the run")
    return Fault(kind, step, worker, *(int(p) for p in parts[2:]))


def add_config_args(p: argparse.ArgumentParser) -> None:
    d = Config()
    for name, text in {
        "run_dir": "logs, checkpoints and result.json go here; must be new or empty",
        "steps": None,
        "global_batch": "samples per step over all ranks, constant when ranks are lost",
        "micro_batch": "samples per forward pass; the rest is gradient accumulation",
        "seed": None,
        "data": "tinyshakespeare, sonnets, or a path to a text file",
        "context": None,
        "d_model": None,
        "n_heads": None,
        "n_layers": None,
        "lr": None,
        "ckpt_every": "steps between disk checkpoints, 0 for none",
        "peer_every": "peer mode: steps between in-memory snapshots",
        "peer_copies": "peer mode: ranks that hold a copy of each optimizer shard",
        "hang_timeout": "seconds a rank may keep the others waiting before it is killed",
        "warmup_timeout": "the same, for the first step after a start",
        "collective_timeout": "seconds",
        "max_relaunch": "give up after this many recoveries",
        "log_every": None,
    }.items():
        default = getattr(d, name)
        p.add_argument("--" + name.replace("_", "-"), type=type(default), default=default,
                       help=text)  # fmt: skip
    p.add_argument("--mode", choices=MODES, default=d.mode)
    p.add_argument("--ckpt-write", choices=("auto", "sync", "async"), default="auto",
                   help="auto: sync for full, async otherwise")  # fmt: skip
    p.add_argument("--inject", action="append", default=[], metavar="KIND@STEP[:WORKER[:MS]]",
                   help="kill, term, hang or slow; * for a random step or worker, rN for "
                   "the N-th recovery")  # fmt: skip


def config_from(ns: argparse.Namespace, world: int) -> Config:
    known = Config.__dataclass_fields__
    cfg = Config(**{k: v for k, v in vars(ns).items() if k in known})
    rng = random.Random(cfg.seed)
    cfg.faults = [parse_fault(t, cfg.steps, world, rng) for t in ns.inject]
    if cfg.ckpt_write == "auto":
        cfg.ckpt_write = "sync" if cfg.mode == "full" else "async"
    if cfg.peer_every < 1 or cfg.peer_copies < 1:
        raise ValueError("--peer-every and --peer-copies must be at least 1")
    if cfg.global_batch < world:
        raise ValueError("global batch is smaller than the world size")
    return cfg
