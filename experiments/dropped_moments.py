"""What it costs to go on without the lost optimizer state instead of rolling back.

    python experiments/dropped_moments.py --out results/dropped_moments.json

One process trains the same model on the same batches several times: undisturbed, and with
the Adam moments of one rank's share (or of all ranks) set to zero at a failure step, which
is what is left if a dead worker's shard has no copy. Recovery from a snapshot reproduces the
undisturbed curve, so the distance to it is what the snapshot saves.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import fmean

import torch

from dtfr.data import GlobalBatchSampler, encode, load_text
from dtfr.model import ModelConfig, build_model
from dtfr.sharding import ShardedAdam, ShardLayout


def train(ns: argparse.Namespace, seed: int, world: int, lost: list[int]) -> list[float]:
    device = torch.device(ns.device)
    data = encode(load_text(ns.data), ns.context)
    sampler = GlobalBatchSampler(data.n_windows, ns.batch, seed)
    cfg = ModelConfig(len(data.vocab), ns.context, ns.d_model, 4, ns.n_layers)
    model = build_model(cfg, seed, device)
    opt = ShardedAdam(model, 0, 1, ns.lr)
    owners = ShardLayout(opt.layout.sizes, world).owners
    losses = []
    for step in range(ns.steps):
        if step == ns.fail_at:
            for i, s in opt.slots.items():
                if owners[i] in lost:
                    opt.flat[s] = 0
        x, y = (t.to(device) for t in data.batch(sampler.global_indices(step)))
        opt.zero_grad()
        loss = model(x, y) / ns.batch
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data", default="tinyshakespeare")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--fail-at", type=int, default=300)
    p.add_argument("--world", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--context", type=int, default=64)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--out", type=Path)
    ns = p.parse_args()
    rows = []
    for seed in ns.seeds:
        base = train(ns, seed, ns.world, [])
        for name, lost in (("one shard", [1]), ("all shards", list(range(ns.world)))):
            gap = [b - a for a, b in zip(base, train(ns, seed, ns.world, lost), strict=True)]
            after = gap[ns.fail_at :]
            rows.append({
                "seed": seed, "dropped": name,
                "largest_gap": max(after), "largest_gap_after_steps": after.index(max(after)),
                "mean_gap_first_50": fmean(after[:50]), "mean_gap_last_50": fmean(after[-50:]),
                "gap": [round(g, 5) for g in after],
            })  # fmt: skip
        rows[-1]["undisturbed"] = [round(x, 5) for x in base]
        print(*({k: v for k, v in r.items() if k not in ("gap", "undisturbed")}
                for r in rows[-2:]), sep="\n", flush=True)  # fmt: skip
    if ns.out:
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(ns).items()}
        ns.out.parent.mkdir(parents=True, exist_ok=True)
        ns.out.write_text(json.dumps({
            "host": platform.platform(), "torch": torch.__version__, "config": config,
            "rows": rows}) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
