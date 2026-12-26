"""What the re-shard and the peer copies move and hold, counted for a given model.

    python experiments/state_movement.py --out results/state_movement.json

Counts bytes from the same layout code that the trainer uses. Nothing is trained or sent.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import torch

from dtfr.config import Config
from dtfr.model import CharTransformer, ModelConfig
from dtfr.sharding import ShardLayout
from dtfr.snapshots import ShardLost, find_holders, plan_moves

FLOAT = 4
VOCAB = 65  # characters in the tiny Shakespeare text


def moved(old: ShardLayout, survivors: list[int], new: ShardLayout) -> int:
    holders = find_holders(list(range(old.world)), survivors)
    pairs = zip(old.sizes, plan_moves(old, holders, new), strict=True)
    return FLOAT * sum(2 * n for n, (src, dst) in pairs if src != dst)


def largest(layout: ShardLayout) -> int:
    return FLOAT * max(layout.shard_size(r) for r in range(layout.world))


def reshard(sizes: list[int], world: int) -> dict:
    """One worker lost, averaged over which one it is."""
    old = ShardLayout(sizes, world)
    fresh = ShardLayout(sizes, world - 1)
    rows = []
    for dead in range(world):
        survivors = [r for r in range(world) if r != dead]
        kept = old.after_loss(survivors)
        rows.append((moved(old, survivors, kept), moved(old, survivors, fresh), largest(kept)))
    mean = [sum(column) / world for column in zip(*rows, strict=True)]
    return {
        "world": world,
        "moved_in_place": round(mean[0]), "moved_fresh": round(mean[1]),
        "largest_shard_in_place": round(mean[2]), "largest_shard_fresh": largest(fresh),
    }  # fmt: skip


def copies(sizes: list[int], world: int, k: int) -> dict:
    """The cost of k copies per snapshot, and which losses they survive."""
    layout = ShardLayout(sizes, world)
    ranks = list(range(world))
    survived = {}
    for lost in range(1, min(world, 4)):
        sets = list(combinations(ranks, lost))
        good = 0
        for dead in sets:
            try:
                find_holders(ranks, [r for r in ranks if r not in dead], k)
                good += 1
            except ShardLost:
                pass
        survived[lost] = good / len(sets)
    model = FLOAT * sum(sizes)
    held = largest(layout) * (k + 1)
    return {
        "world": world, "copies": k,
        "sent_per_rank_per_snapshot": largest(layout) * k,
        "host_memory_per_rank": 2 * (model + held),  # two snapshots are kept
        "share_survived_by_simultaneous_losses": survived,
    }  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    d = Config()
    p.add_argument("--d-model", type=int, default=d.d_model)
    p.add_argument("--n-layers", type=int, default=d.n_layers)
    p.add_argument("--worlds", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--out", type=Path)
    ns = p.parse_args()
    with torch.device("meta"):
        cfg = ModelConfig(VOCAB, d.context, ns.d_model, d.n_heads, ns.n_layers)
        sizes = [t.numel() for t in CharTransformer(cfg).parameters()]
    result = {
        "source": "counted from the layout code, no hardware involved",
        "parameters": sum(sizes), "d_model": ns.d_model, "n_layers": ns.n_layers,
        "optimizer_state_bytes": 2 * FLOAT * sum(sizes),
        "reshard": [reshard(sizes, w) for w in ns.worlds if w > 1],
        "copies": [copies(sizes, w, k) for w in ns.worlds for k in (1, 2, w - 1)
                   if k < w and not (k == w - 1 and k <= 2)] ,
    }  # fmt: skip
    text = json.dumps(result, indent=1)
    if ns.out:
        ns.out.parent.mkdir(parents=True, exist_ok=True)
        ns.out.write_text(text + "\n")
    mib = 2**20
    print("| workers | moved, in place | moved, fresh layout | largest shard, in place | fresh |")
    print("|---|---|---|---|---|")
    for r in result["reshard"]:
        print(f"| {r['world']} to {r['world'] - 1} | {r['moved_in_place'] / mib:.1f} MiB "
              f"| {r['moved_fresh'] / mib:.1f} MiB | {r['largest_shard_in_place'] / mib:.1f} MiB "
              f"| {r['largest_shard_fresh'] / mib:.1f} MiB |")  # fmt: skip
    print("\n| workers | copies | sent per rank | host memory per rank | survives 1, 2, 3 lost |")
    print("|---|---|---|---|---|")
    for r in result["copies"]:
        s = r["share_survived_by_simultaneous_losses"].values()
        print(f"| {r['world']} | {r['copies']} | {r['sent_per_rank_per_snapshot'] / mib:.1f} MiB "
              f"| {r['host_memory_per_rank'] / mib:.1f} MiB "
              f"| {', '.join(f'{x:.0%}' for x in s)} |")  # fmt: skip


if __name__ == "__main__":
    main()
