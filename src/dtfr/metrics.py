"""From the logs of a run to steps lost, time lost and overhead."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean, median


def read_jsonl(paths) -> list[dict]:
    out = []
    for path in sorted(paths):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # the last line of a process that was killed while writing it
    return sorted(out, key=lambda r: r["t"])


def analyze(logs: list[dict], events: list[dict]) -> dict:
    # (generation, step) -> the records of its ranks. A step can appear in several
    # generations; the last one is the one the final model is built from.
    done: dict[tuple[int, int], list[dict]] = {}
    for r in logs:
        if "loss" in r:
            done.setdefault((r["gen"], r["step"]), []).append(r)
    final = {step: gen for gen, step in sorted(done)}
    curve = [
        {"step": s, "loss": done[g, s][0]["loss"], "samples": done[g, s][0]["samples"],
         "world": done[g, s][0]["world"]}
        for s, g in sorted(final.items())
    ]  # fmt: skip

    def slowest(field: str) -> dict[tuple[int, int], float]:
        return {k: max(r[field] for r in rs) for k, rs in done.items()}

    def at(gen: int, step: int) -> float:
        return max(r["t"] for r in done[gen, step])

    train, ckpt, snap = slowest("train_s"), slowest("ckpt_s"), slowest("snap_s")
    typical = median(train.values()) if train else 0.0
    opened: dict[int, int] = {}  # generation -> the step it starts from
    opened_at: dict[int, float] = {}
    for r in logs:
        if r.get("event") == "generation" and r["gen"] not in opened:
            opened[r["gen"]], opened_at[r["gen"]] = r["step"], r["t"]

    failures = []
    gens = sorted(opened)
    for old, new in zip(gens, gens[1:], strict=False):
        # A generation that never got to train is part of the recovery it interrupted.
        faults = [r for r in logs if r.get("event") == "fault" and old <= r["gen"] < new]
        since = faults[0]["t"] if faults else opened_at[old]
        exits = [e for e in events if e["event"] == "exit" and since <= e["t"] <= opened_at[new]]
        if not faults and not exits:
            continue
        cause = faults[0] if faults else exits[0]
        reached = max((s for g, s in done if g == old), default=opened[old])
        resumed = opened[new]
        steps_new = sorted(s for g, s in done if g == new)
        regained = [s for s in steps_new if s > reached]
        failures.append({
            "gen": old, "kind": cause.get("kind", "crash"), "worker": cause["worker"],
            "steps_completed": reached, "resumed_from": resumed,
            "steps_lost": reached - resumed,
            "faults": len(faults),
            "detect_s": exits[0]["t"] - cause["t"] if exits else None,
            "recovery_s": at(new, steps_new[0]) - cause["t"] if steps_new else None,
            "time_lost_s": at(new, regained[0]) - cause["t"] - typical if regained else None,
        })  # fmt: skip

    # Step to step on the clock, within a generation and without its first step. This also
    # catches work that a checkpoint or a snapshot pushes into the next step.
    gaps = [
        at(g, s) - at(g, s - 1) for g, s in done if (g, s - 1) in done and s - 1 > opened.get(g, 0)
    ]
    times = [r["t"] for r in logs]
    backends = {r["backend"] for r in logs if "backend" in r}
    writes = [v for v in ckpt.values() if v > 1e-4]
    return {
        "backend": ", ".join(sorted(backends)),
        "steps": len(curve),
        "final_loss": curve[-1]["loss"] if curve else None,
        "final_world": curve[-1]["world"] if curve else None,
        "samples": sum(c["samples"] for c in curve),
        "steps_run": len(done),
        "steps_lost": len(done) - len(curve),
        "wall_s": times[-1] - times[0] if times else None,
        "step_s": fmean(gaps) if gaps else None,
        "train_step_s": fmean(train.values()) if train else None,
        "ckpt_per_step_s": fmean(ckpt.values()) if ckpt else None,
        "ckpt_per_write_s": fmean(writes) if writes else None,
        "snapshot_per_step_s": fmean(snap.values()) if snap else None,
        "failures": failures,
        "curve": curve,
    }


def write_result(run_dir: Path) -> dict:
    import torch

    cuda = torch.cuda.is_available()
    result = {
        "config": json.loads((run_dir / "config.json").read_text()),
        "torch": torch.__version__,
        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if cuda else [],
        **analyze(
            read_jsonl(run_dir.glob("trainer_*.jsonl")), read_jsonl(run_dir.glob("events_*.jsonl"))
        ),
    }  # fmt: skip
    (run_dir / "result.json").write_text(json.dumps(result, indent=1))
    return result


def describe(r: dict) -> str:
    def ms(x: float | None) -> str:
        return "-" if x is None else f"{x * 1000:.1f} ms"

    def sec(x: float | None) -> str:
        return "-" if x is None else f"{x:.2f} s"

    lines = [
        f"mode {r['config']['mode']}: {r['steps']} steps, final loss {r['final_loss']:.4f}, "
        f"{r['samples']} samples, {r['final_world']} ranks at the end, {sec(r['wall_s'])}",
        f"per step: train {ms(r['train_step_s'])}, checkpoint {ms(r['ckpt_per_step_s'])}, "
        f"snapshot {ms(r['snapshot_per_step_s'])}",
    ]
    for f in r["failures"]:
        lines.append(
            f"{f['kind']} of worker {f['worker']} after step {f['steps_completed']}: "
            f"{f['steps_lost']} steps lost, detected in {sec(f['detect_s'])}, "
            f"first new step after {sec(f['recovery_s'])}, {sec(f['time_lost_s'])} lost in total"
        )
    return "\n".join(lines)


def compare(a: dict, b: dict) -> dict:
    """How far two runs of the same configuration are apart."""
    la, lb = ({c["step"]: c["loss"] for c in r["curve"]} for r in (a, b))
    common = sorted(la.keys() & lb.keys())
    return {
        "steps_compared": len(common),
        "same_steps": la.keys() == lb.keys(),
        "same_samples": a["samples"] == b["samples"],
        "max_loss_diff": max((abs(la[s] - lb[s]) for s in common), default=None),
    }


def main() -> int:
    p = argparse.ArgumentParser(
        prog="python -m dtfr.metrics", description="Compare the loss curves of two runs."
    )
    p.add_argument("a", type=Path, help="result.json")
    p.add_argument("b", type=Path, help="result.json")
    ns = p.parse_args()
    print(json.dumps(compare(*(json.loads(f.read_text()) for f in (ns.a, ns.b))), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
