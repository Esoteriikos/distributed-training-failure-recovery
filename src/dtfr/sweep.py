"""Measure every recovery mode over checkpoint intervals and failure counts.

    python -m dtfr.sweep run --nproc 4 --out results/sweep_gpu.json
    python -m dtfr.sweep table results/sweep_gpu.json

`run` starts one torchrun job per grid point, one after the other, and adds each result to
the output file as it comes in. Points that are already in the file are skipped, so an
interrupted sweep can be started again.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

LAUNCH = ["-m", "dtfr.launch"]


@dataclass(frozen=True)
class Point:
    mode: str  # full, elastic, peer, or none: no checkpoints at all, the reference for cost
    every: int  # steps between disk checkpoints, or between snapshots in peer mode
    failures: int
    seed: int

    @property
    def name(self) -> str:
        return f"{self.mode}-every{self.every}-fail{self.failures}-seed{self.seed}"


def grid(intervals: list[int], peer_intervals: list[int], failures: list[int],
         seeds: list[int]) -> list[Point]:  # fmt: skip
    points = []
    for seed in seeds:
        points.append(Point("none", 0, 0, seed))
        for f in failures:
            points += [Point(m, n, f, seed) for m in ("full", "elastic") for n in intervals]
            points += [Point("peer", n, f, seed) for n in peer_intervals]
    return points


def arguments(p: Point, steps: int, peer_disk_every: int) -> list[str]:
    args = [f"--steps={steps}", f"--seed={p.seed}"]
    if p.mode == "none":
        args += ["--mode=full", "--ckpt-every=0"]
    elif p.mode == "peer":
        args += ["--mode=peer", f"--peer-every={p.every}", f"--ckpt-every={peer_disk_every}"]
    else:
        args += [f"--mode={p.mode}", f"--ckpt-every={p.every}"]
    # Spread the failures over the run: one at a random step in each equal part of it.
    # The same seed gives the same steps to every mode.
    rng = random.Random(p.seed)
    part = steps // max(p.failures, 1)
    for k in range(p.failures):
        step = k * part + rng.randint(max(2, part // 10), part - 1)
        # Worker k: in elastic and peer mode a lost worker does not come back.
        args.append(f"--inject=kill@{step}:{k}")
    return args


def head_commit() -> str:
    cmd = ["git", "rev-parse", "--short", "HEAD"]
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def machine(result: dict) -> dict:
    """Where a result was measured, for the head of a results file."""
    return {"host": platform.platform(), "torch": result["torch"], "devices": result["devices"],
            "backend": result["backend"]}  # fmt: skip


def run(ns: argparse.Namespace) -> int:
    if max(ns.failures) >= ns.nproc:
        raise SystemExit("each failure takes one worker away; --failures must stay below --nproc")
    points = grid(ns.intervals, ns.peer_intervals, ns.failures, ns.seeds)
    commit = head_commit()
    ns.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if ns.out.exists():
        before = json.loads(ns.out.read_text())
        if before["nproc"] != ns.nproc:
            raise SystemExit(
                f"{ns.out} holds runs with {before['nproc']} workers; use another --out"
            )
        rows = before["rows"]
    have = {Point(**r["point"]) for r in rows}
    bad = 0
    for i, p in enumerate(points, 1):
        if p in have:
            continue
        print(f"[{i}/{len(points)}] {p.name}", flush=True)
        run_dir = ns.runs / p.name
        cmd = [
            sys.executable, "-m", "torch.distributed.run", "--standalone",
            f"--nproc-per-node={ns.nproc}", f"--max-restarts={p.failures + 1}",
            *LAUNCH, f"--run-dir={run_dir}", "--overwrite",
            *arguments(p, ns.steps, ns.peer_disk_every), *ns.extra,
        ]  # fmt: skip
        if subprocess.run(cmd).returncode != 0:
            print(f"{p.name} failed", file=sys.stderr)
            bad += 1
            continue
        r = json.loads((run_dir / "result.json").read_text())
        if rows and rows[0]["devices"] != r["devices"]:
            raise SystemExit(f"{ns.out} holds runs from other devices; use another --out")
        rows.append({"point": asdict(p), **{k: v for k, v in r.items() if k != "curve"}})
        out = {"commit": commit, **machine(r), "nproc": ns.nproc,
               "command": " ".join(sys.orig_argv[1:]), "rows": rows}  # fmt: skip
        ns.out.write_text(json.dumps(out, indent=1))
    return 1 if bad else 0


def summarize(rows: list[dict]) -> list[dict]:
    """One line per (mode, interval, failures), averaged over the seeds."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        p = r["point"]
        groups.setdefault((p["mode"], p["every"], p["failures"]), []).append(r)
    base = {r["point"]["seed"]: r["step_s"] for r in groups.get(("none", 0, 0), [])}
    # What the machinery costs is read from the runs in which nothing failed. Each is held
    # against the reference with its own seed: those two ran on the same machine.
    overhead, percent = {}, {}
    for (mode, every, failures), rs in groups.items():
        pairs = [(r["step_s"], base.get(r["point"]["seed"])) for r in rs]
        pairs = [(a, b) for a, b in pairs if b is not None]
        if failures == 0 and pairs:
            overhead[mode, every] = fmean(a - b for a, b in pairs)
            percent[mode, every] = 100 * fmean((a - b) / b for a, b in pairs)
    lines = []
    for (mode, every, failures), rs in groups.items():
        if mode == "none":
            continue
        fs = [f for r in rs for f in r["failures"]]

        def mean(key: str, fs: list[dict] = fs) -> float | None:
            values = [f[key] for f in fs if f[key] is not None]
            return fmean(values) if values else None

        lines.append({
            "mode": mode, "every": every, "failures": failures, "runs": len(rs),
            "steps_lost": mean("steps_lost"), "recovery_s": mean("recovery_s"),
            "time_lost_s": mean("time_lost_s"), "overhead_s": overhead.get((mode, every)),
            "overhead_pct": percent.get((mode, every)),
            "wall_s": fmean(r["wall_s"] for r in rs),
        })  # fmt: skip
    return lines


def break_even(line: dict, baseline: dict) -> float | None:
    """Steps between failures above which the baseline is the cheaper of the two: the time
    saved per failure over the extra time paid per step. None if one always wins."""
    saved = (baseline["time_lost_s"] or 0) - (line["time_lost_s"] or 0)
    paid = (line["overhead_s"] or 0) - (baseline["overhead_s"] or 0)
    return saved / paid if saved > 0 and paid > 0 else None


def table(ns: argparse.Namespace) -> int:
    data = json.loads(ns.file.read_text())
    lines = summarize(data["rows"])

    def cell(x: float | None, digits: int = 2) -> str:
        return "" if x is None else f"{x:.{digits}f}"

    print("| mode | interval | failures | steps lost | recovery s | time lost s | overhead % "
          "| wall s |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for x in lines:
        print(f"| {x['mode']} | {x['every']} | {x['failures']} | {cell(x['steps_lost'], 1)} "
              f"| {cell(x['recovery_s'])} | {cell(x['time_lost_s'])} "
              f"| {cell(x['overhead_pct'], 1)} | {cell(x['wall_s'], 1)} |")  # fmt: skip
    failed = [x for x in lines if x["time_lost_s"] is not None and x["overhead_s"] is not None]
    fulls = [x for x in failed if x["mode"] == "full"]
    pairs = [(x, b, break_even(x, b)) for x in failed if x["mode"] == "peer"
             for b in fulls if b["failures"] == x["failures"]]  # fmt: skip
    if any(n for *_, n in pairs):
        print("\n| peer interval | full interval | failures | full is cheaper above |")
        print("|---|---|---|---|")
        for x, b, n in pairs:
            if n:
                print(f"| {x['every']} | {b['every']} | {x['failures']} "
                      f"| {n:.0f} steps between failures |")  # fmt: skip
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m dtfr.sweep", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    sub = p.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("--nproc", type=int, required=True, help="GPUs to use")
    r.add_argument("--out", type=Path, default=Path("results/sweep_gpu.json"))
    r.add_argument("--runs", type=Path, default=Path("runs/sweep"))
    r.add_argument("--steps", type=int, default=500)
    r.add_argument("--intervals", type=int, nargs="+", default=[10, 50, 200])
    r.add_argument("--peer-intervals", type=int, nargs="+", default=[1, 5, 20])
    r.add_argument("--peer-disk-every", type=int, default=200,
                   help="disk checkpoints kept as the second line in peer mode")  # fmt: skip
    r.add_argument("--failures", type=int, nargs="+", default=[0, 1, 3])
    r.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    r.add_argument("extra", nargs="*", help="after --: options passed on to dtfr.launch")
    r.set_defaults(fn=run)
    t = sub.add_parser("table")
    t.add_argument("file", type=Path)
    t.set_defaults(fn=table)
    ns = p.parse_args(argv)
    return ns.fn(ns)


if __name__ == "__main__":
    sys.exit(main())
