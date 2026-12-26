"""Many jobs with several random faults each, every one checked against an undisturbed job.

    python -m dtfr.soak --nproc 4 --jobs 20 --out results/soak_gpu.json

Each job draws its faults from its own seed: how many, which kind, in which step or
recovery, and which worker. Apart from the faults all jobs are the same, so each has to end
with the same loss curve and the same number of samples. The exit code is 1 if one does not.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from .metrics import compare
from .sweep import head_commit, machine

LAUNCH = ["-m", "dtfr.launch"]
MODES = ("full", "elastic", "peer")


def draw_faults(seed: int, nproc: int, steps: int, most: int) -> list[str]:
    """Between 1 and `most` faults on different workers, so that one worker is left."""
    rng = random.Random(seed)
    count = rng.randint(1, min(most, nproc - 1))
    workers = rng.sample(range(nproc), count)
    faults = [f"{rng.choice(['kill', 'kill', 'term', 'hang'])}@{rng.randint(2, steps - 1)}"
              f":{workers[0]}"]  # fmt: skip
    for w in workers[1:]:
        if rng.random() < 0.3:
            faults.append(f"kill@r1:{w}")
        else:
            kind = rng.choice(["kill", "kill", "term", "hang"])
            faults.append(f"{kind}@{rng.randint(2, steps - 1)}:{w}")
    return faults


def start(ns: argparse.Namespace, run_dir: Path, mode: str, faults: list[str]) -> dict | None:
    cmd = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        f"--nproc-per-node={ns.nproc}", f"--max-restarts={len(faults) + 1}",
        *LAUNCH, f"--run-dir={run_dir}", "--overwrite", f"--mode={mode}", f"--steps={ns.steps}",
        *(f"--inject={f}" for f in faults), *ns.extra,
    ]  # fmt: skip
    if subprocess.run(cmd, timeout=ns.job_timeout).returncode != 0:
        return None
    return json.loads((run_dir / "result.json").read_text())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m dtfr.soak", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    p.add_argument("--nproc", type=int, required=True)
    p.add_argument("--jobs", type=int, default=20)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--most-faults", type=int, default=3)
    p.add_argument("--tolerance", type=float, default=1e-2, help="largest loss difference")
    p.add_argument("--job-timeout", type=float, default=900)
    p.add_argument("--out", type=Path, default=Path("results/soak_gpu.json"))
    p.add_argument("--runs", type=Path, default=Path("runs/soak"))
    p.add_argument("extra", nargs="*", help="after --: options passed on to dtfr.launch")
    ns = p.parse_args(argv)

    reference = start(ns, ns.runs / "undisturbed", "elastic", [])
    if reference is None:
        raise SystemExit("the undisturbed job failed")
    rows, bad = [], 0
    for seed in range(ns.first_seed, ns.first_seed + ns.jobs):
        mode = MODES[seed % len(MODES)]
        faults = draw_faults(seed, ns.nproc, ns.steps, ns.most_faults)
        print(f"[seed {seed}] {mode} {' '.join(faults)}", flush=True)
        t0 = time.time()
        try:
            r = start(ns, ns.runs / f"seed{seed}", mode, faults)
        except subprocess.TimeoutExpired:
            r = None
        row = {"seed": seed, "mode": mode, "faults": faults, "seconds": round(time.time() - t0, 1)}
        if r is None:
            row["ok"] = False
        else:
            diff = compare(r, reference)
            row |= diff | {
                "fired": sum(f["faults"] for f in r["failures"]),
                "recoveries": len(r["failures"]),
                "steps_lost": r["steps_lost"],
                "slowest_recovery_s": max((f["recovery_s"] or 0 for f in r["failures"]), default=0),
                "final_world": r["final_world"],
            }
            row["ok"] = bool(
                diff["same_steps"] and diff["same_samples"]
                and diff["max_loss_diff"] <= ns.tolerance
            )  # fmt: skip
        bad += not row["ok"]
        rows.append(row)
        ns.out.parent.mkdir(parents=True, exist_ok=True)
        ns.out.write_text(json.dumps({
            "commit": head_commit(), **machine(reference), "nproc": ns.nproc, "steps": ns.steps,
            "tolerance": ns.tolerance, "command": " ".join(sys.orig_argv[1:]), "rows": rows,
        }, indent=1))  # fmt: skip
    worst = max((r["max_loss_diff"] for r in rows if "max_loss_diff" in r), default=None)
    slowest = max((r["slowest_recovery_s"] for r in rows if "slowest_recovery_s" in r), default=0)
    print(f"slowest recovery {slowest:.1f} s")
    print(f"{len(rows) - bad} of {len(rows)} jobs match the undisturbed one, "
          f"largest loss difference {worst}")  # fmt: skip
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
