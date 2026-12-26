"""Starts a job for the tests with torchrun and the test trainer."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

# Largest accepted difference between the loss curves of a recovered and an undisturbed job.
# Ranks sum the same numbers in another order when their count changes, and the difference
# grows through the optimizer. test_tolerance.py checks that a wrong recovery exceeds it.
TOLERANCE = 1e-4

LAUNCH = str(Path(__file__).with_name("cpu_launch.py"))
TINY = ["--data=sonnets", "--context=16", "--d-model=16", "--n-heads=2", "--n-layers=1",
        "--global-batch=12", "--micro-batch=3", "--lr=0.003",
        "--collective-timeout=60"]  # fmt: skip


def run_job(run_dir: Path, world: int, *args: str, restarts: int = 3) -> dict:
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           f"--nproc-per-node={world}", f"--max-restarts={restarts}", LAUNCH,
           *TINY, f"--run-dir={run_dir}", *args]  # fmt: skip
    code = subprocess.run(cmd, timeout=240).returncode
    assert code == 0, f"job ended with {code}"
    return json.loads((run_dir / "result.json").read_text())
