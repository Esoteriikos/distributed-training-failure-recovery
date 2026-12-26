"""Starts a job for the tests: with torchrun, or with a small stand-in that has the same
contract (environment, agent-hosted store, restart of all ranks when one fails)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

from torch.distributed import TCPStore

# Largest accepted difference between the loss curves of a recovered and an undisturbed job.
# Ranks sum the same numbers in another order when their count changes, and the difference
# grows through the optimizer. test_tolerance.py checks that a wrong recovery exceeds it.
TOLERANCE = 2e-3

LAUNCH = str(Path(__file__).with_name("cpu_launch.py"))
TINY = ["--data=sonnets", "--context=16", "--d-model=16", "--n-heads=2", "--n-layers=1",
        "--global-batch=12", "--micro-batch=3", "--lr=0.003",
        "--collective-timeout=60"]  # fmt: skip


def with_torchrun(world: int, args: list[str], restarts: int) -> int:
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           f"--nproc-per-node={world}", f"--max-restarts={restarts}", LAUNCH]  # fmt: skip
    return subprocess.run(cmd + args, timeout=240).returncode


def with_stand_in(world: int, args: list[str], restarts: int) -> int:
    store = TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False,
                     timeout=timedelta(seconds=30))  # fmt: skip
    deadline = time.monotonic() + 240
    for restart in range(restarts + 1):
        procs = []
        for rank in range(world):
            env = os.environ | {
                "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(world),
                "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(store.port),
                "TORCHELASTIC_RESTART_COUNT": str(restart),
                "TORCHELASTIC_USE_AGENT_STORE": "True",
                "TORCHELASTIC_RUN_ID": f"job{os.getpid()}-{store.port}",
            }  # fmt: skip
            procs.append(subprocess.Popen([sys.executable, LAUNCH, *args], env=env))
        try:
            while True:
                codes = [p.poll() for p in procs]
                if any(codes) or None not in codes:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("the job did not finish")
                time.sleep(0.05)
        finally:
            for p in procs:
                p.kill()
                p.wait()
        if not any(codes):
            return 0
    return 1


def run_job(run_dir: Path, world: int, *args: str, torchrun: bool = False) -> dict:
    start = with_torchrun if torchrun else with_stand_in
    code = start(world, [*TINY, f"--run-dir={run_dir}", *args], restarts=3)
    assert code == 0, f"job ended with {code}"
    return json.loads((run_dir / "result.json").read_text())
