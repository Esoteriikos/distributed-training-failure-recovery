"""The recovery modes on CUDA devices with NCCL, started the way a user starts them."""

import json
import subprocess
import sys

import pytest
import torch

from dtfr.metrics import compare

pytestmark = pytest.mark.gpu

ARGS = ["--data=sonnets", "--steps=30", "--ckpt-every=8", "--context=64", "--d-model=128",
        "--n-layers=2", "--n-heads=4", "--global-batch=48", "--micro-batch=12"]  # fmt: skip


def launch(run_dir, *args):
    world = min(torch.cuda.device_count(), 4)
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone",
         f"--nproc-per-node={world}", "--max-restarts=3", "-m", "dtfr.launch",
         f"--run-dir={run_dir}", *ARGS, *args],
        check=True, timeout=600,
    )  # fmt: skip
    return json.loads((run_dir / "result.json").read_text())


@pytest.fixture(scope="module")
def undisturbed(tmp_path_factory):
    return launch(tmp_path_factory.mktemp("gpu") / "run", "--mode=elastic")


@pytest.mark.parametrize("kind", ["kill", "term", "hang"])
@pytest.mark.parametrize("mode", ["full", "elastic", "peer"])
def test_recovered_run_matches(tmp_path, undisturbed, mode, kind):
    r = launch(tmp_path / "run", f"--mode={mode}", f"--inject={kind}@15:1")
    assert [f["kind"] for f in r["failures"]] == [kind]
    diff = compare(r, undisturbed)
    assert diff["same_steps"] and diff["same_samples"]
    assert diff["max_loss_diff"] < 0.02
