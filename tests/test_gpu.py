"""The recovery modes on CUDA devices with NCCL, started the way a user starts them."""

import json
import subprocess
import sys

import pytest
import torch

from dtfr.metrics import compare

pytestmark = pytest.mark.gpu

ARGS = ["--data=sonnets", "--steps=30", "--ckpt-every=8", "--context=64", "--d-model=128",
        "--n-layers=2", "--n-heads=4", "--global-batch=48", "--micro-batch=12",
        "--collective-timeout=240", "--warmup-timeout=30"]  # fmt: skip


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


# Seconds from the failure to the next step. A survivor that is not released by the abort waits
# for the collective timeout, which is set to more than this.
PATIENCE = 90


def check(r, undisturbed):
    diff = compare(r, undisturbed)
    assert diff["same_steps"] and diff["same_samples"]
    assert diff["max_loss_diff"] < 0.02
    assert r["failures"][0]["recovery_s"] < PATIENCE


@pytest.mark.parametrize("kind", ["kill", "term", "hang"])
@pytest.mark.parametrize("mode", ["full", "elastic", "peer"])
def test_recovered_run_matches(tmp_path, undisturbed, mode, kind):
    r = launch(tmp_path / "run", f"--mode={mode}", f"--inject={kind}@15:1")
    assert [f["kind"] for f in r["failures"]] == [kind]
    check(r, undisturbed)


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs four CUDA devices")
@pytest.mark.parametrize("second", ["kill@r1:3", "hang@r1:3", "kill@15:2"])
def test_second_failure(tmp_path, undisturbed, second):
    """During the recovery, or together with the neighbour that holds the copy."""
    r = launch(tmp_path / "run", "--mode=peer", "--inject=kill@15:1", f"--inject={second}")
    assert r["final_world"] == 2
    check(r, undisturbed)
