"""Whole jobs with a failure in them, against the same job without one."""

import pytest

from agent import TOLERANCE
from dtfr.metrics import compare

pytestmark = pytest.mark.jobs

STEPS, BATCH = 14, 12
COMMON = [f"--steps={STEPS}", "--ckpt-every=4", "--hang-timeout=4", "--warmup-timeout=60"]


@pytest.fixture(scope="module")
def undisturbed(job):
    r = job(3, "--mode=elastic", *COMMON)
    assert r["failures"] == [] and r["steps_run"] == STEPS
    return r


@pytest.fixture(scope="module")
def undisturbed_four(job):
    return job(4, "--mode=elastic", *COMMON)


def check(r, undisturbed, kind, world):
    diff = compare(r, undisturbed)
    assert diff["same_steps"] and diff["steps_compared"] == STEPS
    assert all(c["samples"] == BATCH for c in r["curve"])
    assert r["samples"] == undisturbed["samples"] == STEPS * BATCH
    print("max loss difference", diff["max_loss_diff"])
    assert diff["max_loss_diff"] < TOLERANCE
    assert r["final_world"] == world
    assert [f["kind"] for f in r["failures"]] == [kind]
    return r["failures"][0]


@pytest.mark.parametrize("kind", ["kill", "term", "hang"])
@pytest.mark.parametrize("mode", ["full", "elastic", "peer"])
def test_recovered_run_matches(job, undisturbed, mode, kind):
    r = job(3, f"--mode={mode}", *COMMON, f"--inject={kind}@7:1")
    f = check(r, undisturbed, kind, world=3 if mode == "full" else 2)
    if kind == "term":  # the leaving rank finishes the step and hands over its state
        assert f["steps_completed"] == 7 and f["steps_lost"] == 0
    else:
        assert f["steps_completed"] == 6
        assert f["resumed_from"] == (6 if mode == "peer" else 4)
        assert r["steps_lost"] == f["steps_lost"]


@pytest.mark.parametrize("mode", ["full", "peer"])
def test_losing_rank_zero(job, undisturbed, mode):
    r = job(3, f"--mode={mode}", *COMMON, "--inject=kill@7:0")
    check(r, undisturbed, "kill", world=3 if mode == "full" else 2)


def test_peer_two_failures_in_a_row(job, undisturbed):
    r = job(3, "--mode=peer", *COMMON, "--inject=kill@5:2", "--inject=kill@9:0")
    assert r["final_world"] == 1 and len(r["failures"]) == 2
    assert compare(r, undisturbed)["max_loss_diff"] < TOLERANCE
    assert r["samples"] == STEPS * BATCH


def test_peer_goes_to_disk_when_neighbours_die_together(job, undisturbed):
    r = job(3, "--mode=peer", *COMMON, "--inject=kill@7:0", "--inject=kill@7:1")
    assert r["final_world"] == 1 and r["steps"] == STEPS
    assert compare(r, undisturbed)["max_loss_diff"] < TOLERANCE


def test_two_copies_keep_that_in_memory(job, undisturbed):
    kills = ["--inject=kill@7:0", "--inject=kill@7:1"]
    r = job(3, "--mode=peer", "--peer-copies=2", *COMMON, *kills)
    assert r["final_world"] == 1 and r["steps"] == STEPS
    assert max(f["steps_lost"] for f in r["failures"]) <= 1
    assert compare(r, undisturbed)["max_loss_diff"] < TOLERANCE


def test_slow_rank_is_kept(job, undisturbed):
    r = job(3, "--mode=peer", *COMMON, "--inject=slow@5:1:100")
    assert r["failures"] == [] and r["final_world"] == 3
    assert compare(r, undisturbed)["max_loss_diff"] < TOLERANCE
    assert r["train_step_s"] > 0.05


@pytest.mark.parametrize("kind", ["kill", "hang"])
@pytest.mark.parametrize("mode", ["full", "elastic", "peer"])
def test_failure_during_the_recovery(job, undisturbed_four, mode, kind):
    """Worker 1 dies in a step. While its state is being restored, worker 3 fails too."""
    faults = ["--inject=kill@7:1", f"--inject={kind}@r1:3"]
    r = job(4, f"--mode={mode}", *COMMON, "--warmup-timeout=8", *faults)
    assert r["steps"] == STEPS and r["samples"] == STEPS * BATCH
    assert r["final_world"] == (4 if mode == "full" else 2)
    assert compare(r, undisturbed_four)["max_loss_diff"] < TOLERANCE
    (f,) = r["failures"]
    assert f["faults"] == 2
    assert f["resumed_from"] == (6 if mode == "peer" else 4)


def test_neighbour_lost_during_the_recovery(job, undisturbed_four):
    """Worker 2 held the only copy of worker 1's shard, so memory is not enough."""
    r = job(4, "--mode=peer", *COMMON, "--inject=kill@7:1", "--inject=kill@r1:2")
    assert r["final_world"] == 2 and r["samples"] == STEPS * BATCH
    assert r["failures"][0]["resumed_from"] == 4  # the last disk checkpoint
    assert compare(r, undisturbed_four)["max_loss_diff"] < TOLERANCE
