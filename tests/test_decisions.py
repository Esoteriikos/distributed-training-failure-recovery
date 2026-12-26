"""What the coordinator decides, and what the metrics make of a log."""

import json

import pytest

from dtfr.config import Config
from dtfr.launch import Coordinator, claim
from dtfr.metrics import analyze, compare
from dtfr.trainer import DONE, LEFT, PEER_FAILED, SHARD_LOST, STOPPED


class DictStore(dict):
    def check(self, keys):
        return all(k in self for k in keys)

    def set(self, key, value):
        self[key] = value.encode()

    def get(self, key):
        return self[key]


class NoEvents:
    def add(self, *args, **kwargs):
        pass


def coordinator(mode, world=3, **cfg):
    return Coordinator(Config(mode=mode, **cfg), DictStore(), NoEvents(), 0, world)


def plan(c, gen):
    raw = c.store.get(f"plan/{gen}") if c.store.check([f"plan/{gen}"]) else "null"
    return json.loads(raw)


def exits(c, now=0.0, gen=0, **codes):
    for name, code in codes.items():
        c.store.set(f"exit/{name[1:]}/{gen}", str(code))
    c.tick(now)


def test_peer_mode_reforms_with_the_survivors():
    c = coordinator("peer")
    exits(c, w1=-9)
    assert plan(c, 1) == {"action": "reform", "members": [0, 2]}
    exits(c, w2=-9)
    assert plan(c, 2) == {"action": "reform", "members": [0]}
    exits(c, w0=DONE)
    assert c.store.get("final") == b"0"


def test_peer_mode_falls_back_to_disk_when_a_shard_is_lost():
    c = coordinator("peer", world=4)
    exits(c, w1=-9, w2=-9)
    assert plan(c, 1) == {"action": "reform", "members": [0, 3]}
    exits(c, w0=SHARD_LOST)
    assert plan(c, 2) is None  # the other survivor is about to report the same
    exits(c, w3=SHARD_LOST)
    assert plan(c, 2) == {"action": "relaunch", "members": [0, 3]}
    exits(c, gen=2, w0=DONE, w3=DONE)
    assert c.store.get("final") == b"0"


def test_elastic_waits_for_the_exit_that_explains_a_failed_collective():
    c = coordinator("elastic")
    exits(c, now=10.0, w0=PEER_FAILED)
    assert plan(c, 1) is None
    exits(c, now=11.0, w2=-9)
    assert plan(c, 1) == {"action": "relaunch", "members": [0, 1]}


def test_elastic_relaunches_after_an_orderly_leave():
    c = coordinator("elastic")
    exits(c, w1=LEFT)
    assert plan(c, 1) is None  # the others are still writing their shards
    exits(c, w0=STOPPED, w2=STOPPED)
    assert plan(c, 1) == {"action": "relaunch", "members": [0, 2]}


def test_ranks_that_finish_early_do_not_count_as_lost():
    c = coordinator("peer")
    exits(c, now=0.0, w0=DONE)
    exits(c, now=60.0, w1=DONE)
    assert plan(c, 1) is None and not c.store.check(["final"])
    exits(c, now=61.0, w2=DONE)
    assert c.store.get("final") == b"0"


def test_gives_up_when_nobody_is_left_or_too_often():
    c = coordinator("peer", world=1)
    exits(c, w0=1)
    assert c.store.get("final") == b"1"
    c = coordinator("elastic", world=5, max_relaunch=1)
    exits(c, w0=1)
    exits(c, gen=1, w1=1)
    assert c.store.get("final") == b"1"


@pytest.mark.parametrize("phase,limit", [("c", 10.0), ("w", 180.0)])
def test_only_the_rank_the_others_wait_for_is_hung(phase, limit):
    c = coordinator("peer")
    for w, p in enumerate(["s", phase, "s"]):
        c.store.set(f"beat/{w}", f"0:8:{p}")
    c.tick(0.0)
    c.tick(limit - 1)
    assert not c.store.check(["kill/1/0"])
    c.tick(limit + 1)
    assert c.store.check(["kill/1/0"])
    assert not c.store.check(["kill/0/0"]) and not c.store.check(["kill/2/0"])


def test_a_slow_step_on_every_rank_is_not_a_hang():
    c = coordinator("peer")
    for w in range(3):
        c.store.set(f"beat/{w}", "0:8:c")
    c.tick(0.0)
    c.tick(100.0)
    assert not any(k.startswith("kill/") for k in c.store)


def test_run_directory_belongs_to_one_job(tmp_path, monkeypatch):
    run = tmp_path / "run"
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "0")
    assert claim(run, "a", False) is None
    (run / "log").write_text("x")
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "1")
    assert claim(run, "a", False) is None and (run / "log").exists()
    assert "not empty" in claim(run, "b", False)
    assert claim(run, "b", True) is None and not (run / "log").exists()
    other = tmp_path / "photos"
    other.mkdir()
    (other / "cat.jpg").write_text("x")
    assert "not made by" in claim(other, "b", True)
    assert (other / "cat.jpg").exists()


def step(t, gen, n, world=2):
    base = {"t": t, "gen": gen, "step": n, "loss": 1.0 / n, "samples": 8, "world": world}
    return base | {"worker": 0, "train_s": 1.0, "ckpt_s": 0.0, "snap_s": 0.0}


def test_metrics_of_a_failure():
    logs = [
        {"t": 0.0, "event": "generation", "gen": 0, "step": 0, "worker": 0},
        *(step(float(n), 0, n) for n in range(1, 6)),
        {"t": 5.5, "event": "fault", "gen": 0, "step": 6, "kind": "kill", "worker": 1},
        {"t": 8.0, "event": "generation", "gen": 1, "step": 3, "worker": 0},
        *(step(5.0 + n, 1, n, world=1) for n in range(4, 8)),
    ]
    events = [{"t": 6.0, "event": "exit", "worker": 1, "gen": 0, "code": -9}]
    r = analyze(logs, events)
    assert r["steps"] == 7 and r["samples"] == 56 and r["final_world"] == 1
    assert r["steps_run"] == 9 and r["steps_lost"] == 2
    (f,) = r["failures"]
    assert (f["kind"], f["steps_completed"], f["resumed_from"], f["steps_lost"]) == (
        "kill",
        5,
        3,
        2,
    )
    assert f["detect_s"] == pytest.approx(0.5)
    assert f["recovery_s"] == pytest.approx(3.5)  # step 4 done at 9.0
    assert f["time_lost_s"] == pytest.approx(4.5)  # step 6 done at 11.0, a step takes 1 s
    assert compare(r, r) == {
        "steps_compared": 7, "same_steps": True, "same_samples": True, "max_loss_diff": 0.0,
    }  # fmt: skip
