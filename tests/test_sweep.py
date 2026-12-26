import json

import pytest

from dtfr import sweep
from dtfr.config import Config, add_config_args, config_from
from dtfr.sweep import Point, arguments, break_even, grid, summarize


def row(mode, every, failures, step_s, time_lost=None):
    f = {"steps_lost": 4, "recovery_s": 2.0, "time_lost_s": time_lost}
    return {"point": vars(Point(mode, every, failures, 1)) | {}, "step_s": step_s, "wall_s": 9.0,
            "failures": [f] * failures}  # fmt: skip


def test_grid_has_one_reference_per_seed():
    points = grid([10, 50], [1], [0, 1], [1, 2])
    assert len(points) == len(set(points)) == 2 * (1 + 2 * 5)
    assert sum(p.mode == "none" for p in points) == 2


@pytest.mark.parametrize("failures", [0, 1, 3])
def test_every_mode_gets_the_same_valid_faults(failures):
    import argparse

    seen = set()
    for mode in ("full", "elastic", "peer"):
        p = argparse.ArgumentParser()
        add_config_args(p)
        ns = p.parse_args(arguments(Point(mode, 10, failures, 5), 100, 50))
        cfg = config_from(ns, world=4)
        assert isinstance(cfg, Config) and cfg.mode == mode
        assert len({f.worker for f in cfg.faults}) == failures
        seen.add(tuple(cfg.faults))
    assert len(seen) == 1


def test_summary_and_break_even(tmp_path, capsys):
    rows = [
        row("none", 0, 0, 1.00), row("full", 50, 0, 1.01), row("full", 50, 1, 1.01, 31.0),
        row("peer", 1, 0, 1.06), row("peer", 1, 1, 1.06, 1.0),
    ]  # fmt: skip
    lines = {(x["mode"], x["failures"]): x for x in summarize(rows)}
    assert lines["peer", 1]["overhead_pct"] == pytest.approx(6)
    # 30 s saved per failure against 0.05 s more per step
    assert break_even(lines["peer", 1], lines["full", 1]) == pytest.approx(600)
    assert break_even(lines["full", 1], lines["peer", 1]) is None
    f = tmp_path / "sweep.json"
    f.write_text(json.dumps({"rows": rows}))
    assert sweep.main(["table", str(f)]) == 0
    assert "| 1 | 50 | 1 | 600 steps between failures |" in capsys.readouterr().out


def test_results_of_different_setups_do_not_mix(tmp_path):
    out = tmp_path / "sweep.json"
    out.write_text(json.dumps({"nproc": 4, "rows": []}))
    with pytest.raises(SystemExit, match="4 workers"):
        sweep.main(["run", "--nproc", "2", "--out", str(out), "--failures", "0", "1"])
