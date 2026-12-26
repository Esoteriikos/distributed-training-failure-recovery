import json
import sys

import pytest

import agent
from dtfr import sweep


@pytest.mark.jobs
@pytest.mark.skipif(sys.platform == "win32", reason="the sweep starts jobs with torchrun")
def test_sweep_from_run_to_table(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sweep, "LAUNCH", [agent.LAUNCH])
    out = tmp_path / "sweep.json"
    command = ["run", "--nproc=2", f"--out={out}", f"--runs={tmp_path / 'runs'}", "--steps=20",
               "--intervals", "6", "--peer-intervals", "1", "--failures", "0", "1",
               "--seeds", "1", "--", *agent.TINY]  # fmt: skip
    assert sweep.main(command) == 0
    rows = json.loads(out.read_text())["rows"]
    assert len(rows) == 7
    assert all(r["samples"] == 20 * 12 and r["step_s"] > 0 for r in rows)
    assert all(len(r["failures"]) == r["point"]["failures"] for r in rows)
    monkeypatch.setattr(sweep.subprocess, "run", None)  # a second call has nothing left to do
    monkeypatch.setattr(sweep, "head_commit", lambda: "")
    assert sweep.main(command) == 0
    assert sweep.main(["table", str(out)]) == 0
    table = capsys.readouterr().out
    assert all(
        f"| {m} | {n} | 1 | " in table for m, n in (("full", 6), ("elastic", 6), ("peer", 1))
    )
