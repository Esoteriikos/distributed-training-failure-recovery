"""The module torchrun starts, once per GPU:

    torchrun --standalone --nproc-per-node=4 --max-restarts=3 -m dtfr.launch --mode peer

torchrun ends every process of the job when one of them fails, which rules out survivors
that keep running. So the process torchrun starts is only a supervisor: it owns a trainer
as a child process, and what it does when a trainer dies depends on the mode.

full     It fails too, and torchrun restarts everyone from the last disk checkpoint.
elastic  All trainers are replaced by a new set without the lost one, from disk.
peer     The surviving trainers keep running and rebuild the state from host memory.

The supervisor of rank 0 also coordinates: it decides who is in the next generation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from torch.distributed import Store

from . import metrics
from .config import Config, add_config_args, config_from
from .trainer import DONE, LEFT, PEER_FAILED, POLL, SHARD_LOST, STOPPED, Start, connect

HEALTHY = {DONE, STOPPED, PEER_FAILED, SHARD_LOST}
# Generations count up across torchrun restarts, so checkpoints and logs stay ordered.
GENS_PER_RESTART = 1000


class EventLog:
    def __init__(self, run_dir: Path, worker: int, restart: int) -> None:
        self.path = run_dir / f"events_{worker}_{restart}.jsonl"

    def add(self, event: str, **fields: object) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "event": event, **fields}) + "\n")
        print(event, *(f"{k}={v}" for k, v in fields.items()), flush=True)


class Coordinator:
    """Turns trainer exits and heartbeats into plans. Holds no process itself."""

    def __init__(self, cfg: Config, store: Store, events: EventLog, gen: int, world: int) -> None:
        self.cfg, self.store, self.events = cfg, store, events
        self.gen = gen
        self.members = list(range(world))
        self.started = dict.fromkeys(self.members, gen)  # generation each trainer began in
        self.exits: dict[int, int] = {}
        self.beats: dict[int, tuple[str, float]] = {}
        self.killed: set[tuple[int, int]] = set()
        self.recoveries = 0
        self.first_exit = 0.0

    def tick(self, now: float) -> None:
        self.read_exits(now)
        self.kill_hung(now)
        if self.cfg.mode != "full" and self.exits:
            self.decide(now)

    def read_exits(self, now: float) -> None:
        for w in self.members:
            key = f"exit/{w}/{self.started[w]}"
            if w not in self.exits and self.store.check([key]):
                self.exits[w] = int(self.store.get(key))
                self.first_exit = self.first_exit or now

    def decide(self, now: float) -> None:
        lost = [w for w, code in self.exits.items() if code not in HEALTHY]
        # Trainers that are out but not lost can only come back from disk.
        need_disk = any(c in HEALTHY for c in self.exits.values())
        everyone_out = len(self.exits) == len(self.members)
        if all(c == DONE for c in self.exits.values()):
            if everyone_out:
                self.finish(0)
            return
        crashed = [w for w in lost if self.exits[w] != LEFT]
        if self.cfg.mode == "elastic" or need_disk:
            # An orderly stop is complete when all are out. A failed collective only says
            # that someone else died; give that exit a moment to be reported.
            if not crashed and not everyone_out and now - self.first_exit < 5:
                return
            self.publish("relaunch", lost)
        elif lost:
            self.publish("reform", lost)

    def publish(self, action: str, lost: list[int]) -> None:
        members = [w for w in self.members if w not in lost]
        self.recoveries += 1
        if not members or self.recoveries > self.cfg.max_relaunch:
            self.finish(1)
            return
        self.gen += 1
        self.members = members
        if action == "relaunch":
            self.started = dict.fromkeys(members, self.gen)
        self.exits.clear()
        self.beats.clear()
        self.first_exit = 0.0
        self.store.set(f"plan/{self.gen}", json.dumps({"action": action, "members": members}))
        self.events.add("plan", gen=self.gen, action=action, members=members, lost=lost)

    def finish(self, code: int) -> None:
        self.store.set("final", str(code))

    def kill_hung(self, now: float) -> None:
        """A rank is hung when it stays in its own computation while another rank of the
        same generation has been waiting for it for the whole timeout."""
        waiting, busy = [], []
        for w in self.members:
            if w in self.exits or not self.store.check([f"beat/{w}"]):
                continue
            value = self.store.get(f"beat/{w}").decode()
            if w not in self.beats or self.beats[w][0] != value:
                self.beats[w] = (value, now)
            gen, step, phase = value.split(":")
            if int(gen) == self.gen:
                age = now - self.beats[w][1]
                (waiting if phase == "s" else busy).append((w, int(step), phase, age))
        for w, step, phase, age in busy:
            limit = {"c": self.cfg.hang_timeout, "w": self.cfg.warmup_timeout}.get(phase)
            if limit is None or age < limit or (w, self.started[w]) in self.killed:
                continue
            if any(s >= step and a >= limit for _, s, _, a in waiting):
                self.killed.add((w, self.started[w]))
                self.store.set(f"kill/{w}/{self.started[w]}", "1")
                self.events.add("hung", worker=w, step=step, waited=round(age, 1))


class Supervisor:
    def __init__(self, cfg: Config, trainer: list[str]) -> None:
        env = os.environ
        self.cfg, self.trainer = cfg, trainer
        self.worker, self.world = int(env["RANK"]), int(env["WORLD_SIZE"])
        self.local_rank = int(env["LOCAL_RANK"])
        self.restart = int(env.get("TORCHELASTIC_RESTART_COUNT", "0"))
        self.gen = self.restart * GENS_PER_RESTART
        self.host, self.port = env["MASTER_ADDR"], int(env["MASTER_PORT"])
        self.prefix = f"dtfr/{self.restart}"
        agent_store = env.get("TORCHELASTIC_USE_AGENT_STORE", "").lower() == "true"
        master = self.worker == 0 and not agent_store
        self.store = connect(self.host, self.port, self.prefix, master)
        self.run_dir = Path(cfg.run_dir)
        self.child: subprocess.Popen | None = None
        self.child_gen = -1

    def prepare(self) -> None:
        if self.worker == 0:
            self.cfg.save(self.run_dir / "config.json")
            self.store.set("ready", "1")
        self.store.wait(["ready"])

    def spawn(self, members: list[int], resume: bool) -> None:
        start = Start(self.run_dir / "config.json", self.worker, self.local_rank, self.gen,
                      members, resume, self.host, self.port, self.prefix)  # fmt: skip
        env = dict(os.environ)
        if self.cfg.mode == "peer":
            # By default the NCCL watchdog ends the process when a collective fails.
            env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
        self.child = subprocess.Popen(self.trainer + start.argv(), stdin=subprocess.PIPE, env=env)
        self.child_gen = self.gen

    def end_child(self) -> None:
        if self.child is not None:
            self.child.kill()
            self.child.wait()
            self.child = None

    def run(self) -> int:
        self.prepare()
        events = EventLog(self.run_dir, self.worker, self.restart)
        members = list(range(self.world))
        coordinator = None
        if self.worker == 0:
            coordinator = Coordinator(self.cfg, self.store, events, self.gen, self.world)
        self.spawn(members, resume=self.restart > 0)
        try:
            while True:
                code = self.child.poll() if self.child is not None else None
                if code is not None:
                    self.child = None
                    if code != DONE:
                        events.add("exit", worker=self.worker, gen=self.child_gen, code=code)
                    if self.cfg.mode == "full":
                        return self.finish_full(code)
                    self.store.set(f"exit/{self.worker}/{self.child_gen}", str(code))
                if self.store.check([f"kill/{self.worker}/{self.child_gen}"]) and self.child:
                    self.child.kill()
                    self.store.delete_key(f"kill/{self.worker}/{self.child_gen}")
                if self.store.check([f"plan/{self.gen + 1}"]):
                    self.gen += 1
                    self.follow(json.loads(self.store.get(f"plan/{self.gen}")))
                if coordinator is not None:
                    coordinator.tick(time.monotonic())
                if self.store.check(["final"]):
                    code = int(self.store.get("final"))
                    if self.worker == 0:
                        self.report()
                        time.sleep(1)  # let the others read the store before it goes away
                    return code
                time.sleep(POLL)
        finally:
            self.end_child()

    def follow(self, plan: dict) -> None:
        if self.worker not in plan["members"]:
            self.end_child()
        elif plan["action"] == "relaunch":
            self.end_child()
            self.spawn(plan["members"], resume=True)

    def finish_full(self, code: int) -> int:
        """Leave the rest to torchrun: it restarts the whole job if any process fails. A
        rank that merely lost its peers waits, so that the first failure torchrun sees is
        the rank that died."""
        if code == DONE:
            if self.worker == 0:
                self.report()
            return 0
        if code in HEALTHY:
            time.sleep(5)
        return 1

    def report(self) -> None:
        result = metrics.write_result(self.run_dir)
        print(metrics.describe(result), flush=True)


def claim(run_dir: Path, job: str, overwrite: bool) -> str | None:
    """Take the run directory for this torchrun job. A restarted job finds its own id in
    it; anything else in there belongs to another run. Returns the reason if refused."""
    owner = run_dir / "job_id"
    if run_dir.exists() and any(run_dir.iterdir()):
        if owner.exists() and owner.read_text() == job:
            restarted = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0") != "0"
            if restarted:
                return None
        if not overwrite:
            return f"{run_dir} is not empty; pick another --run-dir or pass --overwrite"
        if not owner.exists():
            return f"{run_dir} was not made by dtfr.launch, not deleting it"
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    owner.write_text(job)
    return None


def main(argv: list[str] | None = None, trainer: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="torchrun ... -m dtfr.launch", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    add_config_args(p)
    p.add_argument("--overwrite", action="store_true", help="delete an existing run directory")
    ns = p.parse_args(argv)
    if "RANK" not in os.environ:
        p.error("start this with torchrun")
    try:
        cfg = config_from(ns, int(os.environ["WORLD_SIZE"]))
    except ValueError as e:
        p.error(str(e))
    if trainer is None:
        import torch

        if torch.cuda.device_count() <= int(os.environ["LOCAL_RANK"]):
            p.error("one CUDA device per process is required")
        trainer = [sys.executable, "-m", "dtfr.trainer"]
    if os.environ["RANK"] == "0":
        problem = claim(Path(cfg.run_dir), os.environ.get("TORCHELASTIC_RUN_ID", ""), ns.overwrite)
        if problem:
            p.error(problem)
    # torchrun ends its processes with SIGTERM; raise so that `finally` ends the trainer.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    return Supervisor(cfg, trainer).run()


if __name__ == "__main__":
    sys.exit(main())
