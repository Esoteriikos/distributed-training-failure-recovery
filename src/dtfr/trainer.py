"""One training process on one device. Started by a supervisor (`dtfr.launch`).

The supervisor and the trainer talk through the job's TCPStore:
  plan/<gen>    who is in a generation; published by the coordinator after a failure
  beat/<worker> "gen:step:phase", so the coordinator can tell a hung rank from the ranks
                that wait for it

Phases: c forward/backward, w work that may take longer (starting, restoring state, the first
step), s waiting for or talking to the other ranks, i idle until the next plan.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import signal
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed import PrefixStore, TCPStore
from torch.nn.parallel import DistributedDataParallel

from . import checkpoint
from .comm import Comm, PeerLost
from .config import Config, Fault
from .data import GlobalBatchSampler, encode, load_text
from .model import ModelConfig, build_model
from .sharding import ShardedAdam, ShardLayout, unflatten_into
from .snapshots import ShardLost, Snapshots, move_shards, new_layout

DONE = 0
STOPPED = 10  # state is on disk, restart me
PEER_FAILED = 11  # a collective failed, this rank is fine
LEFT = 20  # asked to leave, state handed over
SHARD_LOST = 30  # peer memory cannot restore the state, disk has to

POLL = 0.05
# Generations count up across torchrun restarts, so checkpoints and logs stay ordered.
GENS_PER_RESTART = 1000


def connect(host: str, port: int, prefix: str, master: bool = False) -> PrefixStore:
    store = TCPStore(
        host, port, is_master=master, wait_for_workers=False, timeout=timedelta(seconds=60)
    )
    return PrefixStore(prefix, store)


@dataclass
class Start:
    config: Path
    worker: int
    local_rank: int
    gen: int
    members: list[int]
    resume: bool
    host: str
    port: int
    prefix: str

    def argv(self) -> list[str]:
        return [json.dumps(self.__dict__ | {"config": str(self.config)})]

    @classmethod
    def parse(cls, argv: list[str]) -> Start:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("start", help="JSON written by the supervisor")
        raw = json.loads(p.parse_args(argv).start)
        return cls(**raw | {"config": Path(raw["config"])})


class Trainer:
    def __init__(self, start: Start, device: torch.device, backend: str) -> None:
        self.start, self.device, self.backend = start, device, backend
        self.cfg = Config.load(start.config)
        self.run_dir = Path(self.cfg.run_dir)
        self.worker = start.worker
        self.gen, self.members = start.gen, start.members
        self.store = connect(start.host, start.port, start.prefix)
        self.comm: Comm | None = None
        self.step = 0
        self.beat = (self.gen, 0, "w")
        self.leave = False
        self.finished = False
        self.warm = False
        log = self.run_dir / f"trainer_{self.worker}_{start.gen:06d}.jsonl"
        self.log_file = log.open("a", encoding="utf-8")

    def log(self, **rec: object) -> None:
        rec = {"t": time.time(), "worker": self.worker, "gen": self.gen, **rec}
        self.log_file.write(json.dumps(rec) + "\n")
        self.log_file.flush()

    # -- background threads ---------------------------------------------------------------

    def watch(self) -> None:
        """Publish the heartbeat, and call the generation off once a newer plan exists.
        Uses its own connection: a blocking call on a store client holds its lock."""
        s = self.start
        store = connect(s.host, s.port, s.prefix)
        while not self.finished:
            store.set(f"beat/{self.worker}", "{}:{}:{}".format(*self.beat))
            comm = self.comm
            if comm is not None and not comm.called_off.is_set():
                if store.check([f"plan/{comm.gen + 1}"]):
                    self.log(event="called_off", outcome=comm.call_off()[:300])
            time.sleep(POLL)

    @staticmethod
    def die_with_parent() -> None:
        """The supervisor holds the other end of stdin, so end of file means it is gone."""
        while os.read(0, 1024):
            pass
        os._exit(1)

    # -- one generation -------------------------------------------------------------------

    def open_generation(self, gen: int, members: list[int]) -> None:
        self.gen, self.members, self.warm = gen, members, False
        self.beat = (gen, 0, "s")
        self.gather()
        self.comm = Comm(self.store, gen, members, self.worker, self.device, self.backend,
                         self.cfg.collective_timeout)  # fmt: skip
        self.beat = (gen, 0, "w")
        # A fresh module each time: the hooks of the previous DDP wrapper sit on the old
        # parameters.
        self.model = build_model(self.model_cfg, self.cfg.seed, self.device)

    def gather(self) -> None:
        """Wait until every member of the generation is here. Setting up a process group
        blocks until its timeout if a member died since the plan was made; this wait ends
        as soon as there is a newer plan."""
        key = f"gather/{self.gen}"
        self.store.add(key, 1)
        while self.store.add(key, 0) < len(self.members):
            if self.store.check([f"plan/{self.gen + 1}"]):
                raise PeerLost(f"generation {self.gen} was called off")
            time.sleep(0.005)

    def make_optimizer(self, layout: ShardLayout | None = None) -> None:
        comm = self.comm
        self.opt = ShardedAdam(self.model, comm.rank, comm.world, self.cfg.lr, layout)

    def start_training(self) -> None:
        self.beat = (self.gen, 0, "s")
        ids = [self.device] if self.device.type == "cuda" else None
        self.ddp = DistributedDataParallel(self.model, device_ids=ids)
        comm = self.comm
        self.ckpt = checkpoint.Checkpointer(
            self.run_dir / "ckpt", self.gen, comm.rank, comm.world, self.device
        )
        if self.cfg.mode == "peer":
            self.snaps.take(self.step, self.model, self.opt, comm)
        self.log(event="generation", step=self.step, rank=comm.rank, members=self.members)

    def load_from_disk(self) -> None:
        """Rank 0 picks the checkpoint, so all ranks load the same one."""
        key = f"resume/{self.gen}"
        if self.comm.rank == 0:
            found = checkpoint.list_complete(self.run_dir / "ckpt")
            self.store.set(key, json.dumps(found[-1].path.name if found else None))
        name = json.loads(self.store.get(key))
        if name is None:
            return
        found = checkpoint.list_complete(self.run_dir / "ckpt")
        ckpt = next(c for c in found if c.path.name == name)
        checkpoint.load(ckpt, self.model, self.opt)
        self.step = ckpt.step
        self.log(event="loaded", step=ckpt.step, written_by=ckpt.world)
        self.trip_in_recovery()

    def reform(self, gen: int, members: list[int]) -> None:
        """Go on with the survivors from the newest snapshot they all hold."""
        self.open_generation(gen, members)
        self.beat = (gen, 0, "s")
        seq = self.comm.agree_min(self.snaps.newest.seq)
        self.beat = (gen, 0, "w")
        snap = self.snaps.roll_back(seq)
        unflatten_into(snap.model, list(self.model.parameters()))
        self.make_optimizer(new_layout(snap, members))
        self.opt.updates = snap.updates
        self.trip_in_recovery()
        self.beat = (gen, 0, "s")
        sent = move_shards(snap, self.opt, self.comm, self.cfg.peer_copies)
        self.log(event="moved", sent_bytes=4 * sent, shard_bytes=4 * self.opt.flat.numel())
        self.step = snap.step
        self.start_training()

    def recover(self, reason: str) -> None:
        """Peer mode: wait for the coordinator's plan and follow it. A failure during the
        recovery itself just leads to the next plan."""
        self.log(event="interrupted", step=self.step, reason=reason[:300])
        self.beat = (self.gen, self.step, "i")
        while True:
            self.leave_generation()
            gen, plan = self.next_plan()
            if plan["action"] != "reform" or self.worker not in plan["members"]:
                time.sleep(3600)  # the supervisor is about to end this process
            try:
                self.reform(gen, plan["members"])
                return
            except ShardLost:
                raise
            except RuntimeError as e:
                self.log(event="interrupted", step=self.step, reason=str(e)[:300])

    def leave_generation(self) -> None:
        """Let go of everything that keeps the broken group alive before waiting for the
        others. Its connections stay open as long as the DDP wrapper or a pending operation
        refers to it, and a survivor blocked on one of them would sit out the timeout. The
        old model goes too: there may be no room for two."""
        self.comm.close(broken=True)
        self.ddp = self.model = self.opt = self.ckpt = None
        gc.collect()

    def next_plan(self) -> tuple[int, dict]:
        """The newest plan after the current generation."""
        gen = self.gen
        deadline = time.monotonic() + 2 * self.cfg.collective_timeout
        while True:
            while self.store.check([f"plan/{gen + 1}"]):
                gen += 1
            if gen > self.gen:
                return gen, json.loads(self.store.get(f"plan/{gen}"))
            if time.monotonic() > deadline:
                raise TimeoutError("a collective failed but no rank was reported lost")
            time.sleep(0.01)

    # -- the run --------------------------------------------------------------------------

    def run(self) -> int:
        cfg = self.cfg
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "leave", True))
        threading.Thread(target=self.die_with_parent, daemon=True).start()
        threading.Thread(target=self.watch, daemon=True).start()
        self.data = encode(load_text(cfg.data), cfg.context)
        self.sampler = GlobalBatchSampler(self.data.n_windows, cfg.global_batch, cfg.seed)
        self.model_cfg = ModelConfig(
            len(self.data.vocab), cfg.context, cfg.d_model, cfg.n_heads, cfg.n_layers
        )
        self.snaps = Snapshots(self.device, cfg.peer_copies)
        try:
            self.open_generation(self.start.gen, self.start.members)
            self.make_optimizer()
            if self.start.resume:
                self.load_from_disk()
            self.start_training()
        except torch.OutOfMemoryError:
            raise
        except RuntimeError as e:
            self.log(event="interrupted", step=self.step, reason=str(e)[:300])
            traceback.print_exc()
            return PEER_FAILED
        while self.step < cfg.steps:
            failure = None
            try:
                code = self.train_step(self.step + 1)
                if code is not None:
                    return code
            except torch.OutOfMemoryError:
                raise
            except RuntimeError as e:
                if cfg.mode != "peer":
                    self.log(event="interrupted", step=self.step, reason=str(e)[:300])
                    return PEER_FAILED
                failure = str(e)
            # Outside the handler: the exception's frames refer to the broken group.
            if failure is not None:
                try:
                    self.recover(failure)
                except ShardLost as lost:
                    self.log(event="shard_lost", step=self.step, reason=str(lost))
                    return SHARD_LOST
        self.beat = (self.gen, self.step, "i")
        self.ckpt.wait()
        self.log(event="done", step=self.step)
        try:
            self.meet("done")
        except PeerLost:
            pass  # the work is complete; what happens to the others is for the coordinator
        return DONE

    def train_step(self, step: int) -> int | None:
        cfg, comm = self.cfg, self.comm
        t0 = time.perf_counter()
        self.beat = (self.gen, step, "c" if self.warm else "w")
        comm.check()
        faults = [f for f in cfg.faults if f.worker == self.worker]
        for f in faults:
            if f.kind == "slow" and step >= f.step:
                time.sleep(f.ms / 1000)
        starts = self.sampler.rank_indices(step - 1, comm.rank, comm.world)
        parts = starts.split(cfg.micro_batch)
        # DDP averages over the ranks. Scaling each rank's sum by world/global_batch makes
        # that average the mean over the global batch, also when ranks have unequal shares.
        scale = comm.world / cfg.global_batch
        stats = torch.zeros(3, dtype=torch.float64, device=self.device)
        self.opt.zero_grad()
        for part in parts[:-1]:
            with self.ddp.no_sync():
                stats[0] += self.forward_backward(part, scale)
        for f in faults:
            if f.step == step and not f.recovery:
                self.trip(f)
        stats[0] += self.forward_backward(parts[-1], scale, syncs=step)
        self.opt.step()
        stats[1] = len(starts)
        leaving = self.leave  # the signal handler may set it at any moment
        stats[2] = float(leaving)
        if comm.world > 1:
            dist.all_reduce(stats)
        comm.sync()
        loss, samples, leavers = stats.tolist()
        # This reduction is the last use of the communicator in the step. If it carries the
        # right count, the gradients and parameters before it arrived as well.
        if round(samples) != cfg.global_batch or not math.isfinite(loss):
            raise PeerLost(f"step {step} came back with {samples} samples, loss {loss}")
        t1 = time.perf_counter()
        self.step, self.warm = step, True

        due = cfg.ckpt_every > 0 and step % cfg.ckpt_every == 0
        if due or leavers:
            self.ckpt.save(step, self.model, self.opt)
            if cfg.blocking_write or leavers:
                self.ckpt.wait()
        t2 = time.perf_counter()
        # Logged before the snapshot: from here on the step counts as completed.
        rec = {"step": step, "loss": loss / cfg.global_batch, "samples": round(samples),
               "world": comm.world, "train_s": t1 - t0, "ckpt_s": t2 - t1}  # fmt: skip
        snap_due = cfg.mode == "peer" and (step % cfg.peer_every == 0 or leavers)
        snap_due = snap_due and step < cfg.steps
        if not snap_due:
            self.log(**rec, snap_s=0.0)
        else:
            try:
                self.snaps.take(step, self.model, self.opt, comm)
            finally:
                self.log(**rec, snap_s=time.perf_counter() - t2)
        if comm.rank == 0 and step % cfg.log_every == 0:
            print(f"step {step} loss {rec['loss']:.4f} world {comm.world}", flush=True)
        if not leavers or step == cfg.steps:
            return None
        self.meet("handed_over")  # every shard is on disk and, in peer mode, on a neighbour
        if leaving:
            return LEFT
        if cfg.mode != "peer":
            return STOPPED
        raise PeerLost("a rank is leaving")

    def meet(self, name: str) -> None:
        """A barrier through the store. Leaving right after a collective could cut off a
        rank that has not read its last bytes yet."""
        key = f"{name}/{self.gen}"
        self.store.add(key, 1)
        deadline = time.monotonic() + self.cfg.collective_timeout
        while self.store.add(key, 0) < self.comm.world:
            self.comm.check()
            if time.monotonic() > deadline:
                raise PeerLost(f"not every rank reached {name}")
            time.sleep(0.005)

    def forward_backward(
        self, starts: torch.Tensor, scale: float, syncs: int | None = None
    ) -> torch.Tensor:
        x, y = (t.to(self.device, non_blocking=True) for t in self.data.batch(starts))
        loss = self.ddp(x, y)
        if syncs is not None:  # the gradient all-reduce runs inside this backward
            self.beat = (self.gen, syncs, "s")
        (loss * scale).backward()
        return loss.detach()

    def trip_in_recovery(self) -> None:
        """The state is restored in part and the other ranks are waiting for the rest."""
        nth = self.gen // GENS_PER_RESTART + self.gen % GENS_PER_RESTART
        for f in self.cfg.faults:
            if f.worker == self.worker and f.recovery == nth:
                self.trip(f)

    def trip(self, f: Fault) -> None:
        """Injected faults fire once."""
        if f.kind == "slow":
            return
        fired = self.run_dir / f"fired_{f.kind}_{f.step}_{f.recovery}_{f.worker}"
        if fired.exists():
            return  # the step is being redone after the recovery
        fired.touch()
        self.log(event="fault", kind=f.kind, step=f.step, recovery=f.recovery)
        if f.kind == "kill":
            os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))
        elif f.kind == "term":
            signal.raise_signal(signal.SIGTERM)
        elif f.kind == "hang":
            while True:
                time.sleep(3600)


def run_and_exit(argv: list[str], device: torch.device, backend: str) -> None:
    trainer = Trainer(Start.parse(argv), device, backend)
    try:
        code = trainer.run()
    except BaseException as e:  # noqa: BLE001
        trainer.log(event="crash", error=repr(e)[:500])
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Skip the interpreter's teardown: it would wait for collectives that never finish.
    os._exit(code)


def main() -> None:
    argv = sys.argv[1:]
    device = torch.device("cuda", Start.parse(argv).local_rank)
    torch.cuda.set_device(device)
    run_and_exit(argv, device, "nccl")


if __name__ == "__main__":
    main()
