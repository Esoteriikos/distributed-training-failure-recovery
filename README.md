# distributed-training-failure-recovery

Data-parallel training that survives the loss of a worker. It answers one question: when a
worker dies, how little work and time can be lost, and can training go on with fewer workers?

A small transformer is trained with DDP and an optimizer whose state is sharded over the
ranks. Faults are injected at a chosen step, and the run recovers in one of three ways:

| mode | what happens on a failure | state comes from | workers afterwards |
|---|---|---|---|
| `full` | `torchrun` restarts every process | last disk checkpoint | same number |
| `elastic` | the remaining workers are restarted | last disk checkpoint, re-sharded | one fewer |
| `peer` | the remaining workers keep running | host memory of the survivors | one fewer |

`full` is the baseline: a synchronous checkpoint every N steps and a complete restart.

## Quickstart

Linux with CUDA GPUs, Python 3.12 or later, and [uv](https://docs.astral.sh/uv/). The commands use
four GPUs; set `--nproc-per-node` to the number you have, at least two.

```bash
git clone https://github.com/Esoteriikos/distributed-training-failure-recovery
cd distributed-training-failure-recovery
uv sync
uv run torchrun --standalone --nproc-per-node=4 -m dtfr.launch \
    --mode peer --run-dir runs/peer --inject kill@200
```

This trains for 500 steps on the tiny Shakespeare text and kills a random worker in the middle
of step 200. The log shows the exit, the plan for the next generation, and training going on
with three workers. The run ends with a summary: final loss, samples seen, time per step for
training, checkpoints and snapshots, and for each failure the steps lost, the detection time,
the recovery time and the total time lost. The same numbers and the full loss curve are in
`runs/peer/result.json`.

The other modes. `full` needs `--max-restarts`, since `torchrun` does the restart:

```bash
uv run torchrun --standalone --nproc-per-node=4 -m dtfr.launch \
    --mode elastic --run-dir runs/elastic --inject kill@200
uv run torchrun --standalone --nproc-per-node=4 --max-restarts=3 -m dtfr.launch \
    --mode full --run-dir runs/full --inject kill@200
```

Compare the loss curves of two runs:

```bash
uv run python -m dtfr.metrics runs/peer/result.json runs/full/result.json
```

### Faults

`--inject KIND@STEP[:WORKER[:MS]]`, any number of times; `*` picks a step or worker at random.

- `kill`: SIGKILL in the middle of the step, without notice.
- `term`: SIGTERM. The worker finishes the step, hands its state over and leaves.
- `hang`: the worker stops making progress. It is killed once the others have waited for
  `--hang-timeout` seconds.
- `slow`: the worker takes `MS` milliseconds longer in every step from then on. It stays.

`KIND@rN:WORKER` injects the fault into the N-th recovery, while the state is being restored:
`--inject kill@200:1 --inject kill@r1:3` loses worker 1, and worker 3 during the recovery from that.

A SIGTERM sent to a trainer process from outside is handled like `term`.

### Options that matter most

- `--ckpt-every N`: steps between disk checkpoints.
- `--ckpt-write sync|async`: whether the training loop waits for the disk. The default is
  `sync` for `full` and `async` for the other modes.
- `--peer-every M`: steps between in-memory snapshots in `peer` mode.
- `--peer-copies K`: how many other ranks hold a copy of each optimizer shard. Any K workers can
  be lost at the same moment without going back to disk.
- `--global-batch`, `--micro-batch`: the global batch stays the same when workers are lost.
  Each remaining worker accumulates over more micro-batches.

## Results

**Back to training 15 times sooner than with a full restart.** Four workers train a transformer with
0.8 million parameters, and one of them is killed in a random step. Averages over three seeds on a
GitHub-hosted Linux runner with 4 virtual CPUs, gloo backend, torch 2.16.0, commit 83d7759:

| mode | steps between checkpoints or snapshots | steps lost | kill to next finished step | time lost |
|---|---|---|---|---|
| `full` | 50 | 33.3 | 4.86 s | 6.83 s |
| `elastic` | 50 | 33.3 | 2.50 s | 4.80 s |
| `peer` | 1 | 0.0 | 0.32 s | 0.24 s |
| `peer` | 10 | 6.7 | 0.30 s | 0.72 s |

```bash
uv run python tests/on_runner.py sweep run --nproc 4 --steps 150 --seeds 1 2 3 \
    --intervals 10 50 --peer-intervals 1 10 --failures 0 1 --out results/sweep.json -- \
    --data=sonnets --context=64 --d-model=128 --n-heads=4 --n-layers=4 --global-batch=32 --micro-batch=8
```

**60 of 60 jobs with random faults match an undisturbed job.** Each had one to three kills,
terminations or hangs, 115 in total, some of them in the middle of a recovery. Every loss curve
matched to within 2e-07, with the same number of samples. Same machines; the command is in
[`results/soak.json`](results/soak.json).

### On GPUs

One sweep fills the table. It runs every mode over checkpoint intervals, failure counts and
three seeds, and adds each result to `results/sweep_gpu.json`:

```bash
uv run python -m dtfr.sweep run --nproc 4 --out results/sweep_gpu.json
uv run python -m dtfr.sweep table results/sweep_gpu.json
```

Hardware: ... · torch: ... · commit: ...

A single row can be measured with the command next to it, where `RUN` stands for
`uv run torchrun --standalone --nproc-per-node=4 --max-restarts=3 -m dtfr.launch`.

| mode | interval | steps lost | recovery s | time lost s | overhead % | command |
|---|---|---|---|---|---|---|
| `full` (baseline) | 10 | | | | | `RUN --mode full --ckpt-every 10 --inject kill@* --run-dir runs/f10` |
| `full` (baseline) | 50 | | | | | `RUN --mode full --ckpt-every 50 --inject kill@* --run-dir runs/f50` |
| `full` (baseline) | 200 | | | | | `RUN --mode full --ckpt-every 200 --inject kill@* --run-dir runs/f200` |
| `elastic` | 10 | | | | | `RUN --mode elastic --ckpt-every 10 --inject kill@* --run-dir runs/e10` |
| `elastic` | 50 | | | | | `RUN --mode elastic --ckpt-every 50 --inject kill@* --run-dir runs/e50` |
| `elastic` | 200 | | | | | `RUN --mode elastic --ckpt-every 200 --inject kill@* --run-dir runs/e200` |
| `peer` | 1 | | | | | `RUN --mode peer --peer-every 1 --inject kill@* --run-dir runs/p1` |
| `peer` | 5 | | | | | `RUN --mode peer --peer-every 5 --inject kill@* --run-dir runs/p5` |
| `peer` | 20 | | | | | `RUN --mode peer --peer-every 20 --inject kill@* --run-dir runs/p20` |

- **Steps lost**: steps that were complete before the failure and had to be done again.
- **Recovery**: from the failure to the end of the first step after it.
- **Time lost**: from the failure to the end of the step that was running when it happened,
  minus the normal time of one step.
- **Overhead**: time per step in a run in which nothing fails, against the same run without any
  checkpoints (`--mode full --ckpt-every 0`).

The full numbers go to [`results/`](results/). What each choice costs and when which mode is the
right one is in the [write-up](docs/writeup.md).

## Design

**The optimizer state is what gets lost.** DDP keeps a full copy of the model on every rank, so
any survivor has the parameters. The Adam moments are twice that size and are sharded: each rank
holds and updates the moments of its share of the parameters and then broadcasts the updated
parameters, as in ZeRO stage 1. When a worker dies, its shard is gone. When the number of workers
changes, every shard has to be cut anew.

**A supervisor per GPU.** `torchrun` ends all processes of a job when one fails, which rules out
survivors that keep running. So the process that `torchrun` starts is a supervisor with the
trainer as its child. In `full` mode the supervisor fails with its trainer, and `torchrun` does
what it always does. In the other modes it stays up, and the supervisor of rank 0 publishes a plan
through the job's store: who is in the next generation, and whether trainers are restarted or
re-form their process group.

**Snapshots on a ring.** In `peer` mode each rank copies the model and its shard to host memory
every M steps and sends its shard to the next K ranks. After a failure every shard still exists on
its owner or on one of those. The survivors form a new process group, go back to the snapshot, move
the shards to their new owners and continue. A worker can die during the exchange, which leaves
some survivors with the new snapshot and others without. Each rank therefore keeps two, and the
survivors agree on the newest one they all have. If all holders of a shard die together, the
survivors are restarted from disk.

**Shards stay where they are.** Survivors keep the shards they own, and only the lost share is
spread over them, largest parameter first, each to the least loaded rank. For
the default model, going from 8 workers to 7 this way moves 15 MiB of optimizer state instead of the
100 MiB that a fresh layout would move.

**A recovery can fail too.** Every change of membership is a numbered plan. A worker that is lost
during a recovery leads to the next plan, and the survivors drop what they are doing and follow it.
A snapshot is replaced only once the next one is confirmed by all ranks, so the state to go back to
is still there.

**The same batch at any size.** The global batch of a step is a slice of a seeded permutation,
and rank r of W takes every W-th sample from position r. The loss is scaled so that DDP's average
over ranks equals the mean over the global batch, also when ranks have unequal shares. A recovered
run therefore sees the same samples in the same steps as an undisturbed one. Every step checks
that the samples of all ranks add up to the global batch.

**Checkpoints off the training loop.** The state is copied to pinned host buffers on the device
stream, and a thread writes it to disk. Every rank writes only its own shard. A checkpoint counts
once all its files are in place, and it can be loaded by any number of ranks.

**Finding failures.** A dead process is seen by its supervisor. A hung one looks like everyone
else, because all ranks have stopped, so each trainer publishes whether it is computing or waiting
for the others. A rank that computes while another waits for longer than the timeout is hung. NCCL
operations on the surviving ranks do not return by themselves when a peer is gone, so the process
group is aborted when the new plan arrives, and results released by the abort are discarded.

### Rejected

- **A fresh shard layout for the new number of workers.** It is as balanced as the first one, and
  moves almost every shard.
- **A full copy of the optimizer state on every rank.** It survives any number of failures, and
  costs W times the memory and traffic.
- **Dropping the lost moments and going on.** It needs no snapshots, but the run is then a different
  one: it can no longer be compared with an undisturbed run step by step.
- **Incremental optimizer checkpoints.** Adam changes every element of both moments in every step,
  so the difference to the previous checkpoint is as large as the state.

### Related work

- **TorchElastic**, the machinery behind `torchrun`, restarts the whole worker group when a worker
  fails and leaves checkpoints to the script. The `full` mode here is exactly that.
- **[TorchFT](https://github.com/pytorch/torchft)** keeps training through failures with replica
  groups that each hold the replicated weights, so a healthy group can bring back a lost one. Here
  the state is split over the same ranks that fail, so no survivor has all of it. That is what the
  neighbour copies and the re-sharding are for.

## Tests

```bash
uv run pytest                 # everything the machine supports
uv run pytest -m gpu          # all recovery modes over NCCL, two or more GPUs
```

The tests run whole jobs with a kill, a termination or a hang in each mode, with failures one after
the other, at the same moment and during a recovery. They assert that the loss curve matches an
undisturbed run and that exactly steps × global batch samples went into the final model.

`dtfr.soak` does the same with random faults, for as many jobs as asked for:

```bash
uv run python -m dtfr.soak --nproc 4 --jobs 20 --out results/soak_gpu.json
```

## More

- [Write-up](docs/writeup.md): the design in detail, with the measurements behind each choice.
- [GPU runbook](docs/gpu-runbook.md): every measurement as a command, with hardware and run time.
- [For PyTorch](docs/upstream.md): a finding from this work that belongs upstream.

## Licence

MIT, see [LICENSE](LICENSE). The Shakespeare texts used for training are in the public domain.
