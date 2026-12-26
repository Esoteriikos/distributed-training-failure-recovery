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

A SIGTERM sent to a trainer process from outside is handled like `term`.

### Options that matter most

- `--ckpt-every N`: steps between disk checkpoints.
- `--ckpt-write sync|async`: whether the training loop waits for the disk. The default is
  `sync` for `full` and `async` for the other modes.
- `--peer-every M`: steps between in-memory snapshots in `peer` mode.
- `--global-batch`, `--micro-batch`: the global batch stays the same when workers are lost.
  Each remaining worker accumulates over more micro-batches.

## Results

One sweep fills both tables. It runs every mode over checkpoint intervals, failure counts and
three seeds, and adds each result to `results/sweep.json`:

```bash
uv run python -m dtfr.sweep run --nproc 4 --out results/sweep.json
uv run python -m dtfr.sweep table results/sweep.json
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

Fast recovery is paid for in every step, and a failure happens rarely. Past some number of steps
between failures the restart from disk is the cheaper choice. `dtfr.sweep table` computes that
number for each pair of intervals:

| `peer` interval | `full` interval | `full` is cheaper above (steps between failures) |
|---|---|---|
| | | |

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
every M steps and sends its shard to the next rank. After a failure every shard still exists on
its owner or on the owner's neighbour. The survivors form a new process group, go back to the
snapshot, move the shards to their new owners and continue. A worker can die during the exchange,
which leaves some survivors with the new snapshot and others without. Each rank therefore keeps
two, and the survivors agree on the newest one they all have. If two neighbours die together, a
shard is lost, and the survivors are restarted from disk.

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

- **A full copy of the optimizer state on every rank.** It survives any number of failures, and
  costs W times the memory and traffic.
- **Dropping the lost moments and going on.** It needs no snapshots, but the run is then no longer
  comparable with an undisturbed one, and the loss jumps.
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

The tests run whole jobs with a kill, a termination or a hang in each mode. They assert that the
loss curve matches an undisturbed run and that exactly steps × global batch samples went into the
final model.

## Limits

- A lost worker is not replaced in `elastic` and `peer` mode. The job continues with fewer.
- The supervisor of rank 0 and the `torchrun` agent that hosts the store have to survive. Losing
  the trainer of rank 0 is fine, losing its machine ends the job.
- `peer` keeps two snapshots in host memory. Each has the model, the rank's own shard and its
  neighbour's.
- Two neighbours that die between the same two snapshots send the job back to the last disk
  checkpoint.
- A rank that hangs inside the backward pass of its last micro-batch cannot be told apart from
  the ranks waiting for it, and is not detected.
- Only the optimizer state is sharded. The model has to fit on one GPU.
- With several machines, `--run-dir` has to be on a shared file system.
- Loss curves of runs with different numbers of workers agree up to floating-point summation
  order, not bit for bit.
