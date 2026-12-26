# Recovering from a lost worker in data-parallel training

## The question

When a worker dies during data-parallel training, how little work and time can be lost, and can
training continue on the workers that are left?

Three quantities pull against each other: the finished steps that have to be done again, the time
from the failure to the next step, and what the machinery costs in every step in which nothing
fails. A design that loses nothing but slows down every step loses to a plain restart once
failures are rare.

## The setting

DDP keeps a full copy of the model on every rank. The Adam moments, twice the size of the model,
are sharded: each rank holds and updates those of its share of the parameters and then broadcasts
the parameters, as in ZeRO stage 1. A dead worker therefore takes state with it that no survivor
has, and a change in the number of workers means that shards have to move.

The global batch of a step depends only on the step and the seed. Whatever the number of workers,
step 200 trains on the same samples, so a recovered run can be compared with an undisturbed one
step by step.

## Three ways to recover

- **`full`** is the baseline and what a plain `torchrun` script does: a synchronous checkpoint
  every N steps, and `torchrun` restarts all processes when one dies.
- **`elastic`** starts the remaining workers again from the last disk checkpoint, one fewer.
- **`peer`** keeps the remaining workers running. They form a new process group and restore the
  state from host memory.

`torchrun` ends all processes of a job when one fails. To let survivors live, it starts a
supervisor per GPU, which owns the trainer as a child process. In `full` mode the supervisor fails
with its trainer, so the baseline is `torchrun`'s own restart and not an imitation.

## The hard part: the state of the dead worker

### Copies on a ring

Every M steps each rank copies the model and its shard to host memory and sends its shard to the
next K ranks. After a failure, each shard is on its owner or on one of the K ranks after it.

A worker can die in the middle of that exchange. Some survivors then have the new snapshot and some
do not. Each rank keeps its last two, and the survivors agree on the newest one that all of them
have. Two are enough, because nobody can begin a snapshot before the steps after the previous one
are complete, and those need every rank.

### Moving only what has to move

@@MOVES@@

### How many copies

@@COPIES@@

### Rolling back or dropping the lost state

@@DROPPED@@

## Finding out that something is wrong

**Dead** workers are seen by their supervisor within a fraction of a second.

**Hung** workers look like everyone else, because every rank stands still. A plain timeout on the
heartbeat was the first version, and it killed healthy workers during a slow first step. Now each
trainer publishes whether it computes or waits for others, and a worker is hung only if it computes
while another one waits for it.

**Blocked** survivors are the part that took the most care. A survivor may be waiting for the dead
worker, or for another survivor that has already noticed and moved on. On NCCL, operations with a
dead peer do not return at all. A watcher thread therefore aborts the process group when a new plan
appears, and every survivor aborts it when it leaves the generation.

The need for this was invisible for a while. In a ring of three workers both survivors are
neighbours of the dead one and get a connection error at once, and all tests passed. The first
sweep with four workers showed recoveries of 60 seconds. The survivor opposite the dead worker
exchanges data only with the other survivors, and it sat out the whole timeout. The gloo
backend, which the tests use, has no working abort: the call returns and the wait goes on. Destroying
the group on the other ranks did not help either, because a DDP wrapper keeps the connections open
even after it is gone (see [upstream](upstream.md)). The test trainer now closes the connections when the group is aborted, which is what the NCCL abort
stands for, and the tests lose each of four workers in turn with a limit on the recovery time.

**Garbage** can come back from an operation that was aborted. The last reduction of each step also
counts the samples of all ranks. A step in which the count is wrong is thrown away.

## Failures during a recovery

Every change of membership goes through a published plan with a number. A worker that dies during a
recovery leads to the next plan, and survivors drop what they are doing and follow the newest one.
They still have the snapshot from before, since a snapshot is replaced only when the next one is
confirmed by all. If memory is not enough because the holder of a copy died too, the survivors
start again from disk.

@@SOAK@@

## Results on hosted runners

@@SWEEP@@

## Results on GPUs

The tables in the README and here are filled by the runs in the [runbook](gpu-runbook.md). The
measurements above were made with the gloo backend on processors; those over NCCL are still to be
made.

| `peer` interval | `full` interval | `full` is cheaper above (steps between failures) |
|---|---|---|
| | | |

| copies | time per snapshot |
|---|---|
| 1 | |
| 2 | |
| 3 | |

## When the plain restart is the better choice

Fast recovery is paid for in every step, and a failure happens rarely. Past some number of steps
between failures, the restart from disk is cheaper. That number is the time saved per failure over
the extra time per step, and `python -m dtfr.sweep table` computes it from measured runs for each
pair of intervals. A replacement for the lost worker also speaks for `full`: it returns to full
speed, while `elastic` and `peer` go on with one worker fewer.

## Rejected

- **An own launcher in place of `torchrun`.** It was the first design. The baseline would have been
  an imitation, and the launch command an unusual one.
- **A fresh shard layout after every loss.** As balanced as the first one, but it moves almost
  every shard. See above.
- **The optimizer state on every rank.** It survives everything, for W times the memory and traffic.
- **Incremental optimizer checkpoints.** Adam changes every element of both moments in every step,
  so the difference to the previous checkpoint is as large as the state.
- **A single snapshot.** A death during the exchange can leave the survivors at different steps.

## Limits

- A lost worker is not replaced in `elastic` and `peer` mode. The job continues with fewer.
- The supervisor of rank 0 and the `torchrun` agent that hosts the store have to survive. Losing
  the trainer of rank 0 is fine, losing its machine ends the job.
- `peer` keeps two snapshots in host memory. Each has the model, the rank's own shard and the
  shards it holds for others.
- When more workers die between two snapshots than there are copies, and they sit next to each
  other, the job goes back to the last disk checkpoint.
- With only two workers the loss of one ends the parallelism; `peer` then trains on alone.
- A rank that hangs inside the backward pass of its last micro-batch cannot be told apart from
  the ranks waiting for it, and is not detected.
- Only the optimizer state is sharded. The model has to fit on one GPU.
- With several machines, `--run-dir` has to be on a shared file system.
- Loss curves of runs with different numbers of workers agree up to floating-point summation
  order, not bit for bit.
