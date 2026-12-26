# Recovering from a lost worker in data-parallel training

## The question

When a worker dies during data-parallel training, how little work and time can be lost, and can
training continue on the workers that are left?

Three quantities pull against each other: the finished steps that have to be done again, the time
from the failure to the next step, and what the machinery costs in every step in which nothing
fails.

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

A layout for W-1 workers can be computed from scratch, and it is as balanced as the first one. It
also gives almost every parameter a new owner, so almost every shard moves. The layout used here
keeps what the survivors own and spreads only the lost share, largest parameter first, each to the
least loaded rank. The owner list can then no longer be derived from the number of workers, so it
travels with every snapshot and checkpoint.

For the default model (19.1 million parameters, 146 MiB of optimizer state), averaged over
which worker is lost:

| workers | moved, in place | moved, fresh layout | largest shard, in place | largest shard, fresh |
|---|---|---|---|---|
| 4 to 3 | 23.9 MiB | 93.4 MiB | 50.3 MiB | 49.0 MiB |
| 8 to 7 | 15.5 MiB | 99.9 MiB | 24.9 MiB | 22.0 MiB |
| 16 to 15 | 8.1 MiB | 79.4 MiB | 15.5 MiB | 12.0 MiB |

In place moves 3.9 to 9.8 times less, and the largest shard is 3 % to 30 % larger than in a fresh
layout. A restart from disk starts from a fresh layout again.

These are counts from the layout code (`experiments/state_movement.py`,
`results/state_movement.json`).

### How many copies

K copies survive any K workers lost between two snapshots. What that costs and what it buys, for the
same model:

| workers | copies | sent per rank and snapshot | host memory per rank | 2 lost at once: survived | 3 lost at once: survived |
|---|---|---|---|---|---|
| 4 | 1 | 37 MiB | 294 MiB | 33 % | 0 % |
| 4 | 2 | 74 MiB | 368 MiB | 100 % | 0 % |
| 4 | 3 | 111 MiB | 442 MiB | 100 % | 100 % |
| 8 | 1 | 20 MiB | 226 MiB | 71 % | 29 % |
| 8 | 2 | 40 MiB | 266 MiB | 100 % | 86 % |
| 8 | 7 | 140 MiB | 466 MiB | 100 % | 100 % |
| 16 | 1 | 12 MiB | 194 MiB | 87 % | 63 % |
| 16 | 2 | 24 MiB | 218 MiB | 100 % | 97 % |
| 16 | 15 | 180 MiB | 530 MiB | 100 % | 100 % |

One copy is the default, with the disk checkpoint behind it. A second copy survives the loss of any
two workers. With 16 workers it sends 24 MiB per rank, against 180 MiB for the state on every rank.

### Rolling back or dropping the lost state

Going back to a snapshot costs the steps since then and all the machinery above. The cheap
alternative is to go on with zeros in place of the lost moments. What does that do to the loss?

A small model was trained for 600 steps on the tiny Shakespeare text, with the moments of one of
four shards, or of all of them, set to zero at step 300. The numbers are the loss minus that of the
undisturbed run on the same batches, averaged over 3 seeds:

| dropped | largest gap | first 50 steps after | last 50 steps |
|---|---|---|---|
| one shard of four | +0.0244 | +0.0078 | -0.0107 |
| all shards | +0.1526 | +0.0419 | -0.0573 |

Without the moments the run is a different one: the loss first rises above that of the undisturbed
run and later falls below it, for each seed. The rollback gives the same run. A recovered job can be
checked step by step against an undisturbed one, to 2e-07 in the soak below, and a fault cannot hide
behind a change in the training.

Source: `experiments/dropped_moments.py`, `results/dropped_moments.json`, on a GitHub-hosted runner.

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
exchanges data only with the other survivors, and it sat out the whole timeout. The gloo backend,
which the tests use, has no working abort: the call returns and the wait goes on. Destroying the
group on the other ranks did not help either, because a DDP wrapper keeps the connections open even
after it is gone (see [upstream](upstream.md)). The test trainer now closes the connections when the
group is aborted, which is what the NCCL abort stands for. The tests lose each of four workers in
turn, with a limit on the recovery time.

**Garbage** can come back from an operation that was aborted. The last reduction of each step also
counts the samples of all ranks. A step in which the count is wrong is thrown away.

## Failures during a recovery

Every change of membership goes through a published plan with a number. A worker that dies during a
recovery leads to the next plan, and survivors drop what they are doing and follow the newest one.
They still have the snapshot from before, since a snapshot is replaced only when the next one is
confirmed by all. If memory is not enough because the holder of a copy died too, the survivors
start again from disk.

The soak (`dtfr.soak`) puts this under load: 60 jobs with four workers and 30 steps, one to three
random faults each (kill, termination, hang, in a step or during a recovery), 115 faults in total.
All of the 60 jobs ended with the loss curve and the sample count of the undisturbed job. The
largest difference in the loss was 2e-07.

| mode | jobs | steps lost per job | slowest recovery |
|---|---|---|---|
| `full` | 20 | 3.2 | 10.7 s |
| `elastic` | 20 | 3.5 | 6.1 s |
| `peer` | 20 | 0.6 | 5.7 s |

The slowest recoveries include the 3 seconds after which a hung worker is given up. Checkpoints were
taken every 8 steps, snapshots every step. Source: `results/soak.json`.

## Results on hosted runners

Four workers, a transformer with 0.8 million parameters, one worker killed in a random step, three
seeds. Hardware: GitHub-hosted Linux runner with 4 virtual CPUs, gloo backend, torch 2.16.0, commit
83d7759. A step without any checkpoints takes 65 ms.

| mode | interval | steps lost | recovery | time lost | overhead per step |
|---|---|---|---|---|---|
| `full` | 10 | 6.7 | 4.75 s | 5.11 s | +3.0 % |
| `full` | 50 | 33.3 | 4.86 s | 6.83 s | -0.7 % |
| `elastic` | 10 | 6.7 | 2.42 s | 2.79 s | +2.8 % |
| `elastic` | 50 | 33.3 | 2.50 s | 4.80 s | +2.4 % |
| `peer` | 1 | 0.0 | 0.32 s | 0.24 s | +8.2 % |
| `peer` | 10 | 6.7 | 0.30 s | 0.72 s | +2.0 % |

The interval is the number of steps between disk checkpoints, or between snapshots for `peer`. The
recovery is the time from the kill to the end of the next step. The overhead comes from runs without
a failure, against a run without checkpoints on the same machine. Between two runs of the same
sweep the overheads moved by up to three percentage points, which is the precision of that column.

- **Most of a restart is starting.** `full` and `elastic` spend their time on new processes, imports
  and the process group. The survivors of `peer` have all of that already.
- **The snapshot interval sets the price.** With a snapshot in every step `peer` loses no steps and
  takes 8.2 % more time per step. With one every 10 steps it takes 2.0 % more, loses 6.7 steps on
  average and is back to training just as soon.

Source: `results/sweep.json`.

## Rejected

- **An own launcher in place of `torchrun`.** It was the first design. The baseline would have been
  an imitation, and the launch command an unusual one.
- **A fresh shard layout after every loss.** As balanced as the first one, but it moves almost
  every shard. See above.
- **The optimizer state on every rank.** It survives everything, for W times the memory and traffic.
- **Incremental optimizer checkpoints.** Adam changes every element of both moments in every step,
  so the difference to the previous checkpoint is as large as the state.
- **A single snapshot.** A death during the exchange can leave the survivors at different steps.
