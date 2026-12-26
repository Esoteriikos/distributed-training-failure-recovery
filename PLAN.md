# Plan: distributed-training-failure-recovery

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** fast checkpoints, restart on fewer workers, fault injection.

## The question

When a worker dies during data-parallel training, how little work and how little
time can be lost, and can training continue on the workers that are left?

Three quantities matter, and they pull against each other:

- **Steps lost**: steps that were finished before the failure and have to be redone.
- **Recovery time**: wall time from the failure to the first step completed after it.
- **Steady-state overhead**: how much slower every step is because of the machinery
  (checkpoint writes, peer copies, heartbeats) that makes fast recovery possible.

A design that loses nothing but makes every step 20% slower loses to the baseline
once failures are rare. The results have to show where that crossover sits.

## The baseline

What a plain `torchrun` job does: write a full checkpoint to disk every N steps,
synchronously, from rank 0. When any worker dies, every worker is killed and the
whole group restarts with the same world size, loads the last checkpoint, and
redoes every step since. Steps lost is uniform on [0, N). Recovery time is process
start plus checkpoint load plus the redo. Overhead is the synchronous write every
N steps.

## The hard problem

1. **Checkpoint often enough to lose little, cheaply enough not to slow training.**
   The write has to leave the training loop: copy the state to a buffer at the step
   boundary, write it from a background thread, and never block the next step on
   disk. The copy itself still costs something, and that cost sets how small N can be.
2. **Re-shard state when the world size changes.** Model parameters are replicated
   under DDP, so any survivor has them. Optimizer state is not: this project shards
   it across ranks (each rank owns the Adam moments for 1/W of the parameters, in the
   style of ZeRO stage 1). When W becomes W-1, every shard moves to a new owner, and
   the dead rank's shard has to exist somewhere. That is the piece that makes
   "continue on fewer workers" hard rather than a matter of relaunching.
3. **Keep the global batch constant** when the world size changes, so a recovered run
   is the same optimisation problem as an uninterrupted one. Each step's global batch
   is a fixed slice of a seeded permutation of the data. Rank r processes the samples
   at positions r, r+W, r+2W, ... of that slice, in micro-batches, accumulating
   gradients locally under DDP `no_sync`, and syncs on the last micro-batch. The loss
   is scaled by W/B so that DDP's mean over ranks equals the mean over the B samples.
   Ranks may process unequal numbers of samples; the maths is the same for any W.

## Design

Processes, all on one machine, CPU only, gloo backend:

- **Coordinator** (`dtfr run`): hosts a `TCPStore` that outlives any worker, spawns
  W worker processes, injects failures on a schedule, detects failures (process exit,
  or a heartbeat that stops while the other ranks wait in a collective), decides the
  new membership, and records every event with a timestamp. It is the equivalent of
  the torchrun agent plus TorchFT's lighthouse, in one Python process.
- **Workers** (`dtfr.worker`): train a small character-level transformer with DDP.
  Each step they read one control counter from the store (did membership change?)
  and write one heartbeat (`step:phase`). Each process group generation has its own
  store prefix, so a stale generation cannot collide with a new one.
- **Checkpoints**: at a checkpoint step, after the optimizer step, each rank copies
  its optimizer shard (and rank 0 the model) into preallocated CPU buffers, then a
  background thread serialises them and renames the file into place. A checkpoint
  directory is complete when all W shard files plus the manifest exist; the loader
  picks the newest complete one and re-shards to whatever W it is running at.
- **Peer copies**: every M steps each rank snapshots its model copy and its shard into
  memory and sends the shard to rank r+1 (a ring). A single failure leaves every shard
  on at least one survivor. Recovery rolls every survivor back to that snapshot, so it
  is consistent, then moves shards to their new owners with point-to-point sends.

Three recovery modes, selected with `--mode`:

| mode | on failure | state comes from | steps lost | survivors |
|---|---|---|---|---|
| `full` (baseline) | kill all, relaunch W | disk checkpoint | up to N | restarted |
| `elastic` | kill all, relaunch W-1 | disk checkpoint, re-sharded | up to N | restarted |
| `peer` | survivors re-form the group as W-1 | in-memory snapshot + neighbour's shard | up to M | keep running |

Two failure kinds, plus two slowdowns: `kill` (hard: `TerminateProcess` / SIGKILL,
no notice), `term` (SIGTERM on Linux, CTRL_BREAK on Windows: the worker finishes the
step and exits), `hang` (the worker sleeps forever mid-step; the coordinator sees its
heartbeat stuck in the compute phase while the others sit in the collective, kills it,
and the crash path takes over) and `slow` (the worker sleeps a fixed time each step; a
straggler, not a failure, and the results show what it costs).

## Compared with TorchElastic and TorchFT

**TorchElastic** (`torchrun`): the agent restarts the whole worker group when any
worker fails, within `min:max` nodes and up to `max_restarts` times; checkpointing and
resuming are the training script's job. Our `full` and `elastic` modes are this
behaviour, reimplemented so the same coordinator can also run the `peer` mode and so
that failure injection and measurement are built in. We do not reuse the elastic agent
because it is not the thing being measured and its Windows support is thin.

**TorchFT**: fault tolerance across replica groups with a lighthouse quorum service,
membership changes at step granularity without stopping the world, and live recovery
of a rejoining replica from a healthy peer over the network. It assumes the replicated
dimension holds full copies (DDP or the HSDP replica axis), so a survivor's own state
is enough to go on. This project differs in two ways: optimizer state is sharded, so a
survivor does not hold everything and the neighbour copy plus rollback is needed; and
it runs on one CPU machine with a Python coordinator, so it is a study of the recovery
mechanics and their cost, not a drop-in library. Where TorchFT and this project agree
(failure detection by timeout, membership from a quorum service, no disk read on
recovery) the agreement is deliberate.

## Done criteria

Level 1 (works):

- `dtfr run --mode peer --world-size 4 --fail-at 30 --fail-kind kill` trains, loses a
  worker, recovers on 3, finishes, and writes `results/<name>.json` with steps lost,
  recovery time, checkpoint overhead per step and wall time lost.
- A recovered run's loss at each step matches an uninterrupted run within a stated
  tolerance, and the number of samples that contributed to the final model is exactly
  steps x B. Tests assert both, for all three modes, with 2 processes, in CI.
- README in the STANDARDS layout with one command and its real output from this CPU.

Level 2 (measured): steps lost, recovery time, overhead and wall time lost for each
mode across checkpoint intervals and failure rates, against the `full` baseline, in
`results/` and the README, including where the fast modes lose (overhead when nothing
fails).

Level 3 (hard part): the sharded-optimizer re-shard and peer copy with tests showing
each choice helps (ring copy vs full replication, snapshot interval, rollback vs drop).

Level 4 (proven): multiple and repeated failures, failure during recovery, limits on
world size and model size for this machine, write-up.

## Decisions

Recorded as they are made.

- 2026-12-25 **Own coordinator, not torchrun.** Measuring recovery needs control over
  when a worker dies and what survivors do; torchrun gives neither, and its agent
  cannot keep survivors alive.
- 2026-12-25 **Store hosted by the coordinator, not rank 0.** With `env://` the
  TCPStore lives in rank 0; killing rank 0 would then also kill the rendezvous.
- 2026-12-25 **Shard the optimizer state.** Under plain DDP every rank already has
  everything, and "peer checkpoint" would be a no-op. Sharding the Adam moments is
  what makes the re-shard problem real and matches what large jobs do (ZeRO-1).
- 2026-12-25 **Incremental optimizer checkpoints: not done, on purpose.** Adam updates
  every element of both moments every step, so a delta against the previous checkpoint
  is as large as the state. What is incremental is that each rank writes only its own
  shard, so the write is spread across ranks and the bytes per checkpoint do not grow
  with W.
- 2026-12-25 **Pinned buffers only when CUDA exists.** `pin_memory()` needs a CUDA
  context; on this CPU-only machine the staging buffers are ordinary preallocated
  tensors and the code pins them when a GPU is present.
- 2026-12-25 **Dropout off.** The correctness test compares loss curves across
  different world sizes; with dropout the RNG streams would differ per rank and the
  comparison would be meaningless.
