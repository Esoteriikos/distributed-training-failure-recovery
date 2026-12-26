# Plan: distributed-training-failure-recovery

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** fast checkpoints, restart on fewer workers, fault injection.

## Status

2026-12-26:

- **Level 1**: built. The three modes, the four faults, checkpoints, snapshots and metrics are in,
  and CI runs whole jobs under `torchrun` with a kill, a termination and a hang in each mode. In
  those jobs recovered and undisturbed loss curves differ by about 1e-7, and the sample counts are
  equal. CI uses the gloo backend. The level closes with the first run of `pytest -m gpu` and of
  the quickstart on a machine with CUDA GPUs, which is what exercises NCCL and its abort path.
- **Level 2**: the sweep and its tables are built (`dtfr.sweep`). Open: the measurements.
- **Level 3 and 4**: open.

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
synchronously, each rank its own part. When any worker dies, every worker is killed and the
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

`torchrun` starts one supervisor per GPU (`dtfr.launch`), and each supervisor owns a trainer
(`dtfr.trainer`) as a child process. Training runs on CUDA with NCCL.

- **Supervisor.** Watches its trainer. In `full` mode it fails when the trainer fails, so
  `torchrun` restarts the job. In the other modes it reports the exit and follows the plan.
- **Coordinator.** Part of the rank 0 supervisor. Reads exits and heartbeats from the job's
  store, has hung trainers killed, and publishes the plan for each new generation: its members,
  and `reform` (keep running) or `relaunch` (start again from disk).
- **Trainer.** DDP over a sharded Adam. A watcher thread publishes the heartbeat and aborts the
  process group when a newer plan exists.
- **Checkpoints.** Each rank copies its shard (rank 0 also the model) to pinned buffers on the
  device stream; a thread writes and renames the files. A reader at any world size accepts only
  complete directories.
- **Snapshots.** Every M steps the model and the own shard go to host memory and the shard to
  the next rank in a ring. The last two are kept.

| mode | on failure | state comes from | steps lost |
|---|---|---|---|
| `full` (baseline) | `torchrun` restarts W workers | disk | up to N |
| `elastic` | W-1 workers are relaunched | disk, re-sharded | up to N |
| `peer` | W-1 workers re-form the group | host memory | up to M |

Faults: `kill` (SIGKILL in the middle of a step), `term` (finish the step, hand over, leave),
`hang` (stops computing; killed when the others have waited too long), `slow` (a straggler, which
is kept).

## Compared with TorchElastic and TorchFT

**TorchElastic** (`torchrun`): the agent restarts the whole worker group when any worker fails;
checkpointing and resuming are the training script's job. The `full` mode is this, unchanged. The
other two modes run under `torchrun` as well, with the supervisor absorbing the failure.

**TorchFT**: fault tolerance across replica groups with a lighthouse quorum service,
membership changes at step granularity without stopping the world, and live recovery
of a rejoining replica from a healthy peer over the network. It assumes the replicated
dimension holds full copies (DDP or the HSDP replica axis), so a survivor's own state
is enough to go on. This project differs in two ways: optimizer state is sharded, so a
survivor does not hold everything and the neighbour copy plus rollback is needed; and
it is a study of the recovery mechanics and their cost with its own training job, not a
drop-in library. Where TorchFT and this project agree
(failure detection by timeout, membership from a quorum service, no disk read on
recovery) the agreement is deliberate.

## Done criteria

Level 1 (works):

- `torchrun --standalone --nproc-per-node=4 -m dtfr.launch --mode peer --inject kill@200`
  trains, loses a worker, recovers on 3, finishes, and writes `result.json` with steps lost,
  recovery time, checkpoint overhead per step and wall time lost.
- A recovered run's loss at each step matches an uninterrupted run within a stated
  tolerance, and the number of samples that contributed to the final model is exactly
  steps x B. Tests assert both, for all three modes, in CI.
- README in the STANDARDS layout with one command and what it prints.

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

- 2026-12-25 **Shard the optimizer state.** Under plain DDP every rank already has
  everything, and "peer checkpoint" would be a no-op. Sharding the Adam moments is
  what makes the re-shard problem real and matches what large jobs do (ZeRO-1).
- 2026-12-25 **Incremental optimizer checkpoints: not done, on purpose.** Adam updates
  every element of both moments every step, so a delta against the previous checkpoint
  is as large as the state. What is incremental is that each rank writes only its own
  shard, so the write is spread across ranks and the bytes per checkpoint do not grow
  with W.
- 2026-12-25 **Dropout off.** The correctness test compares loss curves across
  different world sizes; with dropout the RNG streams would differ per rank and the
  comparison would be meaningless.
- 2026-12-26 **Supervisors under torchrun, not an own launcher.** The first design started the
  workers itself, because `torchrun` cannot keep survivors alive. With a supervisor in between it
  can, the baseline is the real restart, and the launch command is the usual one.
- 2026-12-26 **Two snapshots, and agreement on one.** With a single buffer a death during the
  ring exchange could leave survivors at different steps, or one with a half-written copy.
- 2026-12-26 **One plan path for every change of membership.** Crash, hang and orderly leave all
  end in a published plan, and a failure during a recovery is just a newer plan.
- 2026-12-26 **Hang detection from who waits for whom.** A plain heartbeat timeout took a slow
  first step for a hang. Now a rank is hung only if it computes while another one waits for it,
  with a longer limit for the first step after a start.
- 2026-12-26 **Check the sample count in every step.** A failed NCCL operation can return without
  an error and leave garbage. The last reduction of a step carries the number of samples, and a
  step whose count is wrong is thrown away.
- 2026-12-26 **A loss tolerance of 1e-4 in the job tests.** Correct recoveries stay near 1e-7. A
  test shows that lost moments, a wrong update count or a skipped batch exceed the limit.
- 2026-12-26 **Synchronous writes in the baseline.** That is what a plain training script does.
  `--ckpt-write async` gives `full` the same writer as the others, to separate the two effects.
