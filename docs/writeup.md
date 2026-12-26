# Recovering from a lost worker in data-parallel training

## The question

When a worker dies during data-parallel training, how little work and time can be lost, and can
training continue on the workers that are left?

Three quantities pull against each other: the finished steps that have to be done again, the time
from the failure to the next step, and what the machinery costs in every step in which nothing
fails. A design that loses nothing but slows down every step loses to a plain restart once
failures are rare.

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

## When the plain restart is the better choice

Fast recovery is paid for in every step, and a failure happens rarely. Past some number of steps
between failures, the restart from disk is cheaper. That number is the time saved per failure over
the extra time per step, and `python -m dtfr.sweep table` computes it from measured runs for each
pair of intervals.
