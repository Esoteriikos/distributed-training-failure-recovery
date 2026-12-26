# Results

| file | what | made by |
|---|---|---|
| `sweep.json` | time, steps lost and overhead per mode, interval and number of failures | `dtfr.sweep` |
| `soak.json` | jobs with random faults against an undisturbed job | `dtfr.soak` |
| `state_movement.json` | bytes moved and held by the re-shard and the peer copies | `experiments/state_movement.py` |
| `dropped_moments.json` | loss after dropping optimizer state | `experiments/dropped_moments.py` |

All four come from one run of the `measure` workflow on GitHub-hosted Linux runners with 4 virtual
CPUs. The jobs use the gloo backend through the test trainer. The files name the commit, the torch
version and the commands. `state_movement.json` is counted from the layout code and does not depend
on the machine. The training text is `src/dtfr/sonnets.txt`, except for `dropped_moments.json`,
which uses tiny Shakespeare.

The files that the [GPU runbook](../docs/gpu-runbook.md) produces are named `sweep_gpu.json`,
`sweep_async.json` and `soak_gpu.json`.
