# Worth sending upstream

## 1. PyTorch: a failed `init_process_group` changes the name of the next group

**Where:** `torch/distributed/distributed_c10d.py`, `init_process_group` and
`_process_group_name`. Seen in torch 2.16.0.

**What happens.** The default group is named after `_world.group_count`, and the counter is raised
before the group is created. If the creation fails, for example because a peer died and the store
wait timed out, the counter stays raised. `destroy_process_group()` is where it would be set back
to 0, but it raises an `AssertionError`, since there is no default group.

The name is part of the store prefix under which the ranks of a group find each other. A process
that retries after a failed attempt therefore looks for its peers under `1/`, while a process that
makes its first attempt looks under `0/`. They wait for each other until the timeout. This hits
in-process recovery, where survivors try again and meet ranks with a different number of failed
attempts.

**Reproduce** (one process, no GPU needed):

```python
from datetime import timedelta
import torch.distributed as dist

world = dist.distributed_c10d._world
store = dist.FileStore("/tmp/repro_store", -1)
try:  # the second rank never comes
    dist.init_process_group("gloo", store=dist.PrefixStore("a", store), rank=0, world_size=2,
                            timeout=timedelta(seconds=2))
except RuntimeError as e:
    print("failed:", e)
print("group_count", world.group_count)  # 1
try:
    dist.destroy_process_group()
except AssertionError as e:
    print("destroy:", e)  # Process group cannot be None
dist.init_process_group("gloo", store=dist.PrefixStore("b", store), rank=0, world_size=1)
print("name of the next group:", dist.group.WORLD.group_name)  # 1, expected 0
```

**Suggested fix.** Remember the counter at the start of `init_process_group` and restore it if the
creation of the default group raises. A test can assert that the group after a failed attempt has
the same name as one without.

**What this repository does meanwhile.** `Comm.close` in `src/dtfr/comm.py` sets the counter back
to 0 after every generation, and the members of a generation meet in the store before they create
the group, so that a creation rarely fails in the first place.

**Before sending:** search the PyTorch issues for `group_count`, and run the script on the current
nightly.

## 2. PyTorch: a destroyed gloo group keeps its peers waiting

**Where:** the gloo backend, `ProcessGroupGloo.abort` and `destroy_process_group`. Seen in torch
2.16.0 on Linux.

**What happens.** Four ranks run an all-reduce and rank 1 is killed. Ranks 0 and 2 get a connection
error at once. Rank 3 exchanges data only with 0 and 2. When those call `destroy_process_group()`
and carry on with other work, their connections to rank 3 stay open, and rank 3 waits until the
timeout of the group, 30 minutes by default. Calling `abort()` on the backend in rank 3 returns
without an error and does not end the wait. It ends at once when ranks 0 and 2 exit.

With NCCL, an abort is documented to end pending operations. Programs that recover inside the
process and are tested with gloo see a different behaviour in the test than in production.

**Reproduce** (one machine, no GPU needed; the script starts its four ranks itself):

```python
import os, signal, subprocess, sys, time
from datetime import timedelta

if len(sys.argv) == 1:
    ranks = [subprocess.Popen([sys.executable, __file__, str(r)]) for r in range(4)]
    sys.exit([p.wait() for p in ranks] and 0)

import torch
import torch.distributed as dist

rank = int(sys.argv[1])
dist.init_process_group("gloo", store=dist.FileStore("/tmp/repro_gloo", -1), rank=rank,
                        world_size=4, timeout=timedelta(seconds=9))
dist.all_reduce(torch.ones(100))
if rank == 1:
    time.sleep(0.5)
    os.kill(os.getpid(), signal.SIGKILL)
start = time.time()
try:
    dist.all_reduce(torch.ones(100))
except RuntimeError:
    print(f"rank {rank}: failed after {time.time() - start:.1f} s", flush=True)
if rank != 3:
    dist.destroy_process_group()
    time.sleep(12)  # carry on with something else
```

Output with torch 2.16.0: ranks 0 and 2 fail after 0.5 s, rank 3 after 9.0 s, the timeout. Delete
`/tmp/repro_gloo` before a second run.

**Suggested fix.** Let `ProcessGroupGloo::abort` and `shutdown` close the pairs of the context, so
that pending operations fail on both ends. If that is not wanted, `abort` should raise instead of
returning as if it had worked.

**What this repository does meanwhile.** Only the tests use gloo. `tests/cpu_trainer.py` shuts the
group's sockets down when the group is aborted.

**Before sending:** search the PyTorch and gloo issues for `ProcessGroupGloo abort`, and run the
script on the current nightly.
