# Worth sending upstream

## PyTorch: a failed `init_process_group` changes the name of the next group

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
