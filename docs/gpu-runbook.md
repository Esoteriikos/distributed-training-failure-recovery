# GPU runbook

The runs that need CUDA GPUs, in order. Each step says what it needs, how long to plan for, and
which file it writes. The times are estimates for four data-centre GPUs in one machine.

**Hardware:** one Linux machine with 4 CUDA GPUs with 16 GB or more, 32 GB of host memory, local
disk. Steps 1 and 2 also work with 2 GPUs if `4` is replaced by `2` in the commands.

## 0. Set up

```bash
git clone https://github.com/Esoteriikos/distributed-training-failure-recovery
cd distributed-training-failure-recovery
uv sync
nvidia-smi --query-gpu=name,driver_version --format=csv
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
```

Plan for 10 minutes, mostly the download of torch.

## 1. The recovery modes over NCCL

```bash
uv run pytest -m gpu --junitxml=results/gpu_tests.xml
```

| needs | time | writes |
|---|---|---|
| 2 or more GPUs, 4 for all tests | 15 min | `results/gpu_tests.xml` |

Runs a kill, a termination and a hang in each mode, compares the loss curves and limits the time to
the next step. With four GPUs it also loses a second worker during the recovery.

If a `peer` test fails on the time limit, or fails while the other modes pass, a survivor was not
released from an operation with the dead worker. The abort of the broken process group is the place
to look: `abort_backend` and `close` in `src/dtfr/comm.py`. The `called_off` lines in
`trainer_*.jsonl` in the run directory say what the abort returned. Run it again with
`NCCL_DEBUG=INFO`.

## 2. The quickstart

```bash
uv run torchrun --standalone --nproc-per-node=4 -m dtfr.launch \
    --mode peer --run-dir runs/peer --inject kill@200
```

| needs | time | writes |
|---|---|---|
| 4 GPUs | 5 min | `runs/peer/result.json` |

Expect a summary with 500 steps, 128000 samples and 3 ranks at the end.

## 3. The sweep

```bash
uv run python -m dtfr.sweep run --nproc 4 --out results/sweep_gpu.json
uv run python -m dtfr.sweep table results/sweep_gpu.json
```

| needs | time | writes |
|---|---|---|
| 4 GPUs | 2 to 4 h | `results/sweep_gpu.json` |

84 jobs: three modes with three intervals each and 0, 1 or 3 failures, and a run without
checkpoints as the reference, for three seeds. It can be stopped and started again; finished points
are kept. For a first look, `--seeds 1 --failures 0 1` takes a quarter of the time.

`table` prints the results as Markdown.

## 4. The same writer for all modes

```bash
uv run python -m dtfr.sweep run --nproc 4 --out results/sweep_async.json --runs runs/sweep_async \
    --failures 0 1 -- --ckpt-write async
uv run python -m dtfr.sweep table results/sweep_async.json
```

| needs | time | writes |
|---|---|---|
| 4 GPUs | 1.5 to 3 h | `results/sweep_async.json` |

The baseline writes synchronously by default. This run gives it the background writer, which shows
how much of the difference is the writer and how much is the way of recovering.

## 5. More copies

```bash
for k in 1 2 3; do
  uv run torchrun --standalone --nproc-per-node=4 -m dtfr.launch --mode peer --peer-copies $k \
      --run-dir runs/copies$k
done
grep -H snapshot_per_step_s runs/copies*/result.json
```

| needs | time | writes |
|---|---|---|
| 4 GPUs | 10 min | `runs/copies1`, `runs/copies2` and `runs/copies3`, each with a `result.json` |

## 6. The soak

```bash
uv run python -m dtfr.soak --nproc 4 --jobs 60 --out results/soak_gpu.json -- \
    --ckpt-every 15 --hang-timeout 5
```

| needs | time | writes |
|---|---|---|
| 4 GPUs | 1 to 2 h | `results/soak_gpu.json` |

Sixty jobs with one to three random faults each. The last line says how many match the undisturbed
job. CUDA kernels are not bit-for-bit reproducible, so the default tolerance is 1e-2.

## 7. Record

Commit the files in `results/`. They carry the GPU model, the torch version, the commit and the
commands. Rows for the README and the write-up come from `dtfr.sweep table`.
