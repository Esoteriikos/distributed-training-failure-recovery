"""The trainer on the test device; the logic under test is the same as on CUDA."""

import sys

import torch

from dtfr.trainer import run_and_exit

if __name__ == "__main__":
    torch.set_num_threads(1)
    run_and_exit(sys.argv[1:], torch.device("cpu"), "gloo")
