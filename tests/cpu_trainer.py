"""The trainer on the test device; the logic under test is the same as on CUDA."""

import os
import socket
import sys

import torch

from dtfr.comm import Comm
from dtfr.trainer import Start, run_and_exit


def close_connections(store_port: int) -> None:
    """What an NCCL abort does for this rank's pending operations, for gloo: its own abort()
    returns and leaves them waiting. Closing both ends also frees the ranks that wait for
    this one. Every TCP connection of this process that does not go to the store is gloo's."""
    for name in os.listdir("/proc/self/fd"):
        try:
            if not os.readlink(f"/proc/self/fd/{name}").startswith("socket:"):
                continue
            with socket.socket(fileno=os.dup(int(name))) as s:
                if s.family == socket.AF_UNIX or s.getpeername()[1] == store_port:
                    continue
                s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # closed since it was listed, or a listening socket


if __name__ == "__main__":
    torch.set_num_threads(1)
    port = Start.parse(sys.argv[1:]).port
    Comm.abort_backend = lambda self: close_connections(port)
    run_and_exit(sys.argv[1:], torch.device("cpu"), "gloo")
