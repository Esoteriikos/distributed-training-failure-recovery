import sys

import pytest
import torch

from agent import run_job

torch.set_num_threads(1)
GPUS = torch.cuda.device_count()


def pytest_collection_modifyitems(items):
    for item in items:
        need = item.get_closest_marker("gpu")
        if need and GPUS < 2:
            item.add_marker(pytest.mark.skip(reason="needs two CUDA devices"))
        if item.get_closest_marker("jobs") and sys.platform != "linux":
            item.add_marker(pytest.mark.skip(reason="jobs are started with torchrun on Linux"))


@pytest.fixture(scope="session")
def job(tmp_path_factory):
    """Run a job with torchrun and return its result."""

    def start(world, *args):
        return run_job(tmp_path_factory.mktemp("job") / "run", world, *args)

    return start
