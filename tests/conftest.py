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


@pytest.fixture(scope="session")
def job(tmp_path_factory):
    """Run a job and return its result; torchrun starts it where that is supported."""

    def start(world, *args):
        run_dir = tmp_path_factory.mktemp("job") / "run"
        return run_job(run_dir, world, *args, torchrun=sys.platform != "win32")

    return start
