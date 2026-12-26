import random

import pytest

from dtfr.config import parse_fault
from dtfr.soak import draw_faults


@pytest.mark.parametrize("nproc", [2, 4])
def test_faults_are_valid_and_leave_a_worker(nproc):
    for seed in range(200):
        texts = draw_faults(seed, nproc, steps=30, most=3)
        faults = [parse_fault(t, 30, nproc, random.Random(0)) for t in texts]
        assert 1 <= len({f.worker for f in faults}) == len(faults) < nproc
        assert faults[0].recovery == 0  # a fault in a recovery needs one before it
        assert texts == draw_faults(seed, nproc, steps=30, most=3)
