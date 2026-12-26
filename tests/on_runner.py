"""Run the soak or the sweep with the test trainer, as the measure workflow does:

python tests/on_runner.py soak --nproc 4 --jobs 5
"""

import sys

import agent
from dtfr import soak, sweep

if __name__ == "__main__":
    tool = {"soak": soak, "sweep": sweep}[sys.argv.pop(1)]
    tool.LAUNCH = [agent.LAUNCH]
    sys.exit(tool.main())
