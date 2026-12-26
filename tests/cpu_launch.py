"""dtfr.launch with the test trainer. torchrun or the agent below starts it per rank."""

import sys
from pathlib import Path

from dtfr.launch import main

if __name__ == "__main__":
    sys.exit(main(trainer=[sys.executable, str(Path(__file__).with_name("cpu_trainer.py"))]))
