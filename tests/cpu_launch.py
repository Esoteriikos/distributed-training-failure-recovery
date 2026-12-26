"""dtfr.launch with the test trainer. torchrun starts it once per rank."""

import sys
from pathlib import Path

from dtfr.launch import main

if __name__ == "__main__":
    sys.exit(main(trainer=[sys.executable, str(Path(__file__).with_name("cpu_trainer.py"))]))
