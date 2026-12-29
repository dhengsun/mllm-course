"""Course evaluation entry point."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "Experiment2" / "code"))
from paper.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
