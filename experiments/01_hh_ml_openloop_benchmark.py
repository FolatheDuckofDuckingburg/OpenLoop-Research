"""Experiment 01 entrypoint delegating to the root reproducible runner."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_experiments import run_all  # noqa: E402


if __name__ == "__main__":
    summary = run_all()
    print("Completed Experiment 01:", summary["artifacts"])
