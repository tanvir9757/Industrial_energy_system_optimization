#!/usr/bin/env python
"""Automate line-by-line profiling

Steps performed:
1.  poetry run kernprof -l examples\eta_research_factory\eta_supply_net.py
2.  poetry run python -m line_profiler  …\.lprof
"""
from pathlib import Path
import subprocess
import sys
import shutil

CURRENT_PATH = Path(__file__)
SCRIPT_PATH = Path(CURRENT_PATH / "eta_supply_net.py")
TARGET_LPROF_PATH = SCRIPT_PATH.with_suffix(".py.lprof")  # -> examples/eta_research_factory/eta_supply_net.py.lprof
TEMP_LPROF_PATH  = Path(SCRIPT_PATH.parent.parent.parent / "eta_supply_net.py.lprof")


def run(cmd: list[str]) -> None:
    """Run a shell command and abort on failure."""
    print(f"\n Running: {' '.join(cmd)}")
    completed = subprocess.run(cmd)
    if completed.returncode:
        sys.exit(f"Command failed with exit code {completed.returncode}")


def main() -> None:
   # Run kernprof to collect line timings
    run(["poetry", "run", "kernprof", "-l", str(SCRIPT_PATH)])

    # Move lprof file to script directory
    if not TEMP_LPROF_PATH.exists():
        sys.exit(f"Expected profile output {TEMP_LPROF_PATH} not found.")

    shutil.move(TEMP_LPROF_PATH, TARGET_LPROF_PATH)

    # Immediately print the profiling report
    run(["poetry", "run", "python", "-m", "line_profiler", str(TARGET_LPROF_PATH)])

    print(f"\n Profiling complete. File stored at {TARGET_LPROF_PATH}")

if __name__ == "__main__":
    main()
