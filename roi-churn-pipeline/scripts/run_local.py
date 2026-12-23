"""Run the local end-to-end path: generate, audit, train, ROI-tune, batch score."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(module: str) -> None:
    print(f"\n=== {module} ===")
    subprocess.check_call([sys.executable, "-m", module], cwd=ROOT)


def main() -> None:
    run("src.generate_data")
    run("src.leakage_audit")
    run("src.train")
    run("src.batch_score")
    print("\nLocal pipeline complete. See artifacts/ for audit and ROI reports.")


if __name__ == "__main__":
    main()
