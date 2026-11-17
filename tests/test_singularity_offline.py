#!/usr/bin/env python3
"""Run the current singularity formula/guard checks without ROS or CBFpy.

The implementation lives in tools/checks to avoid maintaining two divergent
copies. Requires NumPy, PyYAML and JAX; this does not run the robot or the QP.
"""
from pathlib import Path
import runpy


def test_singularity_offline():
    workspace = Path(__file__).resolve().parents[1]
    runpy.run_path(
        str(workspace / "tools/checks/check_singularity_offline.py"),
        run_name="__main__",
    )


if __name__ == "__main__":
    test_singularity_offline()
