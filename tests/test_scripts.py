"""The commands in the README must start from the repo folder without installing the package."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("script", ["backtest.py", "get_candles.py"])
def test_a_script_starts_the_way_the_readme_says(script):
    clean = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, f"scripts/{script}", "--help"],
        cwd=Path(__file__).parents[1],
        env=clean,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0 and f"usage: {script}" in done.stdout, done.stderr
