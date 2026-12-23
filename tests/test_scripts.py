"""The commands in the README must start from the repo folder without installing the package."""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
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


def test_days_missing_from_a_monthly_file_come_from_the_daily_files():
    script = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "get_candles.py"))
    day_ms, minute_ms = script["DAY_MS"], script["MINUTE_MS"]
    start = 19_024 * day_ms  # 1 February 2022

    def candles(first_day, days):
        times = start + np.arange(first_day * 1440, (first_day + days) * 1440) * minute_ms
        return np.column_stack([times, *[times / start] * 4])

    asked = []

    def fetch(url):
        asked.append(url.rsplit("-1m-")[1])
        if (
            "/monthly/" in url
        ):  # listed on 3 February; 10, 26 to 28 February and 1 March are missing
            if "2022-02" in url:
                return np.concatenate([candles(2, 7)[60:], candles(10, 15)])
            return candles(29, 30)
        day = int(url[-6:-4]) - 1 + (28 if "2022-03" in url else 0)
        return None if day == 9 else candles(day, 1)[60 if day == 2 else 0 :]

    script["download"].__globals__["fetch"] = fetch
    rows = script["download"]("XUSDT", start, start + 59 * day_ms - minute_ms)
    days = [f"2022-02-{day}.zip" for day in ("03", "10", "26", "27", "28")]
    assert asked == ["2022-02.zip", *days, "2022-03.zip", "2022-03-01.zip"]
    want = np.concatenate([candles(2, 7)[60:], candles(10, 49)])
    assert np.array_equal(rows, want)
    first, table, missing = script["fill"](rows)
    assert first == start + 2 * day_ms + 60 * minute_ms and missing == 1440
