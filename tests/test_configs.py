"""The two published levels are the same strategy at two sizes."""

from dataclasses import replace
from pathlib import Path

from directionalscalper.settings import load

CONFIGS = Path(__file__).parents[1] / "configs"
SIZES = {"low": 0.55, "medium": 1.05}


def test_only_the_size_differs():
    levels = {name: load(CONFIGS / f"{name}.json") for name in SIZES}
    assert {name: s.total_exposure for name, s in levels.items()} == SIZES
    assert len({replace(s, total_exposure=1.0) for s in levels.values()}) == 1
