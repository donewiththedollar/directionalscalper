"""Small accounts hold fewer coins at once. Big accounts are not affected."""

from pathlib import Path

import pytest

from directionalscalper.fit import fits, lowest_balance, next_slots, slots
from directionalscalper.settings import load

LOW = load(Path(__file__).parents[1] / "configs" / "low.json")


def test_more_balance_means_more_coins():
    counts = [slots(LOW, balance, [1.0] * 30, 10) for balance in (5, 20, 60, 90, 1000)]
    assert counts == sorted(counts)
    assert (counts[0], counts[-1]) == (0, 10) and 1 < counts[2] < 10


def test_a_few_big_minimums_do_not_shrink_the_rest():
    assert slots(LOW, 1000.0, [1.0] * 30 + [500.0] * 6, 10) == 10
    assert not fits(LOW, LOW.full_budget(0.055), 1000.0, 500.0)


def test_one_coin_is_enough():
    assert slots(LOW, 1000.0, [1.0], 10) == 1
    assert slots(LOW, 1000.0, [], 10) == 0
    assert slots(LOW, 100.0, [1.0, 900.0, 900.0, 900.0], 10) == 1


def test_the_count_does_not_flip_around_a_boundary():
    least = [1.0] * 30
    edge = next(b / 10 for b in range(20, 2000) if slots(LOW, b / 10, least, 10) == 5)
    assert next_slots(LOW, edge * 1.01, least, 10, 4) == 4
    assert next_slots(LOW, edge * 1.21, least, 10, 4) == 5
    assert next_slots(LOW, edge * 0.99, least, 10, 5) == 4
    assert next_slots(LOW, edge * 1.01, least, 10, 0) == 5


def test_the_lowest_balance_is_where_the_first_coin_fits():
    lowest = lowest_balance(LOW, [3.0, 1.0])
    assert slots(LOW, lowest * 1.001, [3.0, 1.0], 10) == 1
    assert slots(LOW, lowest * 0.999, [3.0, 1.0], 10) == 0
    assert lowest == pytest.approx(1.0 * (1 + LOW.entry.add_multiplier) ** 3 / 0.55)
