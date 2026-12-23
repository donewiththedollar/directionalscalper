"""Fits the strategy to the size of the account.

A small account holds fewer coins at once, and a first buy is raised to the exchange's smallest
order when needed. A coin fits when that smallest first buy still leaves room for a few adds. The
cap on all positions together never changes.
"""

from .settings import Settings

ADDS = 3  # full adds that must fit on top of the smallest first buy
BUFFER = 1.2  # more coins only when a balance this many times smaller supports them too


def _room(s: Settings) -> float:
    """A first buy with its adds, as a multiple of the first buy."""
    return (1.0 + s.entry.add_multiplier) ** ADDS


def fits(s: Settings, budget: float, balance: float, least: float) -> bool:
    """`least` is the value of the coin's smallest order, `budget` its share of the balance."""
    return least > 0.0 and balance * budget >= least * _room(s)


def slots(s: Settings, balance: float, least: list[float], most: int) -> int:
    """Most coins to hold at once. Zero when not even one coin fits."""

    def fitting(n: int) -> int:
        budget = s.full_budget(s.total_exposure / n)
        return sum(fits(s, budget, balance, value) for value in least)

    half = (len(least) + 1) // 2
    for n in range(min(most, len(least)), 0, -1):
        if fitting(n) >= max(n, half):
            return n
    return int(bool(least) and fitting(1) > 0)


def next_slots(s: Settings, balance: float, least: list[float], most: int, now: int) -> int:
    """The number of coins falls at once and rises with a buffer. `now` is 0 at the start."""
    fair = slots(s, balance, least, most)
    if now and fair > now:
        return max(now, slots(s, balance / BUFFER, least, most))
    return fair


def lowest_balance(s: Settings, least: list[float]) -> float:
    """The balance at which the first coin fits."""
    return min(least) * _room(s) / s.full_budget(s.total_exposure)
