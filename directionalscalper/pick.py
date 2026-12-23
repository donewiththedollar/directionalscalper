"""Which coins get the free slots.

Order logic follows Passivbot by Enarjord (public domain, Unlicense).
"""

from dataclasses import dataclass

from .settings import Pick
from .venue import EPS


@dataclass(slots=True)
class Candidate:
    coin: int
    volume: float
    range: float
    gap: float  # market price over the first-buy level, minus one
    direction: float  # -1 to 1
    waiting: bool  # already has a resting first buy


def _scale(values: list[float], more_is_better: bool) -> list[float]:
    low, high = min(values), max(values)
    width = high - low
    if abs(width) <= EPS:
        return [1.0] * len(values)
    if more_is_better:
        return [(v - low) / width for v in values]
    return [(high - v) / width for v in values]


def choose(candidates: list[Candidate], slots: int, pick: Pick) -> list[int]:
    """Up to `slots` coins, best first. Every candidate is taken when they all fit."""
    if len(candidates) <= slots:
        return [c.coin for c in candidates]
    total = pick.volume + pick.readiness + pick.range + pick.calm
    volume = _scale([c.volume for c in candidates], True)
    ready = _scale([c.gap for c in candidates], False)
    spread = _scale([c.range for c in candidates], True)
    calm = _scale([abs(c.direction) for c in candidates], False)
    w = (pick.volume / total, pick.readiness / total, pick.range / total, pick.calm / total)
    scores = [
        w[0] * volume[i] + w[1] * ready[i] + w[2] * spread[i] + w[3] * calm[i]
        for i in range(len(candidates))
    ]
    scored = sorted((-score, c.coin, c.waiting) for score, c in zip(scores, candidates))
    chosen = scored[:slots]
    if pick.margin > 0.0:
        for held in scored[slots:]:
            newcomers = [c for c in chosen if not c[2]]
            if held[2] and newcomers:
                weakest = max(newcomers)
                if held[0] - weakest[0] <= pick.margin:
                    chosen[chosen.index(weakest)] = held
        chosen.sort()
    return [c[1] for c in chosen]
