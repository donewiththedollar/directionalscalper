"""Strategy settings. Every field must be in the config file, so nothing is implied."""

import json
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints


@dataclass(frozen=True, slots=True)
class Distance:
    """A base plus terms that grow with exposure and with recent price ranges."""

    base: float
    per_exposure: float
    per_hour_range: float
    per_minute_range: float


@dataclass(frozen=True, slots=True)
class Entry:
    first_size: float  # share of the coin's full budget
    add_multiplier: float  # each add is this multiple of the position held
    fast_span: float  # price average spans, minutes
    slow_span: float
    below_average: float  # buys sit at least this far below the lowest average
    drop: Distance  # fall below the entry price that arms an add
    bounce: Distance  # bounce from the low that fires it


@dataclass(frozen=True, slots=True)
class Exit:
    size: float  # share of the coin's full budget sold per exit
    rise: Distance  # rise above the entry price that arms an exit
    pullback: Distance  # pullback from the high that fires it


@dataclass(frozen=True, slots=True)
class Wait:
    """Minutes between buys of one coin."""

    base: float
    min: float
    max: float
    per_exposure: float
    per_downtrend: float


@dataclass(frozen=True, slots=True)
class Pick:
    """Weights and average spans used to choose coins for free slots."""

    volume: float
    readiness: float
    range: float
    calm: float
    volume_span: float
    range_span: float
    direction_span: float
    margin: float


@dataclass(frozen=True, slots=True)
class Unstick:
    """Slow, budgeted loss taking on large stuck positions."""

    loss_budget: float
    above_exposure: float
    fast_span: float
    slow_span: float
    from_average: float
    memory_span: float


@dataclass(frozen=True, slots=True)
class Settings:
    total_exposure: float  # cap on all positions together, times the balance
    slots: int  # most coins held at once
    extra_per_coin: float  # how far one coin may exceed its equal share
    minute_range_span: float
    hour_range_span: float
    entry: Entry
    exit: Exit
    wait: Wait
    pick: Pick
    unstick: Unstick

    def __post_init__(self) -> None:
        positive = {
            "total_exposure": self.total_exposure,
            "slots": self.slots,
            "minute_range_span": self.minute_range_span,
            "hour_range_span": self.hour_range_span,
            "entry.first_size": self.entry.first_size,
            "entry.add_multiplier": self.entry.add_multiplier,
            "entry.drop.base": self.entry.drop.base,
            "entry.bounce.base": self.entry.bounce.base,
            "exit.size": self.exit.size,
            "exit.pullback.base": self.exit.pullback.base,
            "unstick.loss_budget": self.unstick.loss_budget,
            "unstick.above_exposure": self.unstick.above_exposure,
        }
        for name, value in positive.items():
            if not 0.0 < value < float("inf"):
                raise ValueError(f"{name} must be above zero")
        if self.extra_per_coin < 0.0 or self.exit.pullback.per_exposure != 0.0:
            raise ValueError("extra_per_coin or exit.pullback.per_exposure is not supported")
        if self.wait.max < self.wait.min:
            raise ValueError("wait.max is below wait.min")

    def full_budget(self, share: float) -> float:
        """One coin's budget with the extra allowance, given its equal share."""
        if not 0.0 < share < float("inf"):
            return 0.0
        room = max(self.total_exposure / share - 1.0, 0.0)
        return share * (1.0 + min(self.extra_per_coin, room))


def _build(kind: Any, raw: Any, path: str) -> Any:
    if not is_dataclass(kind):
        if kind is float and isinstance(raw, int) and not isinstance(raw, bool):
            return float(raw)
        if not isinstance(raw, kind) or isinstance(raw, bool):
            raise ValueError(f"{path} should be a {kind.__name__}")
        return raw
    names = {f.name for f in fields(kind)}
    if not isinstance(raw, dict) or set(raw) != names:
        found = set(raw) if isinstance(raw, dict) else set()
        raise ValueError(f"{path}: missing {names - found}, unknown {found - names}")
    hints = get_type_hints(kind)
    return kind(**{name: _build(hints[name], raw[name], f"{path}.{name}") for name in names})


def parse(raw: dict[str, Any]) -> Settings:
    return _build(Settings, raw, "strategy")


def load(path: str | Path) -> Settings:
    return parse(json.loads(Path(path).read_text())["strategy"])
