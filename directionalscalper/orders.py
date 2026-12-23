"""Buy and sell orders for one coin.

Order logic follows Passivbot by Enarjord (public domain, Unlicense).
"""

import math
from dataclasses import dataclass, field, replace

from .settings import Distance, Settings
from .venue import (
    DOWN,
    EPS,
    NEAREST,
    UP,
    price_at_distance,
    round_to,
    scaled_size,
    size_gap,
    snap,
    whole,
)

FIRST_BUY = "first_buy"
FIRST_BUY_REST = "first_buy_rest"
ADD = "add"
ADD_CUT = "add_cut"
TAKE_PROFIT = "take_profit"
UNSTICK = "unstick"
STOP = "stop"  # sells everything in a coin that is being delisted


@dataclass(slots=True)
class Order:
    """Quantity is positive for a buy and negative for a sell."""

    coin: int
    qty: float
    price: float
    kind: str


@dataclass(frozen=True, slots=True)
class Venue:
    price_step: float
    qty_step: float
    min_qty: float
    min_cost: float

    def smallest(self, price: float) -> float:
        """Smallest legal quantity at this price."""
        raw = max(self.min_qty, self.min_cost / price if price > 0.0 else 0.0)
        if raw == 0.0:
            return 0.0
        steps = raw / self.qty_step
        near = whole(steps)
        value = near * self.qty_step
        noise = EPS * max(abs(raw), abs(value)) * 4.0
        if near > 0.0 and abs(steps - near) <= 1e-8 and (value >= raw or raw - value <= noise):
            return max(value, raw)
        return math.ceil(steps) * self.qty_step


@dataclass(frozen=True, slots=True)
class Position:
    size: float = 0.0
    price: float = 0.0

    def exposure(self, balance: float) -> float:
        if balance <= 0.0 or self.size == 0.0:
            return 0.0
        return abs(self.size) * self.price / balance

    def after_buy(self, qty: float, price: float, qty_step: float) -> "Position":
        if qty == 0.0:
            return self
        if self.size == 0.0:
            return Position(qty, price)
        size = round_to(self.size + qty, qty_step, NEAREST)
        if size == 0.0:
            return Position()
        return Position(size, self.price * (self.size / size) + price * (qty / size))


@dataclass(slots=True)
class Extremes:
    """Price extremes since the last fill of a position."""

    low: float = math.inf
    bounce_high: float = 0.0
    high: float = 0.0
    pullback_low: float = math.inf

    def update(self, high: float, low: float, close: float) -> None:
        """Take in a completed minute. In a new extreme's minute only the close counts after it."""
        if low < self.low:
            self.low, self.bounce_high = low, close
        else:
            self.bounce_high = max(self.bounce_high, high)
        if high > self.high:
            self.high, self.pullback_low = high, close
        else:
            self.pullback_low = min(self.pullback_low, low)


@dataclass(slots=True)
class Averages:
    entry_low: float
    unstick_high: float
    minute_range: float
    hour_range: float


def _grown(d: Distance, used: float, a: Averages) -> float:
    ranges = a.hour_range * d.per_hour_range + a.minute_range * d.per_minute_range
    return d.base + max(ranges + used * d.per_exposure, 0.0)


@dataclass(slots=True)
class Coin:
    index: int
    settings: Settings
    venue: Venue
    balance: float
    budget: float  # full budget, extra allowance included
    price: float
    position: Position
    extremes: Extremes = field(default_factory=Extremes)
    averages: Averages | None = None

    def _first_price(self) -> float:
        below = self.averages.entry_low * (1.0 - self.settings.entry.below_average)
        return min(self.price, round_to(below, self.venue.price_step, DOWN))

    def buy(self) -> Order | None:
        """The one buy that may rest now."""
        if self.budget <= 0.0 or self.balance <= 0.0:
            return None
        raw = self._raw_buy()
        if raw is None:
            return None
        qty, price, kind = raw
        price = snap(price, self.venue.price_step, DOWN)
        fitted = self._fit(qty, price)
        if fitted < qty and kind == ADD:
            kind = ADD_CUT
        qty = round_to(fitted, self.venue.qty_step, NEAREST)
        return Order(self.index, qty, price, kind) if qty else None

    def _raw_buy(self) -> tuple[float, float, str] | None:
        entry, step, tick = self.settings.entry, self.venue.qty_step, self.venue.price_step
        first_price = self._first_price()
        if first_price <= tick:
            return None
        smallest = self.venue.smallest(first_price)
        wanted = self.balance * self.budget * entry.first_size / first_price
        first = max(smallest, round_to(wanted, step, NEAREST))
        size = self.position.size
        if size == 0.0:
            return first, first_price, FIRST_BUY
        if size < first * 0.8:
            return max(smallest, size_gap(first, size, step)), first_price, FIRST_BUY_REST
        if size < first:
            first = max(round_to(size, step, NEAREST), smallest)
        exposure = self.position.exposure(self.balance)
        if exposure > self.budget * 0.999:
            return None
        used = exposure / self.budget
        drop = _grown(entry.drop, used, self.averages)
        bounce = _grown(entry.bounce, used, self.averages)
        seen = self.extremes
        if not (
            seen.low < self.position.price * (1.0 - drop)
            and seen.bounce_high > seen.low * (1.0 + bounce)
        ):
            return None
        price = min(
            self.price,
            price_at_distance(self.position.price, -drop, bounce, tick, DOWN),
            first_price,
        )
        if price <= tick:
            return None
        wanted = max(
            scaled_size(size, entry.add_multiplier, step),
            self.balance / price * self.budget * entry.first_size,
        )
        qty = max(self.venue.smallest(price), round_to(wanted, step, NEAREST), first)
        fitted = self._fit(qty, price)
        return (fitted, price, ADD_CUT) if fitted < qty else (qty, price, ADD)

    def _fit(self, qty: float, price: float) -> float:
        """Cut a buy so that the filled position stays within the coin's budget."""
        step, size = self.venue.qty_step, self.position.size
        held = replace(self.position, size=round_to(size, step, NEAREST))
        filled = held.after_buy(round_to(qty, step, NEAREST), price, step).exposure(self.balance)
        smallest = self.venue.smallest(price)
        if filled <= self.budget * 1.01:
            return max(qty, smallest)
        now = self.position.exposure(self.balance)
        at_now = size * ((self.budget - filled) / (now - filled))
        at_filled = (size + qty) * ((self.budget - now) / (filled - now))
        return max(round_to(at_now + at_filled - size, step, NEAREST), smallest)

    def take_profit(self) -> Order | None:
        """The profit-taking sell that may rest now."""
        rule, a, seen = self.settings.exit, self.averages, self.extremes
        used = self.position.exposure(self.balance) / self.budget if self.budget > 0.0 else 0.0
        rise = (
            rule.rise.base
            + used * rule.rise.per_exposure
            + a.minute_range * rule.rise.per_minute_range
            + a.hour_range * rule.rise.per_hour_range
        )
        pullback = _grown(rule.pullback, 0.0, a)
        if seen.pullback_low >= seen.high * (1.0 - pullback):
            return None
        entry, tick = self.position.price, self.venue.price_step
        if rise <= 0.0:
            price = self.price
        elif seen.high > entry * (1.0 + rise):
            price = max(self.price, price_at_distance(entry, rise, -pullback, tick, UP))
        else:
            return None
        qty = round_to(self._sell_size(rule.size, price), self.venue.qty_step, NEAREST)
        price = round_to(price, tick, NEAREST)
        return Order(self.index, -qty, price, TAKE_PROFIT) if qty else None

    def _sell_size(self, share: float, price: float) -> float:
        step, size, entry = self.venue.qty_step, self.position.size, self.position.price
        full = self.balance * self.budget / entry if entry > 0.0 else 0.0
        smallest = self.venue.smallest(price)
        wanted = round_to(full * share + max(size - full, 0.0), step, UP)
        qty = min(round_to(size, step, NEAREST), max(smallest, wanted))
        return size if 0.0 < qty < size and size - qty < smallest else qty


def sell_all(coin: int, size: float, price: float, venue: Venue) -> Order:
    """Sell the whole position just under the market."""
    step = venue.price_step
    touch = snap(price, step, DOWN)
    return Order(coin, -size, max(snap(touch - step, step, DOWN), step), STOP)
