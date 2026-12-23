"""Loss budget for stuck positions and the cap on all positions together.

Order logic follows Passivbot by Enarjord (public domain, Unlicense). The loss budget is single
precision on purpose: that is how the reference computes it.
"""

import math
from dataclasses import dataclass
from struct import Struct

from .orders import STOP, TAKE_PROFIT, UNSTICK, Order, Position, Venue
from .settings import Unstick
from .venue import (
    DOWN,
    EPS,
    UP,
    fma,
    round_to,
    snap,
    steps_to_value,
    whole,
    whole_steps,
)

_F32 = Struct("<f")


def f32(x: float) -> float:
    """Round to single precision."""
    return _F32.unpack(_F32.pack(x))[0]


def fma32(a: float, b: float, c: float) -> float:
    """Single-precision a * b + c with a single rounding."""
    product = a * b
    total = product + c
    back = total - product
    lost = (product - (total - back)) + (c - back)
    if lost and not int(math.ldexp(math.frexp(total)[0], 53)) & 1:
        total = math.nextafter(total, math.copysign(math.inf, lost))
    return f32(total)


def weights(span: float) -> tuple[float, float]:
    """(new, old) weight of a single-precision average."""
    new = f32(2.0 / f32(f32(span) + 1.0))
    return new, f32(1.0 - new)


class LossMemory:
    """Realised losses that have not been earned back, slowly forgotten."""

    def __init__(self, span_minutes: float, now_ms: int) -> None:
        self.keep = weights(span_minutes)[1]
        self.minute = now_ms // 60_000
        self.owed = 0.0

    def advance(self, now_ms: int) -> None:
        minute = now_ms // 60_000
        if self.owed:
            for _ in range(self.minute, minute):
                self.owed = f32(self.owed * self.keep)
        self.minute = max(self.minute, minute)

    def book(self, now_ms: int, net: float) -> None:
        self.advance(now_ms)
        self.owed = max(f32(self.owed - f32(net)), 0.0)


@dataclass(slots=True)
class Stuck:
    coin: int
    name: str
    position: Position
    venue: Venue
    price: float
    average: float  # highest unstick average
    budget: float  # full budget, extra allowance included

    def _result(self, qty: float, price: float, fee: float) -> float:
        return qty * (price - self.position.price) - qty * price * fee

    def _used_after(self, balance: float, qty: float, pnl: float) -> float | None:
        balance += pnl
        if not (balance > 0.0 and 0.0 <= qty < self.position.size):
            return None
        return (self.position.size - qty) * self.position.price / (balance * self.budget)

    def sale(self, balance: float, allowance: float, rule: Unstick, fee: float) -> float | None:
        """Quantity to sell at a loss now, if any."""
        floor = rule.above_exposure
        before = self._used_after(balance, 0.0, 0.0)
        if before is None or before <= floor:
            return None
        step, tick = self.venue.qty_step, self.venue.price_step
        if self.price < round_to(self.average * (1.0 + rule.from_average), tick, UP):
            return None
        price = snap(self.price, tick, UP)
        if fma(self.position.size, self._result(1.0, price, fee), balance) <= 0.0:
            return None

        def used(qty: float) -> float | None:
            return self._used_after(balance, qty, self._result(qty, price, fee))

        # Most lots that can go while the position stays at or above the floor.
        low, high = 0.0, math.ceil(self.position.size / step) + 1.0
        while high - low > 1.0:
            middle = low + math.floor((high - low) / 2.0)
            share = used(snap(middle * step, step, DOWN))
            if share is not None and share >= floor:
                low = middle
            else:
                high = middle
        most = snap(low * step, step, DOWN)
        if most <= 0.0:
            return None
        share = used(most)
        if share is None or share >= before:
            return None
        smallest = snap(self.venue.smallest(price), step, UP)
        legal = min(snap(most, step, DOWN), most)
        if legal <= 0.0 or legal + EPS * max(most, smallest) * 4.0 < smallest:
            return None
        cost = max(-self._result(legal, price, fee), 0.0)
        qty = legal
        if cost > allowance:
            qty = min(max(snap(legal * (allowance / cost), step, UP), step, smallest), legal)
        share = used(qty)
        return qty if share is not None and floor <= share < before else None


def _coarse(fraction: float) -> float:
    """Ranking fractions are compared on a coarse single-precision grid."""
    fraction = f32(fraction)
    if abs(fraction) < 16.0:
        return f32(whole(f32(fraction * 1048576.0)) / 1048576.0) + 0.0
    return fraction


def unstick(
    stuck: list[Stuck],
    balance: float,
    owed: float,
    total_exposure: float,
    rule: Unstick,
    maker_fee: float,
) -> Order | None:
    """At most one budgeted loss for the whole account: the coin closest to breaking even."""
    share = f32(f32(rule.loss_budget) * f32(total_exposure))
    owed = f32(owed)
    allowance = max(fma32(share, f32(f32(balance) + owed), -owed), 0.0)
    if allowance <= 0.0:
        return None
    best = None
    for s in stuck:
        qty = s.sale(balance, allowance, rule, maker_fee)
        if qty is None:
            continue
        price, entry = snap(s.price, s.venue.price_step, UP), s.position.price
        key = (
            _coarse(abs((price - s.price) / s.price)),
            -_coarse((price - entry) / entry),
            s.name,
        )
        if best is None or key < best[0]:
            best = key, Order(s.coin, -qty, price, UNSTICK)
    return best and best[1]


def fit_sells(sells: list[Order], position: Position, venue: Venue) -> list[Order]:
    """Fit a coin's sells into its position, the unstick order first, leaving no dust."""
    step = venue.qty_step
    held = whole_steps(position.size, step)

    def least(order: Order) -> float:
        return math.ceil(venue.smallest(order.price) / step - 1e-8)

    if not sells or held <= 0.0:
        return []
    if all(held < least(order) for order in sells):
        sells[0].qty = -position.size
        return sells[:1]
    left, kept = held, []
    for order in sorted(sells, key=lambda o: o.kind != UNSTICK):
        wanted = whole_steps(-order.qty, step)
        lots = min(wanted, left)
        if lots <= 0.0 or lots < least(order):
            continue
        if lots < wanted:
            order.qty = -steps_to_value(lots, step)
        left -= lots
        kept.append(order)
    if left > 0.0 and kept and min(map(least, kept)) > left and kept[-1].kind == TAKE_PROFIT:
        kept[-1].qty = -steps_to_value(whole_steps(-kept[-1].qty, step) + left, step)
    return kept


def cap_buys(
    buys: list[Order],
    positions: list[Position],
    prices: list[float],
    venues: list[Venue],
    balance: float,
    cap: float,
) -> list[Order]:
    """Keep all positions together under `cap` if every buy fills.

    The buys furthest from the market go first. The last one dropped comes back at whatever size
    still fits.
    """
    noise = 1e-12
    held = 0.0
    for p in positions:
        if p.size:
            held += p.exposure(balance)
    if balance <= 0.0 or held >= cap - noise:
        return []

    def fits(chosen: list[Order]) -> bool:
        total = held
        for order in chosen:
            if order.qty > noise:
                p = positions[order.coin]
                filled = p.after_buy(order.qty, order.price, venues[order.coin].qty_step)
                total += filled.exposure(balance) - p.exposure(balance)
        return total < cap - noise

    if fits(buys):
        return buys
    chosen, dropped = list(buys), None
    for order in sorted(buys, key=lambda o: (-(1.0 - o.price / prices[o.coin]), o.coin)):
        if fits(chosen):
            break
        chosen.remove(order)
        dropped = order
    if dropped:
        venue = venues[dropped.coin]
        low, high = 0.0, dropped.qty
        for _ in range(50):
            dropped.qty = (low + high) / 2.0
            if fits([*chosen, dropped]):
                low = dropped.qty
            else:
                high = dropped.qty
        dropped.qty = round_to(low, venue.qty_step, DOWN)
        if dropped.qty > noise and dropped.qty + noise >= venue.smallest(dropped.price):
            chosen.append(dropped)
    return sorted(chosen, key=lambda o: o.coin)


__all__ = ["STOP", "LossMemory", "Stuck", "cap_buys", "f32", "fit_sells", "unstick", "weights"]
