"""Replays recorded minutes through the same planner the live bot uses.

Follows the backtester of Passivbot by Enarjord (public domain, Unlicense): an order decided at a
minute's close can fill from the next minute on, never in the minute it was decided. A resting
order fills only when price trades through it by `trade_through`.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field, replace

import numpy as np

from .averages import (
    DIRECTION,
    ENTRY_LOW,
    HOUR_RANGE,
    MINUTE_RANGE,
    RANGE,
    UNSTICK_HIGH,
    VOLUME,
    Tracker,
    hour_ranges,
)
from .fit import next_slots
from .orders import STOP, Averages, Extremes, Order, Position, Venue
from .plan import CoinView, View, plan
from .risk import LossMemory
from .settings import Settings
from .venue import DOWN, NEAREST, round_to

MINUTE_MS = 60_000
CHUNK = 7 * 1440
BUST = 0.05


@dataclass(frozen=True, slots=True)
class Costs:
    maker_fee: float = 0.0004
    taker_fee: float = 0.00055
    slippage: float = 0.0015
    trade_through: float = 0.0005
    dead_penalty: float = 0.01  # a delisted coin is sold this far below its last price

    def times(self, factor: float) -> "Costs":
        return Costs(*(getattr(self, name) * factor for name in self.__slots__))


@dataclass(slots=True)
class Listing:
    """One coin's minutes from `first` on, without gaps: high, low, close, volume."""

    name: str
    venue: Venue
    first: int
    candles: np.ndarray
    ready_from: int
    margin: list[list[float]] = field(default_factory=list)  # [value up to, maintenance rate]

    @property
    def last(self) -> int:
        return self.first + len(self.candles) - 1


def maintenance(value: float, tiers: list[list[float]]) -> float:
    """Margin a position needs, at the rate of its own tier for the whole position."""
    for up_to, rate in tiers:
        if value <= up_to:
            return value * rate
    return value * tiers[-1][1] if tiers else 0.0


@dataclass(slots=True)
class Fill:
    minute: int
    coin: int
    qty: float
    price: float
    kind: str
    pnl: float
    fee: float
    balance: float
    size: float
    entry: float


@dataclass(slots=True)
class _State:
    listing: Listing
    view: CoinView
    tracker: Tracker
    hours: np.ndarray
    orders: list[Order] = field(default_factory=list)
    filled: bool = False
    values: list[list[float]] | None = None
    candles: list[list[float]] = field(default_factory=list)
    mark: float = float("nan")


class Backtest:
    """Call `run()`; it yields (minute, equity) after every decided minute."""

    def __init__(
        self,
        settings: Settings,
        listings: list[Listing],
        start_ms: int,
        minutes: int,
        decide_from: int,
        balance: float,
        costs: Costs,
        adapt: bool = False,
    ) -> None:
        self.settings, self.costs = settings, costs
        self.adapt = adapt  # fit the number of coins and the first buys to the balance
        self.start_ms, self.minutes, self.decide_from = start_ms, minutes, decide_from
        self.balance = self.starting_balance = balance
        self.owed = LossMemory(settings.unstick.memory_span, start_ms)
        self.fills: list[Fill] = []
        self.orders: list[Order] = []
        self.most_ready = self.slots = 0
        self.margin_use, self.margin_minute = 0.0, 0  # highest maintenance margin over equity
        nan = float("nan")
        self.coins = []
        for item in listings:
            blank = Averages(nan, nan, nan, nan)
            view = CoinView(item.name, item.venue, nan, False, 0.0, blank, nan, nan, None)
            c = item.candles
            hours = hour_ranges(
                c[:, 0].astype(np.float64), c[:, 1].astype(np.float64), self._of_day(item.first)
            )
            if item.first == 0:
                hours[:2] = np.nan  # the reference never sees the hour that ends at minute one
            self.coins.append(_State(item, view, Tracker(settings), hours))

    def _of_day(self, minute: int) -> int:
        return (self.start_ms // MINUTE_MS + minute) % 1440

    def _open_ms(self, minute: int) -> int:
        return self.start_ms + minute * MINUTE_MS

    def equity(self) -> float:
        return self.balance + sum(
            c.view.position.size * (c.mark - c.view.position.price)
            for c in self.coins
            if c.view.position.size
        )

    @property
    def liquidated(self) -> bool:
        return self.margin_use >= 1.0

    def _check_margin(self, k: int, i: int) -> None:
        """Would the exchange close the account, with every coin at this minute's low at once?"""
        equity, needed = self.balance, 0.0
        for c in self.coins:
            size, entry = c.view.position.size, c.view.position.price
            if size:
                low = c.candles[i][1] if self._live(c, k) else c.mark
                equity += size * (low - entry)
                needed += maintenance(size * low, c.listing.margin)
        if needed:
            use = needed / equity if equity > 0.0 else float("inf")
            if use > self.margin_use:
                self.margin_use, self.margin_minute = use, k

    def run(self) -> Iterator[tuple[int, float]]:
        for begin in range(0, self.minutes - 1, CHUNK):
            end = min(begin + CHUNK, self.minutes - 1)
            for coin in self.coins:
                self._load(coin, begin, end)
            for k in range(max(begin, 1), end):
                self._check_margin(k, k - begin)
                self._fill(k, k - begin)
                self._check_margin(k, k - begin)
                if self.liquidated:
                    yield k, 0.0
                    return
                self.owed.advance(self._open_ms(k + 1))
                self._see(k, k - begin)
                if k > self.decide_from:
                    self._decide(k, k - begin)
                self._close_dead(k)
                if k > self.decide_from:
                    equity = self.equity()
                    yield k, equity
                    if self.balance <= 0.0 or equity <= self.starting_balance * BUST:
                        return

    def _load(self, c: _State, begin: int, end: int) -> None:
        """Averages for minutes [begin, end), computed ahead but only read minute by minute."""
        item = c.listing
        a, b = max(begin, item.first), min(end, item.last + 1)
        c.candles, c.values = [], None
        if a >= b:
            return
        rows = item.candles[a - item.first : b - item.first]
        out = np.full((end - begin, 7), np.nan)
        out[a - begin : b - begin, DIRECTION] = c.tracker.direction(rows[:, 2])
        ready = max(item.ready_from, self.decide_from + 1)
        if c.tracker.state is None and a <= ready < b:
            upto = ready - item.first + 1
            hours = c.hours[:upto]
            out[ready - begin, :6] = c.tracker.start(
                item.candles[max(0, upto - 200_000) : upto], hours[~np.isnan(hours)]
            )
            a = ready + 1
        if c.tracker.state is not None and a < b:
            i, j = a - item.first, b - item.first
            of_day = self._of_day(a)
            out[a - begin : b - begin, :6] = c.tracker.minutes(
                item.candles[i:j], of_day, c.hours[i:j]
            )
        full = np.full((end - begin, 4), np.nan)
        first = max(begin, item.first)
        full[first - begin : b - begin] = rows
        c.candles, c.values = full.tolist(), out.tolist()

    def _live(self, c: _State, k: int) -> bool:
        return c.listing.first <= k <= c.listing.last

    def _fill(self, k: int, i: int) -> None:
        for index, c in enumerate(self.coins):
            c.filled = False
            if not c.orders or not self._live(c, k):
                continue
            high, low, _, _ = c.candles[i]
            costs = self.costs
            hit = []
            for order in c.orders:
                if k >= c.listing.ready_from and (
                    low < order.price * (1.0 - costs.trade_through)
                    if order.qty > 0.0
                    else high > order.price * (1.0 + costs.trade_through)
                ):
                    hit.append((order, order.price, costs.maker_fee))
            hit.sort(key=lambda h: h[0].qty > 0.0)
            for order, price, fee in hit:
                if order.qty < 0.0:
                    if c.view.position.size:
                        self._book(k, index, order, price, fee, self._open_ms(k))
                else:
                    c.view.last_buy_ms = self._open_ms(k)
                    self._book(k, index, order, price, fee, self._open_ms(k))

    def _book(self, k: int, coin: int, order: Order, price: float, rate: float, now: int) -> None:
        c = self.coins[coin]
        c.filled = True
        before, qty, pnl = c.view.position, order.qty, 0.0
        step = c.listing.venue.qty_step
        if qty > 0.0:
            c.view.position = before.after_buy(qty, price, step)
        else:
            left = round_to(before.size + qty, step, NEAREST)
            if left < 0.0:
                left, qty = 0.0, -before.size
            pnl = abs(qty) * (price - before.price)
            c.view.position = replace(before, size=left) if left else Position()
        fee = -(abs(qty) * price) * rate
        self.balance += fee
        self.balance += pnl
        self.owed.book(now, pnl + fee)
        after = c.view.position
        self.fills.append(
            Fill(k, coin, qty, price, order.kind, pnl, fee, self.balance, after.size, after.price)
        )

    def _see(self, k: int, i: int) -> None:
        for c in self.coins:
            if not self._live(c, k):
                continue
            high, low, close, _ = c.candles[i]
            c.mark = close
            if c.view.position.size:
                if c.filled:
                    c.view.extremes = Extremes()
                else:
                    c.view.extremes.update(high, low, close)

    def _dies(self, c: _State, k: int) -> bool:
        return k >= c.listing.last and c.listing.last + 1440 < self.minutes

    def _decide(self, k: int, i: int) -> None:
        ready, settings = 0, self.settings
        for c in self.coins:
            v = c.view
            v.price = c.mark
            v.ready = self._live(c, k) and k >= c.listing.ready_from
            if not v.ready:
                continue
            ready += 1
            row = c.values[i]
            a = v.averages
            a.entry_low, a.unstick_high = row[ENTRY_LOW], row[UNSTICK_HIGH]
            a.minute_range, a.hour_range = row[MINUTE_RANGE], row[HOUR_RANGE]
            v.volume, v.range = row[VOLUME], row[RANGE]
            v.direction = None if row[DIRECTION] != row[DIRECTION] else row[DIRECTION]
        if ready:
            self.most_ready = max(self.most_ready, ready)
            before, self.slots = self.slots, min(settings.slots, self.most_ready)
            if self.adapt:
                views = [c.view for c in self.coins if c.view.ready]
                least = [v.venue.smallest(v.price) * v.price for v in views]
                self.slots = next_slots(settings, self.balance, least, self.slots, before)
                settings = replace(settings, slots=max(self.slots, 1))
            share = settings.total_exposure / max(self.slots, 1)
            for c in self.coins:
                if c.view.ready:
                    c.view.share = share
        for c in self.coins:
            v = c.view
            v.leaving = self._dies(c, k)
            v.waiting = not v.position.size and any(order.qty > 0.0 for order in c.orders)
            c.orders = []
        view = View(
            self._open_ms(k),
            self.balance,
            self.owed.owed,
            self.costs.maker_fee,
            [c.view for c in self.coins],
            self.adapt,
        )
        self.orders = plan(settings, view)
        for order in self.orders:
            self.coins[order.coin].orders.append(order)

    def _close_dead(self, k: int) -> None:
        for index, c in enumerate(self.coins):
            if k != c.listing.last or not self._dies(c, k) or not c.view.position.size:
                continue
            tick = c.listing.venue.price_step
            market = round_to(c.mark * (1.0 - self.costs.slippage), tick, DOWN)
            dead = (c.mark * (1.0 - self.costs.dead_penalty) / tick) // 1.0 * tick
            price = min(max(dead, tick), max(market, tick))
            order = Order(index, -c.view.position.size, price, STOP)
            self._book(k, index, order, price, self.costs.taker_fee, self._open_ms(k + 1))
            c.orders = []
