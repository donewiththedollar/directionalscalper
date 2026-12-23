"""The live loop: once a minute, look at candles and positions, and keep the right orders resting.

It decides with the same planner as the backtest. Without `--live` it only prints what it would do.
"""

import json
import logging
import time
from dataclasses import astuple, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .averages import (
    ENTRY_LOW,
    HOUR_RANGE,
    MINUTE_RANGE,
    RANGE,
    UNSTICK_HIGH,
    VOLUME,
    Tracker,
    hour_ranges,
)
from .exchange import MINUTE_MS, Exchange, KeyRefused, Resting, Trade, Wanted, difference
from .fit import fits, lowest_balance, next_slots
from .orders import Averages, Extremes, Position, Venue
from .plan import CoinView, View, plan
from .risk import LossMemory
from .settings import Settings

log = logging.getLogger("directionalscalper")

HISTORY = 54_000  # minutes of candles a coin needs before it may trade, as in the backtest
SPARE = 5
GOOD_BALANCE = 1000.0  # USDT
GOOD_LIST = 10  # coins, for the bigger size
KEEP = 3 * 60  # minutes of candles kept in memory while running
LATE = 3.0  # seconds to wait before asking again for a minute that is not there yet


@dataclass(slots=True)
class CoinState:
    symbol: str
    venue: Venue
    tracker: Tracker
    candles: np.ndarray  # open time, high, low, close, volume
    values: np.ndarray | None = None  # averages at the last close
    direction: float | None = None


@dataclass(slots=True)
class Trades:
    """What the orders of one coin depend on besides the position itself."""

    last_fill_ms: int = 0
    last_buy_ms: int | None = None
    extremes: Extremes = field(default_factory=Extremes)
    seen_ms: int = 0  # open time of the last minute already in `extremes`


class Memory:
    """What must survive a restart: realised losses, entry prices, last fills, price extremes."""

    def __init__(self, path: Path, span: float, now_ms: int) -> None:
        self.path = path
        self.losses = LossMemory(span, now_ms)
        self.seen_ms = now_ms
        self.seen_ids: list[str] = []
        self.coins: dict[str, Trades] = {}
        self.entries: dict[str, float] = {}
        self.slots = 0  # coins to hold at once
        if path.exists():
            saved = json.loads(path.read_text())
            self.losses.owed, self.losses.minute = saved["owed"], saved["minute"]
            self.seen_ms, self.seen_ids = saved["seen_ms"], saved["seen_ids"]
            self.entries, self.slots = saved["entries"], saved["slots"]
            for symbol, (fill, buy, extremes, seen) in saved["coins"].items():
                self.coins[symbol] = Trades(fill, buy, Extremes(*extremes), seen)

    def save(self) -> None:
        state = {
            "owed": self.losses.owed,
            "minute": self.losses.minute,
            "seen_ms": self.seen_ms,
            "seen_ids": self.seen_ids,
            "entries": self.entries,
            "slots": self.slots,
            "coins": {symbol: astuple(coin) for symbol, coin in self.coins.items()},
        }
        part = self.path.with_suffix(".part")
        part.write_text(json.dumps(state))
        part.replace(self.path)

    def book(self, trades: list[Trade]) -> None:
        """Take in new trades. `entries` holds the average entry prices before them."""
        for trade in trades:
            if trade.trade_id in self.seen_ids:
                continue
            net, coin = 0.0, self.coins.setdefault(trade.symbol, Trades())
            coin.last_fill_ms = trade.time_ms
            # Extremes count from the minute after the fill.
            coin.extremes, coin.seen_ms = Extremes(), trade.time_ms // MINUTE_MS * MINUTE_MS
            if trade.qty > 0.0:
                coin.last_buy_ms = trade.time_ms
            elif trade.symbol in self.entries:
                net = (trade.price - self.entries[trade.symbol]) * -trade.qty
            self.losses.book(trade.time_ms, net - trade.fee)
            self.seen_ids.append(trade.trade_id)
            self.seen_ms = max(self.seen_ms, trade.time_ms)
        self.seen_ids = self.seen_ids[-500:]


class NotStarted(Exception):
    """Something the user has to change first, in plain words."""


class Bot:
    def __init__(
        self,
        settings: Settings,
        symbols: list[str],
        exchange: Exchange,
        memory: Memory,
        maker_fee: float,
        paper_balance: float | None = None,
    ) -> None:
        self.settings, self.exchange, self.memory = settings, exchange, memory
        self.maker_fee, self.paper_balance = maker_fee, paper_balance
        self.symbols = symbols
        self.coins: dict[str, CoinState] = {}
        self.waiting: set[str] = set()  # coins with a resting first buy
        self.missing: set[str] = set()  # coins whose history could not be loaded yet
        self.most_ready = 0

    @property
    def dry(self) -> bool:
        return self.paper_balance is not None

    def check(self) -> None:
        """Say how this account will be traded, or why it cannot be."""
        name, s = self.exchange.name, self.settings
        if not self.dry and (refusal := self.exchange.refusal()):
            raise NotStarted(refusal)
        venues, prices = self.exchange.venues(self.symbols), self.exchange.prices()
        for symbol in self.symbols:
            if symbol not in venues or symbol not in prices:
                log.warning("%s is not trading on %s, skipped", symbol, name)
        least = {c: v.smallest(prices[c]) * prices[c] for c, v in venues.items() if c in prices}
        if not least:
            raise NotStarted(f"None of the coins in the config is trading on {name}.")
        balance, held = self.paper_balance, False
        if balance is None:
            problems = self.exchange.problems(list(least))
            if problems:
                raise NotStarted(" ".join(problems))
            balance, held = self.exchange.balance(), bool(self.exchange.positions())
        values = list(least.values())
        count = next_slots(s, balance, values, s.slots, self.memory.slots)
        budget = s.full_budget(s.total_exposure / max(count, 1))
        log.info("Rebound on %s, balance %.2f USDT, up to %d coins at once", name, balance, count)
        for symbol, value in least.items():
            if not fits(s, budget, balance, value):
                log.info("%s skipped: its smallest order, %.2f USDT, is too big", symbol, value)
        self._advise(balance, len(least))
        if count == 0:
            text = (
                f"{balance:,.2f} USDT is too little for every coin in the config. "
                f"The first one fits from about {lowest_balance(s, values) * 1.05:,.0f} USDT."
            )
            if not held:
                raise NotStarted(text)
            log.warning("%s Positions are still managed, but no new ones are opened.", text)

    def _advise(self, balance: float, coins: int) -> None:
        """Say what went wrong in the backtest with accounts and lists like this. Never blocks."""
        if balance < GOOD_BALANCE:
            log.warning(
                "We recommend at least 1,000 USDT. Starting with 100 or 250 USDT lost money on the "
                "second coin list in the backtest, on both sizes. Starting anyway."
            )
        if self.settings.total_exposure > 1.0 and coins < GOOD_LIST:
            log.warning(
                "We recommend at least 10 coins on medium, and this list has %d. With 5 coins, one "
                "of six backtests was wiped out and another lost 91%%. Starting anyway.",
                coins,
            )

    def warm_up(self, now_ms: int) -> None:
        """Load enough history for every average. Takes a few minutes for 36 coins."""
        self._load(self.symbols, now_ms // MINUTE_MS * MINUTE_MS)

    def _load(self, symbols: list[str], until: int) -> None:
        venues = self.exchange.venues(symbols)
        for symbol in symbols:
            if symbol not in venues:
                continue
            try:
                # A few minutes extra, because the newest one can come late.
                since = until - (HISTORY + SPARE) * MINUTE_MS
                candles = self.exchange.candles(symbol, since, until)
            except Exception as error:  # noqa: BLE001
                log.error("%s could not be loaded, trying again within the hour: %s", symbol, error)
                self.missing.add(symbol)
                continue
            if len(candles) < HISTORY or not contiguous(candles):
                have = len(candles) / 1440
                log.warning("%s has %.1f days of history, needs %.1f", symbol, have, HISTORY / 1440)
                self.missing.add(symbol)
                continue
            self.missing.discard(symbol)
            self.coins[symbol] = start(symbol, venues[symbol], candles, self.settings)
            log.info("%s ready", symbol)

    def step(self, now_ms: int) -> list[Wanted]:
        """One decision. Returns the orders that should be resting."""
        until = now_ms // MINUTE_MS * MINUTE_MS
        if self.missing and until // MINUTE_MS % 30 == 0:
            self._load(sorted(self.missing), until)
        late = [c for c in self.coins.values() if not self._update(c, until)]
        if late:  # BloFin can deliver the last minute half a minute late
            time.sleep(LATE)
            late = [c for c in late if not self._update(c, until)]
        # One minute behind is good enough. Dropping the coin would cancel its orders for nothing.
        behind = {c.symbol for c in late if c.candles[-1, 0] < until - 2 * MINUTE_MS}
        fresh = set(self.coins) - behind
        longs, balance, resting = {}, self.paper_balance, []
        if not self.dry:
            resting = self.exchange.resting()
            self.waiting = {order.symbol for order in resting if order.qty > 0}
            # Look a minute further back than the last trade, in case an older one showed up late.
            trades = self.exchange.trades(self.memory.seen_ms - MINUTE_MS)
            self.memory.book([t for t in trades if t.symbol in self.symbols])
            longs, balance = self.exchange.positions(), self.exchange.balance()
            self.memory.entries = {symbol: p.price for symbol, p in longs.items()}
        self.memory.losses.advance(until)
        names = list(self.coins)
        count = self._slots(balance, fresh)
        settings = replace(self.settings, slots=max(count, 1))
        orders = plan(settings, self._view(longs, balance, fresh, until, settings))
        unseen = [s for s in longs if s in self.symbols and s not in self.coins]
        if unseen:  # the plan cannot count these, so buying more could break the size cap
            log.error("holding %s without price history: no buys until it loads", unseen)
            orders = [order for order in orders if order.qty < 0.0]
        wanted = [self.exchange.wanted(order, names[order.coin]) for order in orders]
        if self.dry:
            self.waiting = {names[order.coin] for order in orders if order.qty > 0}
        else:
            self._sync(wanted, resting)
            self.memory.save()
        return wanted

    def _update(self, coin: CoinState, until: int) -> bool:
        """Take in the minutes completed since last time. False when the last one is missing."""
        since = int(coin.candles[-1, 0]) + MINUTE_MS
        if since < until:
            try:
                new = self.exchange.candles(coin.symbol, since, until)
            except Exception as error:  # noqa: BLE001
                log.error("no new candles for %s: %s", coin.symbol, error)
                return False
            if len(new) and int(new[0, 0]) == since and contiguous(new):
                advance(coin, new)
        return int(coin.candles[-1, 0]) + MINUTE_MS == until

    def _slots(self, balance: float, fresh: set[str]) -> int:
        """How many coins to hold at once with this balance."""
        self.most_ready = max(self.most_ready, len(fresh))
        prices = {s: float(c.candles[-1, 3]) for s, c in self.coins.items()}
        least = [c.venue.smallest(prices[s]) * prices[s] for s, c in self.coins.items()]
        most = min(self.settings.slots, self.most_ready)
        count = next_slots(self.settings, balance, least, most, self.memory.slots)
        if count != self.memory.slots:
            log.info("up to %d coins at once with %.2f USDT", count, balance)
        self.memory.slots = count
        return count

    def _view(
        self,
        longs: dict[str, Position],
        balance: float,
        fresh: set[str],
        until: int,
        settings: Settings,
    ) -> View:
        share = settings.total_exposure / settings.slots
        views = []
        for symbol, coin in self.coins.items():
            trades = self.memory.coins.setdefault(symbol, Trades())
            position = longs.get(symbol, Position())
            if position.size:
                track_extremes(trades, coin.candles)
            v = coin.values
            views.append(
                CoinView(
                    name=symbol,
                    venue=coin.venue,
                    price=float(coin.candles[-1, 3]),
                    ready=symbol in fresh,
                    share=share,
                    averages=Averages(
                        v[ENTRY_LOW], v[UNSTICK_HIGH], v[MINUTE_RANGE], v[HOUR_RANGE]
                    ),
                    volume=v[VOLUME],
                    range=v[RANGE],
                    direction=coin.direction,
                    position=position,
                    extremes=trades.extremes,
                    last_buy_ms=trades.last_buy_ms,
                    waiting=symbol in self.waiting and not position.size,
                )
            )
        now = until - MINUTE_MS  # the backtest stamps a decision with its candle's open time
        return View(now, balance, self.memory.losses.owed, self.maker_fee, views, round_up=True)

    def _sync(self, wanted: list[Wanted], resting: list[Resting]) -> None:
        cancel, send = difference(wanted, resting)
        for order in cancel:
            self._try("cancel", self.exchange.cancel, order)
        try:
            for request in send:
                self._try("send", self.exchange.send, request)
        except KeyRefused as error:  # every other order would be refused too
            log.error("%s", error)

    def _try(self, what: str, call: Any, value: Any) -> None:
        """One refused order must not stop the others. The next minute tries again."""
        try:
            call(value)
            log.info("%s %s", what, value)
        except KeyRefused:
            raise
        except Exception as error:  # noqa: BLE001
            log.error("could not %s %s: %s", what, value, error)


def contiguous(candles: np.ndarray) -> bool:
    return bool((np.diff(candles[:, 0]) == MINUTE_MS).all())


def _hours(candles: np.ndarray) -> np.ndarray:
    of_day = int(candles[0, 0]) // MINUTE_MS % 1440
    ranges = hour_ranges(candles[:, 1].copy(), candles[:, 2].copy(), of_day)
    if of_day % 60:
        ranges[: 61 - of_day % 60] = np.nan  # the first hour is not complete
    return ranges


def start(symbol: str, venue: Venue, candles: np.ndarray, settings: Settings) -> CoinState:
    tracker = Tracker(settings)
    hours = _hours(candles)
    coin = CoinState(symbol, venue, tracker, candles)
    coin.values = tracker.start(candles[:, 1:], hours[~np.isnan(hours)])
    direction = tracker.direction(candles[:, 3])[-1]
    coin.direction = None if np.isnan(direction) else float(direction)
    return coin


def advance(coin: CoinState, new: np.ndarray) -> None:
    joined = np.concatenate([coin.candles[-KEEP:], new])
    hours = _hours(joined)[-len(new) :]
    of_day = int(new[0, 0]) // MINUTE_MS % 1440
    coin.values = coin.tracker.minutes(new[:, 1:], of_day, hours)[-1]
    direction = coin.tracker.direction(new[:, 3])[-1]
    coin.direction = None if np.isnan(direction) else float(direction)
    coin.candles = joined


def track_extremes(trades: Trades, candles: np.ndarray) -> None:
    """Take in the minutes completed since last time."""
    for row in candles[candles[:, 0] > trades.seen_ms]:
        trades.extremes.update(float(row[1]), float(row[2]), float(row[3]))
    trades.seen_ms = max(trades.seen_ms, int(candles[-1, 0]))


def run(bot: Bot) -> None:
    """Forever: a few seconds after each minute closes, decide."""
    bot.check()
    bot.warm_up(int(time.time() * 1000))
    while True:
        time.sleep(62.0 - time.time() % 60.0)
        try:
            wanted = bot.step(int(time.time() * 1000))
        except Exception:  # a network error must not kill the loop, orders keep resting
            log.exception("this minute was skipped")
            continue
        if bot.dry:
            for request in wanted:
                log.info("would rest: %s", request)
