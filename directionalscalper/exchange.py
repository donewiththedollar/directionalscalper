"""What the bot needs from an exchange, in the bot's own terms.

Symbols look like BTC-USDT. Amounts are always in coins, positive to buy and negative to sell.
Each exchange has its own file that translates to and from its own words and units.
"""

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import numpy as np

from .orders import Order, Position, Venue

MINUTE_MS = 60_000


@dataclass(frozen=True, slots=True)
class Wanted:
    """An order that should rest on the exchange. Sells only ever reduce the position."""

    symbol: str
    qty: Decimal
    price: Decimal

    def __str__(self) -> str:
        side = "buy" if self.qty > 0 else "sell"
        return f"{side} {plain(abs(self.qty))} {self.symbol} at {plain(self.price)}"


@dataclass(frozen=True, slots=True)
class Resting:
    """An order of ours that is open on the exchange. `qty` is what is still unfilled."""

    order_id: str
    symbol: str
    qty: Decimal
    price: Decimal
    reduces: bool  # can only close a long position


@dataclass(frozen=True, slots=True)
class Trade:
    trade_id: str
    symbol: str
    time_ms: int
    qty: float
    price: float
    fee: float  # positive when paid


def now_ms() -> int:
    return int(time.time() * 1000)


def plain(value: Decimal) -> str:
    """Decimal text without an exponent or trailing zeros."""
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def on_step(value: float, step: Decimal) -> Decimal:
    return (Decimal(repr(value)) / step).to_integral_value() * step


def difference(wanted: list[Wanted], resting: list[Resting]) -> tuple[list[Resting], list[Wanted]]:
    """(orders to cancel, orders to send). An order that is already right keeps its place."""
    left, send = list(resting), []
    for want in wanted:
        for have in left:
            same = (have.symbol, have.qty, have.price) == (want.symbol, want.qty, want.price)
            if same and have.reduces == (want.qty < 0):
                left.remove(have)
                break
        else:
            send.append(want)
    return left, send


class KeyRefused(Exception):
    """The exchange will not take any order from this API key. The text says which key to make."""


class CheckFailed(Exception):
    """The account could not be checked. The text is safe to show: no key, uid or code in it."""


class Exchange(ABC):
    name: str
    candles_per_page: int

    def __init__(self) -> None:
        # At debug level ccxt logs the API key and whole answers. That must never happen here.
        logging.getLogger("ccxt").setLevel(logging.INFO)
        self.steps: dict[str, tuple[Decimal, Decimal]] = {}  # price step, amount step in coins
        self.shorted: set[str] = set()  # one-way mode, and someone holds a short there

    def wanted(self, order: Order, symbol: str) -> Wanted:
        tick, step = self.steps[symbol]
        return Wanted(symbol, on_step(order.qty, step), on_step(order.price, tick))

    def _read(self, call: Callable[[dict[str, Any]], Any], params: dict[str, Any]) -> Any:
        """Exchanges now and then answer a good request with a server error. Ask again."""
        for wait in (1.0, 3.0):
            try:
                return call(params)
            except Exception:  # noqa: BLE001
                time.sleep(wait)
        return call(params)

    def refusal(self) -> str | None:
        """Why this account may not trade live, asked before anything else. None when it may."""
        return None

    def _refuse_short(self, symbol: str) -> None:
        if symbol in self.shorted:
            raise ValueError(f"{symbol} has a short position in one-way mode, leaving it alone")

    def candles(self, symbol: str, since_ms: int, until_ms: int) -> np.ndarray:
        """Finished minutes from since_ms up to, not including, until_ms.

        Columns: open time, high, low, close, volume in coins.
        """
        rows: dict[int, list[float]] = {}
        end, history = until_ms, until_ms - since_ms > 60 * MINUTE_MS
        while end > since_ms:
            page = self._whole_page(symbol, since_ms, end, 3 if history else 1)
            if not page:
                break
            rows |= {int(r[0]): r for r in page}
            end = min(int(r[0]) for r in page)
        return np.array([rows[t] for t in sorted(rows)]).reshape(-1, 5)

    def _whole_page(self, symbol: str, since_ms: int, end_ms: int, tries: int) -> list[list[float]]:
        """Now and then an exchange leaves out part of old history the first time it is asked."""
        whole = min((end_ms - since_ms) // MINUTE_MS, self.candles_per_page)
        page: list[list[float]] = []
        for again in range(tries):
            if again:
                time.sleep(1.0)
            found = self._candle_page(symbol, since_ms, end_ms)
            page = max(page, [r for r in found if since_ms <= r[0] < end_ms], key=len)
            if len(page) == whole and max(r[0] for r in page) == end_ms - MINUTE_MS:
                break
        return page

    @abstractmethod
    def _candle_page(self, symbol: str, since_ms: int, end_ms: int) -> list[list[float]]:
        """The newest candles before end_ms, as many as one request gives."""

    @abstractmethod
    def venues(self, symbols: list[str]) -> dict[str, Venue]:
        """Steps and smallest orders of the symbols that are trading, in coins."""

    @abstractmethod
    def prices(self) -> dict[str, float]:
        """Last price of every symbol."""

    @abstractmethod
    def problems(self, symbols: list[str]) -> list[str]:
        """Account settings the bot cannot work with, in plain words."""

    @abstractmethod
    def positions(self) -> dict[str, Position]:
        """Long positions."""

    @abstractmethod
    def balance(self) -> float:
        """USDT in the account, open results not included."""

    @abstractmethod
    def resting(self) -> list[Resting]:
        """Open orders that this bot placed."""

    @abstractmethod
    def trades(self, since_ms: int) -> list[Trade]:
        """Our trades since a time, oldest first."""

    @abstractmethod
    def send(self, want: Wanted) -> None:
        """Place a post-only limit order."""

    @abstractmethod
    def cancel(self, order: Resting) -> None: ...
