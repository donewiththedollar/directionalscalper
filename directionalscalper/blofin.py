"""BloFin USDT perpetuals.

BloFin counts in contracts: one contract is `contractValue` coins, and `size`, `minSize` and
`lotSize` are numbers of contracts. `_Contract` is the only place that converts. In one-way mode
every order has `positionSide: "net"` and a short is a negative size; in long/short mode the long
side is its own position, `positionSide: "long"`.
"""

import re
import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .exchange import CheckFailed, Exchange, KeyRefused, Resting, Trade, Wanted, now_ms, plain
from .orders import Position, Venue

PREFIX = "dscalper"  # BloFin allows only letters and digits in an order id
# The code of BloFin's CCXT application, the one ccxt itself uses. A key made for an application
# only takes orders with that application's code, and users of this bot make their key for CCXT.
BROKER_ID = "ec6dd3a7dd982d0b"
# 152011: an API Transaction key, which takes no code. 152013: a key made for another application.
WRONG_KEY = ("152011", "152013")
RIGHT_KEY = (
    "Create a new key on BloFin: choose 'Connect to Third-Party Applications', not 'API "
    "Transaction', and pick CCXT. Do not pick Quantum Void Labs, those keys only work on "
    "voidx.trade. Then start the bot again with that key."
)
REFERRAL_CODE = "quantumvoidlabs"  # live trading needs an account opened with this code
REFERRAL_LINK = f"https://partner.blofin.com/d/{REFERRAL_CODE}"
PAGE = 100
REQUEST_GAP_MS = 130  # the limit is 500 requests a minute
TRADE_GAP = 0.35  # seconds; the limit is 30 orders and cancels in ten seconds


@dataclass(frozen=True, slots=True)
class _Contract:
    value: Decimal  # coins in one contract
    lot: Decimal  # contracts
    least: Decimal  # contracts

    def coins(self, contracts: str) -> Decimal:
        return Decimal(contracts) * self.value

    def contracts(self, coins: Decimal) -> Decimal:
        size = coins / self.value
        if size % self.lot or size < self.least:
            raise ValueError(f"{coins} coins are not a valid number of contracts")
        return size


@dataclass(frozen=True, slots=True)
class KeyFacts:
    """What BloFin says about a key, without the uid or anybody's referral code."""

    third_party: bool
    sub_account: bool | None  # None: BloFin did not say
    referral: str  # "ours", "empty" or "other"


def _facts(reply: dict[str, Any]) -> KeyFacts:
    row = reply.get("data")
    if isinstance(row, list) and len(row) == 1:  # one object in BloFin's docs, a list in its tests
        row = row[0]
    if not isinstance(row, dict) or "referralCode" not in row:
        raise CheckFailed("BloFin's answer has no referral code field")
    kind = str(row.get("type"))
    if kind not in ("1", "2"):
        raise CheckFailed("BloFin's answer has an unknown key type")
    code = str(row["referralCode"] or "").strip().casefold()
    referral = {"": "empty", REFERRAL_CODE: "ours"}.get(code, "other")
    parent = row.get("parentUid")
    sub_account = None if parent in (None, "") else str(parent) != "0"
    return KeyFacts(kind == "2", sub_account, referral)


class Blofin(Exchange):
    """Thin wrapper over ccxt's raw calls. Without a key only public data works."""

    name = "BloFin"
    candles_per_page = 1440

    def __init__(
        self, key: str = "", secret: str = "", passphrase: str = "", demo: bool = False
    ) -> None:
        import ccxt

        super().__init__()
        self.api = ccxt.blofin(
            {
                "apiKey": key,
                "secret": secret,
                "password": passphrase,
                "enableRateLimit": True,
                "rateLimit": REQUEST_GAP_MS,
            }
        )
        self.api.set_sandbox_mode(demo)
        self.demo = demo
        self.contracts: dict[str, _Contract] = {}
        self.hedged: bool | None = None
        self.next_trade = 0.0

    def _data(self, call: Any, params: dict[str, Any]) -> Any:
        return self._read(call, params)["data"]

    def key_facts(self) -> KeyFacts:
        """Reads only. Raises CheckFailed when BloFin gives no usable answer after three tries."""
        try:
            return self._read(lambda _: _facts(self.api.private_get_user_query_apikey({})), {})
        except CheckFailed:
            raise
        except Exception as error:
            # The error text can hold BloFin's whole answer, so only its number is passed on.
            code = re.search(r'"code"\s*:\s*"?(\d+)', str(error))
            text = type(error).__name__ + (f", BloFin code {code[1]}" if code else "")
            raise CheckFailed(text) from None

    def refusal(self) -> str | None:
        if self.demo:  # demo trading stays open to every account on purpose
            return None
        try:
            facts = self.key_facts()
        except CheckFailed as error:
            return (
                f"The check of your BloFin account could not be completed ({error}). This says "
                "nothing about the account itself. Nothing was traded. Please try again."
            )
        found = []
        if facts.referral != "ours":
            found.append(
                "This bot needs a BloFin account opened with the project's link, and BloFin does "
                f"not show that for this one. The link: {REFERRAL_LINK}"
            )
        if not facts.third_party:
            found.append(f"BloFin refuses orders from an API Transaction key here. {RIGHT_KEY}")
        return " ".join([*found, "Nothing was traded."]) if found else None

    def _pages(self, call: Any, params: dict[str, Any], key: str) -> list[dict[str, Any]]:
        """Newest first. `after` asks for rows older than an id."""
        rows: dict[str, dict[str, Any]] = {}
        after: dict[str, str] = {}
        while True:
            page = self._data(call, {**params, **after, "limit": PAGE}) or []
            fresh = [row for row in page if row[key] not in rows]
            rows |= {row[key]: row for row in fresh}
            if len(page) < PAGE or not fresh:
                return list(rows.values())
            after = {"after": page[-1][key]}

    def venues(self, symbols: list[str]) -> dict[str, Venue]:
        listed = {}
        for row in self._data(self.api.public_get_market_instruments, {"instType": "SWAP"}):
            symbol = row["instId"]
            linear = row["contractType"] == "linear" and row["settleCurrency"] == "USDT"
            if symbol not in symbols or row["state"] != "live" or not linear:
                continue
            c = _Contract(*(Decimal(row[k]) for k in ("contractValue", "lotSize", "minSize")))
            tick, step = Decimal(row["tickSize"]), c.lot * c.value
            self.contracts[symbol] = c
            self.steps[symbol] = tick, step
            listed[symbol] = Venue(float(tick), float(step), float(c.least * c.value), 0.0)
        return listed

    def prices(self) -> dict[str, float]:
        rows = self._data(self.api.public_get_market_tickers, {})
        return {row["instId"]: float(row["last"]) for row in rows if row["last"]}

    def _candle_page(self, symbol: str, since_ms: int, end_ms: int) -> list[list[float]]:
        # BloFin marks a finished minute as confirmed up to half a minute late, but its numbers
        # no longer change once the minute is over.
        wanted = min((end_ms - since_ms) // 60_000, self.candles_per_page)
        params = {"instId": symbol, "bar": "1m", "after": end_ms, "limit": wanted}
        rows = self._data(self.api.public_get_market_candles, params)
        return [[float(r[i]) for i in (0, 2, 3, 4, 6)] for r in rows]

    def problems(self, symbols: list[str]) -> list[str]:
        found = []
        if self._data(self.api.private_get_account_margin_mode, {})["marginMode"] != "cross":
            found.append("The account is set to isolated margin for every coin.")
        rows = self._data(self.api.private_get_account_positions, {}) or []
        isolated = {r["instId"] for r in rows if r["marginMode"] != "cross"} & set(symbols)
        found += [f"{symbol} is set to isolated margin." for symbol in sorted(isolated)]
        if found:
            found.append("The bot needs cross margin. Change it on BloFin and start again.")
        self.positions()
        found += [
            f"{symbol} has a short position in one-way mode. Close it, or take the coin out."
            for symbol in sorted(self.shorted & set(symbols))
        ]
        return found

    def _mode(self) -> bool:
        mode = self._data(self.api.private_get_account_position_mode, {})["positionMode"]
        if mode not in ("net_mode", "long_short_mode"):
            raise ValueError(f"unknown position mode {mode!r}")
        return mode == "long_short_mode"

    def positions(self) -> dict[str, Position]:
        self.hedged = self._mode()
        longs = {}
        self.shorted = set()
        for row in self._data(self.api.private_get_account_positions, {}) or []:
            symbol, side, size = row["instId"], row["positionSide"], Decimal(row["positions"])
            if side not in ("net", "long", "short"):
                raise ValueError(f"{symbol}: open position with unknown side {side!r}")
            if symbol not in self.contracts or not size or side == "short":
                continue
            if size < 0:
                self.shorted.add(symbol)
                continue
            coins = self.contracts[symbol].coins(row["positions"])
            longs[symbol] = Position(float(coins), float(row["averagePrice"]))
        return longs

    def balance(self) -> float:
        params = {"productType": "USDT-FUTURES"}
        details = self._data(self.api.private_get_account_balance, params)["details"]
        return sum(float(row["balance"]) for row in details if row["currency"] == "USDT")

    def resting(self) -> list[Resting]:
        found = []
        for r in self._pages(self.api.private_get_trade_orders_pending, {}, "orderId"):
            if not (r["clientOrderId"] or "").startswith(PREFIX):
                continue
            if r["instId"] not in self.contracts:
                continue
            left = Decimal(r["size"]) - Decimal(r["filledSize"] or "0")
            sell = r["side"] == "sell"
            qty = self.contracts[r["instId"]].coins(str(-left if sell else left))
            reduces = sell and (r["reduceOnly"] == "true" or r["positionSide"] == "long")
            found.append(Resting(r["orderId"], r["instId"], qty, Decimal(r["price"]), reduces))
        return found

    def trades(self, since_ms: int) -> list[Trade]:
        params = {"begin": since_ms, "end": now_ms()}
        found = []
        for r in self._pages(self.api.private_get_trade_fills_history, params, "tradeId"):
            when = int(r["ts"])
            if when < since_ms or r["instId"] not in self.contracts:
                continue
            if r["positionSide"] == "short":
                continue
            coins = float(self.contracts[r["instId"]].coins(r["fillSize"]))
            qty = coins if r["side"] == "buy" else -coins
            price, fee = float(r["fillPrice"]), float(r["fee"] or 0.0)
            found.append(Trade(r["tradeId"], r["instId"], when, qty, price, fee))
        return sorted(found, key=lambda t: (t.time_ms, int(t.trade_id)))

    def _trade(self, call: Any, params: dict[str, Any]) -> Any:
        time.sleep(max(self.next_trade - time.monotonic(), 0.0))
        self.next_trade = time.monotonic() + TRADE_GAP
        return call(params)

    def send(self, want: Wanted) -> None:
        self._refuse_short(want.symbol)
        if self.hedged is None:
            self.hedged = self._mode()
        size = self.contracts[want.symbol].contracts(abs(want.qty))
        request = {
            "instId": want.symbol,
            "marginMode": "cross",
            "positionSide": "long" if self.hedged else "net",
            "side": "buy" if want.qty > 0 else "sell",
            "orderType": "post_only",
            "price": plain(want.price),
            "size": plain(size),
            "reduceOnly": "true" if want.qty < 0 else "false",
            "clientOrderId": f"{PREFIX}{time.time_ns()}",
        }
        # BloFin's own client leaves the code out in demo trading. Whether demo would accept it
        # is not known.
        if not self.demo:
            request["brokerId"] = BROKER_ID
        try:
            reply = self._trade(self.api.private_post_trade_order, request)
            # A refusal can also sit inside a reply that is marked as successful.
            rows = reply.get("data") or []
            rows = rows if isinstance(rows, list) else [rows]
            if any(row.get("code") not in (None, "", "0") for row in rows):
                raise ValueError(f"BloFin refused the order: {reply}")
        except Exception as error:
            for code in WRONG_KEY:
                if f"'{code}'" in str(error) or f'"{code}"' in str(error):
                    text = f"BloFin refuses orders from this API key ({code}). {RIGHT_KEY}"
                    raise KeyRefused(text) from error
            raise

    def cancel(self, order: Resting) -> None:
        request = {"instId": order.symbol, "orderId": order.order_id}
        self._trade(self.api.private_post_trade_cancel_order, request)
