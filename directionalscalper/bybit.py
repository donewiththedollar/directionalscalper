"""Bybit USDT perpetuals.

Bybit names sides "Buy" and "Sell", never "long" and "short". A long position is `side: "Buy"`,
and an empty one is `side: ""`. In hedge mode `positionIdx` 1 is the long position and 2 the
short one, so closing a long is a "Sell" order with `positionIdx` 1. In one-way mode it is 0.
"""

import time
from decimal import Decimal
from typing import Any

from .exchange import MINUTE_MS, Exchange, Resting, Trade, Wanted, now_ms, plain
from .orders import Position, Venue

PREFIX = "ds-"
BROKER_ID = "Nu000450"  # this project's broker code. ccxt sends it as the Referer of every POST
LINEAR = {"category": "linear"}


def ours(name: str) -> str:
    """BTCUSDT is BTC-USDT here."""
    return f"{name[:-4]}-USDT" if name.endswith("USDT") else name


def theirs(symbol: str) -> str:
    return symbol.replace("-", "")


class Bybit(Exchange):
    """Thin wrapper over ccxt's raw v5 calls. Without a key only public data works."""

    name = "Bybit"
    candles_per_page = 1000

    def __init__(self, key: str = "", secret: str = "", demo: bool = False) -> None:
        import ccxt

        super().__init__()
        self.api = ccxt.bybit({"apiKey": key, "secret": secret, "enableRateLimit": True})
        self.api.options["brokerId"] = BROKER_ID
        self.api.set_sandbox_mode(demo)
        self.hedged: dict[str, bool] = {}

    def _pages(self, call: Any, params: dict[str, Any]) -> list[dict[str, Any]]:
        rows, cursor = [], ""
        while True:
            page = self._read(call, {**params, **({"cursor": cursor} if cursor else {})})
            result = page["result"]
            rows += result["list"]
            cursor = result.get("nextPageCursor", "")
            if not cursor or not result["list"]:
                return rows

    def venues(self, symbols: list[str]) -> dict[str, Venue]:
        listed = {}
        params = {**LINEAR, "limit": 1000}
        for row in self._pages(self.api.public_get_v5_market_instruments_info, params):
            symbol = ours(row["symbol"])
            if symbol not in symbols or row["status"] != "Trading":
                continue
            tick, lot = row["priceFilter"]["tickSize"], row["lotSizeFilter"]
            self.steps[symbol] = Decimal(tick), Decimal(lot["qtyStep"])
            listed[symbol] = Venue(
                float(tick),
                float(lot["qtyStep"]),
                float(lot["minOrderQty"]),
                float(lot["minNotionalValue"]),
            )
        return listed

    def prices(self) -> dict[str, float]:
        rows = self._read(self.api.public_get_v5_market_tickers, LINEAR)["result"]["list"]
        return {ours(row["symbol"]): float(row["lastPrice"]) for row in rows}

    def _candle_page(self, symbol: str, since_ms: int, end_ms: int) -> list[list[float]]:
        params = {
            **LINEAR,
            "symbol": theirs(symbol),
            "interval": "1",
            "start": since_ms,
            "end": end_ms - MINUTE_MS,
            "limit": self.candles_per_page,
        }
        rows = self._read(self.api.public_get_v5_market_kline, params)["result"]["list"]
        return [[float(r[i]) for i in (0, 2, 3, 4, 5)] for r in rows]

    def problems(self, symbols: list[str]) -> list[str]:
        found = []
        mode = self._read(self.api.private_get_v5_account_info, {})["result"]["marginMode"]
        if mode != "REGULAR_MARGIN":
            found.append(f"The bot needs cross margin, and this Bybit account uses {mode}.")
        self.positions()
        found += [
            f"{symbol} has a short position in one-way mode. Close it, or take the coin out."
            for symbol in sorted(self.shorted & set(symbols))
        ]
        return found

    def _longs(self, rows: list[dict[str, Any]]) -> dict[str, Position]:
        longs = {}
        for row in rows:
            symbol, side, index = ours(row["symbol"]), row["side"], int(row["positionIdx"])
            if index not in (0, 1, 2):
                raise ValueError(f"{symbol}: unknown positionIdx {index}")
            self.hedged[symbol] = index != 0
            size = float(row["size"] or 0.0)
            if size == 0.0:
                continue
            if side not in ("Buy", "Sell"):
                raise ValueError(f"{symbol}: open position with unknown side {side!r}")
            if index and (index == 1) != (side == "Buy"):
                raise ValueError(f"{symbol}: side {side} does not fit positionIdx {index}")
            if side == "Buy":
                longs[symbol] = Position(size, float(row["avgPrice"]))
            elif index == 0:
                self.shorted.add(symbol)
        return longs

    def positions(self) -> dict[str, Position]:
        self.shorted = set()
        params = {**LINEAR, "settleCoin": "USDT", "limit": 200}
        return self._longs(self._pages(self.api.private_get_v5_position_list, params))

    def _hedge(self, symbol: str) -> bool:
        """Position mode of one symbol. Empty positions are not in the list of all positions."""
        if symbol not in self.hedged:
            params = {**LINEAR, "symbol": theirs(symbol)}
            self._longs(self._read(self.api.private_get_v5_position_list, params)["result"]["list"])
        return self.hedged[symbol]

    def balance(self) -> float:
        params = {"accountType": "UNIFIED", "coin": "USDT"}
        accounts = self._read(self.api.private_get_v5_account_wallet_balance, params)
        return float(accounts["result"]["list"][0]["coin"][0]["walletBalance"])

    def resting(self) -> list[Resting]:
        params = {**LINEAR, "settleCoin": "USDT", "limit": 50}
        found = []
        for r in self._pages(self.api.private_get_v5_order_realtime, params):
            if not r["orderLinkId"].startswith(PREFIX):
                continue
            left = Decimal(r["leavesQty"])
            qty = left if r["side"] == "Buy" else -left
            reduces = r["side"] == "Sell" and str(r["reduceOnly"]).lower() == "true"
            price = Decimal(r["price"])
            found.append(Resting(r["orderId"], ours(r["symbol"]), qty, price, reduces))
        return found

    def trades(self, since_ms: int) -> list[Trade]:
        """Bybit answers at most seven days at once."""
        found, week, now = {}, 7 * 86_400_000, now_ms()
        for start in range(since_ms, now, week):
            params = {
                **LINEAR,
                "execType": "Trade",
                "startTime": start,
                "endTime": min(start + week, now),
                "limit": 100,
            }
            for r in self._pages(self.api.private_get_v5_execution_list, params):
                qty = float(r["execQty"]) * (1.0 if r["side"] == "Buy" else -1.0)
                price, fee = float(r["execPrice"]), float(r["execFee"])
                when = int(r["execTime"])
                found[r["execId"]] = Trade(r["execId"], ours(r["symbol"]), when, qty, price, fee)
        return sorted(found.values(), key=lambda t: t.time_ms)

    def send(self, want: Wanted) -> None:
        self._refuse_short(want.symbol)
        request = {
            **LINEAR,
            "symbol": theirs(want.symbol),
            "side": "Buy" if want.qty > 0 else "Sell",
            "orderType": "Limit",
            "timeInForce": "PostOnly",
            "qty": plain(abs(want.qty)),
            "price": plain(want.price),
            "positionIdx": 1 if self._hedge(want.symbol) else 0,
            "reduceOnly": want.qty < 0,
            "orderLinkId": f"{PREFIX}{time.time_ns()}",
        }
        self.api.private_post_v5_order_create(request)

    def cancel(self, order: Resting) -> None:
        request = {**LINEAR, "symbol": theirs(order.symbol), "orderId": order.order_id}
        self.api.private_post_v5_order_cancel(request)
