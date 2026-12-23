"""Pretend exchanges: they answer the raw calls in each exchange's own words and units.

The shapes of the answers are the ones in the exchanges' published examples. Orders fill by the
same rule as in the backtest.
"""

from decimal import Decimal

import numpy as np

from directionalscalper.exchange import MINUTE_MS
from directionalscalper.orders import NEAREST, Position, Venue, round_to

NAMES = ["A-USDT", "B-USDT", "C-USDT", "D-USDT", "E-USDT"]


class Market:
    """Orders and long positions in coins. `links` remembers whose order it is."""

    def __init__(self, candles, start_ms, costs, balance, step=0.1):
        self.data, self.start, self.costs, self.cash, self.step = (
            candles,
            start_ms,
            costs,
            balance,
            step,
        )
        self.orders, self.trades = {}, []
        self.held = {name: Position() for name in NAMES}
        self.count = 0

    def rows(self, symbol, since, before):
        """(time, high, low, close, volume), newest first."""
        a, b = max((since - self.start) // MINUTE_MS, 0), (before - self.start) // MINUTE_MS
        part = self.data[NAMES.index(symbol), a:b]
        times = self.start + np.arange(a, a + len(part)) * MINUTE_MS
        return [[str(int(t)), *map(str, map(float, r))] for t, r in zip(times, part)][::-1]

    def place(self, symbol, qty, price, link):
        assert symbol in NAMES and qty and price > 0
        self.count += 1
        key = str(1000 + self.count)
        self.orders[key] = {"symbol": symbol, "qty": qty, "price": price, "link": link}
        return key

    def play(self, minute):
        through = self.costs.trade_through
        for name in NAMES:
            high, low, _, _ = self.data[NAMES.index(name), minute]
            mine = [(k, o) for k, o in self.orders.items() if o["symbol"] == name]
            for key, o in sorted(mine, key=lambda x: (x[1]["qty"] > 0, x[1]["price"])):
                price, qty = float(o["price"]), float(o["qty"])
                if low < price * (1 - through) if qty > 0 else high > price * (1 + through):
                    del self.orders[key]
                    self._trade(name, key, qty, price, minute)

    def _trade(self, name, key, qty, price, minute):
        held = self.held[name]
        fee = abs(qty) * price * self.costs.maker_fee
        self.cash -= fee
        if qty > 0:
            self.held[name] = held.after_buy(qty, price, self.step)
        else:
            self.cash += -qty * (price - held.price)
            left = round_to(held.size + qty, self.step, NEAREST)
            self.held[name] = Position(left, held.price) if left else Position()
        self.trades.append(
            {
                "id": str(len(self.trades) + 1),
                "order": key,
                "symbol": name,
                "qty": qty,
                "price": price,
                "fee": fee,
                "time": self.start + minute * MINUTE_MS,
            }
        )


def after(rows, params, key):
    """BloFin's paging: newest first, `after` gives rows older than an id."""
    rows = sorted(rows, key=lambda r: -int(r[key]))
    if "after" in params:
        rows = [r for r in rows if int(r[key]) < int(params["after"])]
    assert int(params["limit"]) <= 100
    return {"code": "0", "msg": "success", "data": rows[: int(params["limit"])]}


class BlofinApi:
    """One contract is ten coins here, and orders go in hundredths of a contract."""

    VALUE = Decimal("10")
    venue = Venue(0.01, 0.1, 0.1, 0.0)

    def __init__(self, market, hedge):
        self.market, self.hedge, self.margin, self.sent = market, hedge, "cross", []
        self.foreign = []  # positions somebody else opened

    def ok(self, data):
        return {"code": "0", "msg": "success", "data": data}

    def public_get_market_instruments(self, _):
        row = {
            "contractValue": "10",
            "lotSize": "0.01",
            "minSize": "0.01",
            "tickSize": "0.01",
            "state": "live",
            "contractType": "linear",
            "settleCurrency": "USDT",
        }
        return self.ok([{"instId": name, **row} for name in NAMES])

    def public_get_market_tickers(self, _):
        return self.ok([{"instId": n, "last": str(self.market.data[i, 0, 2])} for i, n in PAIRS])

    def public_get_market_candles(self, params):
        assert params["bar"] == "1m"
        before, count = int(params["after"]), min(int(params["limit"]), 1440)
        rows = self.market.rows(params["instId"], before - count * MINUTE_MS, before)
        # open and volume in contracts are filled with nonsense, so using them would show
        return self.ok([[t, "-1", h, lo, c, "-1", v, "-1", "0"] for t, h, lo, c, v in rows])

    def private_get_user_query_apikey(self, _):
        return self.ok({"type": 2, "referralCode": "quantumvoidlabs", "parentUid": "0"})

    def private_get_account_margin_mode(self, _):
        return self.ok({"marginMode": self.margin})

    def private_get_account_position_mode(self, _):
        return self.ok({"positionMode": "long_short_mode" if self.hedge else "net_mode"})

    def private_get_account_positions(self, _):
        rows = [
            {
                "instType": "SWAP",
                "instId": name,
                "marginMode": "cross",
                "positionId": "644159",
                "positionSide": "long" if self.hedge else "net",
                "positions": str(Decimal(repr(p.size)) / self.VALUE),
                "averagePrice": repr(p.price),
                "leverage": "3",
            }
            for name, p in self.market.held.items()
            if p.size
        ]
        return self.ok(rows + self.foreign)

    def private_get_account_balance(self, _):
        usdt = {"currency": "USDT", "balance": repr(self.market.cash), "equity": "-1"}
        return self.ok({"ts": "1", "totalEquity": "-1", "details": [usdt]})

    def private_get_trade_orders_pending(self, params):
        rows = [
            {
                "orderId": key,
                "clientOrderId": o["link"],
                "instId": o["symbol"],
                "marginMode": "cross",
                "positionSide": "long" if self.hedge else "net",
                "side": "buy" if o["qty"] > 0 else "sell",
                "orderType": "post_only",
                "price": f"{o['price']:.18f}",
                "size": f"{abs(o['qty']) / self.VALUE:.18f}",
                "filledSize": "0.000000000000000000",
                "reduceOnly": "true" if o["qty"] < 0 and not self.hedge else "false",
                "state": "live",
            }
            for key, o in self.market.orders.items()
        ]
        return after(rows, params, "orderId")

    def private_get_trade_fills_history(self, params):
        rows = [
            {
                "instId": t["symbol"],
                "tradeId": t["id"],
                "orderId": t["order"],
                "fillPrice": repr(t["price"]),
                "fillSize": str(Decimal(repr(abs(t["qty"]))) / self.VALUE),
                "fillPnl": "0",
                "positionSide": "long" if self.hedge else "net",
                "side": "buy" if t["qty"] > 0 else "sell",
                "fee": repr(t["fee"]),
                "ts": str(t["time"]),
                "brokerId": "",
            }
            for t in self.market.trades
            if int(params["begin"]) <= t["time"] <= int(params["end"])
        ]
        return after(rows, params, "tradeId")

    def private_post_trade_order(self, r):
        self.sent.append(r)
        assert set(r) == {
            "instId",
            "marginMode",
            "positionSide",
            "side",
            "orderType",
            "price",
            "size",
            "reduceOnly",
            "clientOrderId",
            "brokerId",
        }
        assert all(isinstance(value, str) for value in r.values())
        assert r["orderType"] == "post_only" and r["marginMode"] == "cross"
        assert r["positionSide"] == ("long" if self.hedge else "net")
        assert r["reduceOnly"] == ("true" if r["side"] == "sell" else "false")
        assert r["clientOrderId"].isalnum() and len(r["clientOrderId"]) <= 32
        assert r["brokerId"].isalnum() and len(r["brokerId"]) <= 16
        size = Decimal(r["size"])
        assert size >= Decimal("0.01") and size % Decimal("0.01") == 0
        qty = size * self.VALUE * (1 if r["side"] == "buy" else -1)
        key = self.market.place(r["instId"], qty, Decimal(r["price"]), r["clientOrderId"])
        return self.ok([{"orderId": key, "clientOrderId": r["clientOrderId"], "code": "0"}])

    def private_post_trade_cancel_order(self, r):
        assert self.market.orders[r["orderId"]]["symbol"] == r["instId"]
        del self.market.orders[r["orderId"]]
        return self.ok([{"orderId": r["orderId"], "code": "0"}])


PAIRS = list(enumerate(NAMES))


class BybitApi:
    venue = Venue(0.01, 0.1, 0.1, 5.0)

    def __init__(self, market, hedge):
        self.market, self.hedge, self.margin, self.sent = market, hedge, "REGULAR_MARGIN", []
        self.foreign = []

    def ok(self, rows, params=None):
        """Bybit's paging: a cursor to the next page."""
        size = int((params or {}).get("limit", 1000))
        begin = int((params or {}).get("cursor", 0))
        more = str(begin + size) if begin + size < len(rows) else ""
        return {"result": {"list": rows[begin : begin + size], "nextPageCursor": more}}

    def public_get_v5_market_instruments_info(self, params):
        row = {
            "status": "Trading",
            "priceFilter": {"tickSize": "0.01"},
            "lotSizeFilter": {"qtyStep": "0.1", "minOrderQty": "0.1", "minNotionalValue": "5"},
        }
        return self.ok([{"symbol": n.replace("-", ""), **row} for n in NAMES], params)

    def public_get_v5_market_tickers(self, _):
        last = [str(self.market.data[i, 0, 2]) for i, _ in PAIRS]
        return self.ok([{"symbol": n.replace("-", ""), "lastPrice": last[i]} for i, n in PAIRS])

    def public_get_v5_market_kline(self, p):
        rows = self.market.rows(ours(p["symbol"]), int(p["start"]), int(p["end"]) + MINUTE_MS)
        rows = rows[: int(p["limit"])]
        return self.ok([[t, "-1", h, lo, c, v, "-1"] for t, h, lo, c, v in rows])

    def private_get_v5_account_info(self, _):
        return {"result": {"marginMode": self.margin}}

    def private_get_v5_position_list(self, params):
        rows = []
        for name, p in self.market.held.items():
            if "symbol" in params and ours(params["symbol"]) != name:
                continue
            if not p.size and "symbol" not in params:
                continue
            row = {"symbol": name.replace("-", ""), "side": "Buy" if p.size else ""}
            row |= {"size": repr(p.size), "avgPrice": repr(p.price)}
            rows.append({**row, "positionIdx": 1 if self.hedge else 0})
            if self.hedge:
                rows.append({**row, "side": "", "size": "0", "avgPrice": "", "positionIdx": 2})
        return self.ok(rows + self.foreign, params)

    def private_get_v5_account_wallet_balance(self, _):
        return self.ok([{"coin": [{"coin": "USDT", "walletBalance": repr(self.market.cash)}]}])

    def private_get_v5_order_realtime(self, params):
        rows = [
            {
                "orderId": key,
                "orderLinkId": o["link"],
                "symbol": o["symbol"].replace("-", ""),
                "side": "Buy" if o["qty"] > 0 else "Sell",
                "qty": "-1",
                "leavesQty": str(abs(o["qty"])),
                "price": str(o["price"]),
                "reduceOnly": o["qty"] < 0,
            }
            for key, o in self.market.orders.items()
        ]
        return self.ok(rows, params)

    def private_get_v5_execution_list(self, params):
        rows = [
            {
                "execId": t["id"],
                "symbol": t["symbol"].replace("-", ""),
                "side": "Buy" if t["qty"] > 0 else "Sell",
                "execTime": str(t["time"]),
                "execPrice": repr(t["price"]),
                "execQty": repr(abs(t["qty"])),
                "execFee": repr(t["fee"]),
            }
            for t in reversed(self.market.trades)
            if int(params["startTime"]) <= t["time"] <= int(params["endTime"])
        ]
        return self.ok(rows, params)

    def private_post_v5_order_create(self, r):
        self.sent.append(r)
        assert r["category"] == "linear" and r["timeInForce"] == "PostOnly"
        assert r["orderType"] == "Limit" and r["positionIdx"] == (1 if self.hedge else 0)
        assert r["reduceOnly"] == (r["side"] == "Sell")
        qty, price = Decimal(r["qty"]), Decimal(r["price"])
        assert r["reduceOnly"] or qty * price >= 5
        sign = 1 if r["side"] == "Buy" else -1
        self.market.place(ours(r["symbol"]), qty * sign, price, r["orderLinkId"])

    def private_post_v5_order_cancel(self, r):
        assert self.market.orders[r["orderId"]]["symbol"] == ours(r["symbol"])
        del self.market.orders[r["orderId"]]


def ours(name):
    return f"{name[:-4]}-USDT"
