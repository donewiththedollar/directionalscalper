"""Each exchange's own words and units must be read and written correctly."""

from decimal import Decimal

import pytest

from directionalscalper.blofin import DEFAULT_BROKER_ID, Blofin, _Contract
from directionalscalper.bybit import Bybit
from directionalscalper.exchange import Resting, Wanted, difference, on_step, plain
from directionalscalper.orders import ADD, TAKE_PROFIT, Order, Position

D = Decimal


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)


def test_numbers_are_plain_decimals():
    assert plain(on_step(1e-05, D("0.0000010"))) == "0.00001"
    assert plain(on_step(0.1 + 0.2, D("0.1"))) == "0.3"
    assert plain(on_step(58000.0, D("1"))) == "58000"
    assert plain(on_step(-1200.0, D("100"))) == "-1200"


# BloFin

BLOFIN_ROWS = [  # contractValue, lotSize, minSize, tickSize as listed in December 2026
    ("BTC-USDT", "0.001", "0.1", "0.1", "0.1"),
    ("SOL-USDT", "1", "0.01", "0.01", "0.01"),
    ("PEPE-USDT", "10000000", "0.01", "0.01", "0.0000000001"),
]


def blofin(hedge=False, demo=False):
    exchange = Blofin(demo=demo)
    exchange.hedged = hedge
    names = ("instId", "contractValue", "lotSize", "minSize", "tickSize")
    fixed = {"state": "live", "contractType": "linear", "settleCurrency": "USDT"}
    rows = [{**dict(zip(names, row)), **fixed} for row in BLOFIN_ROWS]
    rows.append({**rows[1], "instId": "OLD-USDT", "state": "suspend"})

    class Api:
        sent = []

        def public_get_market_instruments(self, _):
            return {"data": rows}

        def private_post_trade_order(self, request):
            self.sent.append(request)

    exchange.api = Api()
    exchange.api.sent = []
    symbols = [row[0] for row in BLOFIN_ROWS] + ["OLD-USDT"]
    exchange.listed = exchange.venues(symbols)
    return exchange


def test_blofin_steps_are_in_coins():
    listed = blofin().listed
    assert set(listed) == {"BTC-USDT", "SOL-USDT", "PEPE-USDT"}
    assert (listed["BTC-USDT"].qty_step, listed["BTC-USDT"].min_qty) == (0.0001, 0.0001)
    assert (listed["SOL-USDT"].qty_step, listed["SOL-USDT"].price_step) == (0.01, 0.01)
    assert listed["PEPE-USDT"].min_qty == 100_000.0


@pytest.mark.parametrize(
    ("value", "lot", "coins", "contracts"),
    [
        ("0.001", "0.1", "0.0123", "12.3"),
        ("1", "0.01", "2.57", "2.57"),
        ("10000000", "0.01", "2300000", "0.23"),
        ("0.1", "1", "4.2", "42"),
    ],
)
def test_contracts_and_coins_convert_both_ways(value, lot, coins, contracts):
    contract = _Contract(D(value), D(lot), D(lot))
    assert contract.contracts(D(coins)) == D(contracts)
    assert contract.coins(contracts) == D(coins)


@pytest.mark.parametrize("coins", ["0.00015", "0.00001", "0"])
def test_an_amount_that_is_not_whole_lots_is_never_sent(coins):
    with pytest.raises(ValueError, match="valid number of contracts"):
        _Contract(D("0.001"), D("0.1"), D("0.1")).contracts(D(coins))


@pytest.mark.parametrize(("hedge", "side"), [(True, "long"), (False, "net")])
def test_blofin_orders_only_ever_touch_the_long_side(monkeypatch, hedge, side):
    monkeypatch.delenv("BLOFIN_BROKER_ID", raising=False)
    exchange = blofin(hedge)
    exchange.send(exchange.wanted(Order(0, 0.0123, 87000.1, ADD), "BTC-USDT"))
    exchange.send(exchange.wanted(Order(0, -300_000.0, 4.1e-06, TAKE_PROFIT), "PEPE-USDT"))
    buy, sell = exchange.api.sent
    assert (buy["side"], buy["size"], buy["price"]) == ("buy", "12.3", "87000.1")
    assert (sell["side"], sell["size"], sell["price"]) == ("sell", "0.03", "0.0000041")
    assert (buy["reduceOnly"], sell["reduceOnly"]) == ("false", "true")
    for request in (buy, sell):
        assert request["positionSide"] == side and request["marginMode"] == "cross"
        assert request["orderType"] == "post_only" and request["brokerId"] == DEFAULT_BROKER_ID


def test_the_broker_code_can_be_changed(monkeypatch):
    monkeypatch.setenv("BLOFIN_BROKER_ID", "other")
    exchange = blofin()
    exchange.send(Wanted("SOL-USDT", D("1"), D("100")))
    assert exchange.api.sent[0]["brokerId"] == "other"
    monkeypatch.setenv("BLOFIN_BROKER_ID", "none")
    exchange = blofin()
    exchange.send(Wanted("SOL-USDT", D("1"), D("100")))
    assert "brokerId" not in exchange.api.sent[0]


def test_demo_trading_uses_its_own_address_and_no_broker_code(monkeypatch):
    monkeypatch.delenv("BLOFIN_BROKER_ID", raising=False)
    assert Blofin(demo=True).api.urls["api"]["rest"] == "https://demo-trading-openapi.blofin.com"
    assert Blofin().api.urls["api"]["rest"] == "https://openapi.blofin.com"
    exchange = blofin(demo=True)
    exchange.send(Wanted("SOL-USDT", D("1"), D("100")))
    assert "brokerId" not in exchange.api.sent[0]


def blofin_position(side, size, symbol="SOL-USDT"):
    row = {"instId": symbol, "positionSide": side, "positions": size, "marginMode": "cross"}
    return {**row, "averagePrice": "150.5"}


def with_positions(rows, mode):
    exchange = blofin()
    exchange.api.private_get_account_positions = lambda _: {"data": rows}
    exchange.api.private_get_account_position_mode = lambda _: {"data": {"positionMode": mode}}
    return exchange


def test_blofin_positions_in_both_modes():
    net = with_positions([blofin_position("net", "2.5")], "net_mode")
    assert net.positions() == {"SOL-USDT": Position(2.5, 150.5)} and net.hedged is False
    rows = [blofin_position("long", "3"), blofin_position("short", "2")]
    both = with_positions(rows, "long_short_mode")
    assert both.positions() == {"SOL-USDT": Position(3.0, 150.5)} and both.hedged is True
    btc = with_positions([blofin_position("net", "12.3", "BTC-USDT")], "net_mode")
    assert btc.positions() == {"BTC-USDT": Position(0.0123, 150.5)}


def test_a_one_way_short_is_left_alone():
    exchange = with_positions([blofin_position("net", "-2")], "net_mode")
    assert exchange.positions() == {} and exchange.shorted == {"SOL-USDT"}
    with pytest.raises(ValueError, match="short position"):
        exchange.send(Wanted("SOL-USDT", D("1"), D("100")))


@pytest.mark.parametrize("side", ["buy", "", "both"])
def test_a_position_with_an_unknown_side_is_never_read_as_flat(side):
    with pytest.raises(ValueError, match="unknown side"):
        with_positions([blofin_position(side, "1")], "net_mode").positions()


def blofin_order(key, link, **changes):
    row = {
        "orderId": key,
        "clientOrderId": link,
        "instId": "SOL-USDT",
        "positionSide": "net",
        "side": "sell",
        "price": "160.000000000000000000",
        "size": "5.000000000000000000",
        "filledSize": "2.000000000000000000",
        "reduceOnly": "true",
    }
    return {**row, **changes}


def test_only_our_own_blofin_orders_are_managed_and_counted_by_what_is_left():
    exchange = blofin()
    rows = [
        blofin_order("4", "dscalper1"),
        blofin_order("3", "dscalper2", positionSide="long", reduceOnly="false"),
        blofin_order("2", "dscalper3", reduceOnly="false"),
        blofin_order("1", ""),
    ]
    exchange.api.private_get_trade_orders_pending = lambda _: {"data": rows}
    found = exchange.resting()
    assert [o.order_id for o in found] == ["4", "3", "2"]
    assert all(o.qty == D("-3") and o.price == D("160") for o in found)
    assert [o.reduces for o in found] == [True, True, False]


def test_blofin_trades_are_in_coins_and_leave_out_the_short_side():
    exchange = blofin()
    row = {"instId": "BTC-USDT", "fillPrice": "90000", "fillSize": "12.3", "fee": "0.2"}
    rows = [
        {**row, "tradeId": "9", "side": "sell", "positionSide": "long", "ts": "2000"},
        {**row, "tradeId": "8", "side": "buy", "positionSide": "short", "ts": "1500"},
        {**row, "tradeId": "7", "side": "buy", "positionSide": "net", "ts": "1000"},
        {**row, "tradeId": "6", "side": "buy", "positionSide": "net", "ts": "10"},
    ]
    exchange.api.private_get_trade_fills_history = lambda _: {"data": rows}
    found = exchange.trades(500)
    assert [(t.trade_id, t.qty, t.fee) for t in found] == [("7", 0.0123, 0.2), ("9", -0.0123, 0.2)]


# Bybit


def row(symbol, side, size, index, price="100"):
    fields = {"symbol": symbol, "side": side, "size": size, "positionIdx": index}
    return {**fields, "avgPrice": price}


def test_a_bybit_long_is_named_buy():
    exchange = Bybit()
    assert exchange._longs([row("SOLUSDT", "Buy", "3.5", 0)]) == {"SOL-USDT": Position(3.5, 100.0)}
    assert exchange.hedged == {"SOL-USDT": False} and not exchange.shorted


def test_bybit_hedge_mode_lists_both_sides_of_one_symbol():
    exchange = Bybit()
    rows = [row("SOLUSDT", "Buy", "3.5", 1), row("SOLUSDT", "Sell", "2", 2, "120")]
    assert exchange._longs(rows) == {"SOL-USDT": Position(3.5, 100.0)}
    assert exchange.hedged == {"SOL-USDT": True} and not exchange.shorted
    exchange._longs([row("SOLUSDT", "Sell", "2", 0)])
    assert exchange.shorted == {"SOL-USDT"}


def test_an_empty_bybit_position_is_flat_in_both_modes():
    exchange = Bybit()
    rows = [row("AUSDT", "", "0", 0, ""), row("BUSDT", "", "0", 1, ""), row("BUSDT", "", "", 2, "")]
    assert exchange._longs(rows) == {}
    assert exchange.hedged == {"A-USDT": False, "B-USDT": True}


@pytest.mark.parametrize("side", ["long", "short", "buy", "None", ""])
def test_an_open_bybit_position_with_an_unknown_side_is_never_read_as_flat(side):
    with pytest.raises(ValueError, match="unknown side"):
        Bybit()._longs([row("SOLUSDT", side, "1", 0)])


def test_bybit_side_and_index_must_agree():
    with pytest.raises(ValueError, match="does not fit"):
        Bybit()._longs([row("SOLUSDT", "Sell", "1", 1)])


@pytest.mark.parametrize(("hedge", "index"), [(True, 1), (False, 0)])
def test_bybit_orders_only_ever_touch_the_long_side(hedge, index):
    exchange, sent = Bybit(), []
    exchange.hedged["SOL-USDT"] = hedge
    exchange.api = type("Api", (), {"private_post_v5_order_create": sent.append})
    exchange.send(Wanted("SOL-USDT", D("1.5"), D("57.10")))
    exchange.send(Wanted("SOL-USDT", D("-1.5"), D("60")))
    buy, sell = sent
    assert buy["side"] == "Buy" and buy["positionIdx"] == index and not buy["reduceOnly"]
    assert (buy["symbol"], buy["price"], buy["qty"]) == ("SOLUSDT", "57.1", "1.5")
    assert sell["side"] == "Sell" and sell["positionIdx"] == index and sell["reduceOnly"]


# Both


def test_an_order_that_is_already_right_is_left_alone():
    want = Wanted("SOL-USDT", D("1.5"), D("57.10"))
    right = Resting("1", "SOL-USDT", D("1.50"), D("57.1"), False)
    old = Resting("2", "SOL-USDT", D("1.5"), D("56"), False)
    assert difference([want], [old, right]) == ([old], [])
    assert difference([want], [old]) == ([old], [want])


def test_a_sell_that_could_open_a_short_is_replaced():
    want = Wanted("SOL-USDT", D("-1.5"), D("57.1"))
    loose = Resting("1", "SOL-USDT", D("-1.5"), D("57.1"), False)
    assert difference([want], [loose]) == ([loose], [want])


def test_a_server_error_is_asked_again():
    answers = [ConnectionError("server error"), {"result": 1}]

    def call(_):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert Bybit()._read(call, {}) == {"result": 1}
