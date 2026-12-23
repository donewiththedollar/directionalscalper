"""The broker codes on the finished request, after ccxt signed it. Fake keys and no network."""

import json
import logging
import sys
from decimal import Decimal

import ccxt
import pytest
import requests

from directionalscalper import __main__ as program
from directionalscalper.blofin import Blofin, _Contract
from directionalscalper.bybit import Bybit
from directionalscalper.exchange import KeyRefused, Resting, Wanted
from directionalscalper.live import Bot

BLOFIN, BYBIT = "ec6dd3a7dd982d0b", "Nu000450"  # BloFin's CCXT application, and our own on Bybit
NEVER = {"blofin": ("cc84bbde7d4b8a8c", BYBIT), "bybit": ("CCXT", BLOFIN)}
BUY = Wanted("SOL-USDT", Decimal("1.5"), Decimal("57.1"))
SELL = Wanted("SOL-USDT", Decimal("-1.5"), Decimal("60"))
KEYS = {
    "blofin": ("BLOFIN_KEY", "BLOFIN_SECRET", "BLOFIN_PASSPHRASE"),
    "bybit": ("BYBIT_KEY", "BYBIT_SECRET"),
}
SWITCHES = ["none", "other", ""]


class Wire:
    """Stands where the network would be."""

    def __init__(self):
        self.sent = []
        self.reply = {"code": "0", "retCode": 0, "retMsg": "OK", "result": {}}
        self.reply["data"] = [{"orderId": "1", "code": "0"}]

    def send(self, _, request, **__):
        self.sent.append(request)
        response = requests.Response()
        response.status_code, response.url, response.request = 200, request.url, request
        response._content = json.dumps(self.reply).encode()
        response.headers["Content-Type"] = "application/json"
        return response


@pytest.fixture
def wire(monkeypatch):
    wire = Wire()
    monkeypatch.setattr(
        "requests.adapters.HTTPAdapter.send", lambda *args, **more: wire.send(*args, **more)
    )
    monkeypatch.setattr("time.sleep", lambda _: None)
    return wire


def ready(exchange, hedge):
    if isinstance(exchange, Blofin):
        exchange.contracts["SOL-USDT"] = _Contract(Decimal(1), Decimal("0.01"), Decimal("0.01"))
        exchange.hedged = hedge
    else:
        exchange.hedged["SOL-USDT"] = hedge
    return exchange


def check(wire, name, count=2):
    assert len(wire.sent) == count
    for request in wire.sent:
        body = json.loads(request.body)
        assert "sign" in " ".join(request.headers).lower()  # ccxt is done with it
        if name == "blofin":
            assert request.url == "https://openapi.blofin.com/api/v1/trade/order"
            assert body["brokerId"] == BLOFIN
        else:
            assert request.url.endswith("/v5/order/create")
            assert request.headers["Referer"] == BYBIT
        everything = f"{request.url} {dict(request.headers)} {request.body}"
        assert not any(code in everything for code in NEVER[name])
    assert {json.loads(r.body)["side"].lower() for r in wire.sent} == {"buy", "sell"}


@pytest.mark.parametrize("hedge", [False, True])
@pytest.mark.parametrize("name", KEYS)
def test_every_order_carries_the_code(wire, name, hedge):
    exchange = Blofin("k", "s", "p") if name == "blofin" else Bybit("k", "s")
    ready(exchange, hedge)
    exchange.send(BUY)
    exchange.send(SELL)
    check(wire, name)


@pytest.mark.parametrize("value", SWITCHES)
@pytest.mark.parametrize("name", KEYS)
def test_no_variable_or_config_entry_changes_the_code(wire, monkeypatch, tmp_path, name, value):
    raw = json.loads((program.Path(__file__).parents[1] / "configs" / "low.json").read_text())
    names = ("broker", "broker_id", "brokerId", "broker_code", "referer")
    raw |= dict.fromkeys(names, value) | {"options": {"brokerId": value}, "exchange": name}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(raw))
    for variable in ("BLOFIN_BROKER_ID", "BYBIT_BROKER_ID", "BROKER_ID"):
        monkeypatch.setenv(variable, value)
    for variable in KEYS[name]:
        monkeypatch.setenv(variable, "fake")
    bots = []
    monkeypatch.setattr(program, "run", bots.append)
    arguments = ["bot", "--config", str(config), "--live", "--state", str(tmp_path / "state.json")]
    monkeypatch.setattr(sys, "argv", arguments)
    program.main()
    exchange = ready(bots[0].exchange, False)
    exchange.send(BUY)
    exchange.send(SELL)
    check(wire, name)


def test_there_is_no_command_line_option_for_the_code(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["bot", "--help"])
    with pytest.raises(SystemExit):
        program.main()
    assert "broker" not in capsys.readouterr().out.lower()


def test_the_blofin_code_is_the_one_ccxt_uses():
    assert ccxt.blofin().options["brokerId"] == BLOFIN


def test_demo_trading(wire):
    blofin, bybit = ready(Blofin("k", "s", "p", True), False), ready(Bybit("k", "s", True), False)
    blofin.send(BUY)
    bybit.send(BUY)
    first, second = wire.sent
    assert first.url.startswith("https://demo-trading-openapi.blofin.com/")
    assert "brokerId" not in json.loads(first.body) and "cc84bbde7d4b8a8c" not in str(first.body)
    assert second.url.startswith("https://api-testnet.bybit.com/")
    assert second.headers["Referer"] == BYBIT


REFUSALS = [
    {"code": "152011", "msg": "Transaction API Key does not support brokerId"},
    {"code": "152013", "msg": "brokerId does not match"},
    {"code": "0", "msg": "", "data": [{"code": "152011", "msg": "does not support brokerId"}]},
    {"code": "1", "msg": "", "data": [{"code": "152013", "msg": "does not match"}]},
]


@pytest.mark.parametrize("reply", REFUSALS)
def test_a_wrong_blofin_key_is_named_once_and_never_answered_without_the_code(wire, caplog, reply):
    wire.reply = reply
    exchange = ready(Blofin("k", "s", "p"), False)
    with pytest.raises(KeyRefused, match="Connect to Third-Party Applications"):
        exchange.send(BUY)
    bot = Bot.__new__(Bot)
    bot.exchange = exchange
    wire.sent.clear()
    with caplog.at_level(logging.INFO):
        bot._sync([BUY, SELL], [])
    assert len(caplog.records) == 1 and "\n" not in caplog.text.strip()
    assert "Create a new key" in caplog.text and "API Transaction" in caplog.text
    assert "pick CCXT" in caplog.text and "Do not pick Quantum Void Labs" in caplog.text
    assert len(wire.sent) == 1 and json.loads(wire.sent[0].body)["brokerId"] == BLOFIN


def test_any_other_refusal_is_reported_and_the_next_order_still_goes_out(wire, caplog):
    wire.reply = {"code": "0", "msg": "", "data": [{"code": "999999", "msg": "something else"}]}
    bot = Bot.__new__(Bot)
    bot.exchange = ready(Blofin("k", "s", "p"), False)
    bot._sync([BUY, SELL], [])
    check(wire, "blofin")
    assert caplog.text.count("could not send") == 2 and "Create a new key" not in caplog.text


def test_cancelling_on_bybit_carries_the_code_too(wire):
    ready(Bybit("k", "s"), False).cancel(
        Resting("7", "SOL-USDT", Decimal(1), Decimal("57.1"), False)
    )
    assert wire.sent[0].headers["Referer"] == BYBIT
