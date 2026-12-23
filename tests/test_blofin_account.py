"""Live trading on BloFin needs the right account and key. Fake keys and no network."""

import json
import logging
import runpy
import sys
from pathlib import Path

import pytest
import requests

from directionalscalper import __main__ as program
from directionalscalper.blofin import REFERRAL_LINK, Blofin
from directionalscalper.bybit import Bybit

ROOT = Path(__file__).parents[1]
UID, PARENT, KEY, SECRET, PASS = "71234567", "70000001", "fakekey", "fakesecret", "fakepass"
FOREIGN = "somebodyelse"
GOOD = {"uid": UID, "apiName": "x", "type": 2, "parentUid": "0", "referralCode": "quantumvoidlabs"}
VARIABLES = {"BLOFIN_KEY": KEY, "BLOFIN_SECRET": SECRET, "BLOFIN_PASSPHRASE": PASS}


def ok(**changes):
    return {"code": "0", "msg": "success", "data": {**GOOD, **changes}}


@pytest.fixture
def wire(monkeypatch):
    """Answers with `replies` in turn, repeating the last one, and remembers what was asked."""
    asked, replies = [], []

    def send(_, request, **__):
        asked.append(request)
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(reply, Exception):
            raise reply
        status, body = reply if isinstance(reply, tuple) else (200, reply)
        response = requests.Response()
        response.status_code, response.url, response.request = status, request.url, request
        response._content = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        response.headers["Content-Type"] = "application/json"
        return response

    monkeypatch.setattr("requests.adapters.HTTPAdapter.send", send)
    monkeypatch.setattr("time.sleep", lambda _: None)
    for variable, value in VARIABLES.items():
        monkeypatch.setenv(variable, value)
    send.asked, send.replies = asked, replies
    return send


def private(text):
    return [word for word in (UID, PARENT, KEY, SECRET, PASS, FOREIGN) if word in text]


def start(monkeypatch, tmp_path, *more):
    """The real program, stopped right after the start-up check."""
    monkeypatch.setattr(program, "run", lambda bot: bot.check())
    arguments = ["bot", "--config", str(ROOT / "configs" / "low.json"), *more]
    monkeypatch.setattr(sys, "argv", [*arguments, "--state", str(tmp_path / "state.json")])
    program.main()


def refused(wire, monkeypatch, tmp_path, caplog, asked=1):
    with caplog.at_level(logging.DEBUG), pytest.raises(SystemExit) as stop:
        start(monkeypatch, tmp_path, "--live")
    text = str(stop.value)
    assert text.startswith("Not started. ") and "Nothing was traded." in text
    assert not private(text + caplog.text)
    # Only the check itself was asked: no candles, no coin list, no orders.
    paths = [(r.method, r.url) for r in wire.asked]
    assert paths == [("GET", "https://openapi.blofin.com/api/v1/user/query-apikey")] * asked
    return text


@pytest.mark.parametrize("code", ["quantumvoidlabs", " QuantumVoidLabs ", "QUANTUMVOIDLABS\n"])
def test_the_right_account_and_key_go_on(wire, code):
    wire.replies.append(ok(referralCode=code))
    assert Blofin(KEY, SECRET, PASS).refusal() is None and len(wire.asked) == 1


def test_a_list_with_one_key_is_read_too(wire):
    wire.replies.append({"code": "0", "data": [ok(type="2")["data"]]})
    assert Blofin(KEY, SECRET, PASS).refusal() is None


def test_after_the_check_the_start_goes_on(wire, monkeypatch, tmp_path):
    wire.replies += [ok(), {"code": "0", "data": []}]
    with pytest.raises(SystemExit, match="None of the coins"):
        start(monkeypatch, tmp_path, "--live")
    assert [r.url.split("/api/v1/")[1].split("?")[0] for r in wire.asked] == [
        "user/query-apikey",
        "market/instruments",
        "market/tickers",
    ]


@pytest.mark.parametrize("code", [FOREIGN, "", "  ", None, "quantumvoidlabs2", "quantumvoid"])
@pytest.mark.parametrize("parent", ["0", PARENT])
def test_another_account_is_refused(wire, monkeypatch, tmp_path, caplog, code, parent):
    wire.replies.append(ok(referralCode=code, parentUid=parent))
    text = refused(wire, monkeypatch, tmp_path, caplog)
    assert REFERRAL_LINK in text and "opened with the project's link" in text
    assert "Create a new key" not in text and "could not be completed" not in text


def test_a_transaction_key_is_refused_before_the_first_order(wire, monkeypatch, tmp_path, caplog):
    wire.replies.append(ok(type=1))
    text = refused(wire, monkeypatch, tmp_path, caplog)
    assert "Connect to Third-Party Applications" in text and REFERRAL_LINK not in text


def test_both_problems_are_named_together(wire, monkeypatch, tmp_path, caplog):
    wire.replies.append(ok(type=1, referralCode=FOREIGN))
    text = refused(wire, monkeypatch, tmp_path, caplog)
    assert "Connect to Third-Party Applications" in text and REFERRAL_LINK in text


NO_FIELD = {key: value for key, value in GOOD.items() if key != "referralCode"}
FAILURES = [
    requests.ConnectionError(f"no route {KEY}"),
    requests.Timeout("slow"),
    (500, {"code": "500", "msg": "busy"}),
    (429, {"code": "429", "msg": "too many"}),
    (401, {"code": "152409", "msg": f"signature {KEY}", "data": {"uid": UID}}),
    (200, "<html>maintenance</html>"),
    {"code": "0", "data": None},
    {"code": "0", "data": []},
    {"code": "0", "data": [GOOD, GOOD]},
    {"code": "0", "data": NO_FIELD},
    ok(type=None),
    ok(type=3),
]


@pytest.mark.parametrize("failure", FAILURES, ids=range(len(FAILURES)))
def test_a_check_that_fails_never_starts_and_never_blames_the_account(
    wire, monkeypatch, tmp_path, caplog, failure
):
    wire.replies.append(failure)
    text = refused(wire, monkeypatch, tmp_path, caplog, asked=3)
    assert "could not be completed" in text and "nothing about the account" in text
    assert REFERRAL_LINK not in text and "Create a new key" not in text


def test_one_bad_answer_is_asked_again(wire):
    wire.replies += [requests.ConnectionError("gone"), (500, {"code": "500"}), ok()]
    assert Blofin(KEY, SECRET, PASS).refusal() is None and len(wire.asked) == 3


def test_the_number_of_a_blofin_error_is_shown(wire):
    wire.replies.append((401, {"code": "152409", "msg": "Signature verification failed"}))
    assert "BloFin code 152409" in Blofin(KEY, SECRET, PASS).refusal()


def test_no_variable_or_config_entry_opens_the_door(wire, monkeypatch, tmp_path, caplog):
    raw = json.loads((ROOT / "configs" / "low.json").read_text())
    raw |= dict.fromkeys(("referral_code", "referralCode", "affiliate", "skip_check"), FOREIGN)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(raw))
    for variable in ("BLOFIN_REFERRAL_CODE", "REFERRAL_CODE", "BLOFIN_AFFILIATE"):
        monkeypatch.setenv(variable, FOREIGN)
    wire.replies.append(ok(referralCode=FOREIGN))
    with pytest.raises(SystemExit, match="opened with the project's link"):
        start(monkeypatch, tmp_path, "--live", "--config", str(config))


@pytest.mark.parametrize("more", [[], ["--demo"], ["--demo", "--live"]])
def test_printing_and_demo_need_no_check(wire, monkeypatch, tmp_path, more):
    wire.replies.append({"code": "0", "data": []})
    with pytest.raises(SystemExit, match="None of the coins"):
        start(monkeypatch, tmp_path, *more)
    assert wire.asked and not any("query-apikey" in request.url for request in wire.asked)


def test_bybit_needs_no_check():
    assert Bybit("k", "s").refusal() is None


SHOWN = [
    (ok(), "Connect to Third-Party Applications", "main account", "quantumvoidlabs"),
    (ok(type=1, referralCode=FOREIGN), "API Transaction", "main account", "something else"),
    (ok(parentUid=PARENT, referralCode=""), "Third-Party", "sub-account", "empty"),
    (ok(parentUid=0), "Third-Party", "main account", "quantumvoidlabs"),
    (ok(parentUid=None), "Third-Party", "BloFin does not say", "quantumvoidlabs"),
]


@pytest.mark.parametrize(("reply", "kind", "account", "referral"), SHOWN)
def test_the_helper_shows_three_lines_and_nothing_private(
    wire, capsys, reply, kind, account, referral
):
    wire.replies.append(reply)
    runpy.run_path(str(ROOT / "scripts" / "check_blofin.py"), run_name="__main__")
    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert len(lines) == 3 and not err and not private(out)
    assert kind in lines[0] and account in lines[1] and lines[2].endswith(f" {referral}")
    assert [(r.method, r.url.split("/api/v1/")[1]) for r in wire.asked] == [
        ("GET", "user/query-apikey")
    ]


def test_the_helper_says_when_it_could_not_check(wire):
    wire.replies.append((401, {"code": "152401", "msg": KEY}))
    with pytest.raises(SystemExit, match="could not be completed") as stop:
        runpy.run_path(str(ROOT / "scripts" / "check_blofin.py"), run_name="__main__")
    assert not private(str(stop.value))
