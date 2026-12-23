"""The live loop, run against pretend exchanges, must decide exactly what the backtest decides."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pretend import NAMES, BlofinApi, BybitApi, Market

from directionalscalper import blofin, bybit, live
from directionalscalper.backtest import Backtest, Costs, Listing
from directionalscalper.exchange import MINUTE_MS
from directionalscalper.fit import lowest_balance
from directionalscalper.orders import Position
from directionalscalper.settings import parse

VECTORS = json.loads((Path(__file__).parent / "vectors" / "base.json").read_text())
START = 1_700_000_000_000 // 3_600_000 * 3_600_000
HISTORY, STEPS = 1500, 3000
NOW = START + HISTORY * MINUTE_MS
KINDS = {"blofin": (blofin.Blofin, BlofinApi), "bybit": (bybit.Bybit, BybitApi)}


def settings():
    """The real strategy with averages forty times shorter, so little history is needed."""
    s = parse(VECTORS["settings"])
    short = 1 / 40
    return replace(
        s,
        slots=3,
        minute_range_span=s.minute_range_span * short,
        hour_range_span=8.0,
        entry=replace(
            s.entry, fast_span=s.entry.fast_span * short, slow_span=s.entry.slow_span * short
        ),
        pick=replace(
            s.pick,
            volume_span=s.pick.volume_span * short,
            range_span=s.pick.range_span * short,
            direction_span=s.pick.direction_span * short,
        ),
        unstick=replace(
            s.unstick,
            fast_span=s.unstick.fast_span * short,
            slow_span=s.unstick.slow_span * short,
            above_exposure=0.05,
        ),
    )


def market():
    """Random walks with lively minutes: (coin, minute, [high, low, close, volume])."""
    rng = np.random.default_rng(3)
    steps = rng.normal(0, 0.004, (len(NAMES), HISTORY + STEPS + 1))
    close = np.round(100 * np.exp(np.cumsum(steps, axis=1)), 2)
    wick = np.abs(rng.normal(0, 0.003, (2, *close.shape)))
    high = np.round(close * (1 + wick[0]), 2)
    low = np.round(close * (1 - wick[1]), 2)
    return np.stack([high, low, close, rng.uniform(10, 1000, close.shape)], axis=2)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr(live, "HISTORY", HISTORY)
    monkeypatch.setattr(blofin, "PAGE", 2)  # so that every list needs several pages
    monkeypatch.setattr(blofin, "TRADE_GAP", 0.0)


def connect(kind, hedge=True, balance=10_000.0, candles=None):
    """An exchange object of ours, talking to a pretend server."""
    ours, theirs = KINDS[kind]
    exchange = ours()
    data = market() if candles is None else candles
    exchange.api = theirs(Market(data, START, Costs(), balance), hedge)
    return exchange, exchange.api.market


def make_bot(tmp_path, exchange, rules=None, paper=None):
    rules = rules or settings()
    memory = live.Memory(tmp_path / "state.json", rules.unstick.memory_span, START)
    return live.Bot(rules, NAMES, exchange, memory, Costs().maker_fee, paper)


@pytest.mark.parametrize(
    ("kind", "hedge", "balance"),
    [
        ("blofin", True, 10_000.0),
        ("blofin", False, 10_000.0),
        ("blofin", False, 120.0),  # too small for three coins at the planned sizes
        ("bybit", True, 10_000.0),
        ("bybit", False, 120.0),
    ],
)
def test_live_decides_what_the_backtest_decides(tmp_path, monkeypatch, kind, hedge, balance):
    data, rules = market(), settings()
    exchange, server = connect(kind, hedge, balance, data)
    venue = exchange.api.venue
    listings = [Listing(n, venue, 0, data[i], HISTORY - 1) for i, n in enumerate(NAMES)]
    minutes = HISTORY + STEPS + 1
    replay = Backtest(rules, listings, START, minutes, HISTORY - 2, balance, Costs(), adapt=True)
    clock = [NOW]
    for module in (blofin, bybit):
        monkeypatch.setattr(module, "now_ms", lambda: clock[0])
    bot = make_bot(tmp_path, exchange, rules)
    bot.warm_up(NOW)
    seen, counts = 0, set()
    for k, _ in replay.run():
        clock[0] = START + (k + 1) * MINUTE_MS + 2_000
        if k >= HISTORY:
            server.play(k)
        if k == HISTORY + STEPS // 2:  # a restart in the middle must change nothing
            coins, bot = bot.coins, make_bot(tmp_path, exchange, rules)
            bot.coins, bot.most_ready = coins, len(coins)
        wanted = bot.step(clock[0])
        got = [(w.symbol, float(w.qty), float(w.price)) for w in wanted]
        assert got == [(NAMES[o.coin], o.qty, o.price) for o in replay.orders], f"minute {k}"
        assert len(server.orders) == len(wanted)
        seen += len(got)
        counts.add(replay.slots)
    assert len(server.trades) == len(replay.fills) > 50
    kinds = {f.kind for f in replay.fills}
    assert kinds >= {"first_buy", "add", "take_profit"}
    assert server.cash == pytest.approx(replay.balance)
    assert seen > 400
    if balance == 10_000.0:
        assert counts == {3} and "unstick" in kinds
    else:
        assert min(counts) < 3


@pytest.mark.parametrize("kind", KINDS)
def test_a_dry_run_never_touches_the_account(tmp_path, kind):
    exchange, server = connect(kind)

    def refuse(_):
        raise AssertionError("private call in a dry run")

    for name in dir(exchange.api):
        if name.startswith("private"):
            setattr(exchange.api, name, refuse)
    bot = make_bot(tmp_path, exchange, paper=10_000.0)
    bot.check()
    bot.warm_up(NOW)
    assert bot.step(NOW) and not server.orders


def fail(exchange, monkeypatch, symbol):
    """One coin's candles fail while the returned list is not empty."""
    down, real = [True], exchange.candles

    def candles(name, since, until):
        if down and name == symbol:
            raise ConnectionError("server error")
        return real(name, since, until)

    monkeypatch.setattr(exchange, "candles", candles)
    return down


def test_a_coin_that_fails_to_load_does_not_stop_the_others(tmp_path, monkeypatch):
    exchange, _ = connect("blofin")
    down, bot = fail(exchange, monkeypatch, NAMES[0]), make_bot(tmp_path, exchange)
    bot.warm_up(NOW)
    assert bot.missing == {NAMES[0]} and set(bot.coins) == set(NAMES[1:])
    assert bot.step(NOW)
    down.clear()
    bot.step(NOW + (30 - NOW // MINUTE_MS % 30) * MINUTE_MS)
    assert not bot.missing and set(bot.coins) == set(NAMES)


def test_one_coin_without_new_candles_does_not_stop_the_others(tmp_path, monkeypatch):
    exchange, _ = connect("blofin")
    bot = make_bot(tmp_path, exchange)
    bot.warm_up(NOW)
    before = {w.symbol for w in bot.step(NOW)}
    late = sorted(before)[0]
    fail(exchange, monkeypatch, late)
    assert late in {w.symbol for w in bot.step(NOW + MINUTE_MS)}  # one minute late is tolerated
    wanted = bot.step(NOW + 2 * MINUTE_MS)
    assert wanted and all(w.symbol != late for w in wanted)


def test_a_minute_that_comes_late_is_asked_for_again(tmp_path, monkeypatch):
    exchange, _ = connect("blofin")
    bot = make_bot(tmp_path, exchange)
    bot.warm_up(NOW)
    down = fail(exchange, monkeypatch, NAMES[0])
    monkeypatch.setattr("time.sleep", lambda _: down.clear())
    bot.step(NOW + MINUTE_MS)
    assert all(c.candles[-1, 0] == NOW for c in bot.coins.values())


def test_no_buys_while_a_held_coin_is_unknown(tmp_path, monkeypatch):
    exchange, server = connect("blofin")
    fail(exchange, monkeypatch, NAMES[0])
    bot = make_bot(tmp_path, exchange)
    bot.warm_up(NOW)
    assert any(w.qty > 0 for w in bot.step(NOW))
    server.held[NAMES[0]] = Position(1.0, 50.0)
    assert not any(w.qty > 0 for w in bot.step(NOW))


@pytest.mark.parametrize("kind", KINDS)
def test_an_account_is_refused_only_when_not_one_coin_fits(tmp_path, caplog, kind):
    caplog.set_level("INFO")
    exchange, server = connect(kind)
    venues, prices = exchange.venues(NAMES), exchange.prices()
    least = [venues[n].smallest(prices[n]) * prices[n] for n in NAMES]
    lowest = lowest_balance(settings(), least)
    server.cash = lowest * 1.001
    make_bot(tmp_path, exchange).check()
    assert "up to 1 coins at once" in caplog.text
    assert "skipped: its smallest order" in caplog.text
    server.cash = lowest * 0.999
    with pytest.raises(live.NotStarted, match=f"fits from about {lowest * 1.05:,.0f} USDT"):
        make_bot(tmp_path, exchange).check()
    server.held[NAMES[0]] = Position(2.0, 50.0)  # what is held is still managed
    make_bot(tmp_path, exchange).check()
    assert "still managed" in caplog.text


def test_a_held_coin_is_kept_when_the_account_shrinks(tmp_path):
    exchange, server = connect("blofin")
    bot = make_bot(tmp_path, exchange)
    bot.warm_up(NOW)
    price = {n: float(c.candles[-1, 3]) for n, c in bot.coins.items()}
    server.cash = 60.0
    server.held |= {n: Position(0.1, price[n] / 2) for n in NAMES[:3]}
    wanted = bot.step(NOW)
    assert bot.memory.slots < 3
    assert {w.symbol for w in wanted if w.qty < 0} == set(NAMES[:3])
    assert not any(w.qty > 0 and w.symbol in NAMES[3:] for w in wanted)


def test_any_list_works_down_to_one_coin(tmp_path):
    exchange, _ = connect("blofin")
    bot = make_bot(tmp_path, exchange)
    bot.symbols = [NAMES[2], "NOTHERE-USDT"]
    bot.check()
    bot.warm_up(NOW)
    wanted = bot.step(NOW)
    assert bot.memory.slots == 1 and {w.symbol for w in wanted} == {NAMES[2]}
    bot.symbols = ["NOTHERE-USDT"]
    with pytest.raises(live.NotStarted, match="None of the coins"):
        bot.check()


def test_isolated_margin_and_one_way_shorts_are_refused(tmp_path):
    exchange, _ = connect("blofin", hedge=False)
    row = {"instId": NAMES[1], "positionSide": "net", "averagePrice": "50"}
    exchange.api.foreign = [{**row, "positions": "1", "marginMode": "isolated"}]
    with pytest.raises(live.NotStarted, match="B-USDT is set to isolated margin"):
        make_bot(tmp_path, exchange).check()
    exchange.api.foreign = [{**row, "positions": "-1", "marginMode": "cross"}]
    with pytest.raises(live.NotStarted, match="B-USDT has a short position"):
        make_bot(tmp_path, exchange).check()
    exchange.api.foreign, exchange.api.margin = [], "isolated"
    with pytest.raises(live.NotStarted, match="isolated margin for every coin"):
        make_bot(tmp_path, exchange).check()
    exchange, _ = connect("bybit")
    exchange.api.margin = "ISOLATED_MARGIN"
    with pytest.raises(live.NotStarted, match="needs cross margin"):
        make_bot(tmp_path, exchange).check()


def test_a_short_answer_about_old_candles_is_asked_again(tmp_path, monkeypatch):
    exchange, _ = connect("blofin")
    real, asked = exchange._candle_page, []

    def page(symbol, since, end):
        asked.append((symbol, end))
        rows = real(symbol, since, end)
        return rows[: len(rows) // 2] if asked.count((symbol, end)) == 1 else rows

    monkeypatch.setattr(exchange, "_candle_page", page)
    bot = make_bot(tmp_path, exchange)
    bot.warm_up(NOW)
    assert set(bot.coins) == set(NAMES) and not bot.missing


def test_a_new_coin_joins_once_it_has_enough_history(tmp_path, monkeypatch):
    exchange, _ = connect("blofin")
    real, listed = exchange._candle_page, NOW - (HISTORY - 20) * MINUTE_MS

    def page(symbol, since, end):
        rows = real(symbol, since, end)
        return [r for r in rows if symbol != NAMES[0] or r[0] >= listed]

    monkeypatch.setattr(exchange, "_candle_page", page)
    bot = make_bot(tmp_path, exchange)
    bot.warm_up(NOW)
    assert bot.missing == {NAMES[0]}
    bot.step(NOW + (60 - NOW // MINUTE_MS % 30) * MINUTE_MS)
    assert not bot.missing and NAMES[0] in bot.coins


def test_a_newest_minute_that_is_late_at_the_start_does_not_drop_the_coin(tmp_path, monkeypatch):
    exchange, _ = connect("blofin")
    now, real = NOW + 10 * MINUTE_MS, exchange._candle_page
    lag = [MINUTE_MS]

    def page(symbol, since, end):
        return [r for r in real(symbol, since, end) if r[0] < now - lag[0]]

    monkeypatch.setattr(exchange, "_candle_page", page)
    bot = make_bot(tmp_path, exchange)
    bot.warm_up(now)
    assert set(bot.coins) == set(NAMES) and not bot.missing
    lag[0] = 0
    bot.step(now)
    assert all(c.candles[-1, 0] == now - MINUTE_MS for c in bot.coins.values())


def test_small_accounts_and_short_lists_get_a_warning_and_still_start(tmp_path, caplog):
    exchange, server = connect("blofin")
    low, medium = (replace(settings(), total_exposure=size) for size in (0.55, 1.05))
    server.cash = 999.0
    make_bot(tmp_path, exchange, low).check()
    assert "at least 1,000 USDT" in caplog.text and "at least 10 coins" not in caplog.text
    caplog.clear()
    server.cash = 1000.0
    make_bot(tmp_path, exchange, low).check()
    assert not caplog.records
    make_bot(tmp_path, exchange, medium).check()
    assert "this list has 5" in caplog.text and "at least 1,000 USDT" not in caplog.text
