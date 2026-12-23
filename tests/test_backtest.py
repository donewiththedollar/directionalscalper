"""Money rules of the backtest: liquidation, delisted coins, and no look-ahead."""

import numpy as np
import pytest
from pretend import NAMES
from test_live import HISTORY, START, STEPS, market, settings

from directionalscalper.backtest import Backtest, Costs, Listing, maintenance
from directionalscalper.orders import Venue

VENUE = Venue(0.01, 0.1, 0.1, 5.0)


def replay(data, margin=(), balance=10_000.0, last=None):
    count = HISTORY + STEPS + 1
    coins = [
        Listing(n, VENUE, 0, data[i][: last if i == 0 else None], HISTORY - 1, list(margin))
        for i, n in enumerate(NAMES)
    ]
    run = Backtest(settings(), coins, START, count, HISTORY - 2, balance, Costs())
    path = list(run.run())
    return run, path


def test_maintenance_uses_the_tier_of_the_whole_position():
    tiers = [[1000.0, 0.02], [10000.0, 0.1]]
    assert maintenance(1000.0, tiers) == pytest.approx(20.0)
    assert maintenance(2000.0, tiers) == pytest.approx(200.0)
    assert maintenance(50000.0, tiers) == pytest.approx(5000.0)


def test_liquidation_ends_the_run_with_nothing():
    run, path = replay(market(), margin=[[1e12, 30.0]])
    assert run.liquidated and path[-1][1] == 0.0
    safe, path = replay(market(), margin=[[1e12, 0.05]])
    assert not safe.liquidated and 0.0 < safe.margin_use < 1.0 and path[-1][1] > 0.0


def test_a_delisted_coin_is_sold_below_its_last_price():
    data = market()
    held = [f for f in replay(data)[0].fills if f.coin == 0 and f.size > 0]
    last = held[0].minute  # the coin dies right after its first buy
    run, _ = replay(data, last=last + 1)
    final = [f for f in run.fills if f.coin == 0][-1]
    close = data[0, last, 2]
    assert final.kind == "stop" and final.minute == last and final.size == 0.0
    assert close * 0.989 - 0.011 <= final.price <= close * 0.99


def test_the_future_cannot_change_the_past():
    data = market()
    cut = HISTORY + STEPS // 2
    changed = data.copy()
    changed[:, cut:, :3] *= np.linspace(1.0, 0.4, data.shape[1] - cut)[None, :, None]
    before = [f for f in replay(data)[0].fills if f.minute < cut]
    after = [f for f in replay(changed)[0].fills if f.minute < cut]
    assert before == after and before
