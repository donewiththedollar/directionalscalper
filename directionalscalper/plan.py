"""One decision for the whole account: what should be resting on the venue until the next minute.

Order logic follows Passivbot by Enarjord (public domain, Unlicense).
"""

import math
from dataclasses import dataclass, field

from .fit import fits
from .orders import STOP, Averages, Coin, Extremes, Order, Position, Venue, sell_all
from .pick import Candidate, choose
from .risk import Stuck, cap_buys, fit_sells, unstick
from .settings import Settings

_RANK = {"take_profit": 0, "unstick": 1, "stop": 2}


@dataclass(slots=True)
class CoinView:
    """What the planner sees of one coin at a minute's close."""

    name: str
    venue: Venue
    price: float  # last completed close
    ready: bool  # current candle and enough history
    share: float  # equal share of the exposure cap
    averages: Averages
    volume: float
    range: float
    direction: float | None
    position: Position = Position()
    extremes: Extremes = field(default_factory=Extremes)
    last_buy_ms: int | None = None
    waiting: bool = False  # a first buy is already resting
    leaving: bool = False  # the coin is being delisted


@dataclass(slots=True)
class View:
    """What the planner sees of the account."""

    now_ms: int
    balance: float  # wallet balance without open results
    owed: float  # realised losses still counted against the unstick budget
    maker_fee: float
    coins: list[CoinView]
    round_up: bool = False  # raise first buys to the smallest order where the coin still fits


def _first_buy_is_legal(c: CoinView, s: Settings, balance: float, round_up: bool) -> bool:
    budget = s.full_budget(c.share)
    least = c.venue.smallest(c.price) * c.price
    if balance <= 0.0 or budget <= 0.0 or least <= 0.0:
        return False
    planned = balance * budget * s.entry.first_size
    return planned >= least or (round_up and fits(s, budget, balance, least))


def _may_buy_now(c: CoinView, s: Settings, now_ms: int, balance: float) -> bool:
    if c.direction is None:
        return False
    if c.last_buy_ms is None:
        return True
    w = s.wait
    minutes = w.max
    if not (w.per_exposure > 0.0 and c.position.size and c.share <= 0.0):
        used = c.position.exposure(balance) / c.share if c.position.size else 0.0
        fixed = w.base + w.per_exposure * used
        minutes = min(max(fixed + w.per_downtrend * max(-c.direction, 0.0), w.min), w.max)
    return now_ms >= c.last_buy_ms + math.ceil(minutes * 60_000.0)


def _active(s: Settings, view: View) -> set[int]:
    """Everything held, plus the best candidates for the free slots."""
    held = {i for i, c in enumerate(view.coins) if c.position.size}
    free = min(s.slots, sum(c.ready for c in view.coins)) - len(held)
    if free <= 0:
        return held
    candidates = [
        Candidate(
            i,
            c.volume,
            c.range,
            c.price / (c.averages.entry_low * (1.0 - s.entry.below_average)) - 1.0,
            c.direction,
            c.waiting,
        )
        for i, c in enumerate(view.coins)
        if c.ready
        and not c.position.size
        and not c.leaving
        and c.direction is not None
        and _first_buy_is_legal(c, s, view.balance, view.round_up)
    ]
    return held | set(choose(candidates, free, s.pick))


def plan(s: Settings, view: View) -> list[Order]:
    """The orders that should be resting: per coin, sells before buys."""
    balance, coins = view.balance, view.coins
    active = _active(s, view)
    buys: list[Order] = []
    sells: list[list[Order]] = [[] for _ in coins]
    stuck = []
    for i in sorted(active):
        c = coins[i]
        if c.position.size and c.leaving:
            sells[i].append(sell_all(i, c.position.size, c.price, c.venue))
            continue
        budget = s.full_budget(c.share)
        coin = Coin(i, s, c.venue, balance, budget, c.price, c.position, c.extremes, c.averages)
        if _may_buy_now(c, s, view.now_ms, balance):
            order = coin.buy()
            if order:
                buys.append(order)
        if c.position.size:
            order = coin.take_profit()
            if order:
                sells[i].append(order)
            stuck.append(
                Stuck(i, c.name, c.position, c.venue, c.price, c.averages.unstick_high, budget)
            )
    loss = unstick(stuck, balance, view.owed, s.total_exposure, s.unstick, view.maker_fee)
    if loss:
        sells[loss.coin].append(loss)
    for i in active:
        if sells[i] and sells[i][0].kind != STOP:
            c = coins[i]
            sells[i] = fit_sells(sells[i], c.position, c.venue)
            sells[i].sort(key=lambda o, price=c.price: (o.price / price - 1.0, _RANK[o.kind]))
    if buys:
        buys = cap_buys(
            buys,
            [c.position for c in coins],
            [c.price for c in coins],
            [c.venue for c in coins],
            balance,
            s.total_exposure,
        )
    by_coin = {order.coin: order for order in buys}
    orders = []
    for i in sorted(active):
        orders += sells[i]
        if i in by_coin:
            orders.append(by_coin[i])
    return orders
