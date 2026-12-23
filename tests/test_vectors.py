"""Recorded decisions of the reference engine must be reproduced exactly."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from directionalscalper.orders import Averages, Extremes, Position, Venue
from directionalscalper.plan import CoinView, View, plan
from directionalscalper.settings import parse

DATA = json.loads((Path(__file__).parent / "vectors" / "base.json").read_text())


def views():
    settings = parse(DATA["settings"])
    keys = DATA["columns"]
    for decision in DATA["decisions"]:
        coins = []
        for raw, listed in zip(decision["coins"], DATA["venues"]):
            row = {k: math.nan if v is None else v for k, v in zip(keys, raw)}
            listed = dict(listed)
            coins.append(
                CoinView(
                    name=listed.pop("name"),
                    venue=Venue(**listed),
                    price=row["price"],
                    ready=row["ready"] == 1,
                    leaving=row["leaving"] == 1,
                    share=row["share"],
                    position=Position(float(row["size"]), float(row["entry"])),
                    extremes=Extremes(
                        *(float(row[k]) for k in ("low", "bounce_high", "high", "pullback_low"))
                    ),
                    last_buy_ms=None if math.isnan(row["last_buy_ms"]) else row["last_buy_ms"],
                    averages=Averages(
                        entry_low=row["entry_low"],
                        unstick_high=row["unstick_high"],
                        minute_range=row["minute_range"],
                        hour_range=row["hour_range"],
                    ),
                    volume=row["volume"],
                    range=row["range"],
                    direction=None if math.isnan(row["direction"]) else row["direction"],
                    waiting=row["waiting"] == 1,
                )
            )
        view = View(
            decision["now_ms"],
            decision["balance"],
            decision["owed"],
            DATA["maker_fee"],
            coins,
        )
        yield replace(settings, total_exposure=decision["total_exposure"]), view, decision["orders"]


@pytest.mark.parametrize("case", range(len(DATA["decisions"])))
def test_orders_match_exactly(case):
    settings, view, expected = list(views())[case]
    got = [[o.coin, o.qty, o.price, o.kind] for o in plan(settings, view)]
    assert got == expected
