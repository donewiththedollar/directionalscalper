"""Reproduce the published backtest of one risk level on one coin list.

    python scripts/backtest.py --config configs/low.json --list A

Run scripts/get_candles.py first. A full run takes roughly half an hour. `--days 60` gives a
quick look at the first two months.

`--blofin` uses BloFin's fees and smallest orders and fits the number of coins to the balance, as
the bot does. `--balance 500 --blofin` shows what a small account would have done.
"""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from directionalscalper.backtest import MINUTE_MS, Backtest, Costs, Listing  # noqa: E402
from directionalscalper.orders import Venue  # noqa: E402
from directionalscalper.settings import load  # noqa: E402

DAY = 1440
ROOT = Path(__file__).resolve().parents[1]


def venue_of(coin: dict, blofin: dict | None) -> Venue:
    if blofin is None:
        return Venue(coin["price_step"], coin["qty_step"], coin["min_qty"], coin["min_cost"])
    if "blofin" in coin:
        return Venue(**coin["blofin"], min_cost=0.0)
    least = blofin["median_smallest_order"]
    return Venue(coin["price_step"], coin["qty_step"], coin["qty_step"], least)


def listings(
    setup: dict, name: str, folder: Path, minutes: int, start: int, blofin: dict | None
) -> list[Listing]:
    found = []
    for coin in setup["lists"][name]:
        with np.load(folder / f"{coin['symbol']}.npz") as saved:
            first = (int(saved["first"]) - setup["first_minute"]) // MINUTE_MS
            candles = saved["candles"][: max(minutes - first, 0)]
        if not len(candles):
            continue
        ready = max(first + setup["warmup_minutes"], start)
        found.append(
            Listing(coin["coin"], venue_of(coin, blofin), first, candles, ready, coin["margin"])
        )
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "low.json")
    parser.add_argument("--list", choices=["A", "B"], default="A")
    parser.add_argument("--balance", type=float, default=100_000.0)
    parser.add_argument("--costs", type=float, default=1.0, help="2 doubles fees and slippage")
    parser.add_argument("--blofin", action="store_true", help="BloFin fees and order sizes")
    parser.add_argument("--coins", help="only these, for example BTC,ETH,SOL")
    parser.add_argument("--days", type=float, help="stop after this many days")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "candles")
    parser.add_argument("--fills", type=Path, help="write every fill to this csv file")
    args = parser.parse_args()

    settings = load(args.config)
    setup = json.loads((ROOT / "backtest" / "coins.json").read_text())
    origin = setup["first_minute"]
    begin = int(datetime.fromisoformat(setup["start"]).replace(tzinfo=UTC).timestamp() * 1000)
    start = (begin - origin) // MINUTE_MS
    minutes = (setup["last_minute"] - origin) // MINUTE_MS + 1
    if args.days:
        minutes = min(minutes, start + int(args.days * DAY))
    if args.coins:
        chosen = args.coins.split(",")
        setup["lists"][args.list] = [c for c in setup["lists"][args.list] if c["coin"] in chosen]
    blofin = setup["blofin"] if args.blofin else None
    fees = {k: blofin[k] for k in ("maker_fee", "taker_fee")} if blofin else {}
    costs = Costs(**fees).times(args.costs)
    coins = listings(setup, args.list, args.data, minutes, start, blofin)
    print(f"{args.config.stem}, list {args.list}: {len(coins)} coins from {setup['start']}")

    run = Backtest(
        settings, coins, origin, minutes, start - 1, args.balance, costs, adapt=args.blofin
    )
    clock, peak, worst, worst_at, years = time.time(), args.balance, 0.0, start, {}
    equity = args.balance
    for k, equity in run.run():
        peak = max(peak, equity)
        if 1.0 - equity / peak > worst:
            worst, worst_at = 1.0 - equity / peak, k
        if k % DAY == 0:
            year = datetime.fromtimestamp((origin + k * MINUTE_MS) / 1000, UTC).year
            years[year] = equity
            if k % (30 * DAY) < DAY:
                print(f"  day {(k - start) // DAY}: {equity:,.0f}", flush=True)
    when = datetime.fromtimestamp((origin + worst_at * MINUTE_MS) / 1000, UTC)
    span = (minutes - start) / DAY / 365.25
    growth = max(equity / args.balance, 0.0)
    print(f"result: {args.balance:,.0f} -> {equity:,.0f}, {growth ** (1 / span) - 1:+.1%} a year")
    print(f"worst drop: {worst:.1%} on {when:%Y-%m-%d}, {len(run.fills)} fills")
    if run.liquidated:
        print("LIQUIDATED: the exchange would have closed the account, everything is lost")
    print(f"highest maintenance margin: {run.margin_use:.0%} of equity (100% is liquidation)")
    print(f"coins traded: {len({f.coin for f in run.fills})}, {time.time() - clock:.0f} s")
    before = args.balance
    for year, value in years.items():
        print(f"  {year}: {value / before - 1:+.1%}")
        before = value
    if args.fills:
        lines = ["time,coin,qty,price,kind,pnl,fee,balance"]
        for f in run.fills:
            stamp = datetime.fromtimestamp((origin + f.minute * MINUTE_MS) / 1000, UTC)
            name = coins[f.coin].name
            lines.append(
                f"{stamp:%Y-%m-%dT%H:%M},{name},{f.qty},{f.price},{f.kind},{f.pnl},{f.fee},{f.balance}"
            )
        args.fills.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
