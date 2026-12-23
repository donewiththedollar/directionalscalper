# Directional Scalper

**Rebound** is one long-only strategy for USDT perpetual futures, in two sizes: **Rebound Low** (the
default) and **Rebound Medium**. It is made for **BloFin**, and Bybit works too. It buys a coin after
a drop and a small bounce, adds in steps if the coin keeps falling, and sells after a rise and a
small pullback. It holds up to ten coins at once, picked every minute from a list.

**Live trading on BloFin only works with an account opened through this link:
<https://partner.blofin.com/d/quantumvoidlabs>.** The bot checks this when it starts and does not
trade otherwise. The project earns a commission from these accounts. Printing decisions, BloFin demo
trading and Bybit work without it.

Any balance and any coin list can run. **We recommend at least 1,000 USDT, and at least ten coins on
medium.** In the backtest, 100 and 250 USDT lost money on one of the two coin lists, and medium with
only five coins was wiped out once in six tries.

It never uses a normal stop loss. Losing positions are held and sold off slowly. That is where the
profit comes from, and it is also why the account can fall very far.

> [!CAUTION]
> **You can lose everything.** Read the worst drops below before you use this. The live part has
> been tested against recorded data and a pretend exchange, **not with real money**.

## What the backtest says

April 2021 to December 2026, on one-minute candles, after fees and slippage, starting with 100,000
USDT. Coins that were later delisted are included. **List B is the fairer guide.** The strategy
was tuned on list A over these same years, which flatters list A. List B is a different set of coins
that was run once, after the sizes were fixed.

| | Low, list A | Low, list B | Medium, list A | Medium, list B |
| --- | ---: | ---: | ---: | ---: |
| Most it may hold, times the account | 0.55 | 0.55 | 1.05 | 1.05 |
| Profit per year | +17.9% | +8.4% | +37.3% | +20.5% |
| **Worst drop from a peak** | **-27%** | **-45%** | **-49%** | **-76%** |
| Profit per year, doubled costs | +15.9% | +9.3% | +34.3% | +18.7% |
| 2021 (from April) | +51% | +43% | +125% | +97% |
| 2022 | +18% | **-35%** | +35% | **-71%** |
| 2023 | +7% | +21% | +14% | +110% |
| 2024 | +9% | +27% | +19% | +66% |
| 2025 | +9% | +7% | +18% | +21% |
| 2026 (to 20 December) | +13% | +4% | +26% | +22% |

**What this means:** on medium, an account of 10,000 can shrink to about 1,700 (seen in the run with
BloFin's order sizes below). On low, it can shrink to about 5,500. On list B, both sizes lost money
in 2022 and only got back to where they were around the end of 2024.

**Bigger sizes get wiped out.** At 1.6 times the account the same strategy did well on list A and
lost everything on list B in November 2022. Raising `total_exposure` is the quickest way to lose the
account.

**Do not space the buys closer together.** With the four `entry.drop` values 20% smaller, medium lost
63% on list B over the whole period, and was down 90% at its worst.

What the backtest leaves out: funding payments, orders that only fill in part, exchange outages, and
your own orders moving the price. Most of the coins are ones that are still traded today, so
the past looks better than it was.

**The backtest uses Binance candles, not BloFin's.** On the day we compared them, the two prices were
0.03% apart in a typical minute. BloFin is a much smaller market, though: a typical coin on the list
trades about 2% of its Binance volume there. Expect some differences in which orders fill.

**BloFin's fees** are 0.02% for resting orders and 0.06% for market orders. The table assumes 0.04% and
0.055%. With BloFin's fees and order sizes, the same 100,000 USDT gave Low +19% and +13% a year (lists
A and B, worst drops 26% and 40%) and Medium +39% and +32% (49% and 61%). Do not count on the higher
numbers: small changes in which orders fill move list B a lot.

## Any account size, any coins

The backtest started with 100,000 USDT, but the bot fits itself to the account:

- A small account holds fewer coins at once. The number grows with the balance, up to ten.
- If a first buy would be smaller than the exchange's smallest order, it is raised to that order.
- A coin whose smallest order is too big for the account is skipped until the balance is big enough.
- `symbols` can be any list, down to a single coin. The total cap stays the same, so with one coin all
  of it goes into that coin.

At the start the bot prints your balance, how many coins it will hold at once, and which ones it
skips. Below 1,000 USDT, and on medium with fewer than ten coins, it prints a warning and starts
anyway. It only refuses when not even one coin fits, and then it says what balance would.

**Small accounts can lose money.** Profit per year and worst drop on list B, by starting balance, with
BloFin's fees and order sizes:

| Start, USDT | Low | Medium |
| ---: | ---: | ---: |
| 100 | **-8%**, drop 62% | **-10%**, drop 83% |
| 250 | **-8%**, drop 58% | **-22%**, drop 91% |
| 500 | +1%, drop 51% | +10%, drop 87% |
| 1,000 | +12%, drop 45% | +25%, drop 72% |
| 2,500 | +15%, drop 33% | +37%, drop 65% |
| 5,000 | +16%, drop 34% | +38%, drop 59% |
| 10,000 | +18%, drop 34% | +28%, drop 83% |

On list A every balance from 100 USDT up made money. On list B, 500 USDT was the smallest that did,
and only just on Low. A tiny account buys in coarser steps and has to hold fewer coins when prices are
high, so one bad coin hurts it more.

**Few coins are riskier than many.** We also drew random short lists, starting with 1,000 USDT. With 10
or 20 coins all 24 runs made money, between +4% and +52% a year. With 5 coins, two of the six Medium
runs failed: one **lost 91%** and one was **wiped out**, because in 2021 and 2022 only one coin of its
list was trading yet and it held nothing else. Low made money on all six. We recommend
ten coins or more on Medium.

None of the runs came near a margin call: the margin the exchange requires never went above 8% of
the account. The danger is coins that fall and never come back.

## Try it

```bash
pip install -r requirements.txt
python -m directionalscalper --config configs/low.json --balance 1000
```

This only prints what it would do with 1,000 USDT on BloFin. It needs no API key. Starting takes
several minutes, because it first loads five weeks of candles for every coin.

### BloFin

Open your account through <https://partner.blofin.com/d/quantumvoidlabs>. Live trading only works with
an account opened that way, the bot checks it when it starts, and the project earns a commission from
it.

Create an API key: choose **Connect to Third-Party Applications**, not *API Transaction*, and pick
**CCXT**. Do not pick Quantum Void Labs, because those keys only work on voidx.trade. BloFin refuses
this bot's orders from any other key. Give it the **Read** and **Trade** permissions, not Transfer or
Withdraw. BloFin gives you a key and a secret, and you choose a passphrase. Set the account to cross
margin; the bot refuses to start on isolated margin and says which coin is the problem.

```bash
export BLOFIN_KEY=... BLOFIN_SECRET=... BLOFIN_PASSPHRASE=...
python -m directionalscalper --config configs/low.json --demo --live   # BloFin demo trading first
python -m directionalscalper --config configs/low.json --live
```

`python scripts/check_blofin.py` shows what the bot finds out about your key and account. It only
reads.

If BloFin does not accept your key in demo trading, create one in its demo mode.

Orders on BloFin carry CCXT's broker code, which is built in and has to match your key. Only demo
trading goes without it. This project's own broker code is on Bybit orders only.

### Bybit

Use a unified account with cross margin and a key that can trade but not withdraw:

```bash
export BYBIT_KEY=... BYBIT_SECRET=...
python -m directionalscalper --config configs/low.json --exchange bybit --demo --live   # testnet
python -m directionalscalper --config configs/low.json --exchange bybit --live
```

Orders on Bybit carry this project's broker code, which is built in.

Bybit's smallest order is 5 USDT, so a small account holds fewer coins there than on BloFin.

### Good to know

- Use a separate sub-account. One-way mode and hedge mode both work. The bot only touches the long
  side and its own orders.
- Set the leverage of every coin to at least 3x yourself. The bot does not change it. Leverage only
  decides how much margin is set aside; `total_exposure` decides how much is bought.
- `data/blofin.json` remembers losses and recent fills. Keep it between restarts.
- When the exchange announces that a coin will be delisted, sell it and take it out of `symbols`.
- With 36 coins the bot needs 10 to 20 seconds after each minute to collect the new candles, because
  BloFin limits how fast it may ask. The backtest reacts at once.
- If the bot stops, resting orders stay on the exchange and nothing manages your positions.

## Check the numbers yourself

```bash
python scripts/get_candles.py --list A                        # public Binance candles, about 2 GB
python scripts/backtest.py --config configs/low.json --list A   # about half an hour
```

`--list B` is the second set of coins and `--costs 2` doubles fees and slippage. `--blofin` uses
BloFin's fees and smallest orders and fits the number of coins to `--balance`.
`python -m pytest` runs the tests.

## What is in here

| Path | What it does |
| --- | --- |
| `configs/` | the two sizes; only `total_exposure` differs |
| `directionalscalper/plan.py` | one decision: which orders should rest right now |
| `directionalscalper/orders.py`, `risk.py`, `pick.py` | prices and sizes, loss budget and total cap, coin choice |
| `directionalscalper/fit.py` | fits the number of coins and the first buys to the balance |
| `directionalscalper/live.py` | the live loop |
| `directionalscalper/exchange.py`, `blofin.py`, `bybit.py` | what the bot needs from an exchange, and the two exchanges |
| `directionalscalper/backtest.py`, `scripts/` | the backtest and the candle download |

The older strategies are in the `old_strategies/` folder. They are not maintained and not tested.

## Credit and license

The order logic follows [Passivbot](https://github.com/enarjord/passivbot) by Enarjord, which is in
the public domain (Unlicense). Directional Scalper is MIT licensed.
