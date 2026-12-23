"""Download the public one-minute candles the backtest needs from data.binance.vision.

python scripts/get_candles.py            both coin lists, about 4 GB on disk
python scripts/get_candles.py --list A   one list
"""

import argparse
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://data.binance.vision/data/futures/um"
MINUTE_MS = 60_000
DAY_MS = 86_400_000


def fetch(url: str) -> np.ndarray | None:
    """Rows of (open time, high, low, close, volume), or None when the file does not exist."""
    for attempt in range(6):
        try:
            reply = requests.get(url, timeout=60)
            if reply.status_code == 404:
                return None
            if reply.ok:
                break
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f"could not download {url}")
    with zipfile.ZipFile(io.BytesIO(reply.content)) as archive:
        lines = archive.read(archive.namelist()[0]).decode().splitlines()
    rows = [line.split(",")[:6] for line in lines if line[:1].isdigit()]
    table = np.array(rows, dtype=np.float64)[:, [0, 2, 3, 4, 5]]
    table[:, 0] = np.where(table[:, 0] > 1e14, table[:, 0] // 1000, table[:, 0])
    return table


def months(first: date, last: date) -> list[date]:
    found, day = [], first.replace(day=1)
    while day <= last:
        found.append(day)
        day = (day + timedelta(days=32)).replace(day=1)
    return found


def holes(table: np.ndarray, first: date, last: date, name: str) -> list[np.ndarray]:
    """Some monthly files miss whole days, 26 February 2022 for one. The daily files have them."""
    days, counts = np.unique(table[:, 0] // DAY_MS, return_counts=True)
    whole = set(days[counts == DAY_MS // MINUTE_MS])
    day, found = first, []
    while day <= last and day.month == first.month:
        if (day - date(1970, 1, 1)).days not in whole:
            extra = fetch(f"{BASE}/daily/{name}{day}.zip")
            if extra is not None:
                found.append(extra)
        day += timedelta(days=1)
    return found


def download(symbol: str, first_ms: int, last_ms: int) -> np.ndarray:
    first, last = (datetime.fromtimestamp(t / 1000, UTC).date() for t in (first_ms, last_ms))
    parts = []
    for month in months(first, last):
        name = f"klines/{symbol}/1m/{symbol}-1m-"
        table = fetch(f"{BASE}/monthly/{name}{month:%Y-%m}.zip")
        if table is not None:
            listed = datetime.fromtimestamp(table[0, 0] / 1000, UTC).date()
            day = max(month if parts else listed, first)
            parts += [table, *holes(table, day, last, name)]
            continue
        if not parts and month < last.replace(day=1):
            continue  # not listed yet
        day = max(month, first)
        while day <= last and day.month == month.month:
            table = fetch(f"{BASE}/daily/{name}{day}.zip")
            if table is not None:
                parts.append(table)
            day += timedelta(days=1)
    rows = np.concatenate(parts)
    rows = rows[np.unique(rows[:, 0], return_index=True)[1]]
    return rows[(rows[:, 0] >= first_ms) & (rows[:, 0] <= last_ms)]


def fill(rows: np.ndarray) -> tuple[int, np.ndarray, int]:
    """No gaps: a missing minute repeats the last close with zero volume."""
    first = int(rows[0, 0])
    at = ((rows[:, 0] - first) // MINUTE_MS).astype(int)
    table = np.full((at[-1] + 1, 4), np.nan, np.float32)
    table[at] = rows[:, 1:]
    missing = np.isnan(table[:, 2])
    seen = np.maximum.accumulate(np.where(missing, 0, np.arange(len(table))))
    table[missing, :3] = table[seen[missing], 2][:, None]
    table[missing, 3] = 0.0
    return first, table, int(missing.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", choices=["A", "B"], action="append")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "candles")
    args = parser.parse_args()
    setup = json.loads((ROOT / "backtest" / "coins.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    coins = {c["symbol"]: c for name in args.list or ["A", "B"] for c in setup["lists"][name]}
    coins.setdefault("BTCUSDT", {"symbol": "BTCUSDT"})

    def one(coin: dict) -> str:
        path = args.out / f"{coin['symbol']}.npz"
        if path.exists():
            return f"{coin['symbol']}: already here"
        last = coin.get("last_minute", setup["last_minute"])
        first, table, missing = fill(download(coin["symbol"], setup["first_minute"], last))
        part = path.with_suffix(".part.npz")
        np.savez_compressed(part, first=first, candles=table)
        part.rename(path)
        return f"{coin['symbol']}: {len(table)} minutes, {missing} filled"

    with ThreadPoolExecutor(8) as pool:
        for line in pool.map(one, coins.values()):
            print(line, flush=True)


if __name__ == "__main__":
    sys.exit(main())
