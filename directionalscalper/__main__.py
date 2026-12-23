"""Start the bot: python -m directionalscalper --config configs/low.json"""

import argparse
import json
import logging
import os
import time
from pathlib import Path

from .blofin import Blofin
from .bybit import Bybit
from .live import Bot, Memory, NotStarted, run
from .settings import load

EXCHANGES = {
    "blofin": (Blofin, ["BLOFIN_KEY", "BLOFIN_SECRET", "BLOFIN_PASSPHRASE"]),
    "bybit": (Bybit, ["BYBIT_KEY", "BYBIT_SECRET"]),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/low.json"))
    parser.add_argument("--exchange", choices=EXCHANGES, help="instead of the one in the config")
    parser.add_argument("--live", action="store_true", help="really place orders")
    parser.add_argument("--demo", action="store_true", help="BloFin demo trading, Bybit testnet")
    parser.add_argument("--balance", type=float, default=1000.0, help="pretend USDT without --live")
    parser.add_argument("--state", type=Path, help="default: data/<exchange>.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    raw = json.loads(args.config.read_text())
    settings = load(args.config)
    name = args.exchange or raw["exchange"]
    if name not in EXCHANGES:
        parser.error(f"unknown exchange {name!r} in {args.config}")
    kind, variables = EXCHANGES[name]
    keys = []
    if args.live:
        keys = [os.environ.get(variable, "") for variable in variables]
        if not all(keys):
            parser.error(f"--live needs {', '.join(variables)} in the environment")
    suffix = ("-demo" if args.demo else "") + ("" if args.live else "-dry")
    state = args.state or Path(f"data/{name}{suffix}.json")
    state.parent.mkdir(parents=True, exist_ok=True)
    memory = Memory(state, settings.unstick.memory_span, int(time.time() * 1000))
    balance = None if args.live else args.balance
    exchange = kind(*keys, demo=args.demo)
    try:
        run(Bot(settings, raw["symbols"], exchange, memory, raw["maker_fee"], balance))
    except NotStarted as error:
        raise SystemExit(f"Not started. {error}") from None


if __name__ == "__main__":
    main()
