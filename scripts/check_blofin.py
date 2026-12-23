"""Show what BloFin says about your API key and account. Reads only, and never sends an order.

The bot needs a key made with "Connect to Third-Party Applications" and CCXT picked. Do not pick
Quantum Void Labs, those keys only work on voidx.trade. This check cannot see which one you picked.

BLOFIN_KEY=... BLOFIN_SECRET=... BLOFIN_PASSPHRASE=... python scripts/check_blofin.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from directionalscalper.blofin import REFERRAL_CODE, Blofin  # noqa: E402
from directionalscalper.exchange import CheckFailed  # noqa: E402

VARIABLES = ("BLOFIN_KEY", "BLOFIN_SECRET", "BLOFIN_PASSPHRASE")


def main() -> None:
    keys = [os.environ.get(variable, "") for variable in VARIABLES]
    if not all(keys):
        raise SystemExit(f"Set {', '.join(VARIABLES)} first.")
    try:
        facts = Blofin(*keys).key_facts()
    except CheckFailed as error:
        raise SystemExit(f"The check could not be completed: {error}") from None
    kind = "Connect to Third-Party Applications (the application has to be CCXT)"
    if not facts.third_party:
        kind = "API Transaction (choose Connect to Third-Party Applications and pick CCXT)"
    account = {None: "BloFin does not say", True: "sub-account", False: "main account"}
    referral = {"ours": REFERRAL_CODE, "empty": "empty", "other": "something else"}
    print(f"Key type:      {kind}")
    print(f"Account:       {account[facts.sub_account]}")
    print(f"Referral code: {referral[facts.referral]}")


if __name__ == "__main__":
    main()
