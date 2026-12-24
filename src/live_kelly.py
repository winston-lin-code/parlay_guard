"""Live implementation of the paper EV ≥ 10% quarter-Kelly rule."""

from decimal import Decimal, ROUND_DOWN
from typing import NamedTuple

MIN_EV = Decimal(".10")
FRACTION = Decimal(".25")
TRADE_CAP = Decimal(".02")
HAIRCUT = Decimal(".05")
CENT = Decimal(".01")


class Wallet(NamedTuple):
    equity: Decimal
    cap: Decimal


def limit_for_quote(quote, wallet):
    """Recompute EV and Kelly from the all-in US quote at the sized quantity."""
    raw = Decimal(str(quote["probability"]))
    quantity = Decimal(str(quote["quantity"]))
    cost = Decimal(str(quote["total_estimate"]))
    if (not raw.is_finite() or not quantity.is_finite() or not cost.is_finite()
            or not 0 <= raw <= 1 or quantity <= 0 or not 0 < cost < quantity):
        return Decimal(0)
    screened = max(Decimal(0), raw - HAIRCUT)
    unit = cost / quantity
    if screened + Decimal("1e-12") < unit * (1 + MIN_EV):
        return Decimal(0)
    kelly = FRACTION * (screened - unit) / (1 - unit)
    return min(wallet.cap, wallet.equity * min(TRADE_CAP, kelly)).quantize(CENT, rounding=ROUND_DOWN)
