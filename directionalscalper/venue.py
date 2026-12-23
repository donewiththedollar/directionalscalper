"""Price and quantity rounding on the venue's grid.

Order logic follows Passivbot by Enarjord (public domain, Unlicense).

Venue steps are decimal and floats are binary, so a value that sits on a step can land on the
wrong side when divided. Close to a boundary the decimal digits decide.
"""

import math
from fractions import Fraction
from functools import lru_cache

NEAREST, DOWN, UP = 0, -1, 1
EPS = 2.0**-52
_EXACT = 2.0**53


def whole(x: float) -> float:
    """Nearest whole number, halves away from zero."""
    low = math.floor(abs(x))
    return math.copysign(low + (abs(x) - low >= 0.5), x)


def _apply(units: float, mode: int) -> float:
    if mode == NEAREST:
        return whole(units)
    return float(math.floor(units) if mode == DOWN else math.ceil(units))


@lru_cache(maxsize=4096)
def _scale(step: float) -> tuple[float, float] | None:
    """The step as (whole number, power of ten)."""
    power = 1.0
    for _ in range(16):
        top = whole(step * power)
        if 1.0 <= top < 2.0**50 and step == top / power:
            return top, power
        power *= 10.0
    return None


def _on_grid(value: float, scale: tuple[float, float] | None) -> bool:
    if scale is None:
        return False
    top, power = scale
    count = whole(value * power)
    return abs(count) < 2.0**50 and value == count / power and count % top == 0.0


def _decimal(x: float) -> Fraction:
    return Fraction(repr(x))


def fma(a: float, b: float, c: float) -> float:
    """a * b + c with a single rounding."""
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def steps_to_value(count: float, step: float) -> float:
    scale = _scale(step)
    if scale:
        top = count * scale[0]
        if abs(top) < _EXACT:
            return top / scale[1]
    return count * step


def whole_steps(value: float, step: float) -> float:
    return whole(value / step)


def round_to(value: float, step: float, mode: int) -> float:
    """Round onto the grid."""
    units = value / step
    count = _apply(units, mode)
    part = units - math.floor(units)
    edge = abs(part - 0.5) if mode == NEAREST else min(part, 1.0 - part)
    if edge <= 4.0 * EPS * abs(units):
        if _on_grid(value, _scale(step)):
            return value
        ratio = _decimal(value) / _decimal(step)
        if mode == NEAREST:
            low = math.floor(abs(ratio))
            exact = low + (abs(ratio) - low >= Fraction(1, 2))
            count = math.copysign(float(exact), ratio)
        elif ratio.denominator == 1:
            count = float(ratio)
    return steps_to_value(count, step)


def snap(value: float, step: float, mode: int) -> float:
    """Like round_to, but float noise next to a step counts as being on it."""
    if mode == NEAREST:
        return round_to(value, step, mode)
    count = whole_steps(value, step)
    near = count * step
    if abs(value - near) <= EPS * max(abs(value), abs(near)) * 4.0:
        return steps_to_value(count, step)
    return round_to(value, step, mode)


def price_at_distance(base: float, first: float, second: float, step: float, mode: int) -> float:
    """base * (1 + first + second) on the grid."""
    target = fma(base, first + second, base)
    nearest = steps_to_value(whole_steps(target, step), step)
    reach = 8.0 * EPS * max(abs(base), abs(target)) * (1.0 + abs(first) + abs(second))
    if abs(target - nearest) <= reach:
        exact = _decimal(base) * (1 + _decimal(first) + _decimal(second))
        if (exact / _decimal(step)).denominator == 1:
            return float(exact)
    if target == nearest:
        return nearest
    return steps_to_value(_apply(target / step, mode), step)


def scaled_size(size: float, factor: float, step: float) -> float:
    """size * factor to the nearest step, with the size taken as whole steps."""
    if not _on_grid(size, _scale(step)):
        return size * factor
    units = whole_steps(size, step)
    product = units * factor
    if abs(math.floor(product) + 0.5 - product) <= EPS * abs(product) * 4.0:
        exact = _decimal(units) * _decimal(factor)
        low = math.floor(exact)
        return steps_to_value(float(low + (exact - low >= Fraction(1, 2))), step)
    return whole(product) * step


def size_gap(total: float, held: float, step: float) -> float:
    """total - held, rounded down to a step."""
    scale = _scale(step)
    if _on_grid(total, scale) and _on_grid(held, scale):
        gap = whole_steps(total, step) - whole_steps(held, step)
        return steps_to_value(max(gap, 0.0), step)
    return round_to(total - held, step, DOWN)
