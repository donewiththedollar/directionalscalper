"""Running averages one coin's orders and ranking depend on. Fed with completed minutes only.

Follows Passivbot by Enarjord (public domain, Unlicense). The loops are plain Python. They are
compiled when numba is installed, which the backtest needs and the live bot does not.
"""

import math

import numpy as np

from .settings import Settings

try:
    from numba import njit
except ImportError:

    def njit(**_):
        return lambda function: function


# Columns of the output: what the planner needs at each minute's close.
ENTRY_LOW, UNSTICK_HIGH, MINUTE_RANGE, HOUR_RANGE, VOLUME, RANGE, DIRECTION = range(7)
# Averages kept as (top, weight) pairs: three entry prices, three unstick prices, volume,
# ranking range, one-minute range, one-hour range.
_PRICES, _VOLUME, _RANGE, _MINUTE, _HOUR = 6, 6, 7, 8, 9


@njit(cache=True)
def _history(values, new):
    """Average over a stretch of history that then counts with full weight."""
    top = weight = 0.0
    for value in values:
        top = value + (1.0 - new) * top
        weight = 1.0 + (1.0 - new) * weight
    return top / weight


@njit(cache=True)
def _direction(closes, new, front, back, state, out):
    """Average return over root-mean-square return in a sliding window.

    Two stacks give a sliding window without ever subtracting nearly equal sums.
    `state` holds: last log price, fade of the back stack, front length, back length.
    """
    window = front.shape[0]
    for i in range(closes.shape[0]):
        log = math.log(closes[i])
        previous, state[0] = state[0], log
        n_front, n_back = int(state[2]), int(state[3])
        if not math.isnan(previous):
            value = log - previous
            if n_front + n_back == window:
                if n_front == 0:
                    mean = square = 0.0
                    fade = 1.0
                    for j in range(n_back - 1, -1, -1):
                        item = back[j, 0]
                        mean += new * item * fade
                        square += new * item * item * fade
                        front[n_front, 0] = mean
                        front[n_front, 1] = square
                        n_front += 1
                        fade *= 1.0 - new
                    n_back = 0
                    state[1] = 1.0
                n_front -= 1
            mean = square = 0.0
            if n_back:
                mean, square = back[n_back - 1, 1], back[n_back - 1, 2]
            back[n_back, 0] = value
            back[n_back, 1] = mean + new * (value - mean)
            back[n_back, 2] = square + new * (value * value - square)
            n_back += 1
            state[1] *= 1.0 - new
            state[2], state[3] = n_front, n_back
        if n_front + n_back < window:
            out[i] = math.nan
            continue
        mean = square = 0.0
        if n_front:
            mean, square = front[n_front - 1, 0], front[n_front - 1, 1]
        if n_back:
            mean = mean * state[1] + back[n_back - 1, 1]
            square = square * state[1] + back[n_back - 1, 2]
        else:
            mean, square = mean * state[1], square * state[1]
        out[i] = 0.0 if square == 0.0 else min(max(mean / math.sqrt(square), -1.0), 1.0)


@njit(cache=True)
def _minutes(candles, minute_of_day, hour_ranges, new, state, out):
    """Advance every average over completed minutes (high, low, close, volume)."""
    for i in range(candles.shape[0]):
        high, low, close, volume = candles[i]
        if (minute_of_day + i) % 60 == 0 and not math.isnan(hour_ranges[i]):
            state[_HOUR, 0] = new[_HOUR] * hour_ranges[i] + (1.0 - new[_HOUR]) * state[_HOUR, 0]
            state[_HOUR, 1] = new[_HOUR] + (1.0 - new[_HOUR]) * state[_HOUR, 1]
        span = math.log(high / low)
        quote = max(volume, 0.0) * ((high + low + close) / 3.0)
        for a in range(_HOUR):
            value = close if a < _PRICES else (quote if a == _VOLUME else span)
            state[a, 0] = new[a] * value + (1.0 - new[a]) * state[a, 0]
            state[a, 1] = new[a] + (1.0 - new[a]) * state[a, 1]
        _read(state, out[i])


@njit(cache=True)
def _read(state, out):
    p = state[:, 0] / state[:, 1]
    out[ENTRY_LOW] = min(p[0], p[1], p[2])
    out[UNSTICK_HIGH] = max(p[3], p[4], p[5])
    out[MINUTE_RANGE], out[HOUR_RANGE] = p[_MINUTE], p[_HOUR]
    out[VOLUME], out[RANGE] = p[_VOLUME], p[_RANGE]


@njit(cache=True)
def hour_ranges(high, low, minute_of_day):
    """At each full hour, the log range of the hour that just ended. Elsewhere NaN."""
    out = np.full(high.shape[0], np.nan)
    top, bottom = -np.inf, np.inf
    for i in range(high.shape[0]):
        if (minute_of_day + i) % 60 == 0:
            if i:
                out[i] = math.log(top / bottom)
            top, bottom = -np.inf, np.inf
        top, bottom = max(top, high[i]), min(bottom, low[i])
    return out


def _three(fast: float, slow: float) -> list[float]:
    return sorted((fast, slow, math.sqrt(fast * slow)))


class Tracker:
    """All averages of one coin.

    Feed it every minute since the coin's first one. It gives values once `ready_from` minutes of
    history are in; the direction needs a full window of twenty spans.
    """

    def __init__(self, settings: Settings) -> None:
        s = settings
        self.spans = [
            *_three(s.entry.fast_span, s.entry.slow_span),
            *_three(s.unstick.fast_span, s.unstick.slow_span),
            s.pick.volume_span,
            s.pick.range_span,
            s.minute_range_span,
            max(s.hour_range_span, 1.0),
        ]
        self.new = np.array([2.0 / (span + 1.0) for span in self.spans])
        self.state: np.ndarray | None = None
        window = math.ceil(s.pick.direction_span * 20.0)
        self.direction_new = 2.0 / (s.pick.direction_span + 1.0)
        self.front = np.empty((window, 2))
        self.back = np.empty((window, 3))
        self.direction_state = np.array([np.nan, 1.0, 0.0, 0.0])

    def start(self, candles: np.ndarray, hours: np.ndarray) -> np.ndarray:
        """Begin from completed minutes and completed hours' log ranges, oldest first."""
        high, low, close, volume = candles.astype(np.float64).T
        span = np.log(high / low)
        quote = np.maximum(volume, 0.0) * ((high + low + close) / 3.0)
        self.state = np.ones((10, 2))
        for a in range(_MINUTE):
            values = close if a < _PRICES else (quote if a == _VOLUME else span)
            count = min(max(math.ceil(2.0 * self.spans[a]), 1), len(values))
            self.state[a, 0] = _history(values[-count:], self.new[a])
        for a, values in ((_MINUTE, span), (_HOUR, hours)):
            top = weight = 0.0
            new = self.new[a]
            for value in values[-max(math.ceil(2.0 * self.spans[a]), 1) :]:
                top = new * value + (1.0 - new) * top
                weight = new + (1.0 - new) * weight
            self.state[a] = top, weight
        out = np.empty(6)
        _read(self.state, out)
        return out

    def direction(self, closes: np.ndarray) -> np.ndarray:
        """Directionality after each close. Must see every close once, in order."""
        out = np.empty(len(closes))
        args = self.direction_new, self.front, self.back, self.direction_state, out
        _direction(closes.astype(np.float64), *args)
        return out

    def minutes(self, candles: np.ndarray, minute_of_day: int, hours: np.ndarray) -> np.ndarray:
        """Values after each new completed minute. `hours` as from hour_ranges()."""
        out = np.empty((len(candles), 6))
        _minutes(candles.astype(np.float64), minute_of_day, hours, self.new, self.state, out)
        return out
