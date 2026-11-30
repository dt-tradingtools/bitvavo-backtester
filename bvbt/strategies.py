"""Rule-based strategies.

A strategy returns the target share of equity to hold in the coin (0.0 = all cash,
1.0 = fully invested) or None to keep the current position. It only ever sees
candles[0..i], so it cannot peek into the future.
"""

from __future__ import annotations

from .data import Candle


class Strategy:
    name = "base"
    warmup = 1  # candles needed before the first decision

    def target(self, candles: list[Candle], i: int, exposure: float) -> float | None:
        raise NotImplementedError

    def describe(self) -> str:
        return self.name


def _closes(candles: list[Candle], i: int, n: int) -> list[float]:
    return [c.close for c in candles[max(0, i - n + 1): i + 1]]


def sma(candles: list[Candle], i: int, n: int) -> float | None:
    window = _closes(candles, i, n)
    return sum(window) / n if len(window) == n else None


def rsi(candles: list[Candle], i: int, period: int = 14) -> float | None:
    """Wilder RSI computed over a window of 10x the period (close enough to the full-history value)."""
    window = _closes(candles, i, period * 10 + 1)
    if len(window) < period + 1:
        return None
    changes = [b - a for a, b in zip(window, window[1:])]
    gain = sum(max(d, 0) for d in changes[:period]) / period
    loss = sum(max(-d, 0) for d in changes[:period]) / period
    for d in changes[period:]:
        gain = (gain * (period - 1) + max(d, 0)) / period
        loss = (loss * (period - 1) + max(-d, 0)) / period
    if loss == 0:
        return 100.0
    return 100 - 100 / (1 + gain / loss)


class BuyAndHold(Strategy):
    name = "buyhold"

    def target(self, candles, i, exposure):
        return 1.0


class SmaCross(Strategy):
    def __init__(self, fast: int = 20, slow: int = 50):
        if fast >= slow:
            raise ValueError("sma: fast period must be smaller than slow period")
        self.fast, self.slow = fast, slow
        self.warmup = slow

    def target(self, candles, i, exposure):
        return 1.0 if sma(candles, i, self.fast) > sma(candles, i, self.slow) else 0.0

    def describe(self):
        return f"sma:{self.fast},{self.slow}"


class RsiReversion(Strategy):
    """Buy when oversold, sell when overbought, otherwise keep the position."""

    def __init__(self, period: int = 14, low: float = 30, high: float = 70):
        self.period, self.low, self.high = period, low, high
        self.warmup = period * 3

    def target(self, candles, i, exposure):
        value = rsi(candles, i, self.period)
        if value is None:
            return None
        if value < self.low:
            return 1.0
        if value > self.high:
            return 0.0
        return None

    def describe(self):
        return f"rsi:{self.period},{self.low:g},{self.high:g}"


class Breakout(Strategy):
    """Donchian breakout: buy above the highest high of n candles, exit below the lowest low of n/2."""

    def __init__(self, n: int = 20, exit_n: int | None = None):
        self.n = n
        self.exit_n = exit_n or max(2, n // 2)
        self.warmup = n + 1

    def target(self, candles, i, exposure):
        previous = candles[i - self.n: i]
        close = candles[i].close
        if close > max(c.high for c in previous):
            return 1.0
        if close < min(c.low for c in previous[-self.exit_n:]):
            return 0.0
        return None

    def describe(self):
        return f"breakout:{self.n},{self.exit_n}"


def _numbers(args: str) -> list[float]:
    return [float(x) for x in args.split(",") if x.strip()] if args else []


def parse_strategy(spec: str, **claude_options) -> Strategy:
    """Build a strategy from a spec like 'sma:20,50', 'rsi:14,30,70', 'breakout:20', 'buyhold', 'claude'."""
    name, _, args = spec.partition(":")
    nums = _numbers(args)
    name = name.strip().lower()
    if name == "buyhold":
        return BuyAndHold()
    if name == "sma":
        return SmaCross(*(int(x) for x in nums))
    if name == "rsi":
        period = int(nums[0]) if nums else 14
        return RsiReversion(period, *nums[1:3])
    if name == "breakout":
        return Breakout(*(int(x) for x in nums))
    if name == "claude":
        from .claude_strategy import ClaudeStrategy
        return ClaudeStrategy(**claude_options)
    raise ValueError(f"Unknown strategy '{spec}'. Use buyhold, sma:F,S, rsi:P,LOW,HIGH, breakout:N or claude")
