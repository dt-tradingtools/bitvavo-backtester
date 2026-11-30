"""Long-only spot backtest engine.

Rules that keep results honest:
- A strategy decides on the CLOSE of candle i and the order fills at the OPEN of candle i+1
  (no look-ahead).
- Every fill pays the exchange fee and a slippage allowance.
- The benchmark is buy-and-hold from the same first possible fill, with the same costs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .data import DAY_MS, INTERVAL_MS, Candle

MIN_ORDER_EUR = 5.0  # Bitvavo's minimum order size is around 5 EUR


@dataclass
class Costs:
    fee_rate: float = 0.0025  # Bitvavo taker fee at low volume
    slippage: float = 0.0005


@dataclass
class Trade:
    ts: int
    side: str
    price: float
    qty: float
    notional: float
    fee: float


class Portfolio:
    def __init__(self, cash: float, costs: Costs):
        self.cash = cash
        self.qty = 0.0
        self.costs = costs
        self.fees_paid = 0.0
        self.trades: list[Trade] = []
        self.closed_pnls: list[float] = []  # profit of each completed round trip (flat -> long -> flat)
        self._round_cost = 0.0
        self._round_proceeds = 0.0

    def equity(self, price: float) -> float:
        return self.cash + self.qty * price

    def exposure(self, price: float) -> float:
        eq = self.equity(price)
        return 0.0 if eq <= 0 else self.qty * price / eq

    def rebalance(self, target: float, price: float, ts: int, min_change: float = 0.02) -> Trade | None:
        """Move the share of equity held in the coin towards `target` (0..1)."""
        target = min(max(float(target), 0.0), 1.0)
        eq = self.equity(price)
        if eq <= 0:
            return None
        current = self.exposure(price)
        if target == 0.0 and self.qty > 0:
            return self._sell(self.qty, price, ts)
        if abs(target - current) < min_change:
            return None
        if target > current:
            wanted = target * eq - self.qty * price
            notional = min(wanted, self.cash / (1 + self.costs.fee_rate))
            if notional < MIN_ORDER_EUR:
                return None
            return self._buy(notional, price, ts)
        qty = min(self.qty, (self.qty * price - target * eq) / price)
        if qty * price < MIN_ORDER_EUR:
            return None
        return self._sell(qty, price, ts)

    def _buy(self, notional: float, price: float, ts: int) -> Trade:
        fill = price * (1 + self.costs.slippage)
        qty = notional / fill
        fee = notional * self.costs.fee_rate
        self.cash -= notional + fee
        self.qty += qty
        self.fees_paid += fee
        self._round_cost += notional + fee
        trade = Trade(ts, "buy", fill, qty, notional, fee)
        self.trades.append(trade)
        return trade

    def _sell(self, qty: float, price: float, ts: int) -> Trade:
        fill = price * (1 - self.costs.slippage)
        notional = qty * fill
        fee = notional * self.costs.fee_rate
        self.cash += notional - fee
        self.qty -= qty
        if self.qty * price < 0.01:  # treat dust as flat
            self.qty = 0.0
        self.fees_paid += fee
        self._round_proceeds += notional - fee
        if self.qty == 0.0:
            self.closed_pnls.append(self._round_proceeds - self._round_cost)
            self._round_cost = self._round_proceeds = 0.0
        trade = Trade(ts, "sell", fill, qty, notional, fee)
        self.trades.append(trade)
        return trade

    def to_dict(self) -> dict:
        return {
            "cash": self.cash, "qty": self.qty, "fees_paid": self.fees_paid,
            "closed_pnls": self.closed_pnls, "round_cost": self._round_cost,
            "round_proceeds": self._round_proceeds,
            "trades": [t.__dict__ for t in self.trades],
        }

    @classmethod
    def from_dict(cls, data: dict, costs: Costs) -> "Portfolio":
        pf = cls(data["cash"], costs)
        pf.qty = data["qty"]
        pf.fees_paid = data["fees_paid"]
        pf.closed_pnls = list(data["closed_pnls"])
        pf._round_cost = data["round_cost"]
        pf._round_proceeds = data["round_proceeds"]
        pf.trades = [Trade(**t) for t in data["trades"]]
        return pf


@dataclass
class Result:
    strategy: str
    market: str
    interval: str
    initial_cash: float
    equity: list[tuple[int, float]]
    benchmark: list[tuple[int, float]]
    portfolio: Portfolio
    metrics: dict = field(default_factory=dict)
    benchmark_metrics: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def compute_metrics(equity: list[tuple[int, float]], initial: float, interval: str,
                    portfolio: Portfolio | None = None) -> dict:
    if not equity:
        return {}
    final = equity[-1][1]
    years = (equity[-1][0] - equity[0][0]) / (365 * DAY_MS)
    peak, max_dd = equity[0][1], 0.0
    returns = []
    for (_, prev), (_, cur) in zip(equity, equity[1:]):
        if prev > 0:
            returns.append(cur / prev - 1)
    for _, value in equity:
        peak = max(peak, value)
        if peak > 0:
            max_dd = max(max_dd, 1 - value / peak)
    sharpe = None
    if len(returns) > 2:
        mean = sum(returns) / len(returns)
        var = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
        if var > 0:
            bars_per_year = 365 * DAY_MS / INTERVAL_MS[interval]
            sharpe = mean / math.sqrt(var) * math.sqrt(bars_per_year)
    metrics = {
        "final_equity": final,
        "total_return": final / initial - 1,
        "cagr": (final / initial) ** (1 / years) - 1 if years > 0.05 and final > 0 else None,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
    }
    if portfolio is not None:
        wins = [p for p in portfolio.closed_pnls if p > 0]
        metrics.update({
            "trades": len(portfolio.trades),
            "round_trips": len(portfolio.closed_pnls),
            "win_rate": len(wins) / len(portfolio.closed_pnls) if portfolio.closed_pnls else None,
            "fees_paid": portfolio.fees_paid,
        })
    return metrics


def run_backtest(candles: list[Candle], strategy, market: str, interval: str,
                 initial_cash: float = 1000.0, costs: Costs | None = None) -> Result:
    costs = costs or Costs()
    if len(candles) < strategy.warmup + 2:
        raise ValueError(f"Need at least {strategy.warmup + 2} candles, got {len(candles)}. Use more --days.")
    pf = Portfolio(initial_cash, costs)
    bench = Portfolio(initial_cash, costs)
    first = strategy.warmup - 1  # first candle on which the strategy may decide
    equity, bench_equity = [], []
    pending = None
    for i in range(first, len(candles)):
        c = candles[i]
        if pending is not None:
            pf.rebalance(pending, c.open, c.ts)
            pending = None
        if i == first + 1:
            bench.rebalance(1.0, c.open, c.ts)
        equity.append((c.ts, pf.equity(c.close)))
        bench_equity.append((c.ts, bench.equity(c.close)))
        if i < len(candles) - 1:  # a decision on the last candle could never be filled
            target = strategy.target(candles, i, pf.exposure(c.close))
            if target is not None:
                pending = target
    result = Result(strategy.describe(), market, interval, initial_cash, equity, bench_equity, pf)
    result.metrics = compute_metrics(equity, initial_cash, interval, pf)
    result.benchmark_metrics = compute_metrics(bench_equity, initial_cash, interval, bench)
    result.notes = list(getattr(strategy, "notes", []))
    return result
