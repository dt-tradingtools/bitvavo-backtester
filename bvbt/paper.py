"""Paper trading: run a strategy forward on live Bitvavo candles with simulated money.

No API key, no real orders. State is kept in paper/<name>.json so a session can be
stopped and resumed (missed candles are caught up on the next step). Same rules as
the backtest: decide on a candle's close, fill at the next candle's open, pay costs.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from .data import DAY_MS, INTERVAL_MS, load_candles, server_time_ms, validate
from .engine import Costs, Portfolio, Result, compute_metrics
from .strategies import parse_strategy

PAPER_DIR = Path("paper")


def _state_path(name: str) -> Path:
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Session name may only contain letters, digits, - and _")
    return PAPER_DIR / f"{name}.json"


def _load(name: str) -> dict:
    path = _state_path(name)
    if not path.exists():
        raise SystemExit(f"No paper session '{name}'. Start one with: python -m bvbt paper start --name {name} ...")
    return json.loads(path.read_text(encoding="utf-8"))


def _save(state: dict) -> None:
    path = _state_path(state["name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    tmp.replace(path)


def _strategy(state: dict):
    options = dict(state.get("claude_options") or {})
    if state["strategy"].startswith("claude"):
        options.update(anonymize=False, market=state["market"],
                       log_path=PAPER_DIR / f"{state['name']}_decisions.jsonl")
    return parse_strategy(state["strategy"], **options)


def _history_days(strategy, interval: str) -> float:
    return math.ceil((strategy.warmup + 5) * INTERVAL_MS[interval] / DAY_MS) + 1


def start(name: str, market: str, interval: str, strategy_spec: str, cash: float, costs: Costs,
          claude_options: dict | None = None) -> None:
    validate(market, interval)
    if _state_path(name).exists():
        raise SystemExit(f"Paper session '{name}' already exists (paper/{name}.json). Pick another name.")
    state = {
        "name": name, "market": market, "interval": interval, "strategy": strategy_spec,
        "claude_options": claude_options or {}, "initial_cash": cash,
        "costs": {"fee_rate": costs.fee_rate, "slippage": costs.slippage},
        "created": int(time.time() * 1000),
    }
    strategy = _strategy(state)  # validates the spec before anything is saved
    candles = load_candles(market, interval, _history_days(strategy, interval))
    state.update({
        "last_ts": candles[-1].ts,  # trading starts with the next closed candle
        "pending_target": None,
        "bench_pending": True,
        "portfolio": Portfolio(cash, costs).to_dict(),
        "bench": Portfolio(cash, costs).to_dict(),
        "equity": [], "bench_equity": [],
    })
    _save(state)
    print(f"Paper session '{name}' started: {strategy.describe()} on {market} {interval} with {cash:,.2f} EUR (simulated).")
    print(f"Run `python -m bvbt paper step --name {name}` after each candle, or `paper run --name {name}` to keep it running.")


def step(name: str) -> int:
    """Process all candles that closed since the last step. Returns how many were processed."""
    state = _load(name)
    costs = Costs(**state["costs"])
    strategy = _strategy(state)
    pf = Portfolio.from_dict(state["portfolio"], costs)
    bench = Portfolio.from_dict(state["bench"], costs)
    candles = load_candles(state["market"], state["interval"], _history_days(strategy, state["interval"])
                           + (time.time() * 1000 - state["last_ts"]) / DAY_MS)
    new_indexes = [i for i, c in enumerate(candles) if c.ts > state["last_ts"]]
    for i in new_indexes:
        c = candles[i]
        if state["pending_target"] is not None:
            trade = pf.rebalance(state["pending_target"], c.open, c.ts)
            if trade:
                print(f"  {time.strftime('%Y-%m-%d %H:%M', time.gmtime(c.ts / 1000))} {trade.side.upper()} "
                      f"{trade.notional:,.2f} EUR at {trade.price:,.6g}")
            state["pending_target"] = None
        if state["bench_pending"]:
            bench.rebalance(1.0, c.open, c.ts)
            state["bench_pending"] = False
        state["equity"].append([c.ts, pf.equity(c.close)])
        state["bench_equity"].append([c.ts, bench.equity(c.close)])
        if i + 1 >= strategy.warmup:
            target = strategy.target(candles, i, pf.exposure(c.close))
            if target is not None:
                state["pending_target"] = target
        state["last_ts"] = c.ts
    state["portfolio"], state["bench"] = pf.to_dict(), bench.to_dict()
    if hasattr(strategy, "cost_usd"):
        usage = state.setdefault("claude_usage", {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        usage["calls"] += strategy.calls
        usage["input_tokens"] += strategy.input_tokens
        usage["output_tokens"] += strategy.output_tokens
    _save(state)
    return len(new_indexes)


def run(name: str) -> None:
    """Keep stepping until Ctrl+C, waking up shortly after each candle closes."""
    state = _load(name)
    interval_ms = INTERVAL_MS[state["interval"]]
    print(f"Paper session '{name}' running. Stop with Ctrl+C.")
    try:
        while True:
            processed = step(name)
            if processed:
                status(name, write_html=False)
            state = _load(name)
            next_close = state["last_ts"] + 2 * interval_ms  # the next candle opens at last_ts+interval and closes one interval later
            wait = max(5.0, (next_close - server_time_ms()) / 1000 + 10)
            time.sleep(wait)
    except KeyboardInterrupt:
        print("\nStopped. State is saved; `paper run` continues where it left off.")


def result_from_state(state: dict) -> Result:
    costs = Costs(**state["costs"])
    pf = Portfolio.from_dict(state["portfolio"], costs)
    bench = Portfolio.from_dict(state["bench"], costs)
    equity = [tuple(x) for x in state["equity"]]
    bench_equity = [tuple(x) for x in state["bench_equity"]]
    result = Result(state["strategy"], state["market"], state["interval"], state["initial_cash"],
                    equity, bench_equity, pf)
    result.metrics = compute_metrics(equity, state["initial_cash"], state["interval"], pf)
    result.benchmark_metrics = compute_metrics(bench_equity, state["initial_cash"], state["interval"], bench)
    usage = state.get("claude_usage")
    if usage and usage["calls"]:
        from .claude_strategy import PRICES
        model = (state.get("claude_options") or {}).get("model", "claude-opus-5-5")
        if model in PRICES:
            cost = (usage["input_tokens"] * PRICES[model][0] + usage["output_tokens"] * PRICES[model][1]) / 1e6
            result.notes.append(f"Claude API: {usage['calls']} calls, about {cost:.2f} USD so far (not included in equity).")
    return result


def status(name: str, write_html: bool = True) -> None:
    state = _load(name)
    if not state["equity"]:
        print(f"Paper session '{name}': no closed candle processed yet. Run `paper step` after the next candle closes.")
        return
    from .report import print_summary, write_report
    result = result_from_state(state)
    print_summary(result)
    if write_html:
        path = write_report(result, "reports", f"paper_{name}")
        print(f"Report: {path}")
