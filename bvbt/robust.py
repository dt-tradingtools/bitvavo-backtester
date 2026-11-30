"""Robustness checks: parameter sensitivity on a grid, then an out-of-sample test.

1. The history is split in two: the first part ("in-sample") is used to pick parameters,
   the last part ("out-of-sample", default 30 %) is never looked at while picking.
2. Every parameter combination of the grid is backtested in-sample. If only a narrow
   island of settings works, the result is probably luck (overfitting).
3. The best in-sample combination is then run on the out-of-sample candles. This is the
   closest a backtest gets to "what would have happened if I had used it afterwards".
"""

from __future__ import annotations

import csv
import html
import itertools
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import Candle
from .engine import Costs, run_backtest
from .report import _date, _pct
from .strategies import parse_strategy


def expand_grid(spec: str) -> list[str]:
    """'sma:10/20,50/100' -> ['sma:10,50', 'sma:10,100', 'sma:20,50', 'sma:20,100']."""
    name, _, args = spec.partition(":")
    if not args.strip():
        return [name.strip()]
    options = [[v.strip() for v in part.split("/") if v.strip()] for part in args.split(",")]
    return [f"{name.strip()}:{','.join(combo)}" for combo in itertools.product(*options)]


@dataclass
class Row:
    spec: str
    total_return: float
    buy_and_hold: float
    max_drawdown: float
    trades: int
    sharpe: float | None

    @property
    def edge(self) -> float:
        return self.total_return - self.buy_and_hold


@dataclass
class RobustResult:
    market: str
    interval: str
    split_ts: int
    start_ts: int
    end_ts: int
    in_sample: list[Row]          # sorted best first
    out_of_sample: list[Row]      # same specs, sorted best first
    skipped: list[str]

    @property
    def best(self) -> Row:
        return self.in_sample[0]

    @property
    def best_oos(self) -> Row:
        return next(r for r in self.out_of_sample if r.spec == self.best.spec)

    def share_beating(self, rows: list[Row]) -> float:
        return sum(r.edge > 0 for r in rows) / len(rows)

    def verdict(self) -> list[str]:
        lines = []
        n = len(self.in_sample)
        if n > 1:
            share = self.share_beating(self.in_sample)
            median_edge = statistics.median(r.edge for r in self.in_sample)
            if share >= 0.6:
                lines.append(f"Parameters: robust. {share:.0%} of {n} settings beat buy & hold in-sample "
                             f"(median edge {median_edge:+.2%}).")
            elif share >= 0.4:
                lines.append(f"Parameters: mixed. Only {share:.0%} of {n} settings beat buy & hold in-sample "
                             f"(median edge {median_edge:+.2%}); results depend on the exact settings.")
            else:
                lines.append(f"Parameters: fragile. Only {share:.0%} of {n} settings beat buy & hold in-sample "
                             f"(median edge {median_edge:+.2%}); the best result is likely luck.")
        oos = self.best_oos
        if oos.edge > 0:
            lines.append(f"Out-of-sample: held up. The best in-sample setting ({self.best.spec}) beat buy & hold "
                         f"by {oos.edge:.2%} on data it was not chosen on.")
        else:
            lines.append(f"Out-of-sample: did not hold up. The best in-sample setting ({self.best.spec}) trailed "
                         f"buy & hold by {-oos.edge:.2%} on data it was not chosen on.")
        return lines


def _row(spec: str, result) -> Row:
    m, b = result.metrics, result.benchmark_metrics
    return Row(spec, m["total_return"], b["total_return"], m["max_drawdown"], m["trades"], m.get("sharpe"))


def run_robustness(candles: list[Candle], grid: str, market: str, interval: str,
                   initial_cash: float = 1000.0, costs: Costs | None = None,
                   oos_share: float = 0.3, max_combos: int = 500) -> RobustResult:
    if not 0.1 <= oos_share <= 0.5:
        raise ValueError("--oos must be between 0.1 and 0.5")
    if grid.strip().lower().startswith("claude"):
        raise ValueError("robust runs rule-based strategies only")
    specs, skipped = [], []
    for spec in expand_grid(grid):
        try:
            specs.append((spec, parse_strategy(spec).warmup))
        except (ValueError, TypeError) as err:
            skipped.append(f"{spec}: {err}")
    if not specs:
        raise ValueError(f"No valid parameter combination in '{grid}'")
    if len(specs) > max_combos:
        raise ValueError(f"{len(specs)} combinations is too many (limit {max_combos}); use a coarser grid")

    split = int(len(candles) * (1 - oos_share))
    max_warmup = max(w for _, w in specs)
    if split < max_warmup + 30 or len(candles) - split < 30:
        raise ValueError(f"Not enough candles ({len(candles)}) for warm-up {max_warmup} and a 30-candle "
                         "out-of-sample part. Use more --days.")

    in_rows, out_rows = [], []
    for spec, warmup in specs:
        in_rows.append(_row(spec, run_backtest(candles[:split], parse_strategy(spec), market, interval,
                                               initial_cash, costs)))
        # Start early enough that the first decision falls on the first out-of-sample candle.
        out_slice = candles[split - (warmup - 1):]
        out_rows.append(_row(spec, run_backtest(out_slice, parse_strategy(spec), market, interval,
                                                initial_cash, costs)))
    in_rows.sort(key=lambda r: r.total_return, reverse=True)
    out_rows.sort(key=lambda r: r.total_return, reverse=True)
    return RobustResult(market, interval, candles[split].ts, candles[0].ts, candles[-1].ts,
                        in_rows, out_rows, skipped)


def print_robustness(res: RobustResult, top: int = 10) -> None:
    print(f"\nIn-sample:     {_date(res.start_ts)} -> {_date(res.split_ts)} UTC  ({len(res.in_sample)} settings)")
    print(f"Out-of-sample: {_date(res.split_ts)} -> {_date(res.end_ts)} UTC")
    print(f"\n{'in-sample (best first)':24}{'return':>10}{'buy&hold':>10}{'edge':>10}{'max DD':>10}{'trades':>8}")
    for r in res.in_sample[:top]:
        print(f"{r.spec:24}{r.total_return:>+10.2%}{r.buy_and_hold:>+10.2%}{r.edge:>+10.2%}{-r.max_drawdown:>+10.2%}{r.trades:>8}")
    if len(res.in_sample) > top:
        print(f"... {len(res.in_sample) - top} more in the report")
    o = res.best_oos
    print(f"\nBest in-sample setting on out-of-sample data:")
    print(f"{o.spec:24}{o.total_return:>+10.2%}{o.buy_and_hold:>+10.2%}{o.edge:>+10.2%}{-o.max_drawdown:>+10.2%}{o.trades:>8}")
    print()
    for line in res.verdict():
        print(f"-> {line}")
    for s in res.skipped:
        print(f"Skipped {s}")


def write_robustness_report(res: RobustResult, out_dir: str | Path, name: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with (out / f"{name}_grid.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample", "spec", "total_return", "buy_and_hold", "edge", "max_drawdown", "trades", "sharpe"])
        for label, rows in (("in", res.in_sample), ("out", res.out_of_sample)):
            for r in rows:
                writer.writerow([label, r.spec, f"{r.total_return:.6f}", f"{r.buy_and_hold:.6f}", f"{r.edge:.6f}",
                                 f"{r.max_drawdown:.6f}", r.trades, "" if r.sharpe is None else f"{r.sharpe:.4f}"])
    (out / f"{name}_summary.json").write_text(json.dumps({
        "market": res.market, "interval": res.interval,
        "in_sample": [_date(res.start_ts), _date(res.split_ts)],
        "out_of_sample": [_date(res.split_ts), _date(res.end_ts)],
        "best_in_sample": asdict(res.best), "best_on_out_of_sample": asdict(res.best_oos),
        "share_beating_buy_and_hold_in_sample": res.share_beating(res.in_sample),
        "share_beating_buy_and_hold_out_of_sample": res.share_beating(res.out_of_sample),
        "verdict": res.verdict(), "skipped": res.skipped,
    }, indent=2), encoding="utf-8")

    def table(rows: list[Row], highlight: str) -> str:
        body = "".join(
            f"<tr{' class=hl' if r.spec == highlight else ''}><td>{html.escape(r.spec)}</td><td>{_pct(r.total_return)}</td>"
            f"<td>{_pct(r.buy_and_hold)}</td><td class='{'pos' if r.edge > 0 else 'neg'}'>{_pct(r.edge)}</td>"
            f"<td>{_pct(-r.max_drawdown)}</td><td>{r.trades}</td></tr>" for r in rows)
        return ("<table><thead><tr><th>Setting</th><th>Return</th><th>Buy &amp; hold</th><th>Edge</th>"
                f"<th>Max drawdown</th><th>Trades</th></tr></thead><tbody>{body}</tbody></table>")

    verdict = "".join(f"<li>{html.escape(v)}</li>" for v in res.verdict())
    skipped = "".join(f"<li>{html.escape(s)}</li>" for s in res.skipped)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Robustness test - {html.escape(res.market)} {html.escape(res.interval)}</title>
<style>
  :root {{ color-scheme: light dark; --fg:#1f2937; --muted:#6b7280; --line:#e5e7eb; --bg:#ffffff; --hl:#eff6ff; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --fg:#e5e7eb; --muted:#9ca3af; --line:#374151; --bg:#111827; --hl:#1e293b; }} }}
  body {{ font: 15px/1.5 system-ui, sans-serif; color: var(--fg); background: var(--bg); max-width: 960px; margin: 2rem auto; padding: 0 1rem; }}
  h1 {{ font-size: 1.4rem; margin-bottom: .2rem; }} .muted {{ color: var(--muted); }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-variant-numeric: tabular-nums; }}
  th, td {{ text-align: right; padding: .35rem .6rem; border-bottom: 1px solid var(--line); }}
  th:first-child, td:first-child {{ text-align: left; }} tr.hl {{ background: var(--hl); font-weight: 600; }}
  .pos {{ color:#16a34a; }} .neg {{ color:#dc2626; }} .verdict li {{ margin: .4rem 0; }}
</style></head><body>
<h1>Robustness test: {html.escape(res.market)} ({html.escape(res.interval)})</h1>
<div class="muted">In-sample {_date(res.start_ts)} to {_date(res.split_ts)} UTC, out-of-sample {_date(res.split_ts)} to {_date(res.end_ts)} UTC.
Fees and slippage included, orders fill at the next candle's open. Edge = strategy return minus buy &amp; hold over the same period.</div>
<h2>Verdict</h2><ul class="verdict">{verdict}</ul>
<h2>1. Parameter sensitivity (in-sample)</h2>
<p class="muted">Every setting was tested on the in-sample period. A robust strategy works across many neighbouring settings, not just one.</p>
{table(res.in_sample, res.best.spec)}
<h2>2. Out-of-sample check</h2>
<p class="muted">The highlighted setting was chosen on the in-sample period only. Here all settings run on the later, unseen period.</p>
{table(res.out_of_sample, res.best.spec)}
{f'<h2>Skipped settings</h2><ul>{skipped}</ul>' if skipped else ''}
<p class="muted">Past performance does not predict future results. This is a research tool, not investment advice.</p>
</body></html>"""
    path = out / f"{name}.html"
    path.write_text(page, encoding="utf-8")
    return path
