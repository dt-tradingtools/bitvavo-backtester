"""Console summary plus a self-contained HTML report (inline SVG, no dependencies)."""

from __future__ import annotations

import csv
import html
import json
import time
from pathlib import Path

from .engine import Result


def _pct(value) -> str:
    return "n/a" if value is None else f"{value:+.2%}"


def _num(value, digits=2) -> str:
    return "n/a" if value is None else f"{value:,.{digits}f}"


def _date(ts: int) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(ts / 1000))


def summary_rows(result: Result) -> list[tuple[str, str, str]]:
    m, b = result.metrics, result.benchmark_metrics
    return [
        ("Final equity (EUR)", _num(m.get("final_equity")), _num(b.get("final_equity"))),
        ("Total return", _pct(m.get("total_return")), _pct(b.get("total_return"))),
        ("CAGR", _pct(m.get("cagr")), _pct(b.get("cagr"))),
        ("Max drawdown", _pct(-m["max_drawdown"]) if "max_drawdown" in m else "n/a",
         _pct(-b["max_drawdown"]) if "max_drawdown" in b else "n/a"),
        ("Sharpe (annualised)", _num(m.get("sharpe")), _num(b.get("sharpe"))),
        ("Trades", str(m.get("trades", "n/a")), str(b.get("trades", "n/a"))),
        ("Win rate (round trips)", _pct(m.get("win_rate")).lstrip("+"), "-"),
        ("Fees paid (EUR)", _num(m.get("fees_paid")), _num(b.get("fees_paid"))),
    ]


def print_summary(result: Result) -> None:
    start, end = result.equity[0][0], result.equity[-1][0]
    print(f"\n{result.strategy} on {result.market} {result.interval}  ({_date(start)} -> {_date(end)} UTC)")
    print(f"{'':26}{'Strategy':>14}{'Buy & hold':>14}")
    for label, strat, bench in summary_rows(result):
        print(f"{label:26}{strat:>14}{bench:>14}")
    edge = result.metrics["total_return"] - result.benchmark_metrics["total_return"]
    verdict = "beats" if edge > 0 else "trails"
    print(f"\n-> After costs the strategy {verdict} buy & hold by {abs(edge):.2%}.")
    for note in result.notes:
        print(f"Note: {note}")


def _polyline(points: list[tuple[int, float]], x0, x1, y0, y1, width, height, pad) -> str:
    if not points:
        return ""
    sx = (width - 2 * pad) / max(1, x1 - x0)
    sy = (height - 2 * pad) / max(1e-9, y1 - y0)
    return " ".join(f"{pad + (t - x0) * sx:.1f},{height - pad - (v - y0) * sy:.1f}" for t, v in points)


def _equity_svg(result: Result, width=900, height=320, pad=40) -> str:
    series = result.equity + result.benchmark
    x0, x1 = result.equity[0][0], result.equity[-1][0]
    y0 = min(v for _, v in series) * 0.98
    y1 = max(v for _, v in series) * 1.02
    strat = _polyline(result.equity, x0, x1, y0, y1, width, height, pad)
    bench = _polyline(result.benchmark, x0, x1, y0, y1, width, height, pad)
    base_y = height - pad - (result.initial_cash - y0) * (height - 2 * pad) / max(1e-9, y1 - y0)
    markers = []
    sx = (width - 2 * pad) / max(1, x1 - x0)
    for t in result.portfolio.trades:
        if x0 <= t.ts <= x1:
            x = pad + (t.ts - x0) * sx
            color = "#16a34a" if t.side == "buy" else "#dc2626"
            markers.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{height - pad}" y2="{height - pad + 6}" '
                           f'stroke="{color}" stroke-width="1.5"/>')
    return f"""<svg viewBox="0 0 {width} {height}" role="img" aria-label="Equity curve">
  <line x1="{pad}" x2="{width - pad}" y1="{base_y:.1f}" y2="{base_y:.1f}" class="base"/>
  <polyline points="{bench}" class="bench"/>
  <polyline points="{strat}" class="strat"/>
  {''.join(markers)}
  <text x="{pad}" y="{pad - 12}" class="axis">{_num(y1)} EUR</text>
  <text x="{pad}" y="{height - 8}" class="axis">{_date(x0)}</text>
  <text x="{width - pad}" y="{height - 8}" class="axis" text-anchor="end">{_date(x1)}</text>
</svg>"""


def write_report(result: Result, out_dir: str | Path, name: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with (out / f"{name}_trades.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_utc", "side", "price", "qty", "notional_eur", "fee_eur"])
        for t in result.portfolio.trades:
            writer.writerow([_date(t.ts), t.side, f"{t.price:.8g}", f"{t.qty:.8g}", f"{t.notional:.2f}", f"{t.fee:.4f}"])

    (out / f"{name}_summary.json").write_text(json.dumps({
        "strategy": result.strategy, "market": result.market, "interval": result.interval,
        "start": _date(result.equity[0][0]), "end": _date(result.equity[-1][0]),
        "initial_cash": result.initial_cash, "metrics": result.metrics,
        "buy_and_hold": result.benchmark_metrics, "notes": result.notes,
    }, indent=2), encoding="utf-8")

    rows = "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td><td>{html.escape(c)}</td></tr>"
                   for a, b, c in summary_rows(result))
    trades = "".join(
        f"<tr><td>{_date(t.ts)}</td><td class='{t.side}'>{t.side}</td><td>{t.price:,.6g}</td>"
        f"<td>{t.notional:,.2f}</td><td>{t.fee:,.2f}</td></tr>"
        for t in result.portfolio.trades[-100:]
    ) or "<tr><td colspan='5'>No trades</td></tr>"
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in result.notes)
    edge = result.metrics["total_return"] - result.benchmark_metrics["total_return"]
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(result.strategy)} - {html.escape(result.market)} backtest</title>
<style>
  :root {{ color-scheme: light dark; --fg:#1f2937; --muted:#6b7280; --line:#e5e7eb; --bg:#ffffff;
          --strat:#2563eb; --bench:#9ca3af; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --fg:#e5e7eb; --muted:#9ca3af; --line:#374151; --bg:#111827;
          --strat:#60a5fa; --bench:#6b7280; }} }}
  body {{ font: 15px/1.5 system-ui, sans-serif; color: var(--fg); background: var(--bg); max-width: 960px; margin: 2rem auto; padding: 0 1rem; }}
  h1 {{ font-size: 1.4rem; margin-bottom: .2rem; }} .muted {{ color: var(--muted); }}
  .verdict {{ font-size: 1.1rem; margin: 1rem 0; }}
  svg {{ width: 100%; height: auto; }} .strat {{ fill:none; stroke: var(--strat); stroke-width: 2; }}
  .bench {{ fill:none; stroke: var(--bench); stroke-width: 1.5; stroke-dasharray: 4 3; }}
  .base {{ stroke: var(--line); }} .axis {{ fill: var(--muted); font-size: 12px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-variant-numeric: tabular-nums; }}
  th, td {{ text-align: right; padding: .35rem .6rem; border-bottom: 1px solid var(--line); }}
  th:first-child, td:first-child {{ text-align: left; }} .buy {{ color:#16a34a; }} .sell {{ color:#dc2626; }}
  .legend span {{ margin-right: 1.2rem; }}
</style></head><body>
<h1>{html.escape(result.strategy)} on {html.escape(result.market)} ({html.escape(result.interval)})</h1>
<div class="muted">{_date(result.equity[0][0])} to {_date(result.equity[-1][0])} UTC, start capital {_num(result.initial_cash)} EUR,
fees and slippage included, orders fill at the next candle's open.</div>
<p class="verdict">After costs the strategy {'beats' if edge > 0 else '<strong>trails</strong>'} buy &amp; hold by <strong>{abs(edge):.2%}</strong>.</p>
<div class="legend muted"><span style="color:var(--strat)">&#9644; strategy</span><span>&#9476; buy &amp; hold</span>
<span class="buy">| buy</span><span class="sell">| sell</span></div>
{_equity_svg(result)}
<table><thead><tr><th></th><th>Strategy</th><th>Buy &amp; hold</th></tr></thead><tbody>{rows}</tbody></table>
{f'<h2>Notes</h2><ul>{notes}</ul>' if notes else ''}
<h2>Trades (last 100)</h2>
<table><thead><tr><th>Time (UTC)</th><th>Side</th><th>Price</th><th>Amount EUR</th><th>Fee EUR</th></tr></thead><tbody>{trades}</tbody></table>
<p class="muted">Past performance does not predict future results. This is a research tool, not investment advice.</p>
</body></html>"""
    path = out / f"{name}.html"
    path.write_text(page, encoding="utf-8")
    return path
