"""Command line interface: python -m bvbt <command> ..."""

from __future__ import annotations

import argparse
import sys

from . import paper
from .data import INTERVAL_MS, load_candles
from .engine import Costs, run_backtest
from .report import print_summary, write_report
from .strategies import parse_strategy

CLAUDE_WARNING = (
    "Claude mode in a backtest: language models may remember past prices, so backtest results are\n"
    "optimistic even with anonymised data. Every decision is a paid API call (limit: --max-calls).\n"
    "The meaningful test is `paper` mode, which only sees candles that close after it starts."
)


def _add_market_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--market", default="BTC-EUR", help="Bitvavo market, e.g. BTC-EUR, ETH-EUR, PEPE-EUR")
    p.add_argument("--interval", default="1h", choices=list(INTERVAL_MS), help="candle size")


def _add_cost_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cash", type=float, default=1000.0, help="start capital in EUR (simulated)")
    p.add_argument("--fee", type=float, default=0.0025, help="fee per fill, 0.0025 = 0.25%% (Bitvavo taker)")
    p.add_argument("--slippage", type=float, default=0.0005, help="slippage allowance per fill")


def _add_claude_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("claude strategy")
    g.add_argument("--model", default="claude-opus-5-5", help="Claude model id")
    g.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    g.add_argument("--every", type=int, default=1, help="ask Claude every N candles")
    g.add_argument("--lookback", type=int, default=48, help="candles shown to Claude")
    g.add_argument("--max-calls", type=int, default=50, help="hard limit of API calls per run")


def _claude_options(args) -> dict:
    return {"model": args.model, "effort": args.effort, "every": args.every,
            "lookback": args.lookback, "max_calls": args.max_calls}


def cmd_backtest(args) -> None:
    claude = args.strategy.startswith("claude")
    if claude:
        print(CLAUDE_WARNING + "\n")
    options = _claude_options(args) | {"market": args.market, "log_path": f"reports/claude_{args.market}_{args.interval}.jsonl"} if claude else {}
    strategy = parse_strategy(args.strategy, **options)
    candles = load_candles(args.market, args.interval, args.days)
    print(f"Loaded {len(candles)} closed {args.interval} candles for {args.market}.")
    result = run_backtest(candles, strategy, args.market, args.interval, args.cash, Costs(args.fee, args.slippage))
    if claude:
        cost = strategy.cost_usd()
        result.notes.append(f"Claude API: {strategy.calls} calls, {strategy.errors} errors"
                            + (f", about {cost:.2f} USD" if cost is not None else ""))
    print_summary(result)
    name = f"{args.market}_{args.interval}_{args.strategy.replace(':', '_').replace(',', '-')}"
    print(f"\nReport: {write_report(result, args.out, name)}")


def cmd_compare(args) -> None:
    if any(s.startswith("claude") for s in args.strategies):
        raise SystemExit("compare runs rule-based strategies only; test claude with `backtest` or `paper`.")
    candles = load_candles(args.market, args.interval, args.days)
    print(f"Loaded {len(candles)} closed {args.interval} candles for {args.market}. Costs: fee {args.fee:.2%}, slippage {args.slippage:.2%}\n")
    rows = []
    for spec in args.strategies:
        r = run_backtest(candles, parse_strategy(spec), args.market, args.interval, args.cash, Costs(args.fee, args.slippage))
        m = r.metrics
        rows.append((spec, m["total_return"], r.benchmark_metrics["total_return"], m["max_drawdown"], m["trades"], m["fees_paid"]))
    print(f"{'strategy':22}{'return':>10}{'buy&hold':>10}{'edge':>10}{'max DD':>10}{'trades':>8}{'fees EUR':>10}")
    for spec, ret, bench, dd, trades, fees in sorted(rows, key=lambda r: r[1], reverse=True):
        print(f"{spec:22}{ret:>+10.2%}{bench:>+10.2%}{ret - bench:>+10.2%}{-dd:>+10.2%}{trades:>8}{fees:>10.2f}")
    print("\nEdge = strategy return minus buy & hold over the same period (buy & hold starts after each strategy's warm-up).")


def cmd_robust(args) -> None:
    from .robust import print_robustness, run_robustness, write_robustness_report
    candles = load_candles(args.market, args.interval, args.days)
    print(f"Loaded {len(candles)} closed {args.interval} candles for {args.market}. "
          f"Out-of-sample share: {args.oos:.0%}. Costs: fee {args.fee:.2%}, slippage {args.slippage:.2%}")
    res = run_robustness(candles, args.grid, args.market, args.interval, args.cash,
                         Costs(args.fee, args.slippage), args.oos)
    print_robustness(res)
    safe = args.grid.replace(":", "_").replace(",", "-").replace("/", "+")
    print(f"\nReport: {write_robustness_report(res, args.out, f'robust_{args.market}_{args.interval}_{safe}')}")


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m bvbt", description="Backtest and paper-trade strategies on Bitvavo market data.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("backtest", help="test one strategy on past candles")
    _add_market_args(p); _add_cost_args(p); _add_claude_args(p)
    p.add_argument("--strategy", default="sma:20,50", help="buyhold | sma:F,S | rsi:P,LOW,HIGH | breakout:N | claude")
    p.add_argument("--days", type=float, default=180)
    p.add_argument("--out", default="reports")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("compare", help="rank several rule-based strategies on the same data")
    _add_market_args(p); _add_cost_args(p)
    p.add_argument("--strategies", nargs="+", default=["buyhold", "sma:20,50", "sma:50,200", "rsi:14,30,70", "breakout:20"])
    p.add_argument("--days", type=float, default=365)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("robust", help="parameter sensitivity on a grid + out-of-sample test")
    _add_market_args(p); _add_cost_args(p)
    p.add_argument("--grid", required=True,
                   help="strategy with alternatives separated by '/', e.g. sma:10/20/30,50/100/200 or breakout:10/20/30,5/10")
    p.add_argument("--oos", type=float, default=0.3, help="share of the newest candles kept out-of-sample (0.1-0.5)")
    p.add_argument("--days", type=float, default=1000)
    p.add_argument("--out", default="reports")
    p.set_defaults(func=cmd_robust)

    p = sub.add_parser("paper", help="paper-trade forward on live candles (simulated money)")
    psub = p.add_subparsers(dest="paper_command", required=True)
    ps = psub.add_parser("start", help="create a paper session")
    ps.add_argument("--name", required=True)
    _add_market_args(ps); _add_cost_args(ps); _add_claude_args(ps)
    ps.add_argument("--strategy", default="sma:20,50")
    ps.set_defaults(func=lambda a: paper.start(
        a.name, a.market, a.interval, a.strategy, a.cash, Costs(a.fee, a.slippage),
        _claude_options(a) if a.strategy.startswith("claude") else None))
    for cmd, fn, text in (("step", lambda a: print(f"Processed {paper.step(a.name)} new candle(s).") or paper.status(a.name, write_html=False), "process candles closed since the last step"),
                          ("run", lambda a: paper.run(a.name), "keep running until Ctrl+C"),
                          ("status", lambda a: paper.status(a.name), "show results and write an HTML report")):
        pc = psub.add_parser(cmd, help=text)
        pc.add_argument("--name", required=True)
        pc.set_defaults(func=fn)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, RuntimeError) as err:
        raise SystemExit(f"Error: {err}") from err


if __name__ == "__main__":
    main()
