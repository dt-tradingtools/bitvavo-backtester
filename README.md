# Bitvavo Backtester

Test trading strategies on real [Bitvavo](https://bitvavo.com) market data **before** risking money, then paper-trade them forward on live candles. Includes an optional mode where Claude makes the decisions, so "can an AI trade?" can be answered with numbers instead of screenshots.

- **No API key needed:** uses Bitvavo's public candle data, cached as CSV.
- **No look-ahead:** decisions are made on a candle's close and filled at the next candle's open.
- **Costs included:** exchange fee (default 0.25 %) and slippage on every fill.
- **Every result is compared with buy & hold** over the same period, with the same costs.
- **Paper trading:** runs a strategy forward with simulated money; stop and resume at any time.
- **HTML report:** equity curve against buy & hold, buy and sell markers, metrics and trade list. Each run also writes a CSV and JSON.
- **The core needs only the Python standard library.** The `anthropic` package is needed only for Claude mode.

> This is a research tool. It never places real orders, and nothing it outputs is investment advice.

## Quick start

```bash
python -m bvbt compare --market BTC-EUR --interval 1d --days 1000
python -m bvbt backtest --market ETH-EUR --interval 4h --days 365 --strategy breakout:20
```

Example output (BTC-EUR, daily candles, Mar 2024 – Nov 2026):

```
strategy                  return  buy&hold      edge    max DD  trades  fees EUR
breakout:20               +5.35%   -15.09%   +20.44%   -34.19%      28     80.21
rsi:14,30,70              -5.14%    -8.61%    +3.47%   -26.79%       9     25.40
buyhold                   -7.11%    -7.11%    +0.00%   -51.70%       1      2.49
sma:20,50                -15.04%   -11.90%    -3.15%   -38.48%      24     57.93
sma:50,200               -15.79%    -3.40%   -12.39%   -45.99%       5     13.42
```

## Strategies

| Spec | Logic |
|---|---|
| `buyhold` | Buy once and hold |
| `sma:FAST,SLOW` | Long while the fast moving average is above the slow one |
| `rsi:PERIOD,LOW,HIGH` | Buy when RSI < LOW, sell when RSI > HIGH |
| `breakout:N[,EXIT]` | Buy above the N-candle high, sell below the EXIT-candle low (Donchian) |
| `claude` | Claude chooses 0/25/50/75/100 % invested after each candle (see below) |

To add your own, subclass `Strategy` in `bvbt/strategies.py` and return a target exposure between 0 and 1, or `None` to keep the position.

## Robustness test

One good backtest can be luck. `robust` checks two things:

1. **Parameter sensitivity:** every combination of a parameter grid is tested. If only a narrow island of settings beats buy & hold, the result is probably overfitted.
2. **Out-of-sample:** the newest part of the history (default 30 %) is held back. The best setting is chosen on the older part only, then tested on the held-back candles.

```bash
python -m bvbt robust --market BTC-EUR --interval 1d --days 1000 --grid "breakout:10/15/20/30/40,5/10/15"
```

Alternatives are separated by `/`, parameters by `,`. Invalid combinations (e.g. `sma:50,20`) are skipped. The HTML report shows both tables and a plain-language verdict; a CSV and JSON are written next to it.

## Paper trading

```bash
python -m bvbt paper start --name btc-sma --market BTC-EUR --interval 1h --strategy sma:20,50 --cash 1000
python -m bvbt paper run --name btc-sma      # keeps running, wakes up after each candle closes (Ctrl+C to stop)
python -m bvbt paper step --name btc-sma     # or: process new candles once (e.g. from a scheduled task)
python -m bvbt paper status --name btc-sma   # results + HTML report in reports/
```

Session state is stored in `paper/<name>.json`. Candles that closed while the bot was offline are caught up on the next step.

## Claude mode

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...        # or: ant auth login
python -m bvbt paper start --name btc-claude --market BTC-EUR --interval 4h --strategy claude --max-calls 200
python -m bvbt paper run --name btc-claude
```

Guardrails enforced in code, not left to the model:

- Long-only, no leverage. Claude can only answer with 0, 25, 50, 75 or 100 %.
- The answer is constrained with a JSON schema. An invalid answer, refusal or API error keeps the current position.
- A hard limit of API calls per run (`--max-calls`, default 50). `--every N` asks only every N candles.
- Every decision, with Claude's one-line reason, is logged to a `.jsonl` file.
- The cost estimate is shown with the results, and it is **not** deducted from equity, so judge the edge against it.

**Why paper mode instead of backtests for Claude:** language models may remember how past prices moved, which makes LLM backtests look better than reality. Backtests therefore anonymise the data (no coin name, no dates, prices indexed to 100), which reduces this bias but does not remove it. Only candles that close after a paper session starts are a fair test.

Options: `--model` (default `claude-opus-5-5`), `--effort` (default `medium`), `--every`, `--lookback` (default 48 candles), `--max-calls`.

## Costs and options

| Flag | Default | Meaning |
|---|---|---|
| `--cash` | 1000 | Start capital in EUR (simulated) |
| `--fee` | 0.0025 | Fee per fill (Bitvavo taker fee at low volume) |
| `--slippage` | 0.0005 | Slippage allowance per fill |
| `--interval` | 1h | 1m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d |
| `--days` | 180 / 365 | History length for `backtest` / `compare` |

## Tests

```bash
python -m unittest discover tests
```

The tests run offline. They cover fee accounting, next-open fills, the benchmark and Claude-mode guardrails (with a fake client).

## License

MIT
