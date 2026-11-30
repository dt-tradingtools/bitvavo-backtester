"""Offline tests (no network, no API calls). Run with: python -m unittest discover tests"""

import json
import unittest
from types import SimpleNamespace

from bvbt.data import Candle
from bvbt.engine import Costs, Portfolio, run_backtest
from bvbt.strategies import BuyAndHold, SmaCross, Strategy, parse_strategy, rsi

HOUR = 3_600_000


def candles_from(closes):
    out, prev = [], closes[0]
    for k, close in enumerate(closes):
        out.append(Candle(k * HOUR, prev, max(prev, close), min(prev, close), close, 1.0))
        prev = close
    return out


class RecordingStrategy(Strategy):
    """Buys on the first decision and records which candles it was allowed to see."""
    warmup = 1

    def __init__(self):
        self.seen = []

    def target(self, candles, i, exposure):
        self.seen.append(i)
        return 1.0


class PortfolioTests(unittest.TestCase):
    def test_buy_then_sell_pays_fees_both_ways(self):
        pf = Portfolio(1000, Costs(fee_rate=0.01, slippage=0.0))
        pf.rebalance(1.0, 100, 0)
        self.assertAlmostEqual(pf.cash, 0, places=6)
        pf.rebalance(0.0, 100, 1)
        # 1000 / 1.01 bought, then sold minus 1 % again
        self.assertAlmostEqual(pf.cash, 1000 / 1.01 * 0.99, places=6)
        self.assertEqual(len(pf.closed_pnls), 1)
        self.assertLess(pf.closed_pnls[0], 0)

    def test_tiny_rebalance_is_skipped(self):
        pf = Portfolio(1000, Costs())
        pf.rebalance(0.5, 100, 0)
        self.assertIsNone(pf.rebalance(0.51, 100, 1))

    def test_round_trip_serialisation(self):
        pf = Portfolio(1000, Costs())
        pf.rebalance(0.5, 100, 0)
        copy = Portfolio.from_dict(json.loads(json.dumps(pf.to_dict())), Costs())
        self.assertAlmostEqual(copy.equity(120), pf.equity(120))


class BacktestTests(unittest.TestCase):
    def test_fill_happens_on_next_open_not_same_close(self):
        candles = candles_from([100, 200, 200])
        result = run_backtest(candles, RecordingStrategy(), "BTC-EUR", "1h", 1000, Costs(0, 0))
        # decided on close of candle 0 (100) -> filled at open of candle 1 (=100), so +100 % at the end
        self.assertEqual(result.portfolio.trades[0].ts, HOUR)
        self.assertAlmostEqual(result.metrics["total_return"], 1.0)

    def test_strategy_never_called_on_last_candle(self):
        strategy = RecordingStrategy()
        run_backtest(candles_from([1, 2, 3, 4]), strategy, "BTC-EUR", "1h")
        self.assertNotIn(3, strategy.seen)

    def test_buy_and_hold_matches_benchmark(self):
        candles = candles_from([100 + (k % 7) * 3 for k in range(60)])
        result = run_backtest(candles, BuyAndHold(), "BTC-EUR", "1h")
        self.assertAlmostEqual(result.metrics["total_return"], result.benchmark_metrics["total_return"])

    def test_sma_cross_goes_flat_in_downtrend(self):
        closes = [100 + k for k in range(60)] + [160 - 2 * k for k in range(60)]
        result = run_backtest(candles_from(closes), SmaCross(5, 20), "BTC-EUR", "1h")
        self.assertEqual(result.portfolio.qty, 0.0)

    def test_parse_strategy(self):
        self.assertEqual(parse_strategy("sma:10,30").describe(), "sma:10,30")
        self.assertEqual(parse_strategy("rsi:7,25,75").describe(), "rsi:7,25,75")
        with self.assertRaises(ValueError):
            parse_strategy("magic")

    def test_rsi_extremes(self):
        up = candles_from([100 + k for k in range(50)])
        self.assertEqual(rsi(up, 49, 14), 100.0)


class RobustnessTests(unittest.TestCase):
    def test_expand_grid(self):
        from bvbt.robust import expand_grid
        self.assertEqual(expand_grid("sma:10/20,50/100"), ["sma:10,50", "sma:10,100", "sma:20,50", "sma:20,100"])
        self.assertEqual(expand_grid("buyhold"), ["buyhold"])

    def test_invalid_combos_are_skipped_and_oos_is_separate(self):
        from bvbt.robust import run_robustness
        closes = [100 + 10 * ((k // 15) % 2) + k * 0.1 for k in range(400)]
        res = run_robustness(candles_from(closes), "sma:5/50,20/40", "BTC-EUR", "1h", oos_share=0.3)
        self.assertEqual(len(res.in_sample), 2)  # fast must be < slow, so sma:50,20 and sma:50,40 are skipped
        self.assertEqual(len(res.skipped), 2)
        self.assertEqual(res.split_ts, int(400 * 0.7) * HOUR)
        self.assertEqual({r.spec for r in res.in_sample}, {r.spec for r in res.out_of_sample})

    def test_out_of_sample_trades_only_after_split(self):
        from bvbt.robust import run_robustness
        import bvbt.robust as robust
        seen = []
        original = robust.run_backtest

        def spy(candles, strategy, *args, **kwargs):
            result = original(candles, strategy, *args, **kwargs)
            seen.append((candles[0].ts, result))
            return result
        robust.run_backtest = spy
        try:
            res = run_robustness(candles_from([100 + (k % 30) for k in range(300)]), "breakout:10/20", "BTC-EUR", "1h")
        finally:
            robust.run_backtest = original
        oos_results = [r for start, r in seen if start > 0]
        for r in oos_results:
            for t in r.portfolio.trades:
                self.assertGreater(t.ts, res.split_ts)


class ClaudeStrategyTests(unittest.TestCase):
    def make(self, reply_text, **kwargs):
        from bvbt.claude_strategy import ClaudeStrategy
        strategy = ClaudeStrategy.__new__(ClaudeStrategy)  # skip __init__: no real API client in tests
        import anthropic
        strategy._anthropic = anthropic
        strategy.model, strategy.effort = "claude-haiku-5-5", "low"
        strategy.every, strategy.lookback, strategy.max_calls = 1, 10, kwargs.get("max_calls", 5)
        strategy.anonymize, strategy.market, strategy.log_path = True, "BTC-EUR", None
        strategy.warmup = 50
        strategy.calls = strategy.input_tokens = strategy.output_tokens = strategy.errors = 0
        strategy.notes, strategy._limit_noted = [], False
        self.prompts = []

        def create(**request):
            self.prompts.append(request["messages"][0]["content"])
            return SimpleNamespace(
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
                content=[SimpleNamespace(type="text", text=reply_text)],
            )
        strategy.client = SimpleNamespace(messages=SimpleNamespace(create=create))
        return strategy

    def test_decision_and_cost(self):
        strategy = self.make(json.dumps({"target_percent": 50, "reason": "test"}))
        candles = candles_from([100 + k for k in range(60)])
        self.assertEqual(strategy.target(candles, 55, 0.0), 0.5)
        self.assertAlmostEqual(strategy.cost_usd(), (1000 * 0.10 + 100 * 0.50) / 1e6)

    def test_prompt_is_anonymised(self):
        strategy = self.make(json.dumps({"target_percent": 0, "reason": "x"}))
        strategy.target(candles_from([100 + k for k in range(60)]), 55, 0.0)
        self.assertNotIn("BTC", self.prompts[0])
        self.assertIn("t-0,", self.prompts[0])

    def test_invalid_reply_keeps_position(self):
        strategy = self.make("not json")
        self.assertIsNone(strategy.target(candles_from([100 + k for k in range(60)]), 55, 0.0))
        self.assertEqual(strategy.errors, 1)

    def test_max_calls_is_enforced(self):
        strategy = self.make(json.dumps({"target_percent": 100, "reason": "x"}), max_calls=2)
        candles = candles_from([100 + k for k in range(60)])
        results = [strategy.target(candles, i, 0.0) for i in range(49, 55)]
        self.assertEqual(strategy.calls, 2)
        self.assertEqual(results[2:], [None] * 4)


if __name__ == "__main__":
    unittest.main()
