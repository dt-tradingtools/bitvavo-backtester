"""Strategy that asks Claude for the target exposure.

Claude only picks a number (0/25/50/75/100 % invested) inside hard limits enforced in
code: long-only, no leverage, a maximum number of API calls, and on any error the
position is simply kept. Every decision is logged with Claude's reason.

Two honest caveats are printed with every run:
- Backtests with a language model are biased: the model may remember how prices moved.
  Prices are therefore anonymised (no coin name, no dates, indexed to 100) in backtests,
  which reduces but does not remove the problem. Paper trading forward is the real test.
- Each decision is a paid API call.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .data import Candle
from .strategies import Strategy, rsi, sma

# USD per million tokens (input, output). Used only for the cost estimate.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Models that support the server-side fallback on a refusal.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1"}
ALLOWED_PERCENT = [0, 25, 50, 75, 100]

SYSTEM_PROMPT = """You are the decision module of a long-only spot crypto paper-trading bot.
After each closed candle you choose what share of the account should be held in the coin:
0, 25, 50, 75 or 100 percent. The rest is held in cash. There is no shorting and no leverage.

Keep in mind:
- Every change of position costs about 0.3 percent of the traded amount in fees and slippage.
  Changing the position without a clear reason loses money, so keep the current share unless
  the data gives you a real reason to change it.
- Decide only from the data in the message. If you think you recognise the market or period,
  ignore that memory: it would not be available in live trading.
- Staying in cash is a valid decision when there is no edge.

Give the reason in one or two short sentences."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "target_percent": {"type": "integer", "enum": ALLOWED_PERCENT},
        "reason": {"type": "string"},
    },
    "required": ["target_percent", "reason"],
    "additionalProperties": False,
}


class ClaudeStrategy(Strategy):
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", every: int = 1,
                 lookback: int = 48, max_calls: int = 50, anonymize: bool = True,
                 market: str = "", log_path: str | Path | None = None):
        try:
            import anthropic
        except ImportError as err:
            raise SystemExit("The claude strategy needs the Anthropic SDK: pip install anthropic") from err
        self._anthropic = anthropic
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile
        self.model, self.effort = model, effort
        self.every, self.lookback, self.max_calls = max(1, every), lookback, max_calls
        self.anonymize, self.market = anonymize, market
        self.log_path = Path(log_path) if log_path else None
        self.warmup = max(lookback, 50)
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.errors = 0
        self.notes: list[str] = []
        self._limit_noted = False

    def describe(self) -> str:
        return f"claude:{self.model},effort={self.effort},every={self.every}"

    def cost_usd(self) -> float | None:
        if self.model not in PRICES:
            return None
        price_in, price_out = PRICES[self.model]
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1_000_000

    # ---------------------------------------------------------------- decision

    def target(self, candles: list[Candle], i: int, exposure: float) -> float | None:
        if (i - self.warmup + 1) % self.every != 0:
            return None
        if self.calls >= self.max_calls:
            if not self._limit_noted:
                self.notes.append(f"Reached max_calls={self.max_calls}; position kept from then on.")
                self._limit_noted = True
            return None

        prompt = self._prompt(candles, i, exposure)
        data = self._ask(prompt)
        if data is None:
            return None
        percent = int(data["target_percent"])
        if percent not in ALLOWED_PERCENT:  # hard limit in code, whatever the model says
            return None
        self._log({"ts": candles[i].ts, "close": candles[i].close, "exposure_before": round(exposure, 3),
                   "target_percent": percent, "reason": data.get("reason", "")})
        return percent / 100

    def _ask(self, prompt: str) -> dict | None:
        anthropic = self._anthropic
        kwargs = dict(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        )
        try:
            if self.model in FALLBACK_MODELS:
                response = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
            else:
                response = self.client.messages.create(**kwargs)
        except anthropic.AuthenticationError as err:
            raise SystemExit("Claude API: no valid credentials. Set ANTHROPIC_API_KEY or run `ant auth login`.") from err
        except anthropic.BadRequestError as err:
            raise SystemExit(f"Claude API rejected the request: {err.message}") from err
        except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as err:
            self.errors += 1
            self._log({"error": type(err).__name__, "detail": str(err)[:300]})
            time.sleep(2)
            return None

        self.calls += 1
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        if response.stop_reason in ("refusal", "max_tokens"):
            self.errors += 1
            self._log({"error": f"stop_reason={response.stop_reason}"})
            return None
        text = next((block.text for block in response.content if block.type == "text"), None)
        try:
            return json.loads(text) if text else None
        except json.JSONDecodeError:
            self.errors += 1
            self._log({"error": "invalid JSON", "detail": (text or "")[:300]})
            return None

    # ------------------------------------------------------------------ prompt

    def _prompt(self, candles: list[Candle], i: int, exposure: float) -> str:
        window = candles[max(0, i - self.lookback + 1): i + 1]
        scale = 100.0 / window[-1].close if self.anonymize else 1.0
        rows = []
        for k, c in enumerate(window):
            label = f"t-{len(window) - 1 - k}" if self.anonymize else time.strftime("%Y-%m-%d %H:%M", time.gmtime(c.ts / 1000))
            rows.append(f"{label},{c.open * scale:.4g},{c.high * scale:.4g},{c.low * scale:.4g},"
                        f"{c.close * scale:.4g},{c.volume:.4g}")
        sma20, sma50, rsi14 = sma(candles, i, 20), sma(candles, i, 50), rsi(candles, i, 14)
        change = window[-1].close / window[0].close - 1
        asset = "an anonymised crypto asset (prices indexed so the last close = 100)" if self.anonymize \
            else f"{self.market} (prices in quote currency, times in UTC)"
        indicators = [f"Change over the shown period: {change:+.2%}"]
        if sma20 and sma50:
            indicators.append(f"Close vs SMA20: {window[-1].close / sma20 - 1:+.2%}, "
                              f"SMA20 vs SMA50: {sma20 / sma50 - 1:+.2%}")
        if rsi14 is not None:
            indicators.append(f"RSI(14): {rsi14:.1f}")
        return (
            f"Market: {asset}\n"
            f"Current share of the account held in the coin: {exposure:.0%}\n"
            + "\n".join(indicators)
            + "\n\nLast candles, oldest first (label,open,high,low,close,volume):\n"
            + "\n".join(rows)
            + "\n\nChoose the target share for the next candle."
        )

    def _log(self, entry: dict) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
