"""
AGENT 1 — MARKET DATA INTELLIGENCE AGENT
Independent real-time/delayed financial data collection, validation,
stale-price detection, missing-candle detection, and multi-provider comparison.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

import pandas as pd
from pydantic import BaseModel

from agents.base_agent import BaseAgent
from data.providers import apply_live_tick, compare_providers, get_candles_with_provenance
from data.registry import INSTRUMENTS, TIMEFRAMES
from monitoring.market_monitor import is_market_open, session_info


class MarketDataOutput(BaseModel):
    symbol: str
    timeframe: str
    current_price: float
    prev_close: float
    bid: float
    ask: float
    spread: float
    feed_status: str
    provider: str
    market_state: str
    session: str
    session_tip: str
    candle_count: int
    last_candle_utc: str
    age_seconds: float
    is_stale: bool
    missing_candles_est: int
    provider_comparison: Dict[str, Any]
    discrepancy_detected: bool
    confidence: float
    data_sources: List[str]
    _warnings: List[str] = []


class MarketDataAgent(BaseAgent):
    name = "MarketDataAgent"
    role = "Independent real-time financial data collection and validation"
    stage = "A"
    dependencies = []
    essential = True
    output_schema = MarketDataOutput

    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        symbol = ctx["symbol"]
        tf = ctx.get("timeframe", "15m")
        spec = INSTRUMENTS[symbol]
        db = ctx["db"]

        pre_df = ctx.get("preloaded_df")
        if pre_df is not None and not pre_df.empty:
            raw_df = pre_df.copy()
            provider_name = "Injected/Preloaded Dataset"
            feed_status = "HISTORICAL"
        else:
            raw_df, prov = get_candles_with_provenance(spec, tf, db, limit=500)
            provider_name = prov.provider
            feed_status = prov.status.value

        if raw_df is None or raw_df.empty:
            raise RuntimeError(f"No OHLCV data available for {symbol} ({tf})")

        live_feed = ctx.get("live_feed")
        tickdb_feed = ctx.get("tickdb_feed")
        live_tick = live_feed.get_price(spec.ticker) if (live_feed and spec.source == "binance") else None
        tdb_q = tickdb_feed.get_quote(symbol) if tickdb_feed else None

        price = float(raw_df["close"].iloc[-1])
        if live_tick:
            price = float(live_tick[1])
        elif tdb_q and tdb_q.get("last"):
            price = float(tdb_q["last"])

        df = apply_live_tick(raw_df, price, TIMEFRAMES.get(tf, 900))
        ctx["market_df"] = df  # Pass DataFrame in runtime context for Stage B/C Python calculations

        quote = live_feed.get_quote(spec.ticker) if (live_feed and spec.source == "binance") else {}
        if not quote and tdb_q and tdb_q.get("bid") and tdb_q.get("ask"):
            quote = {"bid": tdb_q["bid"], "ask": tdb_q["ask"]}

        bid = float(quote.get("bid") or price)
        ask = float(quote.get("ask") or price)
        spread = max(0.0, ask - bid)

        last_ts = float(df["time"].iloc[-1].timestamp())
        age_sec = max(0.0, time.time() - last_ts)
        mkt_state = is_market_open(spec)
        tf_sec = TIMEFRAMES.get(tf, 900)
        is_stale = (age_sec > max(3600.0, tf_sec * 4)) and ("CLOSED" not in mkt_state) and pre_df is None

        # Detect missing candle gaps in last 100 bars
        diffs = df["time"].tail(100).diff().dt.total_seconds().dropna()
        missing_est = int((diffs > tf_sec * 2.5).sum()) if ("OPEN" in mkt_state and tf_sec < 86400) else 0

        comp = {"quotes": [], "providers_checked": 1, "max_deviation_pct": 0.0, "discrepancy_detected": False}
        if pre_df is None:
            comp = compare_providers(spec, price)

        sess, sess_tip = session_info()
        warnings: List[str] = []
        if is_stale:
            warnings.append(f"Price data is stale ({age_sec:.0f}s old) while market is {mkt_state}.")
        if comp.get("discrepancy_detected"):
            warnings.append(f"Abnormal price discrepancy ({comp['max_deviation_pct']:.2f}%) across providers.")
        if missing_est > 5 and spec.category == "Crypto":
            warnings.append(f"Detected {missing_est} candle time gaps in recent history.")

        conf = 92.0 if feed_status == "LIVE" else (78.0 if feed_status in ("DELAYED", "HISTORICAL") else 60.0)
        if is_stale:
            conf -= 30.0
        if comp.get("discrepancy_detected"):
            conf -= 15.0

        logs.append(f"Validated {len(df)} candles for {symbol} ({tf}) | price={price:.{spec.digits}f} | status={feed_status}")
        return {
            "symbol": symbol,
            "timeframe": tf,
            "current_price": price,
            "prev_close": float(df["close"].iloc[-2]) if len(df) > 1 else price,
            "bid": bid,
            "ask": ask,
            "spread": round(spread, spec.digits),
            "feed_status": feed_status,
            "provider": provider_name,
            "market_state": mkt_state,
            "session": sess,
            "session_tip": sess_tip,
            "candle_count": len(df),
            "last_candle_utc": str(df["time"].iloc[-1]),
            "age_seconds": round(age_sec, 1),
            "is_stale": is_stale,
            "missing_candles_est": missing_est,
            "provider_comparison": comp,
            "discrepancy_detected": bool(comp.get("discrepancy_detected")),
            "confidence": max(10.0, conf),
            "data_sources": [provider_name],
            "_warnings": warnings,
        }
