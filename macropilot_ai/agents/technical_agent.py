"""
AGENT 3 — TECHNICAL ANALYSIS AGENT
Independent quantitative chart analyst using deterministic Python calculations
for EMA 9/20/50/100/200, SMA, RSI, MACD, ADX, ATR, Bollinger Bands, VWAP,
Fibonacci, Pivot levels, BOS, CHoCH, FVGs, Order Blocks, and Liquidity Sweeps.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel

from agents.base_agent import BaseAgent
from analysis.technical import analyze_smc, compute_indicators, compute_mtf_bias_matrix, compute_pivots_and_fib
from data.registry import INSTRUMENTS


class TechnicalOutput(BaseModel):
    symbol: str
    timeframe: str
    trend: str
    momentum: str
    volatility_state: str
    indicators: Dict[str, Any]
    pivots_fib: Dict[str, Any]
    smc_summary: Dict[str, Any]
    mtf_bias: Dict[str, str]
    key_levels: Dict[str, Any]
    confidence: float
    data_sources: List[str]
    _warnings: List[str] = []


class TechnicalAgent(BaseAgent):
    name = "TechnicalAgent"
    role = "Independent quantitative chart analyst"
    stage = "B"
    dependencies = ["MarketDataAgent"]
    essential = True
    output_schema = TechnicalOutput

    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        symbol = ctx["symbol"]
        tf = ctx.get("timeframe", "15m")
        spec = INSTRUMENTS[symbol]
        raw_df: Optional[pd.DataFrame] = ctx.get("market_df")
        if raw_df is None or raw_df.empty:
            raise RuntimeError("market_df missing from context")

        d = compute_indicators(raw_df)
        ctx["indicators_df"] = d
        smc = analyze_smc(d, tf)
        ctx["smc_data"] = smc
        pivots = compute_pivots_and_fib(d)

        last = d.iloc[-1]
        price = float(last["close"])
        e9, e20, e50, e100, e200 = (
            float(last["ema9"]), float(last["ema20"]), float(last["ema50"]),
            float(last["ema100"]), float(last["ema200"]),
        )
        rsi = float(last["rsi"]) if not pd.isna(last["rsi"]) else 50.0
        adx = float(last["adx"]) if not pd.isna(last["adx"]) else 20.0
        atr = float(last["atr"]) if not pd.isna(last["atr"]) else price * 0.005
        macd_h = float(last["macd_hist"]) if not pd.isna(last["macd_hist"]) else 0.0

        if price > e50 and e20 > e50 and e50 > e200:
            trend = "STRONG_BULLISH"
        elif price < e50 and e20 < e50 and e50 < e200:
            trend = "STRONG_BEARISH"
        elif price > e50:
            trend = "BULLISH"
        elif price < e50:
            trend = "BEARISH"
        else:
            trend = "NEUTRAL"

        momentum = "BULLISH" if (rsi >= 55 and macd_h > 0) else ("BEARISH" if (rsi <= 45 and macd_h < 0) else "NEUTRAL")
        atr_pct = (atr / price * 100.0) if price > 0 else 0.0
        vol_state = "HIGH" if atr_pct > 1.2 else ("LOW" if atr_pct < 0.25 else "NORMAL")

        mtf = {}
        if ctx.get("preloaded_df") is None and ctx.get("db") is not None:
            mtf = compute_mtf_bias_matrix(spec, ctx["db"])

        ind_snapshot = {
            "close": round(price, spec.digits),
            "ema9": round(e9, spec.digits), "ema20": round(e20, spec.digits),
            "ema50": round(e50, spec.digits), "ema100": round(e100, spec.digits), "ema200": round(e200, spec.digits),
            "sma20": round(float(last["sma20"]), spec.digits), "sma50": round(float(last["sma50"]), spec.digits),
            "rsi": round(rsi, 2), "macd": round(float(last["macd"]), 5),
            "macd_signal": round(float(last["macd_signal"]), 5), "macd_hist": round(macd_h, 5),
            "adx": round(adx, 2), "atr": round(atr, spec.digits),
            "bb_up": round(float(last["bb_up"]), spec.digits), "bb_dn": round(float(last["bb_dn"]), spec.digits),
            "vwap": round(float(last["vwap"]), spec.digits) if not pd.isna(last["vwap"]) else None,
        }

        smc_summary = {
            "trend": smc["trend"],
            "struct_event": smc.get("struct"),
            "sweep": smc.get("sweep"),
            "pdh": smc.get("pdh"),
            "pdl": smc.get("pdl"),
            "eq_price": smc.get("eq_price"),
            "fvg_bull_count": len(smc["fvg_bull"]),
            "fvg_bear_count": len(smc["fvg_bear"]),
            "ob_bull_count": len(smc["ob_bull"]),
            "ob_bear_count": len(smc["ob_bear"]),
            "structures": [asdict(s) for s in smc.get("structures", [])],
        }

        key_levels = {
            "resistance": [round(x, spec.digits) for _, x in smc.get("bsl", [])[-2:]],
            "support": [round(x, spec.digits) for _, x in smc.get("ssl", [])[-2:]],
            "pivot_p": round(pivots["P"], spec.digits) if "P" in pivots else None,
            "fib_618": round(pivots["fib_618"], spec.digits) if "fib_618" in pivots else None,
        }

        conf = 84.0 if len(d) >= 150 else 65.0
        logs.append(f"TechnicalAgent: trend={trend}, smc={smc['trend']}, RSI={rsi:.1f}, ADX={adx:.1f}")
        return {
            "symbol": symbol,
            "timeframe": tf,
            "trend": trend,
            "momentum": momentum,
            "volatility_state": vol_state,
            "indicators": ind_snapshot,
            "pivots_fib": {k: round(v, spec.digits) for k, v in pivots.items()},
            "smc_summary": smc_summary,
            "mtf_bias": mtf,
            "key_levels": key_levels,
            "confidence": conf,
            "data_sources": ["Python Deterministic TA & SMC Engine"],
            "_warnings": [] if len(d) >= 100 else ["Fewer than 100 bars available for EMA200 warmup."],
        }
