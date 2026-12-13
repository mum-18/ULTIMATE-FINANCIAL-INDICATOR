"""
AGENT 7 — REVERSAL DETECTION AGENT
Dedicated market reversal prediction and early-warning intelligence.
Operates independently from StrategyAgent with 3 warning levels:
- LEVEL 1: REVERSAL WATCH
- LEVEL 2: REVERSAL CONFIRMATION
- LEVEL 3: HIGH REVERSAL RISK
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel

from agents.base_agent import BaseAgent
from analysis.orderflow import compute_volume_profile
from analysis.technical import analyze_smc, compute_indicators
from data.registry import INSTRUMENTS


class ReversalOutput(BaseModel):
    symbol: str
    timeframe: str
    current_trend: str
    potential_reversal_direction: str
    warning_level: str  # NONE, LEVEL 1: REVERSAL WATCH, LEVEL 2: REVERSAL CONFIRMATION, LEVEL 3: HIGH REVERSAL RISK
    bull_reversal_score: int
    bear_reversal_score: int
    evidence: List[str]
    suggested_protective_action: str
    confidence: float
    data_sources: List[str]
    _warnings: List[str] = []


def evaluate_reversal_direction(
    d: pd.DataFrame, smc: Dict[str, Any], vp: Optional[Dict[str, Any]],
    existing_trend_side: str, digits: int = 2
) -> Dict[str, Any]:
    """
    Analyze RSI/MACD divergence, ADX roll-over, EMA cross, ATR expansion,
    candlestick rejection, liquidity sweeps, CHoCH/BOS, and S/R rejection.
    """
    if d is None or len(d) < 20:
        return {"score": 0, "warnings": []}

    last = d.iloc[-1]
    prev = d.iloc[-2]
    price = float(last["close"])
    rsi = float(last["rsi"]) if not pd.isna(last["rsi"]) else 50.0
    rsi_prev5 = float(d["rsi"].iloc[-6]) if len(d) >= 6 and not pd.isna(d["rsi"].iloc[-6]) else rsi
    macd_h = float(last["macd_hist"]) if not pd.isna(last["macd_hist"]) else 0.0
    macd_h_prev = float(prev["macd_hist"]) if not pd.isna(prev["macd_hist"]) else 0.0
    adx = float(last["adx"]) if not pd.isna(last["adx"]) else 20.0
    adx_prev = float(prev["adx"]) if not pd.isna(prev["adx"]) else adx
    atr = float(last["atr"]) if not pd.isna(last["atr"]) else 0.0
    atr_mean = float(d["atr"].tail(20).mean()) if not pd.isna(d["atr"].tail(20).mean()) else atr

    score = 0
    warnings: List[str] = []
    st_ev = smc.get("struct")
    sweep = smc.get("sweep")

    if existing_trend_side == "BUY":
        if st_ev and "down" in st_ev["event"] and st_ev["bars_ago"] <= 6:
            score += 30
            warnings.append(f"Opposing structure break ({st_ev['event']})")
        if float(last["high"]) >= float(d["high"].tail(10).max()) and rsi < rsi_prev5 - 2.0:
            score += 20
            warnings.append(f"Bearish RSI divergence (RSI {rsi:.1f} vs {rsi_prev5:.1f})")
        if rsi >= 68 and macd_h < macd_h_prev:
            score += 20
            warnings.append(f"Momentum deterioration (RSI {rsi:.0f}, MACD hist declining)")
        if sweep and sweep[0] == "bear":
            score += 20
            warnings.append(f"Bearish liquidity sweep above {sweep[1]:.{digits}f}")
        if float(last["close"]) < float(prev["low"]) and float(last["close"]) < float(last["open"]):
            score += 15
            warnings.append("Bearish candlestick rejection / failed continuation")
        if vp and float(prev["close"]) > vp["vah"] and price < vp["vah"]:
            score += 15
            warnings.append("Failed breakout above VAH (re-entering Value Area)")
        if adx > 25 and adx < adx_prev:
            score += 10
            warnings.append(f"ADX trend strength rolling over ({adx:.1f} < {adx_prev:.1f})")
    else:
        if st_ev and "up" in st_ev["event"] and st_ev["bars_ago"] <= 6:
            score += 30
            warnings.append(f"Opposing structure break ({st_ev['event']})")
        if float(last["low"]) <= float(d["low"].tail(10).min()) and rsi > rsi_prev5 + 2.0:
            score += 20
            warnings.append(f"Bullish RSI divergence (RSI {rsi:.1f} vs {rsi_prev5:.1f})")
        if rsi <= 32 and macd_h > macd_h_prev:
            score += 20
            warnings.append(f"Bearish exhaustion (RSI {rsi:.0f}, MACD hist curling up)")
        if sweep and sweep[0] == "bull":
            score += 20
            warnings.append(f"Bullish liquidity sweep below {sweep[1]:.{digits}f}")
        if float(last["close"]) > float(prev["high"]) and float(last["close"]) > float(last["open"]):
            score += 15
            warnings.append("Bullish candlestick rejection / failed breakdown")
        if vp and float(prev["close"]) < vp["val"] and price > vp["val"]:
            score += 15
            warnings.append("Failed breakdown below VAL (re-entering Value Area)")
        if adx > 25 and adx < adx_prev:
            score += 10
            warnings.append(f"ADX trend strength rolling over ({adx:.1f} < {adx_prev:.1f})")

    if atr_mean > 0 and atr > 1.35 * atr_mean and score > 0:
        score += 10
        warnings.append("ATR volatility expansion accompanying reversal clues")

    return {"score": min(100, score), "warnings": warnings}


class ReversalAgent(BaseAgent):
    name = "ReversalAgent"
    role = "Dedicated market reversal prediction and early-warning intelligence"
    stage = "B"
    dependencies = ["MarketDataAgent"]
    essential = False
    output_schema = ReversalOutput

    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        symbol = ctx["symbol"]
        tf = ctx.get("timeframe", "15m")
        spec = INSTRUMENTS[symbol]

        raw_df: Optional[pd.DataFrame] = ctx.get("market_df")
        if raw_df is None or raw_df.empty:
            raise RuntimeError("market_df missing for ReversalAgent")

        # Independent indicator & SMC computation (does not depend on TechnicalAgent)
        d = compute_indicators(raw_df)
        smc = analyze_smc(d, tf)
        vp = compute_volume_profile(d, bins=48, window=250)

        rev_against_bull = evaluate_reversal_direction(d, smc, vp, "BUY", spec.digits)
        rev_against_bear = evaluate_reversal_direction(d, smc, vp, "SELL", spec.digits)

        current_trend = smc["trend"].upper()
        if rev_against_bull["score"] >= rev_against_bear["score"]:
            dom_score = rev_against_bull["score"]
            rev_dir = "BEARISH"
            evidence = rev_against_bull["warnings"]
        else:
            dom_score = rev_against_bear["score"]
            rev_dir = "BULLISH"
            evidence = rev_against_bear["warnings"]

        if dom_score >= 65 and len(evidence) >= 2:
            level = "LEVEL 3: HIGH REVERSAL RISK"
            action = "Consider tightening stops aggressively or recommending partial/full profit exit."
        elif dom_score >= 40 and len(evidence) >= 2:
            level = "LEVEL 2: REVERSAL CONFIRMATION"
            action = "Move protective stop to break-even / ATR trail; avoid adding counter-evidence exposure."
        elif dom_score >= 20:
            level = "LEVEL 1: REVERSAL WATCH"
            action = "Early weakening momentum detected; monitor upcoming bar closes."
        else:
            level = "NONE"
            rev_dir = "NONE"
            action = "No material reversal threat detected."

        ctx["reversal_data"] = {
            "warning_level": level,
            "potential_reversal_direction": rev_dir,
            "bull_reversal_score": rev_against_bull["score"],
            "bear_reversal_score": rev_against_bear["score"],
            "evidence": evidence,
        }

        logs.append(f"ReversalAgent: {level} ({rev_dir}, score={dom_score})")
        return {
            "symbol": symbol,
            "timeframe": tf,
            "current_trend": current_trend,
            "potential_reversal_direction": rev_dir,
            "warning_level": level,
            "bull_reversal_score": rev_against_bull["score"],
            "bear_reversal_score": rev_against_bear["score"],
            "evidence": evidence,
            "suggested_protective_action": action,
            "confidence": 80.0 if len(d) >= 50 else 55.0,
            "data_sources": ["Independent Python Divergence & Structure Scanner"],
            "_warnings": [f"{level}: {'; '.join(evidence)}"] if level != "NONE" else [],
        }
