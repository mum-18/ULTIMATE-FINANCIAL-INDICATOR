"""
AGENT 6 — INDEPENDENT TRADING STRATEGY AGENT
Performs independent deterministic strategy calculations using validated market data
and upstream evidence, generating BUY, SELL, or NO TRADE setups with Entry, SL, TP1/2/3,
invalidation, expiry, and analytical confidence.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel

from agents.base_agent import BaseAgent
from analysis.orderflow import analyze_order_flow, compute_volume_profile
from analysis.technical import analyze_smc, compute_indicators
from data.registry import INSTRUMENTS, TIMEFRAMES


class StrategyOutput(BaseModel):
    instrument: str
    timeframe: str
    direction: str  # BUY, SELL, NO TRADE
    decision: str
    score: float
    entry: float
    entry_zone: List[float]
    sl: float
    tp1: float
    tp2: float
    tp3: float
    risk_dist: float
    rr1: float
    rr2: float
    rr3: float
    atr: float
    price: float
    market_trend: str
    fundamental_bias: str
    technical_evidence: List[str]
    liquidity_evidence: List[str]
    news_risk: str
    invalidation_level: str
    setup_expiry_utc: str
    analytical_confidence: float
    reasons: List[Tuple[float, str]]
    confidence: float
    data_sources: List[str]
    _warnings: List[str] = []


class StrategyAgent(BaseAgent):
    name = "StrategyAgent"
    role = "Independent trading strategy & opportunity generator"
    stage = "C"
    dependencies = ["MarketDataAgent", "TechnicalAgent"]
    essential = True
    output_schema = StrategyOutput

    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        symbol = ctx["symbol"]
        tf = ctx.get("timeframe", "15m")
        spec = INSTRUMENTS[symbol]

        d: Optional[pd.DataFrame] = ctx.get("indicators_df")
        if d is None:
            raw_df = ctx.get("market_df")
            if raw_df is None or raw_df.empty:
                raise RuntimeError("Market DataFrame unavailable for StrategyAgent")
            d = compute_indicators(raw_df)

        smc = ctx.get("smc_data") or analyze_smc(d, tf)
        vp = ctx.get("volume_profile") or compute_volume_profile(d, window=200)
        flow = ctx.get("orderflow_data") or analyze_order_flow(d, None)

        macro_res = ctx.get("results", {}).get("MacroAgent")
        macro_out = macro_res.output if (macro_res and macro_res.status.value != "FAILED") else {}
        news_res = ctx.get("results", {}).get("NewsAgent")
        news_out = news_res.output if (news_res and news_res.status.value != "FAILED") else {}

        last = d.iloc[-1]
        price = float(last["close"])
        atr = float(last["atr"]) if not pd.isna(last["atr"]) and last["atr"] > 0 else price * 0.005
        reasons: List[Tuple[float, str]] = []
        tech_ev: List[str] = []
        liq_ev: List[str] = []

        def add(pts: float, txt: str, bucket: str = "tech"):
            reasons.append((float(pts), txt))
            if bucket == "liq":
                liq_ev.append(txt)
            else:
                tech_ev.append(txt)

        # 1. Trend & EMA alignment
        e20, e50, e200 = float(last["ema20"]), float(last["ema50"]), float(last["ema200"])
        t_pts = (6 if price > e50 else -6) + (6 if e20 > e50 else -6) + (4 if e50 > e200 else -4)
        if len(d) > 6:
            t_pts += 4 if d["ema20"].iloc[-1] > d["ema20"].iloc[-6] else -4
        add(t_pts, f"EMA Stack ({'Bullish' if t_pts > 0 else 'Bearish'}): price vs EMA50/200.")

        # 2. SMC Structure
        s_pts = 10 if smc["trend"] == "bull" else (-10 if smc["trend"] == "bear" else 0)
        st_ev = smc.get("struct")
        if st_ev and st_ev["bars_ago"] <= 10:
            up = "up" in st_ev["event"]
            s_pts += (12 if "CHoCH" in st_ev["event"] else 10) * (1 if up else -1)
            add(s_pts, f"SMC Structure: {st_ev['event']} ({st_ev['bars_ago']} bars ago).")
        else:
            add(s_pts, f"SMC Sequence: {smc['trend'].upper()}.")

        # 3. Value Area / VWAP
        v_pts = (4 if price > last["vwap"] else -4) if not pd.isna(last["vwap"]) else 0
        if vp:
            v_pts += 4 if price > vp["poc"] else -4
        add(v_pts, f"Value Control: {'Above' if v_pts > 0 else 'Below' if v_pts < 0 else 'At'} VWAP/POC.", "liq")

        # 4. Momentum RSI
        rsi = float(last["rsi"]) if not pd.isna(last["rsi"]) else 50.0
        rp = 6 if 53 <= rsi < 72 else (-6 if 28 < rsi <= 47 else (-5 if rsi >= 78 else (5 if rsi <= 22 else 0)))
        add(rp, f"RSI(14) = {rsi:.1f}.")

        # 5. Institutional Zones (FVG / Order Block)
        near = 0.45 * atr
        for _, lo_z, hi_z in smc["fvg_bull"] + smc["ob_bull"]:
            if lo_z - near <= price <= hi_z + near:
                add(12.0, "Price testing Bullish FVG / Order Block demand.", "liq")
                break
        for _, lo_z, hi_z in smc["fvg_bear"] + smc["ob_bear"]:
            if lo_z - near <= price <= hi_z + near:
                add(-12.0, "Price testing Bearish FVG / Order Block supply.", "liq")
                break

        # 6. Liquidity Sweep
        if smc["sweep"]:
            way, lvl, ago = smc["sweep"]
            add(12.0 if way == "bull" else -12.0, f"Liquidity Sweep ({ago} bars ago) at {lvl:.{spec.digits}f} -> {way.upper()}.", "liq")

        # 7. Real Order Flow
        if flow.get("available"):
            add(flow["pts"], f"Real Order Flow: delta10={flow['ratio10']*100:+.0f}%, div={flow['div'] or 'none'}, absorb={flow['absorb'] or 'none'}.", "liq")

        # 8. Independent Macro Alignment Check (does not blindly obey)
        fund_bias = macro_out.get("fundamental_bias", "NEUTRAL")
        if fund_bias == "BULLISH":
            add(6.0, "Macro alignment: Fundamental bias BULLISH.")
        elif fund_bias == "BEARISH":
            add(-6.0, "Macro alignment: Fundamental bias BEARISH.")

        score = float(np.clip(sum(p for p, _ in reasons), -100.0, 100.0))
        news_risk = news_out.get("high_impact_risk", "")

        decision = "BUY" if score >= 30 else ("SELL" if score <= -30 else "NO TRADE")
        warnings: List[str] = []
        if news_risk and decision in ("BUY", "SELL"):
            warnings.append(f"Setup downgraded to NO TRADE due to high-impact news window: {news_risk}")
            decision = "NO TRADE"

        side_dir = 1 if (decision == "BUY" or (decision == "NO TRADE" and score >= 0)) else -1
        sl_dist = max(0.9 * atr, min(2.4 * atr, 1.5 * atr))
        if side_dir > 0 and smc["sl"]:
            cand_sl = min(p for _, p in smc["sl"][-2:]) - 0.25 * atr
            if 0.6 * atr <= (price - cand_sl) <= 2.6 * atr:
                sl_dist = price - cand_sl
        elif side_dir < 0 and smc["sh"]:
            cand_sl = max(p for _, p in smc["sh"][-2:]) + 0.25 * atr
            if 0.6 * atr <= (cand_sl - price) <= 2.6 * atr:
                sl_dist = cand_sl - price

        entry = price
        zone_pad = 0.15 * atr
        entry_zone = [round(entry - zone_pad, spec.digits), round(entry + zone_pad, spec.digits)]
        sl = entry - side_dir * sl_dist
        tp1 = entry + side_dir * 1.5 * sl_dist
        tp2 = entry + side_dir * 2.5 * sl_dist
        tp3 = entry + side_dir * 3.5 * sl_dist

        expiry_dt = datetime.now(timezone.utc) + timedelta(seconds=TIMEFRAMES.get(tf, 900) * 6)
        conf = min(100.0, max(25.0, abs(score)))

        logs.append(f"StrategyAgent: {symbol} ({tf}) -> {decision} | score={score:+.1f} | R:R2=1:2.5")
        return {
            "instrument": symbol,
            "timeframe": tf,
            "direction": decision,
            "decision": decision,
            "score": round(score, 2),
            "entry": round(entry, spec.digits),
            "entry_zone": entry_zone,
            "sl": round(sl, spec.digits),
            "tp1": round(tp1, spec.digits),
            "tp2": round(tp2, spec.digits),
            "tp3": round(tp3, spec.digits),
            "risk_dist": round(sl_dist, spec.digits),
            "rr1": 1.5,
            "rr2": 2.5,
            "rr3": 3.5,
            "atr": round(atr, spec.digits),
            "price": round(price, spec.digits),
            "market_trend": smc["trend"].upper(),
            "fundamental_bias": fund_bias,
            "technical_evidence": tech_ev,
            "liquidity_evidence": liq_ev,
            "news_risk": news_risk,
            "invalidation_level": f"Bar close {'below' if side_dir > 0 else 'above'} {sl:.{spec.digits}f}",
            "setup_expiry_utc": expiry_dt.strftime("%Y-%m-%d %H:%M UTC"),
            "analytical_confidence": round(conf, 1),
            "reasons": sorted(reasons, key=lambda x: -abs(x[0])),
            "confidence": round(conf, 1),
            "data_sources": ["Deterministic Multi-Factor Strategy Engine"],
            "_warnings": warnings,
        }
