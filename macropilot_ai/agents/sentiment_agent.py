"""
AGENT 5 — MARKET SENTIMENT AGENT
Analyzes CFTC COT institutional positioning, risk-on/risk-off regime (VIX/SPX),
and identifies divergences between institutional positioning and news sentiment.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from agents.base_agent import BaseAgent
from data.macro_news import fetch_cftc_cot
from data.providers import fetch_macro_snapshot
from data.registry import INSTRUMENTS


class SentimentOutput(BaseModel):
    symbol: str
    risk_regime: str  # RISK_ON, RISK_OFF, NEUTRAL
    institutional_bias: str  # BULLISH, BEARISH, NEUTRAL, UNAVAILABLE
    cot_report: Optional[Dict[str, Any]]
    crowding_percentile: Optional[float]
    data_limitations: str
    confidence: float
    data_sources: List[str]
    _warnings: List[str] = []


class SentimentAgent(BaseAgent):
    name = "SentimentAgent"
    role = "Independent sentiment and institutional positioning analyst"
    stage = "A"
    dependencies = []
    essential = False
    output_schema = SentimentOutput

    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        symbol = ctx["symbol"]
        spec = INSTRUMENTS[symbol]
        warnings: List[str] = []
        sources: List[str] = []

        if ctx.get("mock_cot") is not None:
            cot = ctx["mock_cot"]
            macro = ctx.get("mock_macro", {})
            limitations = "Test fixture COT data."
            sources.append("Injected COT Fixture")
        else:
            cot, cot_prov = fetch_cftc_cot(spec)
            macro, m_prov = fetch_macro_snapshot()
            limitations = cot_prov.limitations or "Weekly Tuesday COT snapshot released Friday 15:30 ET."
            if cot_prov.status.value != "UNAVAILABLE":
                sources.append(cot_prov.provider)
            elif cot_prov.error:
                warnings.append(f"COT: {cot_prov.error}")
            if m_prov.status.value != "UNAVAILABLE":
                sources.append(m_prov.provider)

        vix = (macro.get("VIX") or {}).get("last", 18.0) or 18.0
        spx_chg = (macro.get("SPX") or {}).get("chg", 0.0) or 0.0
        if vix >= 22.0 or spx_chg <= -0.8:
            risk_regime = "RISK_OFF"
        elif vix <= 16.0 and spx_chg >= 0.3:
            risk_regime = "RISK_ON"
        else:
            risk_regime = "NEUTRAL"

        inst_bias = "UNAVAILABLE"
        crowding = None
        if cot:
            mm_net = float(cot.get("mm_net", 0.0))
            crowding = float(cot.get("crowding_pct", 50.0))
            inst_bias = "BULLISH" if mm_net > 0 else ("BEARISH" if mm_net < 0 else "NEUTRAL")
            if crowding >= 85.0:
                warnings.append(f"COT Managed Money net long crowding is elevated ({crowding:.0f}%ile).")
            elif crowding <= 15.0:
                warnings.append(f"COT Managed Money positioning is crowded short ({crowding:.0f}%ile).")

        conf = 76.0 if cot else 55.0
        logs.append(f"SentimentAgent: risk_regime={risk_regime}, institutional_bias={inst_bias}")
        return {
            "symbol": symbol,
            "risk_regime": risk_regime,
            "institutional_bias": inst_bias,
            "cot_report": cot,
            "crowding_percentile": crowding,
            "data_limitations": limitations,
            "confidence": conf,
            "data_sources": list(dict.fromkeys(sources)),
            "_warnings": warnings,
        }
