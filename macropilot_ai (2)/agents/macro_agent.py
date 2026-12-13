"""
AGENT 2 — MACROECONOMIC INTELLIGENCE AGENT
Independent fundamental & macroeconomic analyst using FRED, US Treasury Yield Curve,
and cross-asset macro proxies (DXY, US10Y, WTI, Gold).
"""
from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel

from agents.base_agent import BaseAgent
from data.macro_news import fetch_fred_macro_bundle
from data.providers import fetch_macro_snapshot, fetch_treasury_yield_curve


class MacroOutput(BaseModel):
    fundamental_bias: str  # BULLISH, BEARISH, NEUTRAL
    gold_macro_bias: str
    commodity_pressure: str
    usd_strength: str
    rate_expectations: str
    yield_curve_2s10s: float | None
    macro_snapshot: Dict[str, Any]
    fred_indicators: Dict[str, Any]
    treasury_curve: Dict[str, Any]
    drivers: List[str]
    confidence: float
    data_sources: List[str]
    _warnings: List[str] = []


class MacroAgent(BaseAgent):
    name = "MacroAgent"
    role = "Independent fundamental and macroeconomic analyst"
    stage = "A"
    dependencies = []
    essential = False
    output_schema = MacroOutput

    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        symbol = ctx["symbol"]
        warnings: List[str] = []
        sources: List[str] = []

        if ctx.get("mock_macro") is not None:
            macro = ctx["mock_macro"]
            fred = ctx.get("mock_fred", {})
            curve = ctx.get("mock_curve", {})
            sources.append("Injected Macro Test Fixture")
        else:
            macro, m_prov = fetch_macro_snapshot()
            fred, f_prov = fetch_fred_macro_bundle()
            curve, t_prov = fetch_treasury_yield_curve()
            for p in (m_prov, f_prov, t_prov):
                if p.status.value != "UNAVAILABLE":
                    sources.append(p.provider)
                elif p.error:
                    warnings.append(f"{p.component}: {p.error}")

        dxy_chg = (macro.get("DXY") or {}).get("chg", 0.0) or 0.0
        us10y_chg = (macro.get("US10Y") or {}).get("chg", 0.0) or 0.0
        vix_last = (macro.get("VIX") or {}).get("last", 18.0) or 18.0
        wti_chg = (macro.get("WTI") or {}).get("chg", 0.0) or 0.0

        # USD Strength assessment
        usd_score = (1 if dxy_chg > 0.1 else (-1 if dxy_chg < -0.1 else 0)) + (1 if us10y_chg > 0.5 else (-1 if us10y_chg < -0.5 else 0))
        usd_strength = "STRONG" if usd_score > 0 else ("WEAK" if usd_score < 0 else "NEUTRAL")

        # Yield Curve 10Y-2Y
        y2, y10 = curve.get("2Y"), curve.get("10Y")
        spread_2s10s = round(float(y10) - float(y2), 3) if (y2 is not None and y10 is not None) else None

        # Inflation & Fed Policy from FRED
        cpi_yoy = (fred.get("CORE_CPI") or {}).get("yoy_pct") or (fred.get("CPI") or {}).get("yoy_pct")
        fed_funds = (fred.get("FED_FUNDS") or {}).get("latest")
        real_yield = (fred.get("US10Y_REAL") or {}).get("latest")
        unrate = (fred.get("UNEMPLOYMENT") or {}).get("latest")

        drivers: List[str] = []
        if cpi_yoy is not None:
            drivers.append(f"CPI/Core CPI YoY: {cpi_yoy:.2f}%")
        if fed_funds is not None:
            drivers.append(f"Effective Fed Funds Rate: {fed_funds:.2f}%")
        if real_yield is not None:
            drivers.append(f"10Y Real Yield (TIPS): {real_yield:.2f}%")
        if unrate is not None:
            drivers.append(f"US Unemployment Rate: {unrate:.1f}%")
        if spread_2s10s is not None:
            drivers.append(f"US Treasury 10Y-2Y Spread: {spread_2s10s:+.3f}%")
        if macro.get("DXY"):
            drivers.append(f"DXY: {macro['DXY']['last']:.2f} ({dxy_chg:+.2f}%)")
        if macro.get("US10Y"):
            drivers.append(f"US10Y Yield: {macro['US10Y']['last']:.2f}% ({us10y_chg:+.2f}%)")

        # Gold macro bias: inverse to USD & real yields, positive on elevated VIX
        gold_score = (-1 if dxy_chg > 0.1 else (1 if dxy_chg < -0.1 else 0)) + (-1 if us10y_chg > 0.5 else (1 if us10y_chg < -0.5 else 0))
        if vix_last >= 22.0:
            gold_score += 1
        gold_bias = "BULLISH" if gold_score > 0 else ("BEARISH" if gold_score < 0 else "NEUTRAL")

        # Commodity pressure
        comm_bias = "BULLISH" if (wti_chg > 0.5 or dxy_chg < -0.15) else ("BEARISH" if (wti_chg < -0.5 and dxy_chg > 0.15) else "NEUTRAL")

        # Symbol-specific fundamental bias
        if symbol in ("XAUUSD", "XAGUSD"):
            fund_bias = gold_bias
        elif symbol in ("USOIL", "BRENT", "NATGAS", "COPPER"):
            fund_bias = comm_bias
        elif symbol.endswith("USD") and symbol != "USD":
            fund_bias = "BULLISH" if usd_strength == "WEAK" else ("BEARISH" if usd_strength == "STRONG" else "NEUTRAL")
        elif symbol.startswith("USD") or symbol == "DXY":
            fund_bias = "BULLISH" if usd_strength == "STRONG" else ("BEARISH" if usd_strength == "WEAK" else "NEUTRAL")
        else:
            fund_bias = "NEUTRAL"

        rate_exp = "HAWKISH / HIGHER-FOR-LONGER" if (cpi_yoy and cpi_yoy > 2.8) else ("DOVISH / EASING BIAS" if (unrate and unrate >= 4.4) else "DATA-DEPENDENT / HOLD")
        conf = 78.0 if sources else 45.0
        logs.append(f"MacroAgent evaluated {symbol}: fundamental_bias={fund_bias}, USD={usd_strength}, Gold={gold_bias}")

        return {
            "fundamental_bias": fund_bias,
            "gold_macro_bias": gold_bias,
            "commodity_pressure": comm_bias,
            "usd_strength": usd_strength,
            "rate_expectations": rate_exp,
            "yield_curve_2s10s": spread_2s10s,
            "macro_snapshot": macro,
            "fred_indicators": fred,
            "treasury_curve": curve,
            "drivers": drivers,
            "confidence": conf,
            "data_sources": list(dict.fromkeys(sources)),
            "_warnings": warnings,
        }
