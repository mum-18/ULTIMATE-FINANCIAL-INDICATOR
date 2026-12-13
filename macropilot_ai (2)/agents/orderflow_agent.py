"""
AGENT 4 — ORDER FLOW & LIQUIDITY AGENT
Independent institutional market-structure researcher.
Explicitly distinguishes actual exchange aggressor volume vs polled/tick volume
and never fabricates institutional order flow when unavailable.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel

from agents.base_agent import BaseAgent
from analysis.orderflow import analyze_order_flow, build_footprint, compute_volume_profile, detect_stacked_imbalances
from data.registry import INSTRUMENTS


class OrderFlowOutput(BaseModel):
    symbol: str
    order_flow_available: bool
    volume_classification: str
    delta_ratio_10: float
    cvd_last: float
    divergence: Optional[str]
    absorption: Optional[str]
    flow_score: float
    volume_profile: Optional[Dict[str, Any]]
    stacked_imbalances: List[Dict[str, Any]]
    confidence: float
    data_sources: List[str]
    _warnings: List[str] = []


class OrderFlowAgent(BaseAgent):
    name = "OrderFlowAgent"
    role = "Independent institutional market-structure & order-flow researcher"
    stage = "B"
    dependencies = ["MarketDataAgent"]
    essential = False
    output_schema = OrderFlowOutput

    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        symbol = ctx["symbol"]
        spec = INSTRUMENTS[symbol]
        d: Optional[pd.DataFrame] = ctx.get("indicators_df")
        if d is None:
            d = ctx.get("market_df")
        if d is None or d.empty:
            raise RuntimeError("Market DataFrame unavailable for OrderFlowAgent")

        live_feed = ctx.get("live_feed")
        feed_stats = None
        stacked: List[Dict[str, Any]] = []
        if live_feed and spec.source == "binance":
            feed_stats = {
                "60": live_feed.flow_window(spec.ticker, 60),
                "300": live_feed.flow_window(spec.ticker, 300),
            }
            fp = build_footprint(live_feed.get_all_trades(spec.ticker), spec.fp_bin, minutes=12)
            for m_ts, side, lo_i, hi_i in detect_stacked_imbalances(fp, spec.fp_bin)[-5:]:
                stacked.append({"minute_ts": m_ts, "side": side, "low": lo_i, "high": hi_i})

        flow = analyze_order_flow(d, feed_stats)
        vp = compute_volume_profile(d, bins=48, window=250)
        ctx["volume_profile"] = vp
        ctx["orderflow_data"] = flow

        vp_summary = None
        if vp:
            vp_summary = {
                "poc": round(vp["poc"], spec.digits),
                "vah": round(vp["vah"], spec.digits),
                "val": round(vp["val"], spec.digits),
                "hvn": [round(x, spec.digits) for x in vp["hvn"]],
                "lvn": [round(x, spec.digits) for x in vp["lvn"]],
                "state": vp["state"],
            }

        warnings: List[str] = []
        if not flow["available"]:
            warnings.append(f"Order flow unavailable for {symbol}: {flow['volume_type']} (no synthetic delta fabricated).")

        conf = 85.0 if flow["available"] else 50.0
        logs.append(f"OrderFlowAgent: available={flow['available']}, type={flow['volume_type']}, pts={flow['pts']:+.1f}")
        return {
            "symbol": symbol,
            "order_flow_available": bool(flow["available"]),
            "volume_classification": flow["volume_type"],
            "delta_ratio_10": round(float(flow["ratio10"]), 4),
            "cvd_last": round(float(flow["cvd_last"]), 2),
            "divergence": flow["div"],
            "absorption": flow["absorb"],
            "flow_score": round(float(flow["pts"]), 2),
            "volume_profile": vp_summary,
            "stacked_imbalances": stacked,
            "confidence": conf,
            "data_sources": ["Binance Aggressor Trades & Volume Profile" if flow["available"] else "Volume Profile (No Exchange Delta)"],
            "_warnings": warnings,
        }
