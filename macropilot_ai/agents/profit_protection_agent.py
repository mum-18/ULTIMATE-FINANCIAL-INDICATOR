"""
AGENT 8 — SMART PROFIT PROTECTION AGENT
Independent trade-monitoring and profit-protection analyst for hypothetical or
manually recorded positions. Never executes broker orders.
Discloses slippage and price-gap risk on all exit recommendations.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel

from agents.base_agent import BaseAgent
from data.registry import INSTRUMENTS


class ProfitProtectionOutput(BaseModel):
    monitored_count: int
    recommendations: List[Dict[str, Any]]
    overall_action: str  # NONE, HOLD, PROTECT_PROFITS, PARTIAL_EXIT, FULL_EXIT
    slippage_gap_disclosure: str
    confidence: float
    data_sources: List[str]
    _warnings: List[str] = []


class ProfitProtectionAgent(BaseAgent):
    name = "ProfitProtectionAgent"
    role = "Independent hypothetical position-monitoring & profit-protection analyst"
    stage = "C"
    dependencies = ["MarketDataAgent"]
    essential = False
    output_schema = ProfitProtectionOutput

    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        symbol = ctx["symbol"]
        spec = INSTRUMENTS[symbol]
        positions: List[Dict[str, Any]] = ctx.get("hypothetical_positions") or []
        md_out = ctx["results"]["MarketDataAgent"].output
        curr_price = float(md_out["current_price"])

        d: Optional[pd.DataFrame] = ctx.get("indicators_df")
        if d is None:
            d = ctx.get("market_df")
        atr = float(d["atr"].iloc[-1]) if (d is not None and not d.empty and "atr" in d and not pd.isna(d["atr"].iloc[-1])) else curr_price * 0.005

        rev_res = ctx["results"].get("ReversalAgent")
        rev_out = rev_res.output if (rev_res and rev_res.status.value != "FAILED") else {}
        bull_rev_score = int(rev_out.get("bull_reversal_score", 0))
        bear_rev_score = int(rev_out.get("bear_reversal_score", 0))
        rev_level = rev_out.get("warning_level", "NONE")

        recs: List[Dict[str, Any]] = []
        warnings: List[str] = []
        priority_action = "NONE"

        for pos in positions:
            if pos["symbol"] != symbol:
                continue
            side = pos["side"].upper()
            entry = float(pos["entry_price"])
            sl = float(pos["stop_loss"])
            units = float(pos["units"])
            tx_cost = float(pos.get("tx_cost", 0.0))

            risk_dist = max(abs(entry - sl), 1e-9)
            favorable_move = (curr_price - entry) if side == "BUY" else (entry - curr_price)
            unrealized_pl = favorable_move * units - tx_cost
            r_achieved = favorable_move / risk_dist
            relevant_rev = bull_rev_score if side == "BUY" else bear_rev_score

            be_stop = entry + (tx_cost / max(units, 1e-9)) * (1 if side == "BUY" else -1)
            atr_trail = (curr_price - 1.2 * atr) if side == "BUY" else (curr_price + 1.2 * atr)

            if r_achieved >= 0.8 and relevant_rev >= 65:
                action = "FULL_EXIT"
                rationale = f"Profitable ({r_achieved:+.2f}R) with {rev_level} (score {relevant_rev}/100)."
                priority_action = "FULL_EXIT"
            elif r_achieved >= 1.5 and relevant_rev >= 40:
                action = "PARTIAL_EXIT"
                rationale = f"Reached {r_achieved:+.2f}R; lock 50% partial profit & trail remainder at {atr_trail:.{spec.digits}f}."
                if priority_action != "FULL_EXIT":
                    priority_action = "PARTIAL_EXIT"
            elif favorable_move >= 1.5 * atr:
                action = "PROTECT_PROFITS"
                rationale = f"Move >= 1.5x ATR; tighten protective stop to ATR trail {atr_trail:.{spec.digits}f}."
                if priority_action == "NONE":
                    priority_action = "PROTECT_PROFITS"
            elif favorable_move >= 1.0 * atr:
                action = "PROTECT_PROFITS"
                rationale = f"Move >= 1.0x ATR; move stop to cost-adjusted break-even {be_stop:.{spec.digits}f}."
                if priority_action == "NONE":
                    priority_action = "PROTECT_PROFITS"
            elif r_achieved <= -1.0:
                action = "FULL_EXIT"
                rationale = "Invalidation/Stop-Loss threshold breached."
                priority_action = "FULL_EXIT"
            else:
                action = "HOLD"
                rationale = "Trade developing within normal structure; maintain initial stop-loss."
                if priority_action == "NONE":
                    priority_action = "HOLD"

            recs.append({
                "position_id": pos.get("id"),
                "symbol": symbol,
                "side": side,
                "entry": round(entry, spec.digits),
                "current_price": round(curr_price, spec.digits),
                "unrealized_pl": round(unrealized_pl, 2),
                "r_achieved": round(r_achieved, 2),
                "suggested_breakeven_stop": round(be_stop, spec.digits),
                "suggested_atr_trail": round(atr_trail, spec.digits),
                "reversal_score": relevant_rev,
                "action": action,
                "rationale": rationale,
            })

        disclosure = (
            "Advisory only: exit recommendations cannot guarantee profit preservation. "
            "Execution is subject to market slippage, spread widening, and overnight/news price gaps."
        )
        logs.append(f"ProfitProtectionAgent: monitored={len(recs)}, overall_action={priority_action}")
        return {
            "monitored_count": len(recs),
            "recommendations": recs,
            "overall_action": priority_action,
            "slippage_gap_disclosure": disclosure,
            "confidence": 88.0 if recs else 70.0,
            "data_sources": ["Deterministic Position & ATR Protection Engine"],
            "_warnings": warnings,
        }
