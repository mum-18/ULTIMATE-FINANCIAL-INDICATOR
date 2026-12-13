"""
AGENT 9 — INDEPENDENT RISK MANAGEMENT AGENT
Dedicated risk-control specialist with independent veto authority.
Default settings: 0.5% risk/trade, 2.0% max daily risk, max 3 simultaneous
hypothetical positions, min 1:2 reward/risk.
"""
from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel

from agents.base_agent import BaseAgent
from data.registry import INSTRUMENTS
from risk.risk_engine import RiskConfig, compute_risk_plan, evaluate_risk_veto


class RiskOutput(BaseModel):
    approved: bool
    veto: bool
    veto_reasons: List[str]
    risk_plan: Dict[str, Any]
    projected_daily_risk_pct: float
    open_positions_count: int
    config_snapshot: Dict[str, Any]
    confidence: float
    data_sources: List[str]
    _warnings: List[str] = []


class RiskAgent(BaseAgent):
    name = "RiskAgent"
    role = "Dedicated risk-control specialist with independent veto authority"
    stage = "C"
    dependencies = ["MarketDataAgent", "StrategyAgent"]
    essential = True
    output_schema = RiskOutput

    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        symbol = ctx["symbol"]
        spec = INSTRUMENTS[symbol]
        cfg: RiskConfig = ctx.get("risk_config") or RiskConfig()
        md_out = ctx["results"]["MarketDataAgent"].output
        strat_out = ctx["results"]["StrategyAgent"].output
        news_res = ctx["results"].get("NewsAgent")
        news_risk = news_res.output.get("high_impact_risk", "") if (news_res and news_res.status.value != "FAILED") else ""

        open_positions = ctx.get("hypothetical_positions") or []
        plan = compute_risk_plan(cfg, spec, strat_out)
        veto_res = evaluate_risk_veto(
            cfg=cfg,
            spec=spec,
            setup=strat_out,
            open_positions=open_positions,
            spread=float(md_out.get("spread", 0.0)),
            data_is_stale=bool(md_out.get("is_stale", False)),
            news_risk=news_risk,
        )

        warnings = list(veto_res["warnings"]) + list(veto_res["veto_reasons"])
        logs.append(f"RiskAgent: approved={veto_res['approved']}, veto={veto_res['veto']}, daily_risk={veto_res['projected_daily_risk_pct']}%")
        return {
            "approved": veto_res["approved"],
            "veto": veto_res["veto"],
            "veto_reasons": veto_res["veto_reasons"],
            "risk_plan": plan,
            "projected_daily_risk_pct": veto_res["projected_daily_risk_pct"],
            "open_positions_count": len(open_positions),
            "config_snapshot": {
                "account_balance": cfg.account_balance,
                "risk_per_trade_pct": cfg.risk_per_trade_pct,
                "max_daily_risk_pct": cfg.max_daily_risk_pct,
                "max_simultaneous_positions": cfg.max_simultaneous_positions,
                "min_reward_risk": cfg.min_reward_risk,
            },
            "confidence": 95.0,
            "data_sources": ["Deterministic Risk & Position Sizing Engine"],
            "_warnings": warnings,
        }
