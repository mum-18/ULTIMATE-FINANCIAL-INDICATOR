"""
AGENT 12 — FINAL AI SUPERVISOR
Central coordination and decision authority.
Evaluates mandatory gates (data quality, calculations, SL, risk limits, R:R, RiskAgent veto)
and publishes one of the 9 official decision outcomes with full audit trail.
"""
from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel

from agents.base_agent import AgentResult, AgentStatus, BaseAgent

DECISION_OUTCOMES = (
    "APPROVED BUY SETUP",
    "APPROVED SELL SETUP",
    "WAIT FOR CONFIRMATION",
    "NO TRADE",
    "REJECTED SETUP",
    "REVERSAL WATCH",
    "PROTECT PROFITS",
    "PARTIAL EXIT RECOMMENDATION",
    "FULL EXIT RECOMMENDATION",
)


class SupervisorOutput(BaseModel):
    decision: str
    explanation: str
    mandatory_gates_passed: bool
    failed_gates: List[str]
    agent_statuses: Dict[str, str]
    llm_disagreements: List[str]
    confidence: float
    data_sources: List[str]
    _warnings: List[str] = []


class SupervisorAgent(BaseAgent):
    name = "SupervisorAgent"
    role = "Central coordination and final decision authority"
    stage = "E"
    dependencies = ["MarketDataAgent", "TechnicalAgent", "StrategyAgent", "RiskAgent"]
    essential = True
    output_schema = SupervisorOutput

    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        results: Dict[str, AgentResult] = ctx.get("results", {})
        md_out = results["MarketDataAgent"].output
        strat_out = results["StrategyAgent"].output
        risk_out = results["RiskAgent"].output

        rev_res = results.get("ReversalAgent")
        rev_out = rev_res.output if (rev_res and rev_res.status != AgentStatus.FAILED) else {}
        pp_res = results.get("ProfitProtectionAgent")
        pp_out = pp_res.output if (pp_res and pp_res.status != AgentStatus.FAILED) else {}
        llm_res = results.get("LLMReviewAgent")
        llm_out = llm_res.output if (llm_res and llm_res.status != AgentStatus.FAILED) else {}

        failed_gates: List[str] = []
        if md_out.get("is_stale"):
            failed_gates.append("Critical market data is stale.")
        if strat_out.get("sl") is None or strat_out.get("risk_dist", 0) <= 0:
            failed_gates.append("Stop-loss is missing or invalid.")
        if risk_out.get("veto"):
            failed_gates.extend(risk_out.get("veto_reasons", ["RiskAgent vetoed setup."]))

        # Priority 1: Open hypothetical position management recommendations
        pp_action = pp_out.get("overall_action", "NONE")
        rev_level = rev_out.get("warning_level", "NONE")
        strat_dir = strat_out.get("direction", "NO TRADE")
        llm_cons = llm_out.get("consensus_recommendation", "WAIT")
        disagreements = llm_out.get("disagreements", [])

        if pp_action == "FULL_EXIT":
            decision = "FULL EXIT RECOMMENDATION"
            explanation = "ProfitProtectionAgent triggered FULL EXIT based on invalidation or high reversal risk on monitored hypothetical position."
        elif pp_action == "PARTIAL_EXIT":
            decision = "PARTIAL EXIT RECOMMENDATION"
            explanation = "ProfitProtectionAgent recommends PARTIAL EXIT to lock in gains amid emerging reversal clues."
        elif pp_action == "PROTECT_PROFITS":
            decision = "PROTECT PROFITS"
            explanation = "ProfitProtectionAgent recommends tightening stops to break-even or ATR trail on open hypothetical position."
        elif "LEVEL 3" in rev_level:
            decision = "REVERSAL WATCH"
            explanation = f"ReversalAgent flagged {rev_level}; holding off new trend entries."
        elif strat_dir == "NO TRADE":
            decision = "NO TRADE"
            explanation = f"StrategyAgent score ({strat_out.get('score'):+.1f}) is inside neutral band or blocked by news risk."
        elif failed_gates:
            decision = "REJECTED SETUP"
            explanation = f"Mandatory validation gate(s) failed: {'; '.join(failed_gates)}"
        elif llm_cons == "REJECT":
            decision = "REJECTED SETUP"
            explanation = "Multi-LLM Critic consensus rejected the setup."
        elif llm_cons == "WAIT" and llm_out.get("mode") == "MULTI_LLM":
            decision = "WAIT FOR CONFIRMATION"
            explanation = "Deterministic setup is valid, but Multi-LLM reviewers advise waiting for confirmation."
        elif strat_dir == "BUY" and risk_out.get("approved"):
            decision = "APPROVED BUY SETUP"
            explanation = (
                f"BUY setup approved on {ctx['symbol']} ({ctx.get('timeframe')}): "
                f"Entry {strat_out['entry']}, SL {strat_out['sl']}, TP2 {strat_out['tp2']} (R:R 1:{strat_out['rr2']})."
            )
        elif strat_dir == "SELL" and risk_out.get("approved"):
            decision = "APPROVED SELL SETUP"
            explanation = (
                f"SELL setup approved on {ctx['symbol']} ({ctx.get('timeframe')}): "
                f"Entry {strat_out['entry']}, SL {strat_out['sl']}, TP2 {strat_out['tp2']} (R:R 1:{strat_out['rr2']})."
            )
        else:
            decision = "WAIT FOR CONFIRMATION"
            explanation = "Conditions do not meet full multi-agent approval criteria."

        statuses = {name: res.status.value for name, res in results.items()}
        conf = float(strat_out.get("analytical_confidence", 60.0))
        if failed_gates:
            conf = min(conf, 35.0)

        logs.append(f"SupervisorAgent final decision: {decision}")
        return {
            "decision": decision,
            "explanation": explanation,
            "mandatory_gates_passed": len(failed_gates) == 0,
            "failed_gates": failed_gates,
            "agent_statuses": statuses,
            "llm_disagreements": disagreements,
            "confidence": round(conf, 1),
            "data_sources": ["All Upstream Specialized Agents"],
            "_warnings": failed_gates,
        }
