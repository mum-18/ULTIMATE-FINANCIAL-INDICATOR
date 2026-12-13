"""
AGENT 11 — MULTI-LLM INDEPENDENT REVIEW AGENT
Integrates free-tier models across Groq, Google Gemini, and OpenRouter.
Creates 6 independent reviewers (A-F), each producing a separate structured
response. Continues if one provider fails; falls back cleanly to deterministic
mode if all providers are unavailable.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

from pydantic import BaseModel

from agents.base_agent import BaseAgent
from llm.multi_provider import MultiProviderLLMClient

REVIEWER_SPECS = [
    ("REVIEWER_A_MARKET_ANALYST", "REVIEWER A - MARKET ANALYST", "Evaluate overall market conditions, liquidity, and session context."),
    ("REVIEWER_B_TECHNICAL_CRITIC", "REVIEWER B - TECHNICAL CRITIC", "Challenge technical analysis, SMC structure, and trade entry quality."),
    ("REVIEWER_C_FUNDAMENTAL_CRITIC", "REVIEWER C - FUNDAMENTAL CRITIC", "Evaluate macroeconomic contradictions, yields, and news risks."),
    ("REVIEWER_D_RISK_CRITIC", "REVIEWER D - RISK CRITIC", "Challenge stop-loss placement, position size, and reward/risk."),
    ("REVIEWER_E_REVERSAL_CRITIC", "REVIEWER E - REVERSAL CRITIC", "Evaluate the possibility of an opposing market move or trap."),
    ("REVIEWER_F_FINAL_REVIEWER", "REVIEWER F - FINAL INDEPENDENT REVIEWER", "Review all evidence and identify unresolved disagreements."),
]


class LLMReviewOutput(BaseModel):
    mode: str  # MULTI_LLM or DETERMINISTIC_FALLBACK
    providers_available: List[str]
    providers_used: List[str]
    reviewers: Dict[str, Dict[str, Any]]
    disagreements: List[str]
    missing_evidence: List[str]
    consensus_recommendation: str  # APPROVE, REJECT, WAIT
    statistical_disclaimer: str
    confidence: float
    data_sources: List[str]
    _warnings: List[str] = []


class LLMReviewAgent(BaseAgent):
    name = "LLMReviewAgent"
    role = "Multi-LLM independent review & adversarial critic system"
    stage = "D"
    dependencies = ["MarketDataAgent", "StrategyAgent", "RiskAgent"]
    essential = False
    output_schema = LLMReviewOutput

    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        client: MultiProviderLLMClient = ctx.get("llm_client") or MultiProviderLLMClient()
        providers = client.available_providers()
        enable_llm = bool(ctx.get("enable_llm", True))

        md_out = ctx["results"]["MarketDataAgent"].output
        strat_out = ctx["results"]["StrategyAgent"].output
        risk_out = ctx["results"]["RiskAgent"].output
        tech_out = ctx["results"].get("TechnicalAgent").output if ctx["results"].get("TechnicalAgent") else {}
        macro_out = ctx["results"].get("MacroAgent").output if ctx["results"].get("MacroAgent") else {}
        rev_out = ctx["results"].get("ReversalAgent").output if ctx["results"].get("ReversalAgent") else {}

        evidence_package = {
            "symbol": ctx["symbol"],
            "timeframe": ctx.get("timeframe", "15m"),
            "price": md_out.get("current_price"),
            "feed_status": md_out.get("feed_status"),
            "strategy_decision": strat_out.get("decision"),
            "score": strat_out.get("score"),
            "entry": strat_out.get("entry"),
            "sl": strat_out.get("sl"),
            "tp1": strat_out.get("tp1"),
            "tp2": strat_out.get("tp2"),
            "rr2": strat_out.get("rr2"),
            "technical_trend": tech_out.get("trend"),
            "fundamental_bias": macro_out.get("fundamental_bias"),
            "reversal_warning": rev_out.get("warning_level"),
            "risk_approved": risk_out.get("approved"),
            "risk_veto_reasons": risk_out.get("veto_reasons", []),
        }

        reviewers: Dict[str, Dict[str, Any]] = {}
        providers_used: List[str] = []
        warnings: List[str] = []

        if not enable_llm or not providers:
            warnings.append("No LLM providers configured or LLM review disabled; deterministic mode active.")
            for key, title, _ in REVIEWER_SPECS:
                rec = "APPROVE" if (strat_out.get("decision") in ("BUY", "SELL") and risk_out.get("approved")) else "WAIT"
                reviewers[key] = {
                    "title": title,
                    "provider": "deterministic_fallback",
                    "model": "rule_engine",
                    "supporting_evidence": strat_out.get("technical_evidence", [])[:2],
                    "contradictory_evidence": risk_out.get("veto_reasons", []),
                    "missing_data": ["Live LLM qualitative critique unavailable"],
                    "limitations": "Deterministic fallback without LLM reasoning.",
                    "recommendation": rec,
                }
            return {
                "mode": "DETERMINISTIC_FALLBACK",
                "providers_available": providers,
                "providers_used": [],
                "reviewers": reviewers,
                "disagreements": [],
                "missing_evidence": ["External LLM critique unavailable (no API keys configured)."],
                "consensus_recommendation": "APPROVE" if (strat_out.get("decision") in ("BUY", "SELL") and risk_out.get("approved")) else "WAIT",
                "statistical_disclaimer": "LLM agreement is never treated as statistical proof.",
                "confidence": 65.0,
                "data_sources": ["Deterministic Fallback Validator"],
                "_warnings": warnings,
            }

        def _call_reviewer(idx: int, key: str, title: str, mandate: str) -> tuple[str, Dict[str, Any]]:
            prov = providers[idx % len(providers)]
            sys_prompt = (
                f"You are {title}. Mandate: {mandate} "
                "Analyze ONLY the structured JSON evidence. Never invent prices or news. "
                "Return valid JSON with exact keys: supporting_evidence (list), contradictory_evidence (list), "
                "missing_data (list), limitations (string), recommendation ('APPROVE', 'REJECT', or 'WAIT')."
            )
            try:
                res = client.generate_json(prov, sys_prompt, evidence_package)
                return key, {
                    "title": title,
                    "provider": res.get("_provider", prov),
                    "model": res.get("_model", "unknown"),
                    "supporting_evidence": res.get("supporting_evidence", []),
                    "contradictory_evidence": res.get("contradictory_evidence", []),
                    "missing_data": res.get("missing_data", []),
                    "limitations": res.get("limitations", ""),
                    "recommendation": str(res.get("recommendation", "WAIT")).upper(),
                }
            except Exception as ex:
                return key, {
                    "title": title,
                    "provider": prov,
                    "model": "error",
                    "supporting_evidence": [],
                    "contradictory_evidence": [f"Provider error: {type(ex).__name__}"],
                    "missing_data": ["Reviewer failed to respond"],
                    "limitations": "Provider call failed.",
                    "recommendation": "WAIT",
                }

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_call_reviewer, i, k, t, m) for i, (k, t, m) in enumerate(REVIEWER_SPECS)]
            for fut in as_completed(futs):
                k, val = fut.result()
                reviewers[k] = val
                if val["model"] != "error":
                    providers_used.append(val["provider"])

        recs = [v["recommendation"] for v in reviewers.values()]
        unique_recs = set(recs)
        disagreements: List[str] = []
        if len(unique_recs) > 1:
            disagreements.append(f"Reviewers split across {', '.join(sorted(unique_recs))}.")

        missing = sorted({m for v in reviewers.values() for m in v.get("missing_data", []) if m})
        approve_cnt = recs.count("APPROVE")
        reject_cnt = recs.count("REJECT")
        if reject_cnt >= 2:
            cons = "REJECT"
        elif approve_cnt >= 4 and reject_cnt == 0:
            cons = "APPROVE"
        else:
            cons = "WAIT"

        mode = "MULTI_LLM" if providers_used else "DETERMINISTIC_FALLBACK"
        logs.append(f"LLMReviewAgent ({mode}): consensus={cons}, providers_used={list(set(providers_used))}")
        return {
            "mode": mode,
            "providers_available": providers,
            "providers_used": list(dict.fromkeys(providers_used)),
            "reviewers": reviewers,
            "disagreements": disagreements,
            "missing_evidence": missing[:10],
            "consensus_recommendation": cons,
            "statistical_disclaimer": "LLM agreement is qualitative review only and is NOT statistical proof of edge.",
            "confidence": 82.0 if providers_used else 55.0,
            "data_sources": [f"LLM ({p})" for p in dict.fromkeys(providers_used)] or ["Deterministic Fallback"],
            "_warnings": warnings,
        }
