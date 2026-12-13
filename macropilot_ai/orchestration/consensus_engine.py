"""
Consensus & Conflict Detection Engine:
Identifies directional, macro-technical, sentiment-price, and reversal conflicts
across independent agent outputs without blindly averaging them.
"""
from __future__ import annotations

from typing import Any, Dict, List

from agents.base_agent import AgentResult, AgentStatus


class ConsensusEngine:
    @staticmethod
    def detect_conflicts(results: Dict[str, AgentResult]) -> List[str]:
        conflicts: List[str] = []

        tech = results.get("TechnicalAgent")
        macro = results.get("MacroAgent")
        sent = results.get("SentimentAgent")
        rev = results.get("ReversalAgent")
        strat = results.get("StrategyAgent")
        llm = results.get("LLMReviewAgent")

        tech_trend = tech.output.get("trend", "NEUTRAL") if (tech and tech.status != AgentStatus.FAILED) else "NEUTRAL"
        fund_bias = macro.output.get("fundamental_bias", "NEUTRAL") if (macro and macro.status != AgentStatus.FAILED) else "NEUTRAL"
        inst_bias = sent.output.get("institutional_bias", "UNAVAILABLE") if (sent and sent.status != AgentStatus.FAILED) else "UNAVAILABLE"
        strat_dir = strat.output.get("direction", "NO TRADE") if (strat and strat.status != AgentStatus.FAILED) else "NO TRADE"

        if "BULL" in tech_trend and fund_bias == "BEARISH":
            conflicts.append("Technical trend is BULLISH while MacroAgent fundamental bias is BEARISH.")
        elif "BEAR" in tech_trend and fund_bias == "BULLISH":
            conflicts.append("Technical trend is BEARISH while MacroAgent fundamental bias is BULLISH.")

        if strat_dir == "BUY" and inst_bias == "BEARISH":
            conflicts.append("StrategyAgent proposes BUY while CFTC COT Managed Money net positioning is BEARISH.")
        elif strat_dir == "SELL" and inst_bias == "BULLISH":
            conflicts.append("StrategyAgent proposes SELL while CFTC COT Managed Money net positioning is BULLISH.")

        if rev and rev.status != AgentStatus.FAILED:
            lvl = rev.output.get("warning_level", "NONE")
            rev_dir = rev.output.get("potential_reversal_direction", "NONE")
            if strat_dir == "BUY" and rev_dir == "BEARISH" and "LEVEL 2" in lvl or "LEVEL 3" in lvl:
                conflicts.append(f"ReversalAgent warns {lvl} ({rev_dir}) opposing BUY setup.")
            elif strat_dir == "SELL" and rev_dir == "BULLISH" and ("LEVEL 2" in lvl or "LEVEL 3" in lvl):
                conflicts.append(f"ReversalAgent warns {lvl} ({rev_dir}) opposing SELL setup.")

        if llm and llm.status != AgentStatus.FAILED:
            conflicts.extend(llm.output.get("disagreements", []))

        return conflicts
