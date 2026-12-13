"""
Agent Registry: Central catalog of all 12 independent specialized agents.
"""
from __future__ import annotations

from typing import Dict, List

from agents import (
    BaseAgent,
    LLMReviewAgent,
    MacroAgent,
    MarketDataAgent,
    NewsAgent,
    OrderFlowAgent,
    ProfitProtectionAgent,
    ReversalAgent,
    RiskAgent,
    SentimentAgent,
    StrategyAgent,
    SupervisorAgent,
    TechnicalAgent,
)


class AgentRegistry:
    def __init__(self):
        self._agents: Dict[str, BaseAgent] = {
            "MarketDataAgent": MarketDataAgent(),
            "MacroAgent": MacroAgent(),
            "NewsAgent": NewsAgent(),
            "SentimentAgent": SentimentAgent(),
            "TechnicalAgent": TechnicalAgent(),
            "OrderFlowAgent": OrderFlowAgent(),
            "ReversalAgent": ReversalAgent(),
            "StrategyAgent": StrategyAgent(),
            "RiskAgent": RiskAgent(),
            "ProfitProtectionAgent": ProfitProtectionAgent(),
            "LLMReviewAgent": LLMReviewAgent(),
            "SupervisorAgent": SupervisorAgent(),
        }

    def get(self, name: str) -> BaseAgent:
        if name not in self._agents:
            raise KeyError(f"Unknown agent: {name}")
        return self._agents[name]

    def all_agents(self) -> Dict[str, BaseAgent]:
        return dict(self._agents)

    def by_stage(self, stage: str) -> List[BaseAgent]:
        return [a for a in self._agents.values() if a.stage == stage]
