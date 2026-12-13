"""
Dependency Manager: Defines and validates the Stage A-E DAG so independent agents
run in parallel while dependent agents wait only for their required upstream inputs.
"""
from __future__ import annotations

from typing import Dict, List

from agents.base_agent import AgentResult, AgentStatus, BaseAgent


STAGE_ORDER = ["A", "B", "C", "D", "E"]


class DependencyManager:
    def __init__(self, agents: Dict[str, BaseAgent]):
        self.agents = agents

    def get_stage_agents(self, stage: str) -> List[BaseAgent]:
        return [a for a in self.agents.values() if a.stage == stage]

    def dependencies_met(self, agent: BaseAgent, completed: Dict[str, AgentResult]) -> bool:
        for dep in agent.dependencies:
            res = completed.get(dep)
            if res is None or res.status == AgentStatus.FAILED:
                return False
        return True

    def get_dependency_graph(self) -> Dict[str, Dict[str, object]]:
        return {
            name: {"stage": a.stage, "dependencies": list(a.dependencies), "essential": a.essential}
            for name, a in self.agents.items()
        }
