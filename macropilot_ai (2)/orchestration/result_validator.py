"""
Result Validator: Verifies AgentResult schema integrity, confidence bounds, and audit fields.
"""
from __future__ import annotations

from typing import Tuple

from agents.base_agent import AgentResult, AgentStatus


class ResultValidator:
    @staticmethod
    def validate(res: AgentResult) -> Tuple[bool, str]:
        if not res.agent_name or not res.execution_timestamp:
            return False, "Missing agent_name or execution_timestamp"
        if not (0.0 <= res.confidence <= 100.0):
            return False, f"Confidence {res.confidence} out of [0, 100] bounds"
        if res.status == AgentStatus.COMPLETED and not isinstance(res.output, dict):
            return False, "Completed agent output must be a dict"
        return True, "OK"
