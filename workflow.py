"""
MacroPilot AI — Top-Level Multi-Agent Workflow Entry Point.
Coordinates Stage A (Parallel Data & Research) -> Stage B (Parallel Market Analysis)
-> Stage C (Strategy, Risk, Profit Protection) -> Stage D (Multi-LLM Validation)
-> Stage E (Final AI Supervisor) -> Stage F (Continuous Monitoring).
"""
from __future__ import annotations

import os
import sys
_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from typing import Any, Dict, Optional

from database.db_manager import DB_PATH, DatabaseManager
from orchestration.workflow_engine import WorkflowEngine
from risk.risk_engine import RiskConfig


class MacroPilotWorkflow:
    """High-level facade for running the autonomous multi-agent financial intelligence pipeline."""

    def __init__(self, db_path: str = DB_PATH):
        self.db = DatabaseManager(db_path)
        self.engine = WorkflowEngine(self.db)

    def execute(
        self,
        symbol: str = "XAUUSD",
        timeframe: str = "15m",
        risk_config: Optional[RiskConfig] = None,
        enable_llm: bool = True,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self.engine.run_workflow(
            symbol=symbol,
            timeframe=timeframe,
            risk_config=risk_config,
            enable_llm=enable_llm,
            extra_context=extra_context,
        )

    def execute_agent(
        self,
        agent_name: str,
        symbol: str = "XAUUSD",
        timeframe: str = "15m",
        prior_results: Optional[Dict[str, Any]] = None,
        extra_context: Optional[Dict[str, Any]] = None,
    ):
        return self.engine.run_single_agent(
            agent_name=agent_name,
            symbol=symbol,
            timeframe=timeframe,
            prior_results=prior_results,
            extra_context=extra_context,
        )


if __name__ == "__main__":
    wf = MacroPilotWorkflow(":memory:")
    print("MacroPilotWorkflow initialized with agents:", list(wf.engine.registry.all_agents().keys()))
