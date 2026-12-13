"""
Workflow Engine: Coordinates Stage A -> B -> C -> D -> E -> F execution,
dependency checking (including intra-stage topological waves), result validation,
conflict detection, versioning, and audit trails.
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from agents.base_agent import AgentResult, AgentStatus
from database.db_manager import DatabaseManager
from orchestration.agent_registry import AgentRegistry
from orchestration.consensus_engine import ConsensusEngine
from orchestration.dependency_manager import DependencyManager, STAGE_ORDER
from orchestration.result_validator import ResultValidator
from orchestration.task_scheduler import TaskScheduler
from risk.risk_engine import RiskConfig


class WorkflowEngine:
    WORKFLOW_VERSION = "4.0.0"

    def __init__(self, db: DatabaseManager, max_retries: int = 1, timeout_sec: float = 30.0):
        self.db = db
        self.registry = AgentRegistry()
        self.dep_mgr = DependencyManager(self.registry.all_agents())
        self.scheduler = TaskScheduler(max_workers=6, max_retries=max_retries, timeout_sec=timeout_sec)

    def run_workflow(
        self,
        symbol: str,
        timeframe: str = "15m",
        risk_config: Optional[RiskConfig] = None,
        enable_llm: bool = True,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        run_id = str(uuid.uuid4())[:12]
        positions = self.db.get_hypothetical_positions("OPEN")

        ctx: Dict[str, Any] = {
            "run_id": run_id,
            "symbol": symbol,
            "timeframe": timeframe,
            "db": self.db,
            "risk_config": risk_config or RiskConfig(),
            "hypothetical_positions": positions,
            "enable_llm": enable_llm,
            "results": {},
        }
        if extra_context:
            ctx.update(extra_context)

        for stage in STAGE_ORDER:
            pending = list(self.dep_mgr.get_stage_agents(stage))
            while pending:
                runnable = [ag for ag in pending if self.dep_mgr.dependencies_met(ag, ctx["results"])]
                if not runnable:
                    for ag in pending:
                        ctx["results"][ag.name] = AgentResult(
                            agent_name=ag.name,
                            role=ag.role,
                            stage=ag.stage,
                            status=AgentStatus.SKIPPED,
                            confidence=0.0,
                            execution_timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                            dependencies=list(ag.dependencies),
                            error="Skipped: upstream dependency failed or unavailable.",
                            logs=[f"{ag.name} skipped due to unmet dependencies."],
                        )
                    break
                stage_res = self.scheduler.run_stage_parallel(runnable, ctx)
                for name, res in stage_res.items():
                    ok, msg = ResultValidator.validate(res)
                    if not ok:
                        res.warnings.append(f"ResultValidator warning: {msg}")
                    ctx["results"][name] = res
                ran_names = {ag.name for ag in runnable}
                pending = [ag for ag in pending if ag.name not in ran_names]

        conflicts = ConsensusEngine.detect_conflicts(ctx["results"])
        sup_res = ctx["results"].get("SupervisorAgent")
        final_decision = sup_res.output.get("decision", "NO TRADE") if (sup_res and sup_res.status != AgentStatus.FAILED) else "NO TRADE"
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        summary = {
            "run_id": run_id,
            "version": self.WORKFLOW_VERSION,
            "symbol": symbol,
            "timeframe": timeframe,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "duration_ms": duration_ms,
            "final_decision": final_decision,
            "conflicts": conflicts,
            "agent_statuses": {k: v.status.value for k, v in ctx["results"].items()},
        }
        self.db.save_workflow_run(run_id, symbol, timeframe, final_decision, duration_ms, summary)

        return {
            "summary": summary,
            "results": ctx["results"],
            "conflicts": conflicts,
            "dependency_graph": self.dep_mgr.get_dependency_graph(),
            "context": ctx,
        }

    def run_single_agent(
        self, agent_name: str, symbol: str, timeframe: str = "15m",
        prior_results: Optional[Dict[str, AgentResult]] = None,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> AgentResult:
        ag = self.registry.get(agent_name)
        ctx: Dict[str, Any] = {
            "run_id": str(uuid.uuid4())[:12],
            "symbol": symbol,
            "timeframe": timeframe,
            "db": self.db,
            "risk_config": RiskConfig(),
            "hypothetical_positions": self.db.get_hypothetical_positions("OPEN"),
            "results": dict(prior_results or {}),
        }
        if extra_context:
            ctx.update(extra_context)
        return ag.run(ctx)
