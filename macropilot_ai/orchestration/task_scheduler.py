"""
Task Scheduler: Parallel stage execution with retries, timeout management,
and agent-specific short-TTL caching.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from typing import Any, Dict, List

from agents.base_agent import AgentResult, AgentStatus, BaseAgent


class TaskScheduler:
    def __init__(self, max_workers: int = 6, max_retries: int = 1, timeout_sec: float = 30.0):
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.timeout_sec = timeout_sec

    def _run_with_retry(self, agent: BaseAgent, ctx: Dict[str, Any]) -> AgentResult:
        res = agent.run(ctx)
        attempts = 0
        while res.status == AgentStatus.FAILED and attempts < self.max_retries:
            attempts += 1
            time.sleep(0.2 * attempts)
            res = agent.run(ctx)
        return res

    def run_stage_parallel(self, agents: List[BaseAgent], ctx: Dict[str, Any]) -> Dict[str, AgentResult]:
        if not agents:
            return {}
        out: Dict[str, AgentResult] = {}
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(agents))) as pool:
            futs = {pool.submit(self._run_with_retry, ag, ctx): ag for ag in agents}
            for fut, ag in futs.items():
                try:
                    out[ag.name] = fut.result(timeout=self.timeout_sec)
                except FuturesTimeout:
                    out[ag.name] = AgentResult(
                        agent_name=ag.name,
                        role=ag.role,
                        stage=ag.stage,
                        status=AgentStatus.FAILED,
                        confidence=0.0,
                        execution_timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                        duration_ms=self.timeout_sec * 1000.0,
                        dependencies=list(ag.dependencies),
                        error=f"Timeout after {self.timeout_sec}s",
                        logs=[f"{ag.name} timed out after {self.timeout_sec}s"],
                    )
                except Exception as ex:
                    out[ag.name] = AgentResult(
                        agent_name=ag.name,
                        role=ag.role,
                        stage=ag.stage,
                        status=AgentStatus.FAILED,
                        confidence=0.0,
                        execution_timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                        dependencies=list(ag.dependencies),
                        error=f"{type(ex).__name__}: {ex}",
                        logs=[f"{ag.name} scheduler error: {ex}"],
                    )
        return out
