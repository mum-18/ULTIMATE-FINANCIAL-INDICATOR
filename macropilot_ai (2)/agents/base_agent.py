"""
Base Agent Contract for MacroPilot AI.
Every specialized agent inherits from BaseAgent and enforces:
- Input validation
- Independent processing & deterministic calculations
- Pydantic output schema validation
- Independent error handling, status monitoring, execution timing, and logging
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel, Field


class AgentStatus(str, Enum):
    IDLE = "IDLE"
    WAITING = "WAITING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    DEGRADED = "DEGRADED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class AgentResult(BaseModel):
    agent_name: str
    role: str
    stage: str
    status: AgentStatus
    confidence: float = Field(ge=0.0, le=100.0, default=0.0)
    execution_timestamp: str
    duration_ms: float = 0.0
    data_sources: List[str] = Field(default_factory=list)
    dependencies: List[str] = Field(default_factory=list)
    output: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    error: str = ""
    logs: List[str] = Field(default_factory=list)


class BaseAgent(ABC):
    name: str = "BaseAgent"
    role: str = "Generic Agent"
    stage: str = "A"
    dependencies: List[str] = []
    essential: bool = False
    output_schema: Optional[Type[BaseModel]] = None

    def validate_input(self, ctx: Dict[str, Any]) -> None:
        if not ctx.get("symbol"):
            raise ValueError(f"{self.name}: missing required 'symbol' in context")
        for dep in self.dependencies:
            dep_res: Optional[AgentResult] = ctx.get("results", {}).get(dep)
            if dep_res is None or dep_res.status == AgentStatus.FAILED:
                raise RuntimeError(f"{self.name}: required dependency '{dep}' unavailable or failed")

    @abstractmethod
    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        """Perform independent calculations and return raw output dict."""

    def run(self, ctx: Dict[str, Any]) -> AgentResult:
        t0 = time.perf_counter()
        logs: List[str] = [f"[{datetime.now(timezone.utc).strftime('%H:%M:%S.%f')[:-3]}] {self.name} started."]
        ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        try:
            self.validate_input(ctx)
            raw_out = self.execute(ctx, logs)
            if self.output_schema is not None:
                validated = self.output_schema(**raw_out)
                output_dict = validated.model_dump()
            else:
                output_dict = raw_out

            warnings = list(output_dict.pop("_warnings", [])) if isinstance(output_dict, dict) else []
            confidence = float(raw_out.get("confidence", 70.0))
            confidence = max(0.0, min(100.0, confidence))
            data_sources = list(raw_out.get("data_sources", []))
            status = AgentStatus.DEGRADED if warnings and raw_out.get("degraded") else AgentStatus.COMPLETED
            dur = (time.perf_counter() - t0) * 1000.0
            logs.append(f"{self.name} finished ({status.value}) in {dur:.1f}ms.")

            res = AgentResult(
                agent_name=self.name,
                role=self.role,
                stage=self.stage,
                status=status,
                confidence=round(confidence, 1),
                execution_timestamp=ts_str,
                duration_ms=round(dur, 2),
                data_sources=data_sources,
                dependencies=list(self.dependencies),
                output=output_dict,
                warnings=warnings,
                logs=logs,
            )
        except Exception as ex:
            dur = (time.perf_counter() - t0) * 1000.0
            err_msg = f"{type(ex).__name__}: {ex}"
            logs.append(f"{self.name} FAILED: {err_msg}")
            res = AgentResult(
                agent_name=self.name,
                role=self.role,
                stage=self.stage,
                status=AgentStatus.FAILED,
                confidence=0.0,
                execution_timestamp=ts_str,
                duration_ms=round(dur, 2),
                dependencies=list(self.dependencies),
                error=err_msg,
                logs=logs,
            )

        db = ctx.get("db")
        if db is not None and ctx.get("run_id"):
            try:
                db.save_agent_report(
                    ctx["run_id"], self.name, str(ctx.get("symbol", "")), str(ctx.get("timeframe", "")),
                    res.status.value, res.confidence, res.duration_ms,
                    {k: v for k, v in res.output.items() if k != "df"},
                    res.warnings, res.error,
                )
            except Exception:
                pass
        return res
