"""Separately deployable FastAPI HTTP external billing service for LoopGuard API-01/API-02 validation."""

from __future__ import annotations

import os
import time
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from examples.independent_agent import IndependentBillingService

app = FastAPI(title="Independent Billing HTTP Service", version="1.0.0")
_service: IndependentBillingService | None = None


def get_service() -> IndependentBillingService:
    global _service
    db_path = os.getenv("LOOPGUARD_BILLING_DB", "data/billing_http.db")
    if _service is None or _service.db_path != db_path:
        _service = IndependentBillingService(db_path)
    return _service


class ToolExecuteRequest(BaseModel):
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None
    fencing_token: int | None = None
    simulate_delay_after_commit_seconds: float = 0.0
    simulate_primary_down: bool = False


@app.get("/health")
def health() -> dict[str, str]:
    svc = get_service()
    return {"status": "ok", "db_path": svc.db_path}


@app.post("/tools/execute")
def execute_tool(req: ToolExecuteRequest) -> dict[str, Any]:
    svc = get_service()
    svc.persistent_primary_down = req.simulate_primary_down
    res = svc.execute(
        req.tool_name,
        req.args,
        idempotency_key=req.idempotency_key,
        fencing_token=req.fencing_token,
    )
    if req.simulate_delay_after_commit_seconds > 0:
        time.sleep(req.simulate_delay_after_commit_seconds)
    return res
