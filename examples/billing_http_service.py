"""Separately deployable FastAPI HTTP external billing service for LoopGuard API-01/API-02 validation."""

from __future__ import annotations

import hmac
import os
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from examples.independent_agent import IndependentBillingService

_service: IndependentBillingService | None = None
_PLACEHOLDER_PREFIXES = ("replace-with-", "replace_", "your_", "your-", "changeme", "placeholder", "example-")
_WEAK_EXACT_SECRETS = {"secret", "password", "changeme", "placeholder", "example", "dummy", "test", "admin", "token"}


def _is_placeholder_secret(val: str) -> bool:
    low = val.strip().lower()
    return (not low) or (low in _WEAK_EXACT_SECRETS) or any(low.startswith(p) for p in _PLACEHOLDER_PREFIXES)


def _validate_billing_token_config() -> str:
    expected = os.getenv("LOOPGUARD_BILLING_SERVICE_TOKEN", "").strip()
    if _is_placeholder_secret(expected) or len(expected.encode("utf-8")) < 16:
        raise RuntimeError(
            "Billing service requires non-placeholder LOOPGUARD_BILLING_SERVICE_TOKEN (>= 16 bytes)"
        )
    return expected


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Fail startup cleanly in strict production mode when billing token is unconfigured."""
    if os.getenv("LOOPGUARD_STRICT_STARTUP", "0") == "1":
        _validate_billing_token_config()
    yield


app = FastAPI(title="Independent Billing HTTP Service", version="1.0.0", lifespan=_lifespan)


def require_service_auth(x_service_token: str | None = Header(default=None)) -> None:
    """Enforce internal service-to-service authentication via X-Service-Token."""
    try:
        expected = _validate_billing_token_config()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not x_service_token:
        raise HTTPException(status_code=401, detail="Missing X-Service-Token header")
    if not hmac.compare_digest(x_service_token.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=403, detail="Invalid service token")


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
def health() -> JSONResponse:
    """Internal readiness probe: checks independent SQLite DB without leaking secrets."""
    try:
        svc = get_service()
        with svc._connect() as conn:
            conn.execute("SELECT 1").fetchone()
        return JSONResponse(status_code=200, content={"status": "ok", "service": "billing_http"})
    except Exception:
        return JSONResponse(status_code=503, content={"status": "not_ready", "service": "billing_http"})


@app.get("/refunds/{resource_id}", dependencies=[Depends(require_service_auth)])
def get_refunds_for_resource(resource_id: str) -> dict[str, Any]:
    """Read committed refunds for resource_id from this service's independent SQLite DB."""
    svc = get_service()
    with svc._connect() as conn:
        rows = conn.execute(
            "SELECT resource_id, amount_cents, fencing_generation FROM refunds WHERE resource_id = ?",
            (resource_id,),
        ).fetchall()
    return {"resource_id": resource_id, "refunds": [list(r) for r in rows]}


@app.post("/tools/execute", dependencies=[Depends(require_service_auth)])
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
