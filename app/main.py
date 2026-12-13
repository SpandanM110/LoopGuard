"""FastAPI runtime service for LoopGuard scenario execution and benchmark inspection."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from examples.independent_agent import (
    BillingProgressEvaluator,
    IndependentBillingService,
    IndependentSupportAgent,
)
from loopguard.adapters.durable_checkpoint import (
    SQLiteCheckpointSaver,
    is_placeholder_secret,
    validate_production_credential,
)
from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.features.extractor import FeatureExtractor
from loopguard.policy.model_policy import LearnedModelPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from simulator.scenarios import SCENARIO_FAMILIES, generate_scenario


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Fail startup cleanly when LOOPGUARD_STRICT_STARTUP=1 and flush SQLite WAL on shutdown."""
    if os.getenv("LOOPGUARD_STRICT_STARTUP", "0") == "1":
        if os.getenv("LOOPGUARD_DISABLE_LEGACY_DEMO", "0") != "1":
            raise RuntimeError("LOOPGUARD_STRICT_STARTUP=1 requires LOOPGUARD_DISABLE_LEGACY_DEMO=1")
        get_runtime_container()
    try:
        yield
    finally:
        if _runtime_container is not None:
            try:
                _runtime_container.saver.flush_wal()
            except Exception:
                pass
            if _runtime_container.billing_db_path is not None:
                try:
                    with sqlite3.connect(_runtime_container.billing_db_path, timeout=5.0) as bconn:
                        bconn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except Exception:
                    pass


app = FastAPI(
    title="LoopGuard Runtime API",
    version="1.0.0",
    description="Adaptive Runtime Recovery for AI Agents",
    lifespan=_lifespan,
)

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "demo_a_repetitive_execution": {
        "title": "Demo A: Repetitive Execution",
        "scenario_family": "repeated_identical_calls",
        "seed": 100,
        "description": "Agent repeatedly queries page 1 with zero progress; LoopGuard intervenes with RETRY_MODIFIED.",
    },
    "demo_b_legitimate_repetition": {
        "title": "Demo B: Legitimate Repetition",
        "scenario_family": "legitimate_pagination",
        "seed": 100,
        "description": "Agent advances through pages 1, 2, 3...; LoopGuard detects positive progress and chooses CONTINUE.",
    },
    "demo_c_strategy_failure": {
        "title": "Demo C: Strategy Failure",
        "scenario_family": "persistent_api_failure",
        "seed": 100,
        "description": "Agent hits persistent API errors; LoopGuard triggers SWITCH_TOOL to alternative_search.",
    },
}


class RunRequest(BaseModel):
    """Request payload for running a deterministic scenario."""

    scenario_family: str
    seed: int = Field(default=100, ge=0)
    policy_mode: Literal["unprotected", "rule_based", "adaptive_learned"] = "adaptive_learned"


def _require_legacy_demo_enabled() -> None:
    if os.getenv("LOOPGUARD_DISABLE_LEGACY_DEMO", "0") == "1":
        raise HTTPException(
            status_code=403,
            detail="Legacy unauthenticated demo endpoints are disabled; use authenticated /api/v1/* endpoints.",
        )


@app.get("/health")
def health() -> dict[str, str]:
    """Process liveness check (alive does not imply protected-runtime readiness)."""
    return {"status": "ok", "liveness": "alive", "service": "loopguard"}


@app.get("/api/v1/health/live")
def api_liveness() -> dict[str, str]:
    """Dedicated liveness probe returning 200 whenever the server process is responsive."""
    return {"status": "ok", "liveness": "alive", "service": "loopguard"}


@app.get("/scenarios")
def list_scenarios() -> dict[str, Any]:
    """List supported scenario families and the three demo presets (demo mode)."""
    _require_legacy_demo_enabled()
    return {
        "scenario_families": list(SCENARIO_FAMILIES),
        "demo_presets": DEMO_PRESETS,
    }


@app.post("/run")
def run_scenario(req: RunRequest) -> dict[str, Any]:
    """Execute a simulator scenario (demo mode only; disabled when LOOPGUARD_DISABLE_LEGACY_DEMO=1)."""
    _require_legacy_demo_enabled()
    if req.scenario_family not in SCENARIO_FAMILIES:
        raise HTTPException(status_code=400, detail=f"Unknown scenario_family: {req.scenario_family}")

    if req.policy_mode == "unprotected":
        policy = None
    elif req.policy_mode == "rule_based":
        policy = RuleBasedPolicy()
    else:
        policy = LearnedModelPolicy()

    scenario = generate_scenario(req.scenario_family, seed=req.seed)
    runner = LoopGuardLangGraphRunner(policy=policy)
    result = runner.run_scenario(scenario)

    extractor = FeatureExtractor()
    features = extractor.extract(result.trajectory)

    return {
        "task_id": result.trajectory.task_id,
        "task": result.trajectory.task,
        "scenario_family": req.scenario_family,
        "policy_mode": req.policy_mode,
        "completed": result.trajectory.completed,
        "termination_reason": result.trajectory.termination_reason,
        "total_calls": len(result.trajectory.events),
        "wasted_calls": result.wasted_calls,
        "false_interventions": result.false_interventions,
        "final_features": features.model_dump(),
        "events": [ev.model_dump(mode="json") for ev in result.trajectory.events],
        "interventions": result.trajectory.interventions,
        "outcomes": [out.model_dump() for out in result.outcomes],
    }


@app.get("/benchmark")
def get_benchmark() -> dict[str, Any]:
    """Return the saved 480-task benchmark and ablation results if available (demo mode)."""
    _require_legacy_demo_enabled()
    bench_path = Path("benchmarks/results/p2_480_benchmark.json")
    ablation_path = Path("benchmarks/results/p2_ablations.json")
    return {
        "benchmark": json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None,
        "ablations": json.loads(ablation_path.read_text(encoding="utf-8")) if ablation_path.exists() else None,
    }


# ---------------------------------------------------------------------------
# Authenticated Independent Runtime & Durable Approval API (/api/v1/*)
# ---------------------------------------------------------------------------

SUPPORTED_INDEPENDENT_TOOLS: set[str] = {
    "fetch_billing_page",
    "query_backup_ledger",
    "poll_settlement_job",
    "issue_customer_refund",
}

INDEPENDENT_TOOL_RISKS: dict[str, Literal["low", "medium", "high", "destructive"]] = {
    "fetch_billing_page": "low",
    "query_backup_ledger": "low",
    "poll_settlement_job": "low",
    "issue_customer_refund": "destructive",
}

INDEPENDENT_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "fetch_billing_page": {"required": ["account_id"], "allowed_keys": ["account_id", "page"], "types": {"account_id": str, "page": int}},
    "query_backup_ledger": {"required": ["account_id"], "allowed_keys": ["account_id"], "types": {"account_id": str}},
    "poll_settlement_job": {"required": ["job_id"], "allowed_keys": ["job_id"], "types": {"job_id": str}},
    "issue_customer_refund": {
        "required": ["target_id", "amount_cents"],
        "allowed_keys": ["target_id", "amount_cents"],
        "types": {"target_id": str, "amount_cents": int},
    },
}


class RuntimeServiceContainer:
    """Durable container binding an independent external service, SQLite checkpointer, and operator auth."""

    def __init__(
        self,
        *,
        runtime_db_path: str | Path,
        billing_db_path: str | Path | None = None,
        operator_tokens: dict[str, str],
        approval_hmac_secret: str | bytes,
        approval_ttl_seconds: float = 300.0,
        policy_mode: Literal["rule_based", "adaptive_learned"] = "rule_based",
        billing_service_url: str | None = None,
        billing_service_token: str | None = None,
    ) -> None:
        self.runtime_db_path = str(runtime_db_path)
        self.billing_service_url = (billing_service_url or os.getenv("LOOPGUARD_BILLING_SERVICE_URL", "").strip()) or None
        self.billing_service_token = (
            billing_service_token or os.getenv("LOOPGUARD_BILLING_SERVICE_TOKEN", "").strip()
        ) or None
        if self.billing_service_url:
            validate_production_credential(
                self.billing_service_token,
                name="LOOPGUARD_BILLING_SERVICE_TOKEN",
            )
        if not isinstance(operator_tokens, dict) or not operator_tokens:
            raise ValueError("LOOPGUARD_OPERATOR_TOKENS must be a non-empty mapping")
        validated_tokens: dict[str, str] = {}
        for op_id, tok in operator_tokens.items():
            op_key = str(op_id).strip()
            if not op_key:
                raise ValueError("Operator ID in LOOPGUARD_OPERATOR_TOKENS must be non-empty")
            if not isinstance(tok, str):
                raise ValueError(f"Operator token for '{op_key}' must be a string")
            validate_production_credential(tok, name=f"LOOPGUARD_OPERATOR_TOKENS[{op_key!r}]")
            validated_tokens[op_key] = tok.strip()
        validate_production_credential(approval_hmac_secret, name="LOOPGUARD_APPROVAL_HMAC_SECRET")
        self.billing_db_path: str | None = (
            None if self.billing_service_url else str(billing_db_path or "data/billing_service.db")
        )
        self.operator_tokens = validated_tokens
        self.billing_service: IndependentBillingService | None = (
            IndependentBillingService(self.billing_db_path) if self.billing_db_path is not None else None
        )
        self.saver = SQLiteCheckpointSaver(self.runtime_db_path)
        policy = LearnedModelPolicy() if policy_mode == "adaptive_learned" else RuleBasedPolicy()
        self.runner = LoopGuardLangGraphRunner(
            policy=policy,
            progress_evaluator=BillingProgressEvaluator(),
            approved_tools=set(SUPPORTED_INDEPENDENT_TOOLS),
            tool_risk_levels=dict(INDEPENDENT_TOOL_RISKS),
            tool_arg_schemas=dict(INDEPENDENT_TOOL_SCHEMAS),
            strict_tool_authorization=True,
            use_human_interrupt=True,
            durable_db_path=self.runtime_db_path,
            authorized_operators=set(self.operator_tokens.keys()),
            operator_token_verifier=self.verify_operator,
            production_mode=True,
            approval_hmac_secret=approval_hmac_secret,
            approval_ttl_seconds=approval_ttl_seconds,
            require_approval_expiry=True,
            strict_arg_types=True,
        )

    def verify_operator(self, actor: str, token: str | None) -> bool:
        expected = self.operator_tokens.get(actor)
        if not expected or not token:
            return False
        return hmac.compare_digest(expected.encode("utf-8"), str(token).encode("utf-8"))

    def make_agent(self, *, mode: str, account_id: str, amount_cents: int) -> IndependentSupportAgent:
        return IndependentSupportAgent(mode=mode, account_id=account_id, amount_cents=amount_cents)

    def make_executor(self, *, simulate_primary_down: bool = False):
        if not self.billing_service_url:
            assert self.billing_service is not None
            self.billing_service.persistent_primary_down = simulate_primary_down
            return self.billing_service.execute
        base_url = self.billing_service_url.rstrip("/")

        def _http_exec(
            tool_name: str,
            args: dict[str, Any],
            *,
            idempotency_key: str | None = None,
            fencing_token: int | None = None,
        ) -> dict[str, Any]:
            body = json.dumps(
                {
                    "tool_name": tool_name,
                    "args": args,
                    "idempotency_key": idempotency_key,
                    "fencing_token": fencing_token,
                    "simulate_primary_down": simulate_primary_down,
                }
            ).encode("utf-8")
            req_headers = {"Content-Type": "application/json"}
            if self.billing_service_token:
                req_headers["X-Service-Token"] = self.billing_service_token
            req = urllib.request.Request(
                f"{base_url}/tools/execute",
                data=body,
                headers=req_headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return json.loads(resp.read().decode("utf-8"))

        return _http_exec


_runtime_container: RuntimeServiceContainer | None = None


def configure_runtime_container(container: RuntimeServiceContainer | None) -> None:
    """Configure or reset the active durable runtime container (used by server startup and tests)."""
    global _runtime_container
    _runtime_container = container


def get_runtime_container() -> RuntimeServiceContainer:
    """Resolve the active runtime container from explicit configuration or environment variables."""
    global _runtime_container
    if _runtime_container is not None:
        return _runtime_container

    raw_tokens = os.getenv("LOOPGUARD_OPERATOR_TOKENS", "").strip()
    hmac_secret = os.getenv("LOOPGUARD_APPROVAL_HMAC_SECRET", "").strip()
    if is_placeholder_secret(raw_tokens):
        raise HTTPException(
            status_code=503,
            detail="Protected runtime requires non-placeholder LOOPGUARD_OPERATOR_TOKENS",
        )
    try:
        validate_production_credential(hmac_secret, name="LOOPGUARD_APPROVAL_HMAC_SECRET")
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        tokens = json.loads(raw_tokens)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Invalid LOOPGUARD_OPERATOR_TOKENS config: {exc}") from exc
    if not isinstance(tokens, dict) or not tokens:
        raise HTTPException(status_code=503, detail="LOOPGUARD_OPERATOR_TOKENS must be a non-empty JSON object")
    validated_tokens: dict[str, str] = {}
    for op_id, tok in tokens.items():
        op_key = str(op_id).strip()
        if not op_key:
            raise HTTPException(status_code=503, detail="Operator credentials must use non-empty operator IDs")
        if not isinstance(tok, str):
            raise HTTPException(status_code=503, detail=f"Operator token for '{op_key}' must be a string")
        try:
            validate_production_credential(tok, name=f"LOOPGUARD_OPERATOR_TOKENS[{op_key!r}]")
        except ValueError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        validated_tokens[op_key] = tok.strip()

    rt_db = os.getenv("LOOPGUARD_RUNTIME_DB", "data/runtime_api.db")
    billing_url = os.getenv("LOOPGUARD_BILLING_SERVICE_URL", "").strip() or None
    billing_tok = os.getenv("LOOPGUARD_BILLING_SERVICE_TOKEN", "").strip() or None
    if billing_url:
        try:
            validate_production_credential(billing_tok, name="LOOPGUARD_BILLING_SERVICE_TOKEN")
        except ValueError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    svc_db = None if billing_url else os.getenv("LOOPGUARD_BILLING_DB", "data/billing_service.db")
    try:
        _runtime_container = RuntimeServiceContainer(
            runtime_db_path=rt_db,
            billing_db_path=svc_db,
            billing_service_url=billing_url,
            billing_service_token=billing_tok,
            operator_tokens=validated_tokens,
            approval_hmac_secret=hmac_secret,
        )
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _runtime_container


def require_operator_auth(
    container: RuntimeServiceContainer = Depends(get_runtime_container),
    x_operator_id: str | None = Header(default=None),
    x_operator_token: str | None = Header(default=None),
) -> str:
    """Enforce operator authentication and authorization at the API boundary."""
    if not x_operator_id or not x_operator_token:
        raise HTTPException(status_code=401, detail="Missing operator authentication headers")
    if x_operator_id not in container.operator_tokens:
        raise HTTPException(status_code=403, detail="Operator is not authorized")
    if not container.verify_operator(x_operator_id, x_operator_token):
        raise HTTPException(status_code=401, detail="Invalid operator credentials")
    return x_operator_id


class IndependentExecuteRequest(BaseModel):
    task_id: str = Field(min_length=1, max_length=128)
    task: str = Field(min_length=1, max_length=500)
    mode: Literal["stuck_loop", "legitimate_pagination", "persistent_outage", "destructive_refund"] = "stuck_loop"
    account_id: str = Field(default="cust_alpha", min_length=1)
    amount_cents: int = Field(default=2500, gt=0)
    max_budget: int = Field(default=6, ge=1, le=50)
    approval_ttl_seconds: float | None = Field(default=None, gt=0)


class ApprovalResumeRequest(BaseModel):
    approved: bool
    mode: Literal["stuck_loop", "legitimate_pagination", "persistent_outage", "destructive_refund"] = "destructive_refund"
    account_id: str = Field(default="cust_alpha", min_length=1)
    amount_cents: int = Field(default=2500, gt=0)
    approval_ttl_seconds: float | None = Field(default=None, gt=0)
    lease_seconds: float = Field(default=30.0, gt=0, le=3600.0)


class KillSwitchRequest(BaseModel):
    reason: str = Field(min_length=1, max_length=300)
    scope: str = Field(default="global", min_length=1)


def _serialize_runtime_result(task_id: str, res: Any, container: RuntimeServiceContainer) -> dict[str, Any]:
    pending = container.saver.load_session(task_id)
    pending_view = (
        {
            "task_id": pending.get("task_id"),
            "approval_status": pending.get("approval_status"),
            "approved_tool": pending.get("approved_tool"),
            "approved_target": pending.get("approved_target"),
            "approval_requested_at": pending.get("approval_requested_at"),
            "approval_expires_at": pending.get("approval_expires_at"),
            "approved_call_fingerprint": pending.get("approved_call_fingerprint"),
        }
        if isinstance(pending, dict)
        else None
    )
    return {
        "task_id": res.trajectory.task_id,
        "completed": res.trajectory.completed,
        "termination_reason": res.trajectory.termination_reason,
        "approval_status": res.approval_status,
        "wasted_calls": res.wasted_calls,
        "interventions": res.trajectory.interventions,
        "events": [ev.model_dump(mode="json") for ev in res.trajectory.events],
        "audit_log": list(res.audit_log),
        "pending_approval": pending_view,
    }


def _evaluate_readiness() -> tuple[bool, dict[str, Any]]:
    """Verify mandatory readiness: model artifact, protected credentials, local DB, and remote HTTP service."""
    model_path = Path(os.getenv("LOOPGUARD_MODEL_PATH", "models/loopguard_policy_v1.joblib"))
    model_ok = model_path.exists()
    runtime_ok = False
    db_ok = False
    remote_billing_ok = True
    remote_billing_required = False
    errors: list[str] = []

    if not model_ok:
        errors.append("model_artifact_missing")

    try:
        container = get_runtime_container()
        runtime_ok = True
        try:
            with sqlite3.connect(container.runtime_db_path, timeout=5.0) as c1:
                c1.execute("SELECT 1").fetchone()
            if container.billing_db_path is not None:
                with sqlite3.connect(container.billing_db_path, timeout=5.0) as c2:
                    c2.execute("SELECT 1").fetchone()
            db_ok = True
        except Exception:
            errors.append("database_unavailable")

        if container.billing_service_url:
            remote_billing_required = True
            remote_billing_ok = False
            try:
                health_url = f"{container.billing_service_url.rstrip('/')}/health"
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    if resp.status == 200 and body.get("status") == "ok":
                        remote_billing_ok = True
                    else:
                        errors.append("remote_billing_unhealthy")
            except Exception:
                errors.append("remote_billing_unavailable")
    except HTTPException as exc:
        errors.append(f"protected_runtime_unconfigured: {exc.detail}")
    except Exception:
        errors.append("protected_runtime_error")

    ready = model_ok and runtime_ok and db_ok and remote_billing_ok
    payload = {
        "status": "ok" if ready else "not_ready",
        "ready": ready,
        "liveness": "ok",
        "model_artifact_present": model_ok,
        "protected_runtime_configured": runtime_ok,
        "database_ready": db_ok,
        "remote_billing_required": remote_billing_required,
        "remote_billing_ready": remote_billing_ok,
        "checks": {
            "model_artifact": model_ok,
            "protected_runtime": runtime_ok,
            "database": db_ok,
            "remote_billing_service": remote_billing_ok,
        },
        "errors": errors,
    }
    return ready, payload


@app.get("/api/v1/health/ready")
def api_readiness() -> JSONResponse:
    """Readiness probe returning 200 only when all mandatory runtime dependencies are valid."""
    ready, payload = _evaluate_readiness()
    return JSONResponse(status_code=200 if ready else 503, content=payload)


@app.get("/api/v1/health/detailed")
def detailed_health() -> JSONResponse:
    """Detailed readiness status returning HTTP 503 if any mandatory runtime dependency is missing/unavailable."""
    ready, payload = _evaluate_readiness()
    return JSONResponse(status_code=200 if ready else 503, content=payload)


@app.post("/api/v1/tasks/execute")
def execute_independent_task(
    req: IndependentExecuteRequest,
    operator: str = Depends(require_operator_auth),
    container: RuntimeServiceContainer = Depends(get_runtime_container),
) -> dict[str, Any]:
    """Execute an independent customer-billing agent protected by LoopGuard and an external service."""
    req_hash = hashlib.sha256(
        json.dumps(
            {
                "task_id": req.task_id,
                "task": req.task,
                "mode": req.mode,
                "account_id": req.account_id,
                "amount_cents": req.amount_cents,
                "max_budget": req.max_budget,
                "approval_ttl_seconds": req.approval_ttl_seconds,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    sub_status, cached = container.saver.begin_task_submission(req.task_id, req_hash)
    if sub_status == "IN_PROGRESS":
        raise HTTPException(status_code=409, detail=f"Task '{req.task_id}' execution is already in progress")
    if sub_status == "CONFLICT_MISMATCH":
        raise HTTPException(
            status_code=409,
            detail=f"Task '{req.task_id}' already exists with different request parameters",
        )
    if sub_status == "CONFLICT_ACTIVE":
        raise HTTPException(
            status_code=409,
            detail=f"Task '{req.task_id}' already has an active durable session",
        )
    if sub_status != "ACQUIRED" and cached is not None:
        return {**cached, "idempotent_replay": True}

    agent = container.make_agent(mode=req.mode, account_id=req.account_id, amount_cents=req.amount_cents)
    init_tool, init_args = agent.next_call({})
    available: list[Literal["CONTINUE", "RETRY_MODIFIED", "SWITCH_TOOL", "REPLAN", "ASK_HUMAN", "STOP"]] = [
        "CONTINUE",
        "RETRY_MODIFIED",
        "SWITCH_TOOL",
        "REPLAN",
        "ASK_HUMAN",
        "STOP",
    ]
    try:
        res = container.runner.run(
            task_id=req.task_id,
            task=req.task,
            agent=agent,
            tool_executor=container.make_executor(simulate_primary_down=(req.mode == "persistent_outage")),
            initial_tool=init_tool,
            initial_args=init_args,
            available_actions=available,
            max_budget=req.max_budget,
            approval_ttl_seconds=req.approval_ttl_seconds,
        )
    except ValueError as exc:
        container.saver.fail_task_submission(req.task_id)
        raise HTTPException(status_code=422, detail=f"{req.task_id}: {exc}") from exc
    except RuntimeError as exc:
        container.saver.fail_task_submission(req.task_id)
        raise HTTPException(status_code=409, detail=f"{req.task_id}: {exc}") from exc
    except Exception:
        container.saver.fail_task_submission(req.task_id)
        raise
    payload = _serialize_runtime_result(req.task_id, res, container)
    payload["submitted_by"] = operator
    final_status = "PENDING_APPROVAL" if res.approval_status == "PENDING_APPROVAL" else "COMPLETED"
    container.saver.complete_task_submission(req.task_id, final_status, payload)
    return payload


@app.get("/api/v1/approvals/pending/{task_id}")
def get_pending_approval(
    task_id: str,
    _operator: str = Depends(require_operator_auth),
    container: RuntimeServiceContainer = Depends(get_runtime_container),
) -> dict[str, Any]:
    """Inspect a persisted pending approval record before approving or rejecting."""
    pending = container.saver.load_session(task_id)
    if pending is None:
        raise HTTPException(status_code=404, detail=f"No pending approval found for task_id='{task_id}'")
    return {
        "task_id": pending.get("task_id"),
        "approval_status": pending.get("approval_status"),
        "approved_tool": pending.get("approved_tool"),
        "approved_target": pending.get("approved_target"),
        "approval_requested_at": pending.get("approval_requested_at"),
        "approval_expires_at": pending.get("approval_expires_at"),
        "approved_call_fingerprint": pending.get("approved_call_fingerprint"),
        "fencing_generation": container.saver.get_fencing_generation(task_id),
    }


@app.post("/api/v1/approvals/{task_id}/resume")
def resume_approval_endpoint(
    task_id: str,
    req: ApprovalResumeRequest,
    x_operator_token: str | None = Header(default=None),
    operator: str = Depends(require_operator_auth),
    container: RuntimeServiceContainer = Depends(get_runtime_container),
) -> dict[str, Any]:
    """Authenticate operator and resume a durable pending human approval via SQLite persistence."""
    agent = container.make_agent(mode=req.mode, account_id=req.account_id, amount_cents=req.amount_cents)
    try:
        res = container.runner.resume(
            task_id,
            req.approved,
            agent=agent,
            tool_executor=container.make_executor(),
            lease_seconds=req.lease_seconds,
            actor=operator,
            operator_token=x_operator_token,
            approval_ttl_seconds=req.approval_ttl_seconds,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Task session not found: {task_id}") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    payload = _serialize_runtime_result(task_id, res, container)
    payload["reviewed_by"] = operator
    container.saver.complete_task_submission(
        task_id, f"RESUMED_{res.approval_status}", payload, only_if_exists=True
    )
    return payload


class ReconcileRequest(BaseModel):
    fingerprint: str = Field(min_length=8)
    succeeded: bool
    task_id: str = Field(default="manual")


@app.get("/api/v1/tasks/{task_id}/audit")
def get_task_audit(
    task_id: str,
    _operator: str = Depends(require_operator_auth),
    container: RuntimeServiceContainer = Depends(get_runtime_container),
) -> dict[str, Any]:
    """Retrieve durable redacted audit events for task_id across restarts."""
    return {"task_id": task_id, "audit_log": container.saver.get_audit_log(task_id)}


@app.get("/api/v1/tasks/{task_id}/status")
def get_task_status(
    task_id: str,
    _operator: str = Depends(require_operator_auth),
    container: RuntimeServiceContainer = Depends(get_runtime_container),
) -> dict[str, Any]:
    """Retrieve persisted task approval, fencing, and kill-switch status."""
    pending = container.saver.load_session(task_id)
    fencing_gen = container.saver.get_fencing_generation(task_id)
    ks = container.runner.get_active_kill_switch(task_id)
    return {
        "task_id": task_id,
        "pending_session": pending is not None,
        "approval_status": pending.get("approval_status") if isinstance(pending, dict) else "NONE",
        "fencing_generation": fencing_gen,
        "kill_switch": ks,
    }


@app.post("/api/v1/reconcile")
def api_reconcile_in_doubt(
    req: ReconcileRequest,
    operator: str = Depends(require_operator_auth),
    container: RuntimeServiceContainer = Depends(get_runtime_container),
) -> dict[str, Any]:
    """Explicitly reconcile an IN_DOUBT execution state after verifying downstream state."""
    changed = container.runner.reconcile_tool_execution(
        req.task_id, req.fingerprint, succeeded=req.succeeded, actor=operator
    )
    if not changed:
        raise HTTPException(
            status_code=409,
            detail=f"Fingerprint '{req.fingerprint}' is not currently in IN_DOUBT state",
        )
    return {
        "fingerprint": req.fingerprint,
        "state": container.runner.idempotency_store.get_state(req.fingerprint),
        "reconciled_by": operator,
    }


@app.post("/api/v1/kill-switch")
def api_activate_kill_switch(
    req: KillSwitchRequest,
    operator: str = Depends(require_operator_auth),
    container: RuntimeServiceContainer = Depends(get_runtime_container),
) -> dict[str, Any]:
    """Activate durable operator kill switch."""
    return container.runner.activate_kill_switch(reason=req.reason, actor=operator, scope=req.scope)


@app.delete("/api/v1/kill-switch")
def api_deactivate_kill_switch(
    scope: str = "global",
    operator: str = Depends(require_operator_auth),
    container: RuntimeServiceContainer = Depends(get_runtime_container),
) -> dict[str, Any]:
    """Deactivate operator kill switch."""
    container.runner.deactivate_kill_switch(scope=scope, actor=operator)
    return {"scope": scope, "active": False, "deactivated_by": operator}
