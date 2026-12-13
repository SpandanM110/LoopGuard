"""Real multi-process HTTP integration & server-restart tests (API-01, API-02, NEW-03, NEW-05, API-06)."""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from examples.independent_agent import BillingProgressEvaluator, IndependentLangGraphAgent
from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.controller.recovery import SafetyController, SQLiteIdempotencyStore
from loopguard.policy.rule_policy import RuleBasedPolicy


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http_ok(url: str, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(0.15)
    raise RuntimeError(f"Service at {url} did not become ready within {timeout}s: {last_err}")


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


def test_real_subprocess_api_restart_and_separate_http_billing_service(tmp_path: Path) -> None:
    """NEW-03/NEW-05/API-02/API-07: Separate billing & API uvicorn processes + kill/restart durable resume."""
    bill_db = tmp_path / "ext_billing.db"
    rt_db = tmp_path / "ext_runtime.db"
    p_bill = _free_port()
    p_api = _free_port()

    svc_tok = "subproc-billing-svc-tok-0123456789ab"
    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = os.getcwd()
    bill_env = {
        **base_env,
        "LOOPGUARD_BILLING_DB": str(bill_db),
        "LOOPGUARD_BILLING_SERVICE_TOKEN": svc_tok,
    }
    api_env = {
        **base_env,
        "LOOPGUARD_RUNTIME_DB": str(rt_db),
        "LOOPGUARD_BILLING_SERVICE_URL": f"http://127.0.0.1:{p_bill}",
        "LOOPGUARD_BILLING_SERVICE_TOKEN": svc_tok,
        "LOOPGUARD_OPERATOR_TOKENS": '{"alice_admin":"subproc-tok-999-0123456789abcdefghij"}',
        "LOOPGUARD_APPROVAL_HMAC_SECRET": "subproc-hmac-secret-0123456789abcdef",
        "LOOPGUARD_DISABLE_LEGACY_DEMO": "1",
        "LOOPGUARD_STRICT_STARTUP": "1",
    }

    proc_bill = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "examples.billing_http_service:app", "--host", "127.0.0.1", "--port", str(p_bill)],
        env=bill_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc_api: subprocess.Popen[bytes] | None = None
    proc_api2: subprocess.Popen[bytes] | None = None
    headers = {"X-Operator-Id": "alice_admin", "X-Operator-Token": "subproc-tok-999-0123456789abcdefghij"}
    try:
        _wait_http_ok(f"http://127.0.0.1:{p_bill}/health")

        proc_api = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(p_api)],
            env=api_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        ready_body = _wait_http_ok(f"http://127.0.0.1:{p_api}/api/v1/health/ready")
        assert ready_body["ready"] is True

        # Legacy unauthenticated route is disabled in production env
        sc_code, _ = _http_json("GET", f"http://127.0.0.1:{p_api}/scenarios")
        assert sc_code == 403

        # 1. Execute stuck loop across real HTTP -> external HTTP billing service -> SQLite
        st_code, st_body = _http_json(
            "POST",
            f"http://127.0.0.1:{p_api}/api/v1/tasks/execute",
            payload={
                "task_id": "http_stuck_1",
                "task": "Fetch cust_alpha invoices",
                "mode": "stuck_loop",
                "account_id": "cust_alpha",
                "max_budget": 6,
            },
            headers=headers,
        )
        assert st_code == 200
        assert st_body["completed"] is True
        assert any(iv.get("action") == "RETRY_MODIFIED" for iv in st_body["interventions"])

        # 2. Submit destructive refund over HTTP -> pauses BEFORE calling billing HTTP service refund commit
        rf_code, rf_body = _http_json(
            "POST",
            f"http://127.0.0.1:{p_api}/api/v1/tasks/execute",
            payload={
                "task_id": "http_refund_1",
                "task": "Refund cust_http_srv",
                "mode": "destructive_refund",
                "account_id": "cust_http_srv",
                "amount_cents": 4900,
                "max_budget": 4,
            },
            headers=headers,
        )
        assert rf_code == 200
        assert rf_body["approval_status"] == "PENDING_APPROVAL"
        with sqlite3.connect(bill_db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0

        # 3. Terminate API server subprocess completely, then boot a fresh subprocess on same runtime DB
        proc_api.terminate()
        proc_api.wait(timeout=10.0)
        proc_api = None

        p_api2 = _free_port()
        proc_api2 = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(p_api2)],
            env=api_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        _wait_http_ok(f"http://127.0.0.1:{p_api2}/api/v1/health/ready")

        res_code, res_body = _http_json(
            "POST",
            f"http://127.0.0.1:{p_api2}/api/v1/approvals/http_refund_1/resume",
            payload={
                "approved": True,
                "mode": "destructive_refund",
                "account_id": "cust_http_srv",
                "amount_cents": 4900,
            },
            headers=headers,
        )
        assert res_code == 200
        assert res_body["completed"] is True
        assert res_body["approval_status"] == "APPROVED"

        with sqlite3.connect(bill_db) as conn:
            rows = conn.execute("SELECT resource_id, amount_cents, fencing_generation FROM refunds").fetchall()
            assert rows == [("cust_http_srv", 4900, 1)]

        # 4. Persistent primary outage over real HTTP switches to backup ledger
        out_code, out_body = _http_json(
            "POST",
            f"http://127.0.0.1:{p_api2}/api/v1/tasks/execute",
            payload={
                "task_id": "http_outage_1",
                "task": "Fallback lookup",
                "mode": "persistent_outage",
                "account_id": "cust_alpha",
                "max_budget": 6,
            },
            headers=headers,
        )
        assert out_code == 200
        assert out_body["completed"] is True
        assert any(iv.get("action") == "SWITCH_TOOL" for iv in out_body["interventions"])

        # 5. NEW-07: Shutting down remote billing HTTP service flips API readiness to 503 while liveness stays 200
        proc_bill.terminate()
        proc_bill.wait(timeout=10.0)
        proc_bill = None

        live_code, _ = _http_json("GET", f"http://127.0.0.1:{p_api2}/api/v1/health/live")
        assert live_code == 200
        rdy_code, rdy_body = _http_json("GET", f"http://127.0.0.1:{p_api2}/api/v1/health/ready")
        assert rdy_code == 503
        assert rdy_body["ready"] is False
        assert rdy_body["remote_billing_required"] is True
        assert rdy_body["remote_billing_ready"] is False
        assert "remote_billing_unavailable" in rdy_body["errors"]
        det_code, _ = _http_json("GET", f"http://127.0.0.1:{p_api2}/api/v1/health/detailed")
        assert det_code == 503
    finally:
        for p in (proc_api2, proc_api, proc_bill):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    p.kill()


def test_independent_langgraph_agent_over_http_network_timeout_and_refusal(tmp_path: Path) -> None:
    """API-01/API-02/API-06: Separately authored StateGraph handles HTTP connection refusal and post-commit timeouts."""
    bill_db = tmp_path / "lg_ext_bill.db"
    rt_db = str(tmp_path / "lg_ext_rt.db")
    p_bill = _free_port()
    dead_port = _free_port()

    svc_tok = "lg-ext-billing-svc-tok-0123456789abc"
    env = {
        **os.environ,
        "PYTHONPATH": os.getcwd(),
        "LOOPGUARD_BILLING_DB": str(bill_db),
        "LOOPGUARD_BILLING_SERVICE_TOKEN": svc_tok,
    }
    proc_bill = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "examples.billing_http_service:app", "--host", "127.0.0.1", "--port", str(p_bill)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_http_ok(f"http://127.0.0.1:{p_bill}/health")

        def make_http_executor(port: int, *, delay_after_commit: float = 0.0, timeout: float = 1.0):
            def _exec(
                tool_name: str,
                args: dict[str, Any],
                *,
                idempotency_key: str | None = None,
                fencing_token: int | None = None,
            ) -> dict[str, Any]:
                data = json.dumps(
                    {
                        "tool_name": tool_name,
                        "args": args,
                        "idempotency_key": idempotency_key,
                        "fencing_token": fencing_token,
                        "simulate_delay_after_commit_seconds": delay_after_commit,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/tools/execute",
                    data=data,
                    headers={"Content-Type": "application/json", "X-Service-Token": svc_tok},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            return _exec

        runner = LoopGuardLangGraphRunner(
            policy=RuleBasedPolicy(),
            progress_evaluator=BillingProgressEvaluator(),
            approved_tools={"fetch_billing_page", "query_backup_ledger", "issue_customer_refund"},
            tool_risk_levels={"fetch_billing_page": "low", "query_backup_ledger": "low", "issue_customer_refund": "destructive"},
            tool_arg_schemas={
                "fetch_billing_page": {"required": ["account_id"], "allowed_keys": ["account_id", "page"], "types": {"account_id": str, "page": int}},
                "query_backup_ledger": {"required": ["account_id"], "allowed_keys": ["account_id"], "types": {"account_id": str}},
                "issue_customer_refund": {
                    "required": ["target_id", "amount_cents"],
                    "allowed_keys": ["target_id", "amount_cents"],
                    "types": {"target_id": str, "amount_cents": int},
                },
            },
            authorized_operators={"alice_admin"},
            operator_token_verifier=lambda actor, tok: actor == "alice_admin" and tok == "http-tok",
            production_mode=True,
            use_human_interrupt=True,
            approval_ttl_seconds=120.0,
            approval_hmac_secret="http-graph-hmac-secret-0123456789abc",
            strict_arg_types=True,
            durable_db_path=rt_db,
        )

        # 1. Separate LangGraph StateGraph stuck loop recovers via real HTTP server
        stuck_res = runner.run(
            task_id="lg_http_stuck",
            task="Paginate customer records",
            agent=IndependentLangGraphAgent(mode="stuck_loop", account_id="cust_alpha"),
            tool_executor=make_http_executor(p_bill),
            initial_tool="fetch_billing_page",
            initial_args={"account_id": "cust_alpha", "page": 1},
            available_actions=["CONTINUE", "RETRY_MODIFIED", "SWITCH_TOOL", "STOP"],
            max_budget=6,
        )
        assert stuck_res.trajectory.completed is True
        assert any(iv.get("action") == "RETRY_MODIFIED" for iv in stuck_res.trajectory.interventions)

        # 2. Connection refusal on unreachable port marks IN_DOUBT cleanly (never double-charges)
        refused_res = runner.run(
            task_id="lg_http_refused",
            task="Reach unreachable billing endpoint",
            agent=IndependentLangGraphAgent(mode="stuck_loop", account_id="cust_alpha"),
            tool_executor=make_http_executor(dead_port),
            initial_tool="fetch_billing_page",
            initial_args={"account_id": "cust_alpha", "page": 1},
            available_actions=["CONTINUE", "RETRY_MODIFIED", "STOP"],
            max_budget=4,
        )
        assert refused_res.trajectory.completed is False
        assert refused_res.trajectory.termination_reason.startswith("uncertain_execution_in_doubt")

        # 3. Post-commit HTTP timeout after restart -> server commits refund, client times out -> IN_DOUBT -> reconcile
        runner.run(
            task_id="lg_http_timeout",
            task="Refund cust_timeout_http",
            agent=IndependentLangGraphAgent(mode="destructive_refund", account_id="cust_timeout_http", amount_cents=3300),
            tool_executor=make_http_executor(p_bill),
            initial_tool="issue_customer_refund",
            initial_args={"target_id": "cust_timeout_http", "amount_cents": 3300},
            available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
            max_budget=4,
        )
        restarted_runner = LoopGuardLangGraphRunner(
            policy=RuleBasedPolicy(),
            progress_evaluator=BillingProgressEvaluator(),
            approved_tools={"fetch_billing_page", "query_backup_ledger", "issue_customer_refund"},
            tool_risk_levels={"fetch_billing_page": "low", "query_backup_ledger": "low", "issue_customer_refund": "destructive"},
            tool_arg_schemas={
                "fetch_billing_page": {"required": ["account_id"], "allowed_keys": ["account_id", "page"], "types": {"account_id": str, "page": int}},
                "query_backup_ledger": {"required": ["account_id"], "allowed_keys": ["account_id"], "types": {"account_id": str}},
                "issue_customer_refund": {
                    "required": ["target_id", "amount_cents"],
                    "allowed_keys": ["target_id", "amount_cents"],
                    "types": {"target_id": str, "amount_cents": int},
                },
            },
            authorized_operators={"alice_admin"},
            operator_token_verifier=lambda actor, tok: actor == "alice_admin" and tok == "http-tok",
            production_mode=True,
            use_human_interrupt=True,
            approval_ttl_seconds=120.0,
            approval_hmac_secret="http-graph-hmac-secret-0123456789abc",
            strict_arg_types=True,
            durable_db_path=rt_db,
        )
        timeout_res = restarted_runner.resume(
            "lg_http_timeout",
            True,
            agent=IndependentLangGraphAgent(mode="destructive_refund", account_id="cust_timeout_http", amount_cents=3300),
            tool_executor=make_http_executor(p_bill, delay_after_commit=1.2, timeout=0.3),
            actor="alice_admin",
            operator_token="http-tok",
        )
        assert timeout_res.trajectory.termination_reason.startswith("uncertain_execution_in_doubt")
        fp = SafetyController._call_fingerprint("issue_customer_refund", {"target_id": "cust_timeout_http", "amount_cents": 3300})
        store = SQLiteIdempotencyStore(rt_db)
        assert store.get_state(fp) == "IN_DOUBT"
        assert store.reserve(fp) is False
        assert store.reconcile(fp, succeeded=True) is True
        with sqlite3.connect(bill_db) as conn:
            rows = conn.execute("SELECT resource_id, amount_cents, fencing_generation FROM refunds").fetchall()
            assert rows == [("cust_timeout_http", 3300, 1)]
    finally:
        if proc_bill.poll() is None:
            proc_bill.terminate()
            try:
                proc_bill.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc_bill.kill()


def test_billing_http_service_auth_and_compose_hardening(tmp_path: Path) -> None:
    """NEW-09 / LG-25 / LG-27 / LG-34: Billing auth and Compose loopback/dashboard hardening."""
    compose_prod = Path("docker-compose.yml").read_text(encoding="utf-8")
    assert "8001:8001" not in compose_prod
    assert "127.0.0.1:8000:8000" in compose_prod
    assert 'ports:\n      - "8000:8000"' not in compose_prod
    assert "127.0.0.1:8501:8501" in compose_prod
    assert 'ports:\n      - "8501:8501"' not in compose_prod
    assert "LOOPGUARD_ALLOW_HOSTED_POLICY=false" in compose_prod
    compose_dev = Path("docker-compose.dev.yml").read_text(encoding="utf-8")
    assert "127.0.0.1:8001:8001" in compose_dev
    compose_headless = Path("docker-compose.prod.yml").read_text(encoding="utf-8")
    assert "profiles:" in compose_headless and "demo" in compose_headless
    env_example = Path(".env.example").read_text(encoding="utf-8")
    assert "LOOPGUARD_BILLING_SERVICE_TOKEN" in env_example
    env_prod_example = Path(".env.production.example").read_text(encoding="utf-8")
    assert "LOOPGUARD_STRICT_STARTUP=1" in env_prod_example
    assert "LOOPGUARD_DISABLE_LEGACY_DEMO=1" in env_prod_example

    bill_db = tmp_path / "auth_bill.db"
    rt_db = tmp_path / "auth_rt.db"
    p_unconf = _free_port()
    p_bill = _free_port()
    p_api_notok = _free_port()

    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = os.getcwd()
    # 1. Billing service missing LOOPGUARD_BILLING_SERVICE_TOKEN fails closed (503) on protected routes
    unconf_env = {k: v for k, v in base_env.items() if k != "LOOPGUARD_BILLING_SERVICE_TOKEN"}
    unconf_env["LOOPGUARD_BILLING_DB"] = str(bill_db)
    proc_unconf = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "examples.billing_http_service:app", "--host", "127.0.0.1", "--port", str(p_unconf)],
        env=unconf_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc_bill: subprocess.Popen[bytes] | None = None
    proc_api_notok: subprocess.Popen[bytes] | None = None
    try:
        _wait_http_ok(f"http://127.0.0.1:{p_unconf}/health")
        c1, _ = _http_json(
            "POST",
            f"http://127.0.0.1:{p_unconf}/tools/execute",
            payload={"tool_name": "issue_customer_refund", "args": {"target_id": "cust_bypass", "amount_cents": 9900}},
        )
        assert c1 == 503
        c2, _ = _http_json("GET", f"http://127.0.0.1:{p_unconf}/refunds/cust_bypass")
        assert c2 == 503
    finally:
        if proc_unconf.poll() is None:
            proc_unconf.terminate()
            proc_unconf.wait(timeout=5.0)

    # 2. Configured billing service rejects missing (401) and wrong (403) X-Service-Token and commits nothing
    svc_tok = "billing-internal-secret-987654321"
    bill_env = {
        **base_env,
        "LOOPGUARD_BILLING_DB": str(bill_db),
        "LOOPGUARD_BILLING_SERVICE_TOKEN": svc_tok,
    }
    try:
        proc_bill = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "examples.billing_http_service:app", "--host", "127.0.0.1", "--port", str(p_bill)],
            env=bill_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        h_body = _wait_http_ok(f"http://127.0.0.1:{p_bill}/health")
        assert svc_tok not in json.dumps(h_body)

        no_hdr_code, _ = _http_json(
            "POST",
            f"http://127.0.0.1:{p_bill}/tools/execute",
            payload={
                "tool_name": "issue_customer_refund",
                "args": {"target_id": "cust_bypass", "amount_cents": 9900},
                "fencing_token": 1,
            },
        )
        assert no_hdr_code == 401

        bad_hdr_code, _ = _http_json(
            "POST",
            f"http://127.0.0.1:{p_bill}/tools/execute",
            payload={
                "tool_name": "issue_customer_refund",
                "args": {"target_id": "cust_bypass", "amount_cents": 9900},
                "fencing_token": 1,
            },
            headers={"X-Service-Token": "wrong-service-token-value"},
        )
        assert bad_hdr_code == 403

        ref_no_hdr, _ = _http_json("GET", f"http://127.0.0.1:{p_bill}/refunds/cust_bypass")
        assert ref_no_hdr == 401
        ref_bad_hdr, _ = _http_json(
            "GET",
            f"http://127.0.0.1:{p_bill}/refunds/cust_bypass",
            headers={"X-Service-Token": "wrong-service-token-value"},
        )
        assert ref_bad_hdr == 403

        with sqlite3.connect(bill_db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0

        # Valid X-Service-Token succeeds
        ok_code, ok_body = _http_json(
            "POST",
            f"http://127.0.0.1:{p_bill}/tools/execute",
            payload={
                "tool_name": "issue_customer_refund",
                "args": {"target_id": "cust_bypass", "amount_cents": 1500},
                "idempotency_key": "svc-auth-ok-1",
                "fencing_token": 1,
            },
            headers={"X-Service-Token": svc_tok},
        )
        assert ok_code == 200
        assert ok_body["task_completed"] is True
        ref_ok_code, ref_ok_body = _http_json(
            "GET",
            f"http://127.0.0.1:{p_bill}/refunds/cust_bypass",
            headers={"X-Service-Token": svc_tok},
        )
        assert ref_ok_code == 200
        assert ref_ok_body["refunds"] == [["cust_bypass", 1500, 1]]

        # 3. API server configured with LOOPGUARD_BILLING_SERVICE_URL without valid LOOPGUARD_BILLING_SERVICE_TOKEN fails readiness (503)
        api_notok_env = {k: v for k, v in base_env.items() if k != "LOOPGUARD_BILLING_SERVICE_TOKEN"}
        api_notok_env.update(
            {
                "LOOPGUARD_RUNTIME_DB": str(rt_db),
                "LOOPGUARD_BILLING_SERVICE_URL": f"http://127.0.0.1:{p_bill}",
                "LOOPGUARD_OPERATOR_TOKENS": '{"alice_admin":"subproc-tok-999-0123456789abcdefghij"}',
                "LOOPGUARD_APPROVAL_HMAC_SECRET": "subproc-hmac-secret-0123456789abcdef",
                "LOOPGUARD_DISABLE_LEGACY_DEMO": "1",
            }
        )
        proc_api_notok = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(p_api_notok)],
            env=api_notok_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        _wait_http_ok(f"http://127.0.0.1:{p_api_notok}/api/v1/health/live", timeout=25.0)
        rdy_code, rdy_body = _http_json("GET", f"http://127.0.0.1:{p_api_notok}/api/v1/health/ready")
        assert rdy_code == 503
        assert rdy_body["ready"] is False
    finally:
        for p in (proc_api_notok, proc_bill):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    p.kill()


def test_graceful_sigterm_shutdown_and_client_disconnect_preservation(tmp_path: Path) -> None:
    """P1-02/P1-03: Client disconnect preserves completed task state for replay and SIGTERM flushes WAL cleanly before restart."""
    bill_db = tmp_path / "sig_bill.db"
    rt_db = tmp_path / "sig_rt.db"
    p_bill = _free_port()
    p_api1 = _free_port()
    p_api2 = _free_port()
    svc_tok = "sigterm-billing-svc-tok-0123456789ab"

    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = os.getcwd()
    bill_env = {**base_env, "LOOPGUARD_BILLING_DB": str(bill_db), "LOOPGUARD_BILLING_SERVICE_TOKEN": svc_tok}
    api_env = {
        **base_env,
        "LOOPGUARD_RUNTIME_DB": str(rt_db),
        "LOOPGUARD_BILLING_SERVICE_URL": f"http://127.0.0.1:{p_bill}",
        "LOOPGUARD_BILLING_SERVICE_TOKEN": svc_tok,
        "LOOPGUARD_OPERATOR_TOKENS": '{"alice_admin":"sigterm-op-tok-0123456789abcdefghijk"}',
        "LOOPGUARD_APPROVAL_HMAC_SECRET": "sigterm-hmac-secret-0123456789abcdef",
        "LOOPGUARD_DISABLE_LEGACY_DEMO": "1",
        "LOOPGUARD_STRICT_STARTUP": "1",
    }
    headers = {"X-Operator-Id": "alice_admin", "X-Operator-Token": "sigterm-op-tok-0123456789abcdefghijk"}
    proc_bill = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "examples.billing_http_service:app", "--host", "127.0.0.1", "--port", str(p_bill)],
        env=bill_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc_api1: subprocess.Popen[bytes] | None = None
    proc_api2: subprocess.Popen[bytes] | None = None
    try:
        _wait_http_ok(f"http://127.0.0.1:{p_bill}/health")
        proc_api1 = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(p_api1)],
            env=api_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        _wait_http_ok(f"http://127.0.0.1:{p_api1}/api/v1/health/ready", timeout=25.0)

        # Simulate premature client HTTP socket close immediately after sending execute request
        body_bytes = json.dumps(
            {
                "task_id": "disconnect_refund_1",
                "task": "Refund cust_disc",
                "mode": "destructive_refund",
                "account_id": "cust_disc",
                "amount_cents": 3700,
                "max_budget": 4,
            }
        ).encode("utf-8")
        with socket.create_connection(("127.0.0.1", p_api1), timeout=5.0) as sock:
            http_req = (
                f"POST /api/v1/tasks/execute HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{p_api1}\r\n"
                f"Content-Type: application/json\r\n"
                f"X-Operator-Id: alice_admin\r\n"
                f"X-Operator-Token: sigterm-op-tok-0123456789abcdefghijk\r\n"
                f"Content-Length: {len(body_bytes)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("utf-8") + body_bytes
            sock.sendall(http_req)
        # Wait briefly for server handler to finish saving session + registry despite client closing socket early
        deadline = time.time() + 10.0
        replay_body: dict[str, Any] = {}
        while time.time() < deadline:
            st_code, st_body = _http_json("GET", f"http://127.0.0.1:{p_api1}/api/v1/tasks/disconnect_refund_1/status", headers=headers)
            if st_code == 200 and st_body.get("pending_session"):
                break
            time.sleep(0.15)
        rep_code, replay_body = _http_json(
            "POST",
            f"http://127.0.0.1:{p_api1}/api/v1/tasks/execute",
            payload={
                "task_id": "disconnect_refund_1",
                "task": "Refund cust_disc",
                "mode": "destructive_refund",
                "account_id": "cust_disc",
                "amount_cents": 3700,
                "max_budget": 4,
            },
            headers=headers,
        )
        assert rep_code == 200
        assert replay_body.get("idempotent_replay") is True
        assert replay_body["approval_status"] == "PENDING_APPROVAL"

        # Graceful shutdown via terminate() triggers lifespan WAL flush before exit
        proc_api1.terminate()
        rc = proc_api1.wait(timeout=15.0)
        proc_api1 = None
        assert rc is not None

        # Restart fresh API server and resume cleanly with 1 billing commit
        proc_api2 = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(p_api2)],
            env=api_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        _wait_http_ok(f"http://127.0.0.1:{p_api2}/api/v1/health/ready", timeout=25.0)
        res_code, res_body = _http_json(
            "POST",
            f"http://127.0.0.1:{p_api2}/api/v1/approvals/disconnect_refund_1/resume",
            payload={"approved": True, "mode": "destructive_refund", "account_id": "cust_disc", "amount_cents": 3700},
            headers=headers,
        )
        assert res_code == 200
        assert res_body["completed"] is True
        assert res_body["approval_status"] == "APPROVED"
        with sqlite3.connect(bill_db) as conn:
            assert conn.execute("SELECT resource_id, amount_cents, fencing_generation FROM refunds").fetchall() == [
                ("cust_disc", 3700, 1)
            ]
    finally:
        for p in (proc_api2, proc_api1, proc_bill):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    p.kill()


def test_api_loopback_binding_and_reverse_proxy_forwarding(tmp_path: Path) -> None:
    """LG-34: Compose binds API/dashboard strictly to 127.0.0.1 while a TLS reverse proxy forwards authenticated traffic."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    compose_raw = Path("docker-compose.yml").read_text(encoding="utf-8")
    assert '127.0.0.1:8000:8000' in compose_raw
    assert 'ports:\n      - "8000:8000"' not in compose_raw
    assert '127.0.0.1:8501:8501' in compose_raw
    assert '8001:8001' not in compose_raw

    bill_db = tmp_path / "lg34_bill.db"
    rt_db = tmp_path / "lg34_rt.db"
    p_bill = _free_port()
    p_api = _free_port()
    p_proxy = _free_port()

    svc_tok = "lg34-billing-svc-token-0123456789abcd"
    op_tok = "lg34-operator-token-0123456789abcdefg"
    hmac_sec = "lg34-approval-hmac-sec-0123456789abcd"

    base_env = {**os.environ, "PYTHONPATH": os.getcwd()}
    bill_env = {**base_env, "LOOPGUARD_BILLING_DB": str(bill_db), "LOOPGUARD_BILLING_SERVICE_TOKEN": svc_tok}
    api_env = {
        **base_env,
        "LOOPGUARD_RUNTIME_DB": str(rt_db),
        "LOOPGUARD_BILLING_SERVICE_URL": f"http://127.0.0.1:{p_bill}",
        "LOOPGUARD_BILLING_SERVICE_TOKEN": svc_tok,
        "LOOPGUARD_OPERATOR_TOKENS": json.dumps({"alice_admin": op_tok}),
        "LOOPGUARD_APPROVAL_HMAC_SECRET": hmac_sec,
        "LOOPGUARD_DISABLE_LEGACY_DEMO": "1",
        "LOOPGUARD_STRICT_STARTUP": "1",
    }

    proc_bill = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "examples.billing_http_service:app", "--host", "127.0.0.1", "--port", str(p_bill)],
        env=bill_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc_api: subprocess.Popen[bytes] | None = None
    proxy_srv: ThreadingHTTPServer | None = None
    try:
        _wait_http_ok(f"http://127.0.0.1:{p_bill}/health")
        proc_api = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(p_api)],
            env=api_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        _wait_http_ok(f"http://127.0.0.1:{p_api}/api/v1/health/ready", timeout=25.0)

        # Verify non-loopback local IP (if distinct from 127.0.0.1) refuses direct access to loopback-bound API & billing
        non_loopback_ips: set[str] = set()
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                ip = str(info[4][0])
                if not ip.startswith("127."):
                    non_loopback_ips.add(ip)
        except OSError:
            pass
        for ext_ip in non_loopback_ips:
            for target_port in (p_api, p_bill):
                try:
                    with socket.create_connection((ext_ip, target_port), timeout=1.0):
                        raise AssertionError(f"Expected connection refusal on non-loopback {ext_ip}:{target_port}")
                except OSError:
                    pass

        class _TLSProxySimulator(BaseHTTPRequestHandler):
            def _forward(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = self.rfile.read(length) if length > 0 else None
                fwd_headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in {"host", "content-length", "connection"}
                }
                fwd_headers["X-Forwarded-Proto"] = "https"
                fwd_headers["X-Forwarded-For"] = "203.0.113.10"
                req = urllib.request.Request(
                    f"http://127.0.0.1:{p_api}{self.path}",
                    data=body,
                    headers=fwd_headers,
                    method=self.command,
                )
                try:
                    with urllib.request.urlopen(req, timeout=5.0) as resp:
                        raw = resp.read()
                        self.send_response(resp.status)
                        self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                        self.end_headers()
                        self.wfile.write(raw)
                except urllib.error.HTTPError as exc:
                    raw = exc.read()
                    self.send_response(exc.code)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                self._forward()

            def do_POST(self) -> None:  # noqa: N802
                self._forward()

            def log_message(self, format: str, *args: Any) -> None:
                return

        proxy_srv = ThreadingHTTPServer(("127.0.0.1", p_proxy), _TLSProxySimulator)
        threading.Thread(target=proxy_srv.serve_forever, daemon=True).start()

        # 1. Proxied readiness probe returns 200 without leaking secrets
        rdy_code, rdy_body = _http_json("GET", f"http://127.0.0.1:{p_proxy}/api/v1/health/ready")
        assert rdy_code == 200
        assert rdy_body["ready"] is True

        # 2. Unauthenticated proxied /api/v1/* request fails closed (401)
        unauth_code, _ = _http_json(
            "POST",
            f"http://127.0.0.1:{p_proxy}/api/v1/tasks/execute",
            payload={"task_id": "px_unauth", "task": "Fetch", "mode": "stuck_loop"},
        )
        assert unauth_code == 401

        # 3. Legacy /scenarios through proxy stays 403
        leg_code, _ = _http_json("GET", f"http://127.0.0.1:{p_proxy}/scenarios")
        assert leg_code == 403

        # 4. Authenticated proxied request succeeds
        ok_code, ok_body = _http_json(
            "POST",
            f"http://127.0.0.1:{p_proxy}/api/v1/tasks/execute",
            payload={
                "task_id": "px_ok_1",
                "task": "Fetch cust_alpha invoices",
                "mode": "stuck_loop",
                "account_id": "cust_alpha",
                "max_budget": 6,
            },
            headers={"X-Operator-Id": "alice_admin", "X-Operator-Token": op_tok},
        )
        assert ok_code == 200
        assert ok_body["completed"] is True
        assert svc_tok not in json.dumps(ok_body) and op_tok not in json.dumps(ok_body) and hmac_sec not in json.dumps(ok_body)
    finally:
        if proxy_srv is not None:
            proxy_srv.shutdown()
            proxy_srv.server_close()
        for p in (proc_api, proc_bill):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    p.kill()
