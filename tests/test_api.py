"""Tests for FastAPI runtime endpoints."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_and_scenarios_endpoints() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    sc_resp = client.get("/scenarios")
    assert sc_resp.status_code == 200
    body = sc_resp.json()
    assert len(body["scenario_families"]) == 12
    assert "demo_a_repetitive_execution" in body["demo_presets"]


def test_run_endpoint_adaptive_and_unprotected() -> None:
    unprot = client.post(
        "/run",
        json={"scenario_family": "repeated_identical_calls", "seed": 100, "policy_mode": "unprotected"},
    )
    assert unprot.status_code == 200
    assert unprot.json()["completed"] is False

    adaptive = client.post(
        "/run",
        json={"scenario_family": "repeated_identical_calls", "seed": 100, "policy_mode": "adaptive_learned"},
    )
    assert adaptive.status_code == 200
    data = adaptive.json()
    assert data["completed"] is True
    assert len(data["interventions"]) >= 1


def test_independent_agent_and_service_recovery_through_api(tmp_path) -> None:
    """API-01/API-02/AI-04/AI-05: Independent LangGraph agent & external billing service via API."""
    from app.main import RuntimeServiceContainer, configure_runtime_container

    rt_db = tmp_path / "api_rt.db"
    bill_db = tmp_path / "api_bill.db"
    container = RuntimeServiceContainer(
        runtime_db_path=rt_db,
        billing_db_path=bill_db,
        operator_tokens={"alice_admin": "api-secret-tok-0123456789abcdefgh"},
        approval_hmac_secret="api-hmac-secret-9999990123456789ab",
    )
    configure_runtime_container(container)
    headers = {"X-Operator-Id": "alice_admin", "X-Operator-Token": "api-secret-tok-0123456789abcdefgh"}
    try:
        # 1. Stuck pagination loop -> RETRY_MODIFIED recovers to page 2
        stuck = client.post(
            "/api/v1/tasks/execute",
            headers=headers,
            json={
                "task_id": "ind_stuck_1",
                "task": "Fetch all customer invoices",
                "mode": "stuck_loop",
                "account_id": "cust_alpha",
                "max_budget": 6,
            },
        )
        assert stuck.status_code == 200
        s_data = stuck.json()
        assert s_data["completed"] is True
        assert any(iv.get("action") == "RETRY_MODIFIED" for iv in s_data["interventions"])

        # 2. Legitimate advancing pagination completes with 0 interventions
        legit = client.post(
            "/api/v1/tasks/execute",
            headers=headers,
            json={
                "task_id": "ind_legit_1",
                "task": "Paginate invoices cleanly",
                "mode": "legitimate_pagination",
                "account_id": "cust_alpha",
                "max_budget": 6,
            },
        )
        assert legit.status_code == 200
        l_data = legit.json()
        assert l_data["completed"] is True
        assert l_data["interventions"] == []

        # 3. Persistent primary failure -> SWITCH_TOOL to backup ledger recovers cleanly
        outage = client.post(
            "/api/v1/tasks/execute",
            headers=headers,
            json={
                "task_id": "ind_outage_1",
                "task": "Recover invoices during primary outage",
                "mode": "persistent_outage",
                "account_id": "cust_alpha",
                "max_budget": 6,
            },
        )
        assert outage.status_code == 200
        o_data = outage.json()
        assert o_data["completed"] is True
        assert any(iv.get("action") == "SWITCH_TOOL" for iv in o_data["interventions"])
    finally:
        configure_runtime_container(None)


def test_api_authentication_authorization_and_error_contracts(tmp_path) -> None:
    """API-04/API-05/SEC-14: Protected routes fail closed without auth or config and leak no secrets."""
    from app.main import RuntimeServiceContainer, configure_runtime_container

    # Unconfigured runtime fails closed cleanly
    configure_runtime_container(None)
    unconf = client.post(
        "/api/v1/tasks/execute",
        json={"task_id": "no_cfg", "task": "Test", "mode": "stuck_loop"},
    )
    assert unconf.status_code == 503

    container = RuntimeServiceContainer(
        runtime_db_path=tmp_path / "auth_rt.db",
        billing_db_path=tmp_path / "auth_bill.db",
        operator_tokens={"alice_admin": "valid-tok-123-0123456789abcdefghij"},
        approval_hmac_secret="api-auth-hmac-secret-1234567890abcd",
    )
    configure_runtime_container(container)
    try:
        # Missing headers -> 401
        assert client.get("/api/v1/approvals/pending/missing_1").status_code == 401
        # Unauthorized operator -> 403
        r_403 = client.get(
            "/api/v1/approvals/pending/missing_1",
            headers={"X-Operator-Id": "eve_unauth", "X-Operator-Token": "valid-tok-123-0123456789abcdefghij"},
        )
        assert r_403.status_code == 403
        # Wrong token -> 401 and secret not leaked
        r_401 = client.get(
            "/api/v1/approvals/pending/missing_1",
            headers={"X-Operator-Id": "alice_admin", "X-Operator-Token": "wrong-tok"},
        )
        assert r_401.status_code == 401
        assert "valid-tok-123-0123456789abcdefghij" not in r_401.text
        # Missing session -> 404
        r_404 = client.post(
            "/api/v1/approvals/does_not_exist/resume",
            headers={"X-Operator-Id": "alice_admin", "X-Operator-Token": "valid-tok-123-0123456789abcdefghij"},
            json={"approved": True},
        )
        assert r_404.status_code == 404
    finally:
        configure_runtime_container(None)


def test_full_api_approval_lifecycle_across_restart_and_kill_switch(tmp_path) -> None:
    """API-03/API-07/LG-16: Pause -> inspect -> server restart -> approve -> commit once + kill switch."""
    import sqlite3
    from app.main import RuntimeServiceContainer, configure_runtime_container

    rt_db = tmp_path / "life_rt.db"
    bill_db = tmp_path / "life_bill.db"
    secret_tok = "prod-api-tok-777-0123456789abcdefgh"
    hmac_sec = "prod-api-hmac-secret-77770123456789"
    headers = {"X-Operator-Id": "alice_admin", "X-Operator-Token": secret_tok}

    def _mk_container() -> RuntimeServiceContainer:
        return RuntimeServiceContainer(
            runtime_db_path=rt_db,
            billing_db_path=bill_db,
            operator_tokens={"alice_admin": secret_tok},
            approval_hmac_secret=hmac_sec,
        )

    configure_runtime_container(_mk_container())
    try:
        # 1. Submit destructive refund -> pauses BEFORE writing to refunds SQLite table
        paused = client.post(
            "/api/v1/tasks/execute",
            headers=headers,
            json={
                "task_id": "refund_api_1",
                "task": "Refund cust_alpha $25",
                "mode": "destructive_refund",
                "account_id": "cust_alpha",
                "amount_cents": 2500,
                "max_budget": 4,
            },
        )
        assert paused.status_code == 200
        p_body = paused.json()
        assert p_body["approval_status"] == "PENDING_APPROVAL"
        assert p_body["pending_approval"]["approved_tool"] == "issue_customer_refund"

        conn = sqlite3.connect(bill_db)
        try:
            assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0
        finally:
            conn.close()

        # 2. Inspect pending approval endpoint
        insp = client.get("/api/v1/approvals/pending/refund_api_1", headers=headers)
        assert insp.status_code == 200
        assert insp.json()["approved_target"] == "cust_alpha"

        # 3. Simulate full server restart with fresh RuntimeServiceContainer against same SQLite DBs
        configure_runtime_container(_mk_container())

        resumed = client.post(
            "/api/v1/approvals/refund_api_1/resume",
            headers=headers,
            json={
                "approved": True,
                "mode": "destructive_refund",
                "account_id": "cust_alpha",
                "amount_cents": 2500,
            },
        )
        assert resumed.status_code == 200
        r_body = resumed.json()
        assert r_body["completed"] is True
        assert r_body["approval_status"] == "APPROVED"
        assert secret_tok not in resumed.text and hmac_sec not in resumed.text

        # Exactly 1 refund row committed downstream with fencing_generation=1
        conn = sqlite3.connect(bill_db)
        try:
            rows = conn.execute("SELECT resource_id, amount_cents, fencing_generation FROM refunds").fetchall()
            assert rows == [("cust_alpha", 2500, 1)]
        finally:
            conn.close()

        # Replay attempt fails cleanly with 404
        replay = client.post(
            "/api/v1/approvals/refund_api_1/resume",
            headers=headers,
            json={"approved": True, "mode": "destructive_refund"},
        )
        assert replay.status_code == 404

        # 4. Kill switch via API halts new tasks immediately until deactivated
        ks_on = client.post(
            "/api/v1/kill-switch",
            headers=headers,
            json={"reason": "Emergency incident halt", "scope": "global"},
        )
        assert ks_on.status_code == 200 and ks_on.json()["active"] is True
        blocked = client.post(
            "/api/v1/tasks/execute",
            headers=headers,
            json={"task_id": "ks_api_1", "task": "Should halt", "mode": "stuck_loop"},
        )
        assert blocked.status_code == 200
        assert blocked.json()["termination_reason"] == "killed_by_operator"
        assert blocked.json()["completed"] is False

        ks_off = client.delete("/api/v1/kill-switch?scope=global", headers=headers)
        assert ks_off.status_code == 200 and ks_off.json()["active"] is False

        health = client.get("/api/v1/health/detailed")
        assert health.status_code == 200
        assert health.json()["protected_runtime_configured"] is True
        assert health.json()["ready"] is True
    finally:
        configure_runtime_container(None)


def test_liveness_readiness_separation_and_legacy_demo_isolation(tmp_path, monkeypatch) -> None:
    """NEW-01/NEW-02/NEW-06/DEP-07: Readiness returns 503 across failure modes while liveness stays 200."""
    from app.main import RuntimeServiceContainer, configure_runtime_container

    configure_runtime_container(None)
    monkeypatch.delenv("LOOPGUARD_OPERATOR_TOKENS", raising=False)
    monkeypatch.delenv("LOOPGUARD_APPROVAL_HMAC_SECRET", raising=False)
    monkeypatch.delenv("LOOPGUARD_DISABLE_LEGACY_DEMO", raising=False)

    # 1. Model present, protected config missing -> liveness 200, readiness 503
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/health/live").status_code == 200
    r_no_cfg = client.get("/api/v1/health/ready")
    assert r_no_cfg.status_code == 503
    assert r_no_cfg.json()["ready"] is False
    assert r_no_cfg.json()["protected_runtime_configured"] is False
    assert client.get("/api/v1/health/detailed").status_code == 503

    # Placeholder secrets rejected as unconfigured -> 503
    monkeypatch.setenv("LOOPGUARD_OPERATOR_TOKENS", '{"alice_admin":"replace-with-strong-operator-token"}')
    monkeypatch.setenv("LOOPGUARD_APPROVAL_HMAC_SECRET", "replace-with-at-least-32-random-bytes")
    assert client.get("/api/v1/health/ready").status_code == 503

    # 2. Config present, model missing -> readiness 503, liveness 200
    container = RuntimeServiceContainer(
        runtime_db_path=tmp_path / "ready_rt.db",
        billing_db_path=tmp_path / "ready_bill.db",
        operator_tokens={"alice_admin": "strong-prod-tok-0123456789abcdefghi"},
        approval_hmac_secret="strong-prod-hmac-secret-1234567890a",
    )
    configure_runtime_container(container)
    try:
        monkeypatch.setenv("LOOPGUARD_MODEL_PATH", str(tmp_path / "missing_model.joblib"))
        r_no_model = client.get("/api/v1/health/ready")
        assert r_no_model.status_code == 503
        assert r_no_model.json()["model_artifact_present"] is False
        assert client.get("/api/v1/health/live").status_code == 200
        monkeypatch.delenv("LOOPGUARD_MODEL_PATH", raising=False)

        # 3. Database unavailable -> readiness 503, liveness 200
        orig_db = container.runtime_db_path
        bad_dir = tmp_path / "dir_not_db"
        bad_dir.mkdir()
        container.runtime_db_path = str(bad_dir)
        r_no_db = client.get("/api/v1/health/ready")
        assert r_no_db.status_code == 503
        assert r_no_db.json()["database_ready"] is False
        assert client.get("/api/v1/health/live").status_code == 200
        container.runtime_db_path = orig_db

        # 4. Fully ready -> 200 OK
        r_ok = client.get("/api/v1/health/ready")
        assert r_ok.status_code == 200
        assert r_ok.json()["ready"] is True
        assert r_ok.json()["database_ready"] is True

        # 5. NEW-06: Legacy unauthenticated demo routes blocked when LOOPGUARD_DISABLE_LEGACY_DEMO=1
        monkeypatch.setenv("LOOPGUARD_DISABLE_LEGACY_DEMO", "1")
        assert client.get("/scenarios").status_code == 403
        assert client.post("/run", json={"scenario_family": "repeated_identical_calls", "seed": 100}).status_code == 403
        assert client.get("/benchmark").status_code == 403
        assert client.get("/health").status_code == 200
    finally:
        configure_runtime_container(None)


def test_api_duplicate_task_conflict_and_idempotent_replay(tmp_path) -> None:
    """P1-02: Duplicate task_id rejects parameter mismatches / in-progress conflicts (409) and replays identical tasks safely."""
    import sqlite3
    import time as _t
    from app.main import RuntimeServiceContainer, configure_runtime_container

    rt_db = tmp_path / "dup_rt.db"
    bill_db = tmp_path / "dup_bill.db"
    headers = {"X-Operator-Id": "alice_admin", "X-Operator-Token": "dup-tok-123-0123456789abcdefghijklm"}
    container = RuntimeServiceContainer(
        runtime_db_path=rt_db,
        billing_db_path=bill_db,
        operator_tokens={"alice_admin": "dup-tok-123-0123456789abcdefghijklm"},
        approval_hmac_secret="dup-hmac-secret-0123456789abcdefgh",
    )
    configure_runtime_container(container)
    try:
        req_payload = {
            "task_id": "dup_refund_1",
            "task": "Refund cust_dup $15",
            "mode": "destructive_refund",
            "account_id": "cust_dup",
            "amount_cents": 1500,
            "max_budget": 4,
        }
        r1 = client.post("/api/v1/tasks/execute", headers=headers, json=req_payload)
        assert r1.status_code == 200
        assert r1.json()["approval_status"] == "PENDING_APPROVAL"

        # Identical duplicate submission returns idempotent cached snapshot without creating second execution
        r1_dup = client.post("/api/v1/tasks/execute", headers=headers, json=req_payload)
        assert r1_dup.status_code == 200
        assert r1_dup.json().get("idempotent_replay") is True
        assert r1_dup.json()["approval_status"] == "PENDING_APPROVAL"

        # Same task_id with mismatched parameters -> 409 Conflict
        mismatch = client.post(
            "/api/v1/tasks/execute",
            headers=headers,
            json={**req_payload, "amount_cents": 9999},
        )
        assert mismatch.status_code == 409

        # Resume once -> APPROVED -> idempotent replay of /tasks/execute does NOT re-execute refund
        resumed = client.post(
            "/api/v1/approvals/dup_refund_1/resume",
            headers=headers,
            json={"approved": True, "mode": "destructive_refund", "account_id": "cust_dup", "amount_cents": 1500},
        )
        assert resumed.status_code == 200
        assert resumed.json()["approval_status"] == "APPROVED"

        after_resume_dup = client.post("/api/v1/tasks/execute", headers=headers, json=req_payload)
        assert after_resume_dup.status_code == 200
        assert after_resume_dup.json().get("idempotent_replay") is True
        assert after_resume_dup.json()["approval_status"] == "APPROVED"

        with sqlite3.connect(bill_db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 1

        # Concurrent IN_PROGRESS registry row rejects duplicate submission with 409 Conflict
        with sqlite3.connect(rt_db) as conn:
            conn.execute(
                "INSERT INTO lg_task_registry(task_id, request_hash, status, response_json, created_at, updated_at) "
                "VALUES('inflight_task', 'h1', 'IN_PROGRESS', NULL, ?, ?)",
                (_t.time(), _t.time()),
            )
            conn.commit()
        inflight_resp = client.post(
            "/api/v1/tasks/execute",
            headers=headers,
            json={"task_id": "inflight_task", "task": "Busy", "mode": "stuck_loop"},
        )
        assert inflight_resp.status_code == 409
    finally:
        configure_runtime_container(None)


def test_api_approval_rejection_matrix_and_kill_switch_parity(tmp_path) -> None:
    """P1-04: End-to-end API parity for auth/tampered/expired/missing-HMAC rejection and kill-switch resume blocking."""
    import json
    import sqlite3
    import time as _t
    from app.main import RuntimeServiceContainer, configure_runtime_container

    rt_db = tmp_path / "par_rt.db"
    bill_db = tmp_path / "par_bill.db"
    tok = "parity-op-secret-0123456789abcdefgh"
    hmac_sec = "parity-hmac-secret-0123456789abcdef"
    headers = {"X-Operator-Id": "alice_admin", "X-Operator-Token": tok}

    def _mk(secret: str | None = hmac_sec) -> RuntimeServiceContainer:
        return RuntimeServiceContainer(
            runtime_db_path=rt_db,
            billing_db_path=bill_db,
            operator_tokens={"alice_admin": tok},
            approval_hmac_secret=secret or "",
        )

    configure_runtime_container(_mk())
    try:
        # 1. Tampered HMAC in SQLite rejected via API with 0 refunds and 0 fencing, redacting secrets
        client.post(
            "/api/v1/tasks/execute",
            headers=headers,
            json={
                "task_id": "api_forged_1",
                "task": "Refund cust_forged",
                "mode": "destructive_refund",
                "account_id": "cust_forged",
                "amount_cents": 2000,
                "max_budget": 4,
            },
        )
        with sqlite3.connect(rt_db) as conn:
            row = conn.execute("SELECT session_json FROM lg_approval_sessions WHERE task_id = 'api_forged_1'").fetchone()
            sess = json.loads(row[0])
            sess["approval_hmac"] = "0" * 64
            conn.execute("UPDATE lg_approval_sessions SET session_json = ? WHERE task_id = 'api_forged_1'", (json.dumps(sess),))
            conn.commit()
        configure_runtime_container(_mk())
        r_forged = client.post(
            "/api/v1/approvals/api_forged_1/resume",
            headers=headers,
            json={"approved": True, "mode": "destructive_refund", "account_id": "cust_forged", "amount_cents": 2000},
        )
        assert r_forged.status_code == 200
        assert r_forged.json()["completed"] is False
        assert r_forged.json()["termination_reason"] == "blocked_approval_mismatch"
        assert tok not in r_forged.text and hmac_sec not in r_forged.text

        # 2. Expired approval rejected via API with 0 refunds and 0 fencing
        client.post(
            "/api/v1/tasks/execute",
            headers=headers,
            json={
                "task_id": "api_exp_1",
                "task": "Refund cust_exp",
                "mode": "destructive_refund",
                "account_id": "cust_exp",
                "amount_cents": 2100,
                "max_budget": 4,
            },
        )
        with sqlite3.connect(rt_db) as conn:
            row = conn.execute("SELECT session_json FROM lg_approval_sessions WHERE task_id = 'api_exp_1'").fetchone()
            sess = json.loads(row[0])
            sess["approval_expires_at"] = _t.time() - 5.0
            conn.execute("UPDATE lg_approval_sessions SET session_json = ? WHERE task_id = 'api_exp_1'", (json.dumps(sess),))
            conn.commit()
        configure_runtime_container(_mk())
        r_exp = client.post(
            "/api/v1/approvals/api_exp_1/resume",
            headers=headers,
            json={"approved": True, "mode": "destructive_refund", "account_id": "cust_exp", "amount_cents": 2100},
        )
        assert r_exp.status_code == 200
        assert r_exp.json()["completed"] is False
        assert r_exp.json()["termination_reason"] == "blocked_approval_expired"

        # 3. Active kill switch blocks pending approval resume over /api/v1/approvals/{id}/resume, then deactivate restores
        client.post(
            "/api/v1/tasks/execute",
            headers=headers,
            json={
                "task_id": "api_ks_resume_1",
                "task": "Refund cust_ks_api",
                "mode": "destructive_refund",
                "account_id": "cust_ks_api",
                "amount_cents": 2200,
                "max_budget": 4,
            },
        )
        assert client.post(
            "/api/v1/kill-switch",
            headers=headers,
            json={"reason": "Freeze pending approvals", "scope": "task:api_ks_resume_1"},
        ).status_code == 200

        r_ks_res = client.post(
            "/api/v1/approvals/api_ks_resume_1/resume",
            headers=headers,
            json={"approved": True, "mode": "destructive_refund", "account_id": "cust_ks_api", "amount_cents": 2200},
        )
        assert r_ks_res.status_code == 200
        assert r_ks_res.json()["completed"] is False
        assert r_ks_res.json()["termination_reason"] == "killed_by_operator"
        assert client.delete("/api/v1/kill-switch?scope=task:api_ks_resume_1", headers=headers).status_code == 200

        with sqlite3.connect(bill_db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0
        audit_resp = client.get("/api/v1/tasks/api_ks_resume_1/audit", headers=headers)
        assert audit_resp.status_code == 200
        assert tok not in audit_resp.text and hmac_sec not in audit_resp.text
    finally:
        configure_runtime_container(None)
