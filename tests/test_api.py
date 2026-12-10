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
