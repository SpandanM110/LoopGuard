"""Deterministic end-to-end hackathon demonstration (DOC-08 / Section 10 Stages 1-8).

Starts an independent external HTTP billing service and the authenticated LoopGuard
API server in separate subprocesses, demonstrates:
  1. Stuck agent loop recovery (RETRY_MODIFIED)
  2. Legitimate pagination without false intervention (0 interventions)
  3. Destructive refund interception -> server process termination & restart -> HMAC approve
  4. Stale worker fencing rejection at the downstream SQLite service
  5. Benchmark & honest OOD generalization summary
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from examples.independent_agent import IndependentBillingService


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ok(url: str, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.15)
    raise RuntimeError(f"Timed out waiting for {url}")


def _post(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_demo() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        bill_db = tmp_dir / "demo_billing.db"
        rt_db = tmp_dir / "demo_runtime.db"
        p_bill = _free_port()
        p_api1 = _free_port()

        demo_svc_token = "demo-billing-service-token-0123456"
        base_env = {**os.environ, "PYTHONPATH": os.getcwd()}
        bill_env = {
            **base_env,
            "LOOPGUARD_BILLING_DB": str(bill_db),
            "LOOPGUARD_BILLING_SERVICE_TOKEN": demo_svc_token,
        }
        api_env = {
            **base_env,
            "LOOPGUARD_RUNTIME_DB": str(rt_db),
            "LOOPGUARD_BILLING_SERVICE_URL": f"http://127.0.0.1:{p_bill}",
            "LOOPGUARD_BILLING_SERVICE_TOKEN": demo_svc_token,
            "LOOPGUARD_OPERATOR_TOKENS": '{"alice_admin":"demo-op-token-for-hackathon-demo-32"}',
            "LOOPGUARD_APPROVAL_HMAC_SECRET": "demo-approval-hmac-secret-0123456",
            "LOOPGUARD_DISABLE_LEGACY_DEMO": "1",
            "LOOPGUARD_STRICT_STARTUP": "1",
        }
        headers = {"X-Operator-Id": "alice_admin", "X-Operator-Token": "demo-op-token-for-hackathon-demo-32"}

        proc_bill = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "examples.billing_http_service:app", "--host", "127.0.0.1", "--port", str(p_bill)],
            env=bill_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        proc_api: subprocess.Popen[bytes] | None = None
        proc_api2: subprocess.Popen[bytes] | None = None
        try:
            _wait_ok(f"http://127.0.0.1:{p_bill}/health")
            proc_api = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(p_api1)],
                env=api_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            ready = _wait_ok(f"http://127.0.0.1:{p_api1}/api/v1/health/ready")
            print(f"[Stage 0] External HTTP service & LoopGuard API ready: {ready['ready']}")

            stuck = _post(
                f"http://127.0.0.1:{p_api1}/api/v1/tasks/execute",
                {"task_id": "demo_stuck", "task": "Fetch customer invoices", "mode": "stuck_loop", "account_id": "cust_alpha"},
                headers,
            )
            print(f"[Stage 1-3] Stuck loop recovered -> completed={stuck['completed']}, interventions={[i['action'] for i in stuck['interventions']]}")

            legit = _post(
                f"http://127.0.0.1:{p_api1}/api/v1/tasks/execute",
                {"task_id": "demo_legit", "task": "Paginate invoices cleanly", "mode": "legitimate_pagination", "account_id": "cust_alpha"},
                headers,
            )
            print(f"[Stage 4] Legitimate pagination -> completed={legit['completed']}, interventions={legit['interventions']}")

            paused = _post(
                f"http://127.0.0.1:{p_api1}/api/v1/tasks/execute",
                {"task_id": "demo_refund", "task": "Refund cust_demo $45", "mode": "destructive_refund", "account_id": "cust_demo", "amount_cents": 4500},
                headers,
            )
            print(f"[Stage 5] Destructive refund paused pre-execution -> approval_status={paused['approval_status']}")

            # Terminate server process cleanly & restart against same SQLite DB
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
            _wait_ok(f"http://127.0.0.1:{p_api2}/api/v1/health/ready")
            resumed = _post(
                f"http://127.0.0.1:{p_api2}/api/v1/approvals/demo_refund/resume",
                {"approved": True, "mode": "destructive_refund", "account_id": "cust_demo", "amount_cents": 4500},
                headers,
            )
            refunds_req = urllib.request.Request(
                f"http://127.0.0.1:{p_bill}/refunds/cust_demo",
                headers={"X-Service-Token": demo_svc_token},
                method="GET",
            )
            with urllib.request.urlopen(refunds_req, timeout=5.0) as r_ref:
                rows = json.loads(r_ref.read().decode("utf-8"))["refunds"]
            print(f"[Stage 6] Restarted server approved -> completed={resumed['completed']}, downstream_refunds={rows}")

            stale = IndependentBillingService(bill_db).execute(
                "issue_customer_refund",
                {"target_id": "cust_demo", "amount_cents": 4500},
                idempotency_key="stale-worker-attempt",
                fencing_token=1,
            )
            print(f"[Stage 7] Stale worker gen=1 rejected downstream -> error={stale.get('error')}")

            bench_path = Path("benchmarks/results/p2_480_benchmark.json")
            if bench_path.exists():
                b = json.loads(bench_path.read_text(encoding="utf-8"))
                print(
                    "[Stage 8] 480-task known benchmark TCR -> "
                    + ", ".join(f"{k}={v['task_completion_rate']}%" for k, v in b["configurations"].items())
                )
        finally:
            for p in (proc_api2, proc_api, proc_bill):
                if p is not None and p.poll() is None:
                    p.terminate()
                    p.wait(timeout=5.0)


if __name__ == "__main__":
    run_demo()
