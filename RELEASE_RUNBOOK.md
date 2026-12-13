# LoopGuard — Clean-Checkout Release Runbook (`LG-30`)

This runbook documents the repeatable clean-checkout verification, Docker Compose deployment, and demonstration procedure for **Python 3.12**.

- **CI vs. Host Evidence Distinction:** GitHub Actions (`.github/workflows/ci.yml`) runs `pip check`, `ruff check .`, `pip-audit -r requirements-lock.txt`, `pytest -v`, Compose syntax checks (`docker compose config --no-interpolate --quiet`), and `docker compose build`. Live container runtime checks, host port probing, restart/recreation volume persistence, and interactive demos are host-executed steps (see [`DEPLOYMENT_VALIDATION.md`](DEPLOYMENT_VALIDATION.md)).

---

## 1. Environment Versions

- **Python:** `3.12` (validated locally on `3.12.10`, Docker `python:3.12-slim`, and GitHub Actions `3.12.16`)
- **Pinned Lockfile:** [`requirements-lock.txt`](requirements-lock.txt)
- **Pinned CI Tooling:** [`requirements-ci.txt`](requirements-ci.txt) (`ruff==0.17.7`, `pip-audit==2.10.1`)
- **Host Container Engine (documented host validation):** Docker Desktop `29.10.1` (`Compose v5.8.1`)

---

## 2. Clean-Checkout Verification (Steps 1–3)

```powershell
# Clean clone & virtual environment (Python 3.12)
git clone https://github.com/SpandanM110/LoopGuard.git
cd LoopGuard
py -3.12 -m venv .venv   # or: python -m venv .venv
.venv\Scripts\Activate.ps1

# 1. Install locked dependencies & pinned audit/lint tools
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
pip install -r requirements-ci.txt
pip install -e . --no-deps

# 2-3. Dependency integrity, lint, security audit & full pytest suite
pip check
ruff check .
pip-audit -r requirements-lock.txt
pytest -v
```

---

## 3. Production Secret Configuration & Compose Validation (Steps 4–7)

Create a local gitignored `.env` starting from [`.env.production.example`](.env.production.example) (never use `.env.example` directly in production, and never commit `.env` or print credentials into logs):

```powershell
Copy-Item .env.production.example .env

# Generate strong random credentials (>= 32 non-placeholder bytes each) and paste into .env:
python -c "import secrets; print('HMAC=', secrets.token_hex(32)); print('OP=', secrets.token_hex(32)); print('SVC=', secrets.token_hex(32))"

# 4. Validate Compose configs (safe without leaking interpolated secrets)
docker compose config --no-interpolate --quiet
docker compose -f docker-compose.yml -f docker-compose.dev.yml config --no-interpolate --quiet
docker compose -f docker-compose.yml -f docker-compose.prod.yml config --no-interpolate --quiet

# 5-6. Clean Docker build & startup
docker compose build --no-cache
docker compose up -d --build --wait
# For headless API + billing without unauthenticated dashboard UI:
# docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build --wait

# 7. Check container health and service isolation
docker compose ps
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/v1/health/ready
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8501/_stcore/health
```

Expected topology invariants:
- `billing` is healthy on internal network only (no host port bound on `127.0.0.1:8001` without `docker-compose.dev.yml`).
- `dashboard` binds strictly to `127.0.0.1:8501:8501` and shares neither `.env` nor SQLite volumes with `api` / `billing`.
- `api` binds strictly to `127.0.0.1:8000:8000` (non-loopback interfaces cannot reach `:8000` directly; deploy behind a TLS-terminating reverse proxy with rate/body limits for remote ingress; see [`SECURITY.md`](SECURITY.md)).

---

## 4. End-to-End Protected Recovery, Approval & Persistence Flow (Steps 8–14)

Use operator headers matching `LOOPGUARD_OPERATOR_TOKENS` (`X-Operator-Id`, `X-Operator-Token`):

```powershell
$headers = @{ "X-Operator-Id" = "alice_admin"; "X-Operator-Token" = "<YOUR_OPERATOR_TOKEN>" }

# 8. Non-destructive stuck-loop recovery workflow (completes via internal billing:8001)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/tasks/execute -Headers $headers -ContentType "application/json" -Body '{"task_id":"runbook_stuck_1","task":"Fetch invoices","mode":"stuck_loop","account_id":"cust_alpha","max_budget":6}'

# 9. Destructive workflow pauses BEFORE downstream mutation (approval_status=PENDING_APPROVAL)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/tasks/execute -Headers $headers -ContentType "application/json" -Body '{"task_id":"runbook_refund_1","task":"Refund cust_rb_1","mode":"destructive_refund","account_id":"cust_rb_1","amount_cents":5500,"max_budget":4}'

# 12. Verify pending approval persists across container restart AND full container recreation
docker compose restart api billing
Invoke-RestMethod -Method Get -Uri http://127.0.0.1:8000/api/v1/approvals/pending/runbook_refund_1 -Headers $headers

docker compose up -d --force-recreate --wait
# 10. Operator approves once
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/approvals/runbook_refund_1/resume -Headers $headers -ContentType "application/json" -Body '{"approved":true,"mode":"destructive_refund","account_id":"cust_rb_1","amount_cents":5500}'

# 11 & 13. Confirm exactly 1 fenced refund row in billing_data volume & persisted audit trail
docker compose exec -T billing python -c "import sqlite3; print(sqlite3.connect('/app/billing_data/billing_http.db').execute('SELECT resource_id, amount_cents, fencing_generation FROM refunds').fetchall())"
Invoke-RestMethod -Method Get -Uri http://127.0.0.1:8000/api/v1/tasks/runbook_refund_1/audit -Headers $headers

# 14. Clean shutdown (add -v only when intentionally wiping stateful demo volumes)
docker compose down
```

---

## 5. Three-Run Repeatability Check (`examples/hackathon_demo.py`)

Before recording the final submission video against the frozen release commit SHA:

```powershell
# Run 3 consecutive passes (isolated temporary SQLite dirs, zero manual DB repair)
for ($i = 1; $i -le 3; $i++) {
    Write-Host "=== Demo Pass $i ==="
    python -m examples.hackathon_demo
    if ($LASTEXITCODE -ne 0) { throw "Demo pass $i failed" }
}
```

Confirm each pass completes **Stages 0–8** (`[Stage 0] External HTTP service & LoopGuard API ready: True` through `[Stage 8] 480-task known benchmark TCR ...`) cleanly with exit code `0`, and inspect captured logs/screenshots to verify no credentials or tokens are shown.
