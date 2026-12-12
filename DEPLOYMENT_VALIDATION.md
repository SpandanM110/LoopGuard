# LoopGuard — Host Docker Compose Deployment Validation Record

**Validation Date:** December 12, 2026 *(host-executed validation on developer Windows machine; separate from GitHub Actions CI)*  
**Re-Verified Code / Image State:** Fresh `--no-cache` container image build (`docker compose build --no-cache`) verified on December 12, 2026 after Phase A security hardening (`127.0.0.1:8501:8501` dashboard loopback binding, `dashboard` isolated from `.env` and `loopguard_data`, `LOOPGUARD_STRICT_STARTUP=1` on both `billing` and `api`, `LOOPGUARD_ALLOW_HOSTED_POLICY=false`).  
**Host Validation Qualification:** These live container runtime, port-isolation, and persistence results were executed on the developer host rather than inside GitHub Actions CI (GitHub Actions independently validates `docker compose config --no-interpolate --quiet` and `docker compose build`).  
**Secret Hygiene:** Local `.env` values, HMAC keys, operator tokens, and `LOOPGUARD_BILLING_SERVICE_TOKEN` values are omitted from this report and excluded from container images via [`.dockerignore`](.dockerignore).

---

## 1. Host Environment & Image Configuration

| Component | Verified Value |
|---|---|
| Operating System / Arch | Windows (`Docker Desktop`, `x86_64`) |
| Docker Engine | `29.10.1` (`build c48360f`) |
| Docker Compose | `v5.8.1` |
| Base Image | `python:3.12-slim` ([`Dockerfile`](Dockerfile)) |
| Dependency Lock | [`requirements-lock.txt`](requirements-lock.txt) (`pip check`: `No broken requirements found.`, `pip-audit`: `No known vulnerabilities found`) |
| Built Images | `loopguard-billing:latest`, `loopguard-api:latest`, `loopguard-dashboard:latest` |
| Build Context Hygiene | [`.dockerignore`](.dockerignore) excludes `.git/`, `.venv/`, `.env`, `.env.*` (retaining `!.env.example`, `!.env.production.example`) and local SQLite files |

---

## 2. Configuration & Lifecycle Commands Executed

| Step | Command | Result |
|---|---|---|
| Production Compose syntax check | `docker compose config --no-interpolate --quiet` | Exit `0`; `.env` loaded on `billing` & `api`, `billing` has zero host ports, `dashboard` bound strictly to `127.0.0.1:8501:8501` |
| Dev override Compose syntax check | `docker compose -f docker-compose.yml -f docker-compose.dev.yml config --no-interpolate --quiet` | Exit `0`; `127.0.0.1:8001:8001` (`host_ip: 127.0.0.1`, `published: "8001"`) present only with dev override |
| Headless production override check | `docker compose -f docker-compose.yml -f docker-compose.prod.yml config --no-interpolate --quiet` | Exit `0`; excludes unauthenticated `dashboard` unless `--profile demo` is enabled |
| Clean no-cache build | `docker compose build --no-cache` | Exit `0`; clean install from `requirements-lock.txt` and `-e . --no-deps` |
| Stack startup | `docker compose up -d --build --wait` | Exit `0`; `billing` (`healthy`), `api` (`healthy`), `dashboard` (`healthy` / `127.0.0.1:8501`) |
| Restart recovery check | `docker compose restart api billing` | Exit `0`; `/api/v1/health/ready` returned `200` and pending approvals persisted |
| Recreation recovery check | `docker compose up -d --force-recreate --wait` | Exit `0`; named volumes preserved across container replacement |

---

## 3. Container Health, Network Binding & Volume Topology

Observed via `docker compose ps` and container runtime inspection after the latest `--no-cache` rebuild:

| Service | Container | Status | Host Binding / Exposure | Secret & Volume Access |
|---|---|---|---|---|
| `billing` | `loopguard-billing-1` | `healthy` | **Internal network only** (`PublishedPort: 0`) | `loopguard_billing_data` → `/app/billing_data`; requires `X-Service-Token` & `LOOPGUARD_STRICT_STARTUP=1` |
| `api` | `loopguard-api-1` | `healthy` | `0.0.0.0:8000->8000/tcp` *(front with TLS reverse proxy & ingress limits in remote deployments; [`SECURITY.md`](SECURITY.md))* | `loopguard_loopguard_data` → `/app/data`; cannot see `/app/.env` or `billing_http.db`; `LOOPGUARD_ALLOW_HOSTED_POLICY=false` |
| `dashboard` | `loopguard-dashboard-1` | `Up` (`127.0.0.1:8501/_stcore/health` → `200 ok`) | **`127.0.0.1:8501->8501/tcp` (loopback-only)** | Isolated demo sandbox; **zero** `.env` mount, zero operator/billing tokens in env, zero access to `/app/data` |

---

## 4. Security, Isolation & Readiness Probes

Executed against the live host Compose stack:

| Probe | Expected Behaviour | Observed Result |
|---|---|---|
| Host port `8001` TCP connect (`127.0.0.1:8001`) | Billing port closed on host in `docker-compose.yml` | Connection refused (`OK`) |
| Image & sandbox isolation (`api` & `dashboard` exec probes) | `/app/.env` absent; `api` cannot see `billing_http.db`; `dashboard` cannot see `runtime_api.db` or `LOOPGUARD_OPERATOR_TOKENS`/`LOOPGUARD_BILLING_SERVICE_TOKEN` | All assertions passed (`OK`) |
| Legacy demo route isolation (`GET /scenarios`) | Disabled under `LOOPGUARD_DISABLE_LEGACY_DEMO=1` | HTTP `403` (`OK`) |
| API operator auth (`POST /api/v1/tasks/execute`) | Reject unauthenticated / unauthorized actor / bad token | `401` (missing token), `403` (unknown actor), `401` (invalid token) (`OK`) |
| Internal billing auth (`http://billing:8001/tools/execute` from `api`) | Reject missing or wrong `X-Service-Token` | `401` (missing header), `403` (invalid token) (`OK`) |
| Dependency-aware readiness (`NEW-07`) | Stopping `billing` flips `/api/v1/health/ready` to `503` while `/api/v1/health/live` stays `200` | `docker compose stop billing` → `/ready` `503` (`remote_billing_ready: false`), `/live` `200`; `start billing` → `/ready` `200` (`OK`) |

---

## 5. End-to-End Persistence & 3-Run Repeatability (`LG-30`)

1. **Non-destructive stuck-loop execution:** `POST /api/v1/tasks/execute` (`mode="stuck_loop"`, `account_id="cust_alpha"`) recovered via internal HTTP calls to `billing:8001` (`HTTP 200`, `completed: true`).
2. **Pre-execution destructive pause:** `POST /api/v1/tasks/execute` (`mode="destructive_refund"`, `amount_cents=5500`) paused prior to billing mutation (`HTTP 200`, `approval_status="PENDING_APPROVAL"`).
3. **Service restart persistence:** `docker compose restart api billing` followed by `GET /api/v1/approvals/pending/<task_id>` returned `PENDING_APPROVAL` (`HTTP 200`).
4. **Full container recreation persistence & single fenced commit:** `docker compose up -d --force-recreate --wait` followed by `POST /api/v1/approvals/<task_id>/resume` (`approved: true`) returned `HTTP 200`, `completed: true`, `approval_status="APPROVED"`. Querying `/app/billing_data/billing_http.db` inside `loopguard-billing-1` confirmed `[[<cust_id>, 5500, 1]]` — exactly one fenced refund committed.
5. **Three consecutive `examples.hackathon_demo` passes:** Executed `python -m examples.hackathon_demo` 3 consecutive times (`Demo Pass 1`–`3`) with exit `0` across all `Stages 0–8` and zero manual database repair.

---

## 6. Deployment Ingress Boundary & Scope Disclosures (`LG-25` / `LG-32` / `K-03`)

- **Ingress / TLS Assumption:** Remote deployments must terminate TLS 1.2+ at a trusted reverse proxy / load balancer in front of `:8000` with rate and body-size limits, never transmitting `X-Operator-Token` over plaintext HTTP across untrusted networks (see [`SECURITY.md`](SECURITY.md)).
- **Dashboard Access:** `docker-compose.yml` restricts the unauthenticated demo UI to `127.0.0.1:8501:8501`. For headless production servers, use [`docker-compose.prod.yml`](docker-compose.prod.yml) (`profiles: [demo]`) or place Streamlit behind an authenticated TLS reverse proxy.
- **Single-Host Scope:** Confirmed single-host Docker Compose behaviour backed by WAL-mode SQLite named volumes (`loopguard_loopguard_data`, `loopguard_billing_data`); multi-host active-active clustering is out of scope.
