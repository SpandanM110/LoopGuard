# LoopGuard — Host Docker Compose Deployment Validation Record

**Validation Date:** December 13, 2026 *(host-executed validation on developer Windows machine; separate from GitHub Actions CI)*  
**Verified Commit SHA (Code / Container Build):** [`ca33d08d2b20ca3298dbe903d40b9d2cc1040efa`](https://github.com/SpandanM110/LoopGuard/commit/ca33d08d2b20ca3298dbe903d40b9d2cc1040efa) (`ca33d08`)  
**Re-Verified Code / Image State:** Fresh `--no-cache` container image build (`docker compose build --no-cache`) and live container verification executed on **December 13, 2026** on the exact `ca33d08` runtime/Compose tree after `LG-33` (unified `>= 32`-byte non-placeholder credentials) and `LG-34` (`127.0.0.1:8000:8000` loopback API bind behind TLS reverse proxy, `127.0.0.1:8501:8501` isolated dashboard bind, `billing` internal-only, `LOOPGUARD_STRICT_STARTUP=1`, `LOOPGUARD_ALLOW_HOSTED_POLICY=false`).  
**Host Validation Qualification:** Live container runtime, port-isolation, reverse-proxy forwarding, persistence, and 3-run demo results were executed on the developer host rather than inside GitHub Actions CI (GitHub Actions CI [**Run #34**](https://github.com/SpandanM110/LoopGuard/actions/runs/49115382311) independently validated `pytest`, `ruff`, `pip check`, `pip-audit`, `docker compose config --no-interpolate --quiet`, and `docker compose build` on `ca33d08`).  
**Secret Hygiene:** Local `.env` values, HMAC keys, operator tokens, and `LOOPGUARD_BILLING_SERVICE_TOKEN` values are omitted from this report and excluded from container images via [`.dockerignore`](.dockerignore).

---

## 1. Host Environment & Image Configuration

| Component | Verified Value |
|---|---|
| Operating System / Arch | `Windows-11-10.0.26300-SP0` (`AMD64`, `Docker Desktop`) |
| Host Python | `3.12.10` |
| Docker Engine CLI / Compose | Docker `29.10.1` (`build c48360f`), Docker Compose `v5.8.1` |
| Base Image | `python:3.12-slim` ([`Dockerfile`](Dockerfile)) |
| Dependency Lock | [`requirements-lock.txt`](requirements-lock.txt) (`pip check`: `No broken requirements found.`, `pip-audit`: `No known vulnerabilities found`, `ruff check .`: `All checks passed!`) |
| Built Images *(Dec 13 `--no-cache`)* | `loopguard-billing:latest`, `loopguard-api:latest`, `loopguard-dashboard:latest` (`1.79 MB` build context) |
| Build Context Hygiene | [`.dockerignore`](.dockerignore) excludes `.git/`, `.venv/`, `.env`, `.env.*` (retaining `!.env.example`, `!.env.production.example`) and local SQLite files |

---

## 2. Configuration & Lifecycle Commands Executed

| Step | Command | Result |
|---|---|---|
| Production Compose syntax check *(Dec 13)* | `docker compose config --no-interpolate --quiet` | Exit `0`; `.env` loaded on `billing` & `api`, `billing` has zero host ports, `api` bound strictly to `127.0.0.1:8000:8000`, `dashboard` bound strictly to `127.0.0.1:8501:8501` |
| Dev override Compose syntax check *(Dec 13)* | `docker compose -f docker-compose.yml -f docker-compose.dev.yml config --no-interpolate --quiet` | Exit `0`; `127.0.0.1:8001:8001` (`host_ip: 127.0.0.1`, `published: "8001"`) present only with dev override |
| Headless production override check *(Dec 13)* | `docker compose -f docker-compose.yml -f docker-compose.prod.yml config --no-interpolate --quiet` & `config --services` | Exit `0`; resolves only `billing` and `api` (excludes unauthenticated `dashboard` unless `--profile demo` is enabled) |
| Clean no-cache build *(Dec 13)* | `docker compose build --no-cache` | Exit `0` (`2m30s`); clean install from `requirements-lock.txt` and `-e . --no-deps` across all 3 images |
| Stack startup *(Dec 13)* | `docker compose up -d --wait` & `docker compose ps` | Exit `0` (`26s`); `loopguard-billing-1` (`healthy`), `loopguard-api-1` (`healthy`, `127.0.0.1:8000->8000/tcp`), `loopguard-dashboard-1` (`healthy`, `127.0.0.1:8501->8501/tcp`) |
| Restart recovery check *(Dec 13)* | `docker compose restart api billing` | Exit `0`; `/api/v1/health/ready` returned `200` and pending approvals persisted |
| Recreation recovery check *(Dec 13)* | `docker compose up -d --force-recreate --wait` | Exit `0`; named volumes preserved across container replacement |
| Clean stack teardown *(Dec 13)* | `docker compose down` | Exit `0` (`12s`); cleanly stopped/removed containers & bridge network while retaining named volumes |
| 3-Run Live Demo Repeatability *(Dec 13)* | `for ($i = 1; $i -le 3; $i++) { python -m examples.hackathon_demo }` | Exit `0` (`1m26s`) across all 3 consecutive passes (`Stages 0–8` passed on each run; separate subprocesses with `>= 32`-byte credentials) |

---

## 3. Container Health, Network Binding & Volume Topology

Observed via `docker compose ps`, `docker compose port`, and container runtime inspection on December 13, 2026:

| Service | Container | Status | Host Binding / Exposure | Secret & Volume Access |
|---|---|---|---|---|
| `billing` | `loopguard-billing-1` | `healthy` | **Internal network only** (`docker compose port billing 8001` empty; no host port published) | `loopguard_billing_data` → `/app/billing_data`; requires `X-Service-Token` (`>= 32B`) & `LOOPGUARD_STRICT_STARTUP=1` |
| `api` | `loopguard-api-1` | `healthy` | **`127.0.0.1:8000->8000/tcp` (loopback-only under `LG-34`)** *(front with TLS reverse proxy & ingress limits in remote deployments; [`SECURITY.md`](SECURITY.md))* | `loopguard_loopguard_data` → `/app/data`; cannot see `/app/.env` or `billing_http.db`; `LOOPGUARD_ALLOW_HOSTED_POLICY=false` |
| `dashboard` | `loopguard-dashboard-1` | `Up` (`healthy` / `127.0.0.1:8501/_stcore/health` → `200 ok`) | **`127.0.0.1:8501->8501/tcp` (loopback-only)** | Isolated demo sandbox; **zero** `.env` mount, zero operator/billing tokens in env, zero access to `/app/data` |

---

## 4. Security, Isolation & Readiness Probes

Executed against the live host Compose stack (`verify_compose.py`, exit `0` in `53s`):

| Probe | Expected Behaviour | Observed Result |
|---|---|---|
| Loopback-only bindings & non-loopback refusal (`LG-34`) | `api` binds `127.0.0.1:8000`, `dashboard` binds `127.0.0.1:8501`, `billing` unexposed on `8001`, non-loopback host IPs refuse direct TCP connections | Verified `127.0.0.1:8000`, `127.0.0.1:8501`, `8001` closed, and all non-loopback host IPs (`172.25.96.1`, `192.168.1.100`, `192.168.56.1`) refused direct connections (`OK`) |
| Image & sandbox isolation (`api` & `dashboard` exec probes) | `/app/.env` absent; `api` cannot see `billing_http.db`; `dashboard` cannot see `runtime_api.db` or `LOOPGUARD_OPERATOR_TOKENS`/`LOOPGUARD_BILLING_SERVICE_TOKEN` | All assertions passed (`OK`) |
| Legacy demo route isolation (`GET /scenarios`) | Disabled under `LOOPGUARD_DISABLE_LEGACY_DEMO=1` | HTTP `403` (`OK`) |
| API operator auth (`POST /api/v1/tasks/execute`) | Reject unauthenticated / unauthorized actor / bad token | `401` (missing token), `403` (unknown actor), `401` (invalid token) (`OK`) |
| Reverse-proxy forwarding (`LG-34`) | Reverse proxy forwarding `X-Forwarded-Proto: https` reaches `127.0.0.1:8000` `/api/v1/health/ready` (`200`), rejects unauth (`401`), completes auth execution (`200`) | All proxied assertions passed (`OK`) |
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

- **Ingress / TLS Assumption (`LG-34`):** [`docker-compose.yml`](docker-compose.yml) binds `api` strictly to `127.0.0.1:8000:8000`; remote deployments must terminate TLS 1.2+ at a trusted reverse proxy / load balancer forwarding to `127.0.0.1:8000` with rate and body-size limits, never transmitting `X-Operator-Token` over plaintext HTTP across untrusted networks (see [`SECURITY.md`](SECURITY.md)).
- **Dashboard Access:** `docker-compose.yml` restricts the unauthenticated demo UI to `127.0.0.1:8501:8501`. For headless production servers, use [`docker-compose.prod.yml`](docker-compose.prod.yml) (`profiles: [demo]`) or place Streamlit behind an authenticated TLS reverse proxy.
- **Single-Host Scope:** Confirmed single-host Docker Compose behaviour backed by WAL-mode SQLite named volumes (`loopguard_loopguard_data`, `loopguard_billing_data`); multi-host active-active clustering is out of scope.
