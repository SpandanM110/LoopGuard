# LoopGuard — Host Docker Compose Deployment Validation Record

**Validation Date:** December 12, 2026  
**Code / Image Baseline:** Container image built after [`8226317`](https://github.com/SpandanM110/LoopGuard/commit/8226317feaeaa8d946214b7e3f56472936ed6f79) + [`.dockerignore`](.dockerignore) (unchanged Dockerfile/Compose topology through [`0f48b6d`](https://github.com/SpandanM110/LoopGuard/commit/0f48b6dc17c5bda1ce75568de01c2fa72deffc37)); live probes re-verified on December 12, 2026.  
**Secret Hygiene:** Local `.env` values, HMAC keys, operator bearer tokens, and `LOOPGUARD_BILLING_SERVICE_TOKEN` values are omitted from this report and excluded from container images via [`.dockerignore`](.dockerignore).

---

## 1. Host Environment & Image Configuration

| Component | Verified Value |
|---|---|
| Operating System / Arch | Windows (`Docker Desktop`, `x86_64`) |
| Docker Engine | `29.10.1` (`build c48360f`) |
| Docker Compose | `v5.8.1` |
| Base Image | `python:3.12-slim` ([`Dockerfile`](Dockerfile)) |
| Dependency Lock | [`requirements-lock.txt`](requirements-lock.txt) (`pip check`: `No broken requirements found.`) |
| Built Images | `loopguard-billing:latest`, `loopguard-api:latest`, `loopguard-dashboard:latest` (`879MB`) |
| Build Context Hygiene | `.dockerignore` reduced context transfer from `12.87MB` to `192.05kB` |

---

## 2. Configuration & Lifecycle Commands Executed

| Step | Command | Result |
|---|---|---|
| Production Compose syntax check | `docker compose config --no-interpolate --quiet` | Exit `0`; `.env` loaded via `env_file`, `billing` exposes no host ports |
| Dev override Compose syntax check | `docker compose -f docker-compose.yml -f docker-compose.dev.yml config --no-interpolate --quiet` | Exit `0`; `127.0.0.1:8001:8001` (`host_ip: 127.0.0.1`, `published: "8001"`) present only with dev override |
| Clean no-cache build | `docker compose build --no-cache` | Exit `0`; clean install from `requirements-lock.txt` and `-e . --no-deps` |
| Stack startup | `docker compose up -d --build --wait` | Exit `0`; `billing` and `api` healthy, `dashboard` up |
| Restart recovery check | `docker compose restart api billing` | Exit `0`; `/api/v1/health/ready` returned `200` and pending approvals persisted |
| Recreation recovery check | `docker compose up -d --force-recreate --wait` | Exit `0`; named volumes preserved across container replacement |

---

## 3. Container Health & Persistent Volumes

`docker compose ps` and `docker volume ls --filter name=loopguard` observed:

| Service | Container | Status | Host Ports | Mounted Persistent Volume |
|---|---|---|---|---|
| `billing` | `loopguard-billing-1` | `healthy` | None (`8000/tcp, 8501/tcp` internal metadata, `PublishedPort: 0`) | `loopguard_billing_data` → `/app/billing_data` |
| `api` | `loopguard-api-1` | `healthy` | `0.0.0.0:8000->8000/tcp` | `loopguard_loopguard_data` → `/app/data` |
| `dashboard` | `loopguard-dashboard-1` | `Up` (`/_stcore/health` → `200 ok`) | `0.0.0.0:8501->8501/tcp` | `loopguard_loopguard_data` → `/app/data` |

---

## 4. Security, Isolation & Readiness Probes

Executed against the live host Compose stack:

| Probe | Expected Behaviour | Observed Result |
|---|---|---|
| Host port `8001` TCP connect (`127.0.0.1:8001`) | Port closed on host in production Compose | Connection refused (`OK`) |
| Baked secret & volume separation inside `loopguard-api-1` | `/app/.env` absent; `/app/billing_data/billing_http.db` absent | Both files absent (`OK`) |
| Legacy demo route isolation (`GET /scenarios`) | Disabled under `LOOPGUARD_DISABLE_LEGACY_DEMO=1` | HTTP `403` (`OK`) |
| API operator auth (`POST /api/v1/tasks/execute`) | Reject unauthenticated / unauthorized actor / bad token | `401` (missing token), `403` (unknown actor), `401` (invalid token) (`OK`) |
| Internal billing auth (`http://billing:8001/tools/execute` from `api`) | Reject missing or wrong `X-Service-Token` | `401` (missing header), `403` (invalid token) (`OK`) |
| Dependency-aware readiness (`NEW-07`) | Stopping `billing` makes `/api/v1/health/ready` fail while `/api/v1/health/live` stays up | `docker compose stop billing` → `/ready` `503` (`remote_billing_ready: false`), `/live` `200`; `start billing` → `/ready` `200` (`OK`) |

---

## 5. End-to-End Workflow, Restart & Recreation Persistence

1. **Non-destructive stuck-loop execution:** `POST /api/v1/tasks/execute` (`mode="stuck_loop"`, `account_id="cust_alpha"`) recovered via internal HTTP calls to `billing:8001` (`HTTP 200`, `completed: true`).
2. **Pre-execution destructive pause:** `POST /api/v1/tasks/execute` (`mode="destructive_refund"`, `amount_cents=5500`) paused prior to billing mutation (`HTTP 200`, `approval_status="PENDING_APPROVAL"`).
3. **Service restart persistence:** `docker compose restart api billing` followed by `GET /api/v1/approvals/pending/<task_id>` still returned `PENDING_APPROVAL` (`HTTP 200`).
4. **Full container recreation persistence & single fenced commit:** `docker compose up -d --force-recreate --wait` followed by `POST /api/v1/approvals/<task_id>/resume` (`approved: true`) returned `HTTP 200`, `completed: true`, `approval_status="APPROVED"`. Querying `/app/billing_data/billing_http.db` inside `loopguard-billing-1` confirmed `[[<cust_id>, 5500, 1]]` — exactly one fenced refund committed.

---

## 6. Issues Encountered & Resolutions

1. **Oversized/unsafe Docker build context:** Before `.dockerignore` was added, `Dockerfile`'s `COPY . .` transferred `12.87MB` including virtual environment / cache metadata and risked copying local `.env` or SQLite files. **Resolution:** Added [`.dockerignore`](.dockerignore) (retaining `!.env.example` only), reducing build context to `192.05kB` and verified `/app/.env` is absent inside running containers.
2. **Compose config validation with host env files:** Validating [`docker-compose.yml`](docker-compose.yml) safely without leaking runtime secrets requires `--no-interpolate` alongside an explicit operator-populated `.env` at runtime.

---

## 7. Deployment Scope Disclosure

This validation confirms single-host Docker Compose behaviour backed by WAL-mode SQLite named volumes (`loopguard_loopguard_data` and `loopguard_billing_data`). Multi-host active-active deployment or external PostgreSQL clustering is out of scope for this release.
