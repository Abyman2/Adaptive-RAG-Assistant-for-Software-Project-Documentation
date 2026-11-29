# CampusDesk Deployment & Environment Configuration (Synthetic Benchmark v2.0)

> **Benchmark Notice:** CampusDesk is a clearly labelled synthetic software project benchmark created for Adaptive RAG v2 evaluation.

## 1. Required Environment Variables
`campusdesk-api` reads configuration via `pydantic-settings` from environment variables (or `.env` in local development):
- `DATABASE_URL`: PostgreSQL async connection string (e.g., `postgresql+asyncpg://campus:pass@localhost:5432/campusdesk`).
- `REDIS_URL`: Redis connection URI (default `redis://localhost:6379/0`).
- `JWT_PRIVATE_KEY_PATH` and `JWT_PUBLIC_KEY_PATH`: File paths to PEM-encoded Ed25519 signing keys.
- `SMTP_RELAY_HOST`: Outbound mail server hostname for digest notifications (default `mailhog` on port `1025` locally).
- `CORS_ALLOWED_ORIGINS`: Comma-separated list of permitted frontend origins.

## 2. Local Container & Test Commands
Developers spin up PostgreSQL 16.4, Redis 7.2, and MailHog locally with `docker compose -f compose.dev.yml up -d`. Backend unit and integration tests run via `pytest -q tests/api` inside the `campusdesk-api` directory, while frontend typechecking runs via `npm run typecheck`.

## 3. Production Docker & Kubernetes Setup
The production API container uses a two-stage `Dockerfile` based on `python:3.11-slim-bookworm` running as non-root user `appuser` (UID `10001`). In Kubernetes (`deploy/k8s/`), `campusdesk-api` runs with `2` minimum replicas and HorizontalPodAutoscaler scaling up to `8` replicas at `70%` CPU utilization.
- **Liveness Probe:** `GET /healthz` (checks process responsiveness).
- **Readiness Probe:** `GET /readyz` (verifies PostgreSQL and Redis connectivity before accepting traffic).
- **Metrics Endpoint:** `GET /metrics` exposes Prometheus-format counters for HTTP latency and booking conflicts.

