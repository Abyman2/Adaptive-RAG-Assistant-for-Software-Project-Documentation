# CampusDesk Architecture Overview (Synthetic Benchmark v2.0)

> **Benchmark Notice:** CampusDesk is a clearly labelled synthetic software project benchmark created for Adaptive RAG v2 evaluation.

## 1. System Purpose & Core Components
CampusDesk is a university facility reservation and IT helpdesk portal built as a modular two-service web application.
- **Web Frontend (`campusdesk-web`):** Built with React 18, TypeScript 5.3, and Vite 5, bundled into static assets and served on port `3000` during local development via `npm run dev:web`.
- **Core API Service (`campusdesk-api`):** Built with Python 3.11 and FastAPI 0.110, running under Uvicorn on port `8000` (`uvicorn app.main:app --port 8000`).
- **Relational Store:** PostgreSQL 16 stores user accounts, room inventories, booking reservations, and helpdesk tickets.
- **Cache & Rate Limiter:** Redis 7.2 stores active refresh-token revocation lists and sliding-window API rate-limit counters.

## 2. Internal Module Responsibilities
Inside `campusdesk-api`, business logic is separated into four packages:
- `app/routers/`: FastAPI route handlers, Pydantic request validation, and OpenAPI schema generation.
- `app/services/`: Domain services including `BookingConflictService` (overlap detection) and `TicketTriageService` (priority assignment).
- `app/repositories/`: Asynchronous SQLAlchemy 2.0 data-access classes using `asyncpg`.
- `app/workers/`: Background APScheduler jobs that auto-expire unconfirmed room holds after `15 minutes` and send SMTP digest emails every `30 minutes`.

## 3. Inter-Component Data Flow
Incoming browser requests hit the Nginx reverse proxy on port `443`, which forwards `/api/*` traffic to `campusdesk-api:8000` and serves static Vite bundles for all other paths. Synchronous reservation checks acquire a PostgreSQL `SERIALIZABLE` advisory lock on `(room_id, booking_date)` to prevent double-booking races before committing the reservation row.

