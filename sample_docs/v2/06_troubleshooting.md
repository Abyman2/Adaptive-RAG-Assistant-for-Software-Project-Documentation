# CampusDesk Troubleshooting & Common Errors (Synthetic Benchmark v2.0)

> **Benchmark Notice:** CampusDesk is a clearly labelled synthetic software project benchmark created for Adaptive RAG v2 evaluation.

## 1. Database & Migration Errors
- **`alembic.util.exc.CommandError: Can't locate revision identified by ...`**: Occurs when a branch switches to an older commit whose migration file is missing. Run `alembic downgrade` to the common ancestor before switching branches, or inspect `alembic current`.
- **`sqlalchemy.exc.TimeoutError: QueuePool limit of size 15 overflow 10 reached`**: Indicates slow unindexed queries or leaked sessions. Verify `async with async_session()` context managers are closed and inspect `pg_stat_activity` for long-running locks.

## 2. Authentication & Rate-Limit Errors
- **`401 Unauthorized (ERR_TOKEN_EXPIRED)`**: The 30-minute Ed25519 access token has expired. Client apps should call `POST /api/v2/auth/token` or refresh flow; if clocks on worker nodes drift by more than `30 seconds`, synchronize NTP (`chronyd`).
- **`429 Too Many Requests` during automated UI tests**: Triggered by the `10 req/min` login limiter on `/api/v2/auth/token`. Reuse a cached test JWT fixture across test cases or set `RATE_LIMIT_ENABLED=false` in `.env.test`.

## 3. Booking & Redis Errors
- **`409 Conflict (ERR_SLOT_OCCUPIED)`**: Returned when another user holds or confirmed the same `room_code` window. Check `hold_expires_at` (15-minute hold TTL) or query `GET /api/v2/rooms` for alternative slots.
- **`redis.exceptions.ReadOnlyError: You can't write against a read only replica`**: Happens when `REDIS_URL` points to a Redis Sentinel read replica instead of the primary master. Update `REDIS_URL` to use the Sentinel service endpoint or primary host.

