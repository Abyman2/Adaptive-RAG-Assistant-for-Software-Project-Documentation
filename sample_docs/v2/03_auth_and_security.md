# CampusDesk Authentication & Authorization (Synthetic Benchmark v2.0)

> **Benchmark Notice:** CampusDesk is a clearly labelled synthetic software project benchmark created for Adaptive RAG v2 evaluation.

## 1. Password Hashing & Token Issuance
User passwords are salted and hashed using **Argon2id** (`argon2-cffi`, time cost `3`, memory cost `65536 KiB`, parallelism `4`) before storage in `users.password_hash`. Upon successful login, `campusdesk-api` signs stateless JWT access tokens using **EdDSA (Ed25519)** asymmetric keys loaded from `JWT_PRIVATE_KEY_PATH`. Access tokens carry claims `sub`, `role`, `dept`, and `exp` and remain valid for **30 minutes** (`1800` seconds). Refresh tokens are opaque 256-bit random strings valid for **14 days** and stored in Redis under key prefix `rt:active:{user_id}`.

## 2. Request Verification Middleware
The FastAPI dependency `verify_bearer_jwt` extracts the `Authorization: Bearer <token>` header, verifies the Ed25519 signature against the public key, and rejects expired tokens with `401 Unauthorized` (`ERR_TOKEN_EXPIRED`).

## 3. Role-Based Access Control (RBAC)
CampusDesk enforces three mutually exclusive roles:
- **`ROLE_STUDENT`**: Can view rooms, create up to `3` concurrent room bookings, and open IT helpdesk tickets.
- **`ROLE_TECHNICIAN`**: Inherits student booking permissions plus can view all open tickets, update ticket status, and attach diagnostic notes.
- **`ROLE_ADMIN`**: Full administrative privileges including room inventory creation, technician assignment overrides, and audit log exports.

## 4. API Rate Limiting & CORS
Redis enforces a sliding-window limit of **120 requests per minute** per client IP on `/api/v2/*` routes and **10 requests per minute** on `/api/v2/auth/token`. Exceeding the threshold returns `429 Too Many Requests` with a `Retry-After` header. Cross-origin requests are restricted to origins listed in `CORS_ALLOWED_ORIGINS` (default `http://localhost:3000`).

