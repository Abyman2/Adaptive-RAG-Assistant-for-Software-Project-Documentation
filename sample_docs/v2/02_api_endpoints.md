# CampusDesk REST API Specification (Synthetic Benchmark v2.0)

> **Benchmark Notice:** CampusDesk is a clearly labelled synthetic software project benchmark created for Adaptive RAG v2 evaluation.

## 1. Authentication & Session Endpoints
All endpoints are prefixed with `/api/v2`.
- **`POST /api/v2/auth/token`**: Exchanges university email and password for a JWT access/refresh pair.
  - Request: `{"email": "ada@campus.edu", "password": "secret"}`
  - Response `200 OK`: `{"access_token": "eyJ...", "refresh_token": "rt_9f2a...", "expires_in": 1800}`
- **`POST /api/v2/auth/logout`**: Revokes the supplied `refresh_token` in Redis and returns `204 No Content`.

## 2. Room Reservation Endpoints
- **`GET /api/v2/rooms`**: Lists reservable rooms; supports query parameters `building` (e.g., `ENG-B`), `min_capacity` (integer), and `page_size` (default `20`, max `100`).
- **`POST /api/v2/bookings`**: Creates a new room reservation hold.
  - Request: `{"room_code": "ENG-204", "start_iso": "2026-11-30T14:00:00Z", "end_iso": "2026-11-30T16:00:00Z", "purpose": "Robotics Lab"}`
  - Response `201 Created`: `{"booking_id": "bk_7102", "status": "PENDING_CONFIRMATION", "hold_expires_at": "2026-11-30T13:15:00Z"}`
  - Returns `409 Conflict` with error code `ERR_SLOT_OCCUPIED` if the requested time window overlaps an existing confirmed booking.
- **`DELETE /api/v2/bookings/{booking_id}`**: Cancels an existing reservation; returns `200 OK` with `{"status": "CANCELLED"}`.

## 3. IT Helpdesk Ticket Endpoints
- **`POST /api/v2/tickets`**: Submits a campus IT support ticket with fields `category` (`NETWORK`, `HARDWARE`, `ACCESS`), `urgency` (`LOW`, `MEDIUM`, `HIGH`), and `summary`. Returns `201 Created` with `ticket_id`.
- **`PATCH /api/v2/tickets/{ticket_id}/assign`**: Assigns a ticket to a technician (`ROLE_TECHNICIAN` or `ROLE_ADMIN` required). Returns `403 Forbidden` for `ROLE_STUDENT`.

