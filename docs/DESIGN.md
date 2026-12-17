# LLM Gateway: Design

*Last updated: 11 Dec 2026 (end of Week 2)*

## 1. Goal

LLM Gateway is a proxy that sits between applications and LLM providers. Apps send requests to one
**OpenAI-compatible** endpoint (`POST /v1/chat/completions`), so any app built with the OpenAI SDK can
switch to the gateway by changing only its `base_url` and `api_key`. The gateway authenticates the
caller with an API key, forwards the request to a provider (currently Ollama), returns the answer in
OpenAI's format (in full or streamed), and records every request in Postgres. Later weeks add rate
limiting, caching, more providers and fallback in this one central place.

## 2. Non-goals (for now)

- **One provider only:** Ollama. Gemini, Groq and OpenAI come in Week 3.
- **No rate limiting or caching** yet (Week 3).
- **No token usage in streamed responses:** `usage` is only returned (and logged) when `stream` is false.
- **Not logged:** requests rejected before the route runs (422 validation errors, 401 auth failures).
- **Text only:** `content` must be a string; images and tool calls are not supported.
- **Unsupported request fields are ignored** (e.g. `top_p`). Supported: `model`, `messages`,
  `temperature`, `max_tokens`, `stream`.
- **No key-management API:** keys are created with a script (`scripts/create_api_key.py`).

## 3. Architecture

```
                 ┌───────────────────────── LLM Gateway ──────────────────────────┐
Client ──HTTP──► │ uvicorn ──► FastAPI app ──► require_api_key ──► OllamaProvider │ ──HTTP──► Ollama
(app / SDK)      │            (main.py)        (auth.py)           (providers/)   │           (native on host,
 Bearer key      │                │                 │                             │            uses GPU)
                 │                │ background      │ key lookup                  │
                 │                ▼ task            ▼                             │
                 │          RequestLogger ──────► Postgres ◄──── Alembic          │
                 │          (request_log.py)   (requests, api_keys) (migrations/) │
                 └────────────────────────────────────────────────────────────────┘
```

- **uvicorn** is the server: it accepts HTTP connections on port 8000.
- **FastAPI** is the framework: it routes requests, validates them, runs dependencies (the API key
  check) and builds responses.
- **Providers** talk to LLM backends. The routes only know the `Provider` interface.
- **Postgres** (in docker compose, with a named volume) stores API keys and one row per request.
  The schema is managed with **Alembic** migrations.
- **Settings** come from environment variables, then `.env`, then defaults.

## 4. Request flow

1. The client sends `POST /v1/chat/completions` with an OpenAI-format JSON body and
   `Authorization: Bearer <key>`.
2. **Validation:** FastAPI checks the body against `ChatCompletionRequest`. If a field is missing or
   has the wrong type, it returns **422** and our code never runs.
3. **Authentication:** the `require_api_key` dependency hashes the key (SHA-256) and looks for an
   active (not revoked) key with that hash. Missing or no match → **401**. Database unavailable →
   **503** (fails closed). On success, the route receives the key's row.
4. The route starts a timer, creates a `LogEntry` (model, provider, stream, `api_key_id`) and
   schedules it to be written **after** the response, as a background task.
5. If `stream` is false: the route calls `provider.chat(request)`.
   - **Translate in:** `OllamaProvider` converts the request to Ollama's format (`max_tokens` →
     `options.num_predict`; optional fields are only sent if the client set them).
   - The provider calls Ollama's `/api/chat` with one shared `httpx.AsyncClient`.
   - **Translate out:** the reply becomes an OpenAI `ChatCompletionResponse` (`id`, `created`,
     `usage` from `prompt_eval_count` / `eval_count`, `finish_reason` from `done_reason`).
   - The route copies token counts and latency into the log entry and returns the response.
6. If `stream` is true: the route calls `provider.chat_stream()`, which reads Ollama's NDJSON stream
   and yields OpenAI-format chunks. The route pulls the first chunk itself (`anext`) before
   responding, so errors before any output still return 404 / 502 / 504. It then returns a
   `StreamingResponse` that sends each chunk as an SSE event (`data: {...}`) and ends with
   `data: [DONE]`. Latency is recorded when the stream ends.
7. **On provider failure:** the provider raises a gateway error; the route returns the matching
   status as JSON (see Section 6) and records the error in the log entry.
8. After the response is sent, the background task inserts the log row. If that fails, the error
   is written to the server log and the request is unaffected.

## 5. Components

| File | Responsibility |
|---|---|
| `app/main.py` | Creates the app, provider and logger; defines routes (`/health` public, `/v1/chat/completions` authenticated); chooses full or streamed responses; formats SSE; maps provider errors to status codes; schedules request logs; closes the HTTP client and database pool on shutdown. |
| `app/auth.py` | Key generation and SHA-256 hashing; `require_api_key` dependency (Bearer header, key lookup, 401 / 503). |
| `app/schemas.py` | Pydantic models for the OpenAI request, response and streaming chunk formats. |
| `app/config.py` | Settings (`OLLAMA_URL`, `REQUEST_TIMEOUT`, `DATABASE_URL`) from env vars, `.env` or defaults; ignores other keys in `.env`. |
| `app/db.py` | Async SQLAlchemy engine (connection pool, asyncpg driver), session factory, `Base`. |
| `app/models.py` | Table classes: `RequestLog` (`requests`) and `ApiKey` (`api_keys`). |
| `app/request_log.py` | `LogEntry` dataclass and `RequestLogger`, which inserts one row and never raises. |
| `app/providers/base.py` | The `Provider` contract (abstract `chat()` and `chat_stream()`, plus `close()`) and the gateway error types. |
| `app/providers/ollama.py` | `OllamaProvider`: translation, calls to Ollama (normal and streaming), httpx errors → gateway errors. |
| `migrations/` | Alembic migrations: create `requests`, create `api_keys`, add `requests.api_key_id`. |
| `scripts/` | Admin and manual-check scripts (`create_api_key.py`, `check_db.py`, SDK and streaming checks). |
| `tests/` | Unit and API tests using fake providers, a fake logger and a faked key check. |

## 6. Data model

**`api_keys`**: `id`, `name`, `key_hash` (SHA-256 hex, unique), `key_prefix` (first 10 characters,
for display), `created_at`, `revoked_at` (`NULL` = active). The plain key is shown once at creation
and never stored.

**`requests`**: `id`, `created_at` (timestamptz, UTC), `model`, `provider`, `stream`, `status_code`,
`latency_ms`, `prompt_tokens`, `completion_tokens` (nullable: errors and streams have none),
`error`, `api_key_id` (foreign key to `api_keys.id`, indexed).

## 7. Error handling

| What went wrong | Where it's caught | HTTP status | Whose fault |
|---|---|---|---|
| Invalid request body (missing field, bad role) | FastAPI validation | 422 | Client |
| Missing, unknown or revoked API key | `require_api_key` | 401 (same message for unknown and revoked) | Client |
| Database unavailable during the key check | `require_api_key` | 503 (fail closed) | Gateway |
| Requested model does not exist | `ModelNotFound` | 404 | Client |
| Ollama not running / unreachable / returned a 5xx | `ProviderUnavailable` | 502 | Provider |
| Ollama slower than `REQUEST_TIMEOUT` | `ProviderTimeout` | 504 | Provider |
| Provider fails after streaming started | `ProviderError` in the stream | 200 already sent → error event, no `[DONE]` | Provider |
| Database unavailable while writing a log | `RequestLogger` | none (request unaffected; error in server log) | Gateway |

Each provider converts its own library's errors into gateway errors, so routes never depend on a
provider's internals. Rule: blame whoever caused the problem; clients should retry 5xx, never 4xx.
Security checks fail closed; side jobs (logging) never fail a request.

## 8. Decisions

| # | Decision | Why | Alternative rejected |
|---|---|---|---|
| D1 | Ollama runs natively on the Mac; the gateway reaches it via `host.docker.internal` when in Docker | Containers on macOS can't use the Apple GPU, so Ollama in Docker is CPU-only and much slower | Ollama in a container (kept as an option for CI/Linux) |
| D2 | `llama3.2:3b` for development | The project is about infrastructure, not answer quality; a small model keeps tests and load tests fast | Larger 8B models |
| D3 | Async throughout (FastAPI, httpx, asyncpg) | The gateway mostly waits on the network; one blocking call would freeze every request | Sync frameworks with a thread per request |
| D4 | Python 3.14 in a project venv; runtime and dev requirements pinned separately | Pinned versions make CI and Docker match local; the image only installs what it runs | Shared system Python, unpinned versions |
| D5 | Adapter pattern: our own OpenAI-format models, each provider translates to and from its native API | Same response, usage and errors for every provider | Pass-through to Ollama's own `/v1` endpoint |
| D6 | Postgres with SQLAlchemy 2.0 async (asyncpg) and Alembic migrations | Permanent, queryable history; typed table classes; versioned schema changes reviewed in PRs | Raw SQL with asyncpg; `create_all()` without migrations |
| D7 | Request logs written by a background task after the response; logger failures are caught and logged | Logging must never add latency or fail a request | Insert before responding; in-memory queue + batch writer |
| D8 | API keys stored only as SHA-256 hashes; Bearer check as a FastAPI dependency; fails closed | A database leak must not leak usable keys; long random keys make a fast hash safe; security checks never fail open | Plain-text keys; bcrypt/argon2 (meant for human passwords) |

## 9. Testing and CI

- **Unit tests** check request/response translation and the key helpers (unique, prefixed keys;
  stable 64-character hashes).
- **API tests** use FastAPI's `TestClient` with a `FakeProvider`, a `FakeLogger` (autouse fixture)
  and `dependency_overrides` for the key check. They cover `/health`, success, 422, 404 / 502 / 504
  mapping, streaming (`[DONE]`, errors before and during a stream) and what gets logged.
- **Auth tests** cover 401 (missing and invalid key) and 503 (database down) by faking only the
  key lookup; the logger test proves a database failure is swallowed and logged.
- **No test needs Ollama or Postgres:** tests are fast, deterministic and run anywhere.
- **CI** (GitHub Actions, 10-minute job timeouts) runs the tests, builds the Docker image and
  smoke-tests `/health` on every pull request and push to `main`.
- Manual end-to-end checks: `scripts/try_openai_sdk.py`, `scripts/try_openai_stream.py`,
  `scripts/try_stream.py`.

Run: `python -m pytest -v`

## 10. Operations

- Start Postgres: `docker compose up -d postgres`.
- **Migrate first, then deploy code:** `alembic upgrade head` (or
  `docker compose run --rm gateway alembic upgrade head` for the containerized stack).
- Create a key: `python -m scripts.create_api_key <name>` (shown once).
- Full stack: `docker compose up -d --build`; the gateway waits for Postgres to be healthy.
- `docker compose down -v` erases the database volume; use only when that is intended.

## 11. Planned

- **Week 3:** Redis rate limiter (per key) and exact-match cache, more providers (Gemini, Groq,
  OpenAI), routing by model, retries, fallback, circuit breaker.
- **Week 4:** semantic cache, metrics endpoint, React dashboard, load test.
- **Week 5:** chaos test, deployment, README with benchmarks, demo video.