# LLM Gateway: Design

*Last updated: 22 Dec 2026 (Week 3: rate limiting and exact-match cache)*

## 1. Goal

LLM Gateway is a proxy that sits between applications and LLM providers. Apps send requests to one
**OpenAI-compatible** endpoint (`POST /v1/chat/completions`), so any app built with the OpenAI SDK can
switch to the gateway by changing only its `base_url` and `api_key`. The gateway authenticates the
caller with an API key, enforces a per-key rate limit (Redis), answers repeated deterministic
requests from a cache (Redis), forwards everything else to a provider (currently Ollama), returns the
answer in OpenAI's format (in full or streamed), and records every request in Postgres. Later work
adds more providers and fallback in this one central place.

## 2. Non-goals (for now)

- **One provider only:** Ollama. Groq and routing by model come next (Week 3).
- **Cache scope:** only non-streaming requests with `temperature` exactly 0, and only exact matches
  (a semantic cache for similar questions comes in Week 4).
- **Rate limits count requests, not tokens:** a short and a long answer cost one ticket each.
- **No token usage in streamed responses:** `usage` is only returned (and logged) when `stream` is false.
- **Not logged:** requests rejected before the route runs (422 validation errors, 401 auth failures,
  429 rate-limited requests).
- **Text only:** `content` must be a string; images and tool calls are not supported.
- **Unsupported request fields are ignored** (e.g. `top_p`). Supported: `model`, `messages`,
  `temperature`, `max_tokens`, `stream`.
- **No key-management API:** keys are created with a script (`scripts/create_api_key.py`).
- **One limit for all keys:** per-key custom limits are not supported yet.

## 3. Architecture

```
                 ┌─────────────────── LLM Gateway ────────────────────┐
Client ──HTTP──► │ uvicorn ──► FastAPI app (main.py)                  │
(app / SDK,      │   1. require_api_key (auth.py) ────────────────────┼──► Postgres ◄── Alembic (migrations/)
 Bearer key)     │   2. enforce_rate_limit (rate_limit.py) ───────────┼──► Redis (token buckets)
                 │   3. exact-match cache (cache.py) ─────────────────┼──► Redis (cached responses)
                 │   4. OllamaProvider (providers/) ──────────────────┼──► Ollama (native on host, uses GPU)
                 │   5. RequestLogger (request_log.py, background) ───┼──► Postgres (requests, api_keys)
                 └────────────────────────────────────────────────────┘
```

- **uvicorn** is the server: it accepts HTTP connections on port 8000.
- **FastAPI** is the framework: it routes requests, validates them, runs dependencies (the API key
  check, then the rate limit) and builds responses.
- **Providers** talk to LLM backends. The routes only know the `Provider` interface.
- **Postgres** (in docker compose, with a named volume) stores API keys and one row per request.
  The schema is managed with **Alembic** migrations.
- **Redis** (in docker compose, no volume) holds short-lived, shared state: one token bucket per
  API key and cached responses. Nothing in it is precious; losing it only resets the buckets and
  empties the cache.
- **Settings** come from environment variables, then `.env`, then defaults.

## 4. Request flow

1. The client sends `POST /v1/chat/completions` with an OpenAI-format JSON body and
   `Authorization: Bearer <key>`.
2. **Validation:** FastAPI checks the body against `ChatCompletionRequest`. If a field is missing or
   has the wrong type, it returns **422** and our code never runs.
3. **Authentication:** the `require_api_key` dependency hashes the key (SHA-256) and looks for an
   active (not revoked) key with that hash. Missing or no match → **401**. Database unavailable →
   **503** (fails closed). On success, the route receives the key's row.
4. **Rate limit:** the `enforce_rate_limit` dependency (which runs after the key check) runs a token
   bucket for this key in Redis as one atomic Lua script. Each request spends one token, cache hit or
   not; tokens refill at `RATE_LIMIT_PER_MINUTE` up to `RATE_LIMIT_CAPACITY`. Empty bucket → **429**
   with `Retry-After`, and the provider is never called. Redis unavailable → the request is allowed
   without a limit check and a warning is logged (fails open).
5. The route starts a timer, prepares the `X-RateLimit-Limit` / `X-RateLimit-Remaining` headers
   (added to every response it returns), creates a `LogEntry` (model, provider, stream, `api_key_id`)
   and schedules it to be written **after** the response, as a background task.
6. If `stream` is false:
   - **Cache lookup:** if the request is cacheable (`temperature` is exactly 0), the route builds the
     key `cache:<api_key_id>:<sha256 of the canonical request>` and looks it up in Redis. **Hit** →
     it returns the saved response with `X-Cache: HIT`, logs `cache_hit = true` (with the saved
     token counts) and never calls the provider. **Miss** → `X-Cache: MISS`, continue.
   - The route calls `provider.chat(request)`.
   - **Translate in:** `OllamaProvider` converts the request to Ollama's format (`max_tokens` →
     `options.num_predict`; optional fields are only sent if the client set them).
   - The provider calls Ollama's `/api/chat` with one shared `httpx.AsyncClient`.
   - **Translate out:** the reply becomes an OpenAI `ChatCompletionResponse` (`id`, `created`,
     `usage` from `prompt_eval_count` / `eval_count`, `finish_reason` from `done_reason`).
   - The route copies token counts and latency into the log entry, saves a cacheable answer in Redis
     for `CACHE_TTL_SECONDS`, and returns the response.
7. If `stream` is true: the route calls `provider.chat_stream()`, which reads Ollama's NDJSON stream
   and yields OpenAI-format chunks. The route pulls the first chunk itself (`anext`) before
   responding, so errors before any output still return 404 / 502 / 504. It then returns a
   `StreamingResponse` that sends each chunk as an SSE event (`data: {...}`) and ends with
   `data: [DONE]`. Latency is recorded when the stream ends. Streams never use the cache.
8. **On provider failure:** the provider raises a gateway error; the route returns the matching
   status as JSON (see Section 7) and records the error in the log entry. Errors are never cached.
9. After the response is sent, the background task inserts the log row. If that fails, the error
   is written to the server log and the request is unaffected.

## 5. Components

| File | Responsibility |
|---|---|
| `app/main.py` | Creates the app, provider and logger; defines routes (`/health` public, `/v1/chat/completions` authenticated and rate-limited); serves cacheable requests from the cache; chooses full or streamed responses; formats SSE; maps provider errors to status codes; adds rate-limit and `X-Cache` headers; schedules request logs; closes the HTTP client, database pool and Redis client on shutdown. |
| `app/auth.py` | Key generation and SHA-256 hashing; `require_api_key` dependency (Bearer header, key lookup, 401 / 503). |
| `app/rate_limit.py` | Token bucket as an atomic Redis Lua script (`check_rate_limit`); `enforce_rate_limit` dependency (429 + `Retry-After`, fails open on Redis errors); `X-RateLimit-*` headers. |
| `app/cache.py` | Exact-match cache: which requests are cacheable, cache keys (canonical JSON + SHA-256, per API key), `get_cached` / `set_cached` with a TTL; Redis errors count as a miss. |
| `app/redis_client.py` | One async Redis client (connection pool, 1-second connect and read timeouts). |
| `app/schemas.py` | Pydantic models for the OpenAI request, response and streaming chunk formats. |
| `app/config.py` | Settings (`OLLAMA_URL`, `REQUEST_TIMEOUT`, `DATABASE_URL`, `REDIS_URL`, `RATE_LIMIT_CAPACITY`, `RATE_LIMIT_PER_MINUTE`, `CACHE_TTL_SECONDS`) from env vars, `.env` or defaults; ignores other keys in `.env`. |
| `app/db.py` | Async SQLAlchemy engine (connection pool, asyncpg driver), session factory, `Base`. |
| `app/models.py` | Table classes: `RequestLog` (`requests`) and `ApiKey` (`api_keys`). |
| `app/request_log.py` | `LogEntry` dataclass and `RequestLogger`, which inserts one row and never raises. |
| `app/providers/base.py` | The `Provider` contract (abstract `chat()` and `chat_stream()`, plus `close()`) and the gateway error types. |
| `app/providers/ollama.py` | `OllamaProvider`: translation, calls to Ollama (normal and streaming), httpx errors → gateway errors. |
| `migrations/` | Alembic migrations: create `requests`, create `api_keys`, add `requests.api_key_id`, add `requests.cache_hit`. |
| `scripts/` | Admin and manual-check scripts (`create_api_key.py`, `check_db.py`, `check_redis.py`, `try_rate_limit.py`, `try_cache.py`, SDK and streaming checks). |
| `tests/` | Unit and API tests using fake providers, a fake logger, a fake cache, a faked key check and a faked rate limiter. |

## 6. Data model

**`api_keys`**: `id`, `name`, `key_hash` (SHA-256 hex, unique), `key_prefix` (first 10 characters,
for display), `created_at`, `revoked_at` (`NULL` = active). The plain key is shown once at creation
and never stored.

**`requests`**: `id`, `created_at` (timestamptz, UTC), `model`, `provider`, `stream`, `status_code`,
`latency_ms`, `prompt_tokens`, `completion_tokens` (nullable: errors and streams have none),
`error`, `api_key_id` (foreign key to `api_keys.id`, indexed), `cache_hit` (boolean, not null,
default `false`). On a cache hit, the token counts are those of the saved answer: they measure
tokens saved, not tokens spent.

**Redis `ratelimit:<api_key_id>`** (not durable): a hash with `tokens` (tokens left, may be
fractional) and `ts` (last update, Redis server time in seconds). It expires after
`capacity / refill rate` seconds without requests; a missing bucket is treated as full.

**Redis `cache:<api_key_id>:<sha256>`** (not durable): the full `ChatCompletionResponse` as JSON,
expiring after `CACHE_TTL_SECONDS`. The hash is taken over the canonical JSON (sorted keys, no
spaces) of `model`, `messages`, `temperature` and `max_tokens`.

## 7. Error handling

| What went wrong | Where it's caught | HTTP status | Whose fault |
|---|---|---|---|
| Invalid request body (missing field, bad role) | FastAPI validation | 422 | Client |
| Missing, unknown or revoked API key | `require_api_key` | 401 (same message for unknown and revoked) | Client |
| Database unavailable during the key check | `require_api_key` | 503 (fail closed) | Gateway |
| Key's token bucket is empty | `enforce_rate_limit` | 429 with `Retry-After`, `X-RateLimit-Limit`, `X-RateLimit-Remaining` | Client |
| Redis unavailable during the rate-limit check | `enforce_rate_limit` | none (request allowed without limit headers; warning in server log) | Gateway |
| Redis unavailable during a cache lookup or store | `get_cached` / `set_cached` | none (treated as a miss, answer not saved; warning in server log) | Gateway |
| Requested model does not exist | `ModelNotFound` | 404 | Client |
| Ollama not running / unreachable / returned a 5xx | `ProviderUnavailable` | 502 (never cached) | Provider |
| Ollama slower than `REQUEST_TIMEOUT` | `ProviderTimeout` | 504 (never cached) | Provider |
| Provider fails after streaming started | `ProviderError` in the stream | 200 already sent → error event, no `[DONE]` | Provider |
| Database unavailable while writing a log | `RequestLogger` | none (request unaffected; error in server log) | Gateway |

Each provider converts its own library's errors into gateway errors, so routes never depend on a
provider's internals. Rule: blame whoever caused the problem; clients should retry 5xx, never 4xx
(a 429 means wait `Retry-After` seconds first). Security checks fail closed; protection,
optimisation and side jobs (rate limiting, caching, logging) never fail a request.

## 8. Decisions

| # | Decision | Why | Alternative rejected |
|---|---|---|---|
| D1 | Ollama runs natively on the Mac; the gateway reaches it via `host.docker.internal` when in Docker | Containers on macOS can't use the Apple GPU, so Ollama in Docker is CPU-only and much slower | Ollama in a container (kept as an option for CI/Linux) |
| D2 | `llama3.2:3b` for development | The project is about infrastructure, not answer quality; a small model keeps tests and load tests fast | Larger 8B models |
| D3 | Async throughout (FastAPI, httpx, asyncpg, async Redis) | The gateway mostly waits on the network; one blocking call would freeze every request | Sync frameworks with a thread per request |
| D4 | Python 3.14 in a project venv; runtime and dev requirements pinned separately | Pinned versions make CI and Docker match local; the image only installs what it runs | Shared system Python, unpinned versions |
| D5 | Adapter pattern: our own OpenAI-format models, each provider translates to and from its native API | Same response, usage and errors for every provider | Pass-through to Ollama's own `/v1` endpoint |
| D6 | Postgres with SQLAlchemy 2.0 async (asyncpg) and Alembic migrations | Permanent, queryable history; typed table classes; versioned schema changes reviewed in PRs | Raw SQL with asyncpg; `create_all()` without migrations |
| D7 | Request logs written by a background task after the response; logger failures are caught and logged | Logging must never add latency or fail a request | Insert before responding; in-memory queue + batch writer |
| D8 | API keys stored only as SHA-256 hashes; Bearer check as a FastAPI dependency; fails closed | A database leak must not leak usable keys; long random keys make a fast hash safe; security checks never fail open | Plain-text keys; bcrypt/argon2 (meant for human passwords) |
| D9 | Rate limiting: token bucket per API key in Redis, run as one atomic Lua script, with Redis `TIME` as the clock | Allows short bursts but enforces a steady average; exact; two numbers per key. The Lua script makes read-refill-spend-write atomic, so concurrent requests can't race. One shared clock for all gateway copies. | Fixed window (2× burst at window edges); sliding log (memory per request); sliding counter (approximate) |
| D10 | If Redis is unavailable, the rate limiter fails open: allow the request and log a warning | Fail closed for security (D8), fail open for protection: a dead counter server must not take the whole gateway down | Fail closed (503 whenever Redis is down) |
| D11 | Exact-match response cache in Redis: only non-streaming requests with `temperature` 0; key = API key id + SHA-256 of the canonical request; TTL `CACHE_TTL_SECONDS` (1 hour); every request still spends a rate-limit token; errors are never cached; Redis errors count as a miss | Only deterministic requests are cached, so a hit returns what the model would have said. Per-key entries mean no data or cache-timing signal crosses between clients. One rate-limit rule for all requests keeps the limiter independent of the cache. | Caching every temperature (hides intended randomness); one shared cache for all keys (cross-client timing leaks); caching streams (needs chunk collection and replay); free cache hits |

## 9. Testing and CI

- **Unit tests** check request/response translation, the key helpers (unique, prefixed keys;
  stable 64-character hashes) and the cache module (cacheable rule, canonical and per-key cache
  keys, Redis down → miss and no crash).
- **API tests** use FastAPI's `TestClient` with a `FakeProvider`, a `FakeLogger` (autouse fixture)
  and `dependency_overrides` for the key check and the rate limiter. They cover `/health`, success,
  422, 404 / 502 / 504 mapping, streaming (`[DONE]`, errors before and during a stream) and what
  gets logged.
- **Auth tests** cover 401 (missing and invalid key) and 503 (database down) by faking only the
  key lookup; the logger test proves a database failure is swallowed and logged.
- **Rate-limit tests** run the real `enforce_rate_limit` with only `check_rate_limit` (the Redis
  call) faked: allowed (headers present), empty bucket (429, `Retry-After`, provider never called)
  and Redis down (200, no limit headers, warning logged).
- **Cache tests** replace the Redis calls with an in-memory `FakeCache`: an identical request is a
  MISS then a HIT with the same body and only one provider call (logged as `[False, True]`);
  `temperature` 0.9 never touches the cache; a provider error is never cached.
- **No test needs Ollama, Postgres or Redis:** tests are fast, deterministic and run anywhere.
- **CI** (GitHub Actions, 10-minute job timeouts) runs the tests, builds the Docker image and
  smoke-tests `/health` on every pull request and push to `main`.
- Manual end-to-end checks: `scripts/try_openai_sdk.py`, `scripts/try_openai_stream.py`,
  `scripts/try_stream.py`, `scripts/check_redis.py`, `scripts/try_rate_limit.py`,
  `scripts/try_cache.py`.

Run: `python -m pytest -v`

## 10. Operations

- Start Postgres and Redis: `docker compose up -d postgres redis`.
- **Migrate first, then deploy code:** `alembic upgrade head` (or
  `docker compose run --rm gateway alembic upgrade head` for the containerized stack).
- Create a key: `python -m scripts.create_api_key <name>` (shown once).
- Full stack: `docker compose up -d --build`; the gateway waits for Postgres and Redis to be healthy.
- Rate limits: `RATE_LIMIT_CAPACITY` (burst size) and `RATE_LIMIT_PER_MINUTE` (refill rate), both
  10 by default. Inspect a key's bucket:
  `docker compose exec redis redis-cli HGETALL ratelimit:<api_key_id>`.
- Cache: `CACHE_TTL_SECONDS` (default 3600). Check a response's `X-Cache` header (`HIT` / `MISS`).
  Cache hit rate: `SELECT avg(cache_hit::int) FROM requests WHERE NOT stream;`.
- Redis has no volume: restarting it resets all buckets to full and empties the cache, which is safe.
- `docker compose down -v` erases the database volume; use only when that is intended.

## 11. Planned

- **Week 3 (remaining):** Groq provider, routing by model, retries with backoff and jitter,
  fallback, circuit breaker.
- **Week 4:** semantic cache, metrics endpoint, React dashboard, load test.
- **Week 5:** chaos test, deployment, README with benchmarks, demo video.
- **Later:** token-based limits (tokens per minute); per-key custom limits; log 401 / 422 / 429
  responses too; cache streamed responses (collect chunks, replay as SSE).