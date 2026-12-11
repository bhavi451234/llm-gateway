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
| `app/providers/base.py` | The `Provider` contract (abstract `chat()` and `chat_stream()`, plus `close()`) and the gateway error types.