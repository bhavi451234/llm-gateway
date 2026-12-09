# LLM Gateway: Design

*Last updated: 9 Dec 2026 (Week 2: streaming added)*

## 1. Goal

LLM Gateway is a proxy that sits between applications and LLM providers. Apps send requests to one
**OpenAI-compatible** endpoint (`POST /v1/chat/completions`), so any app built with the OpenAI SDK can
switch to the gateway by changing only its `base_url`. The gateway forwards the request to a provider
(currently Ollama) and returns the answer in OpenAI's format, either in full or streamed, so providers
can be added or swapped without changing app code. Later weeks add API keys, logging, rate limiting,
caching and fallback in this one central place.

## 2. Non-goals (for now)

- **One provider only:** Ollama. Gemini, Groq and OpenAI come in Week 3.
- **No API keys or authentication**, no request logging, no rate limiting, no caching.
- **No token usage in streamed responses:** `usage` is only returned when `stream` is false.
- **Text only:** `content` must be a string; images and tool calls are not supported.
- **Unsupported request fields are ignored** (e.g. `top_p`). Supported: `model`, `messages`,
  `temperature`, `max_tokens`, `stream`.

## 3. Architecture

```
                 ┌──────────────── LLM Gateway ─────────────────┐
Client ──HTTP──► │ uvicorn ──► FastAPI app ──► OllamaProvider   │ ──HTTP──► Ollama (/api/chat)
(app / SDK)      │            (main.py)        (providers/)     │           (native on host, uses GPU)
                 │               │                  │           │
                 │          schemas.py         config.py        │
                 │       (request/response)  (URL, timeout)     │
                 └──────────────────────────────────────────────┘
```

- **uvicorn** is the server: it accepts HTTP connections on port 8000.
- **FastAPI** is the framework: it routes requests, validates them and builds responses.
- **Providers** talk to LLM backends. The routes only know the `Provider` interface.
- **Settings** come from environment variables, then `.env`, then defaults.

## 4. Request flow

1. The client sends `POST /v1/chat/completions` with an OpenAI-format JSON body.
2. **Validation:** FastAPI checks the body against `ChatCompletionRequest`. If a field is missing or
   has the wrong type, it returns **422** and our code never runs.
3. The route checks `stream`. If it is false (the default), it calls `provider.chat(request)`.
4. **Translate in:** `OllamaProvider` converts the request to Ollama's format (`max_tokens` →
   `options.num_predict`; optional fields are only sent if the client set them).
5. The provider sends it to Ollama's `/api/chat` using one shared `httpx.AsyncClient`.
6. **Translate out:** the provider converts Ollama's reply to OpenAI's format: generates `id` and
   `created`, maps `eval_count` → `usage.completion_tokens`, `done_reason` → `finish_reason`.
7. The route returns the `ChatCompletionResponse` and FastAPI sends it as JSON.
8. **On failure:** the provider raises a gateway error; the route turns it into an HTTP status
   (see Section 6).
9. **Streaming** (`stream: true`): the route calls `provider.chat_stream()`, which reads Ollama's
   NDJSON stream line by line and yields OpenAI-format chunks (`delta` with the new text; the same
   `id` on every chunk; `finish_reason` on the last one). The route pulls the first chunk itself
   (`anext`) before responding, so errors that happen before any output still return
   404 / 502 / 504. It then returns a `StreamingResponse` that sends each chunk as an SSE event
   (`data: {...}`) and ends with `data: [DONE]`. If the provider fails mid-stream, the 200 status has
   already been sent, so an error event is sent instead and the stream ends without `[DONE]`.

## 5. Components

| File | Responsibility |
|---|---|
| `app/main.py` | Creates the app and the provider; defines routes (`/health`, `/v1/chat/completions`); chooses full or streamed responses; formats SSE events; maps provider errors to HTTP status codes; closes the provider on shutdown (`lifespan`). |
| `app/schemas.py` | Pydantic models for the OpenAI request, response and streaming chunk formats; used to validate requests. |
| `app/config.py` | Loads settings (`OLLAMA_URL`, `REQUEST_TIMEOUT`) from env vars, `.env` or defaults. |
| `app/providers/base.py` | The `Provider` contract (abstract `async chat()` and `chat_stream()`, plus `close()`) and the gateway error types. |
| `app/providers/ollama.py` | `OllamaProvider`: translates requests and responses, calls Ollama with a shared HTTP client (normal and streaming), converts httpx errors into gateway errors. |
| `tests/` | Unit tests for translation and API tests using fake providers. |

## 6. Error handling

| What went wrong | Gateway error | HTTP status | Whose fault |
|---|---|---|---|
| Invalid request body (missing field, bad role) | (FastAPI validation) | 422 | Client |
| Requested model does not exist | `ModelNotFound` | 404 | Client |
| Ollama not running / unreachable / returned a 5xx | `ProviderUnavailable` | 502 | Provider |
| Ollama slower than `REQUEST_TIMEOUT` | `ProviderTimeout` | 504 | Provider |
| Provider fails after streaming started | `ProviderError` | 200 already sent → error event in the stream | Provider |

Each provider converts its own library's errors into these types, so routes never depend on a
provider's internals. Rule: blame whoever caused the problem; clients should retry 5xx, never 4xx.
When streaming, `REQUEST_TIMEOUT` applies to the wait between chunks, not to the whole answer.

## 7. Decisions

| # | Decision | Why | Alternative rejected |
|---|---|---|---|
| D1 | Ollama runs natively on the Mac; the gateway reaches it via `host.docker.internal` when in Docker | Containers on macOS can't use the Apple GPU, so Ollama in Docker is CPU-only and much slower | Ollama in a container (kept as an option for CI/Linux) |
| D2 | `llama3.2:3b` for development | The project is about infrastructure, not answer quality; a small model keeps tests and load tests fast | Larger 8B models |
| D3 | Async throughout (FastAPI, httpx; later async Redis and Postgres) | The gateway mostly waits on the network; one blocking call would freeze every request | Sync frameworks with a thread per request |
| D4 | Python 3.14 in a project venv, versions pinned with `pip freeze` | Brand-new Python releases can lack ready-made packages; pinned versions make CI and Docker match local | Shared system Python, unpinned versions |
| D5 | Adapter pattern: our own OpenAI-format models, each provider translates to and from its native API | Same response, usage and errors for every provider, without trusting each provider's compatibility layer | Pass-through to Ollama's own `/v1` endpoint |

## 8. Testing

- **Unit tests** (`tests/test_ollama_translation.py`) check request and response translation using
  fixed fake Ollama data.
- **API tests** (`tests/test_api.py`) use FastAPI's `TestClient` and replace the real provider with a
  `FakeProvider` via `monkeypatch`, covering `/health`, a successful chat, 422 validation, and the
  404 / 502 / 504 error mapping.
- **Streaming tests** check SSE output and `[DONE]`, an error before the first chunk (→ 404), and an
  error mid-stream (→ error event, no `[DONE]`), using fake providers.
- **No test calls Ollama:** tests are fast and deterministic (LLM output is random), run in CI without
  a GPU, and a failure always points at our own code.
- **CI** (GitHub Actions) runs the tests, builds the Docker image and smoke-tests `/health` on every
  pull request and push to `main`.
- Manual end-to-end checks: `scripts/try_openai_sdk.py` and `scripts/try_openai_stream.py` (official
  OpenAI SDK), `scripts/try_stream.py` (provider streaming directly).

Run: `python -m pytest -v`

## 9. Planned

- **Week 2:** API keys per client, Postgres request logging.
- **Week 3:** Redis rate limiter and exact-match cache, more providers (Gemini, Groq, OpenAI), routing by model, retries, fallback, circuit breaker.
- **Week 4:** semantic cache, metrics endpoint, React dashboard, load test.
- **Week 5:** chaos test, deployment, README with benchmarks, demo video.