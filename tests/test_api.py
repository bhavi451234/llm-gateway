import pytest
from fastapi.testclient import TestClient

from app.request_log import LogEntry

import json

from app.auth import require_api_key
from app.models import ApiKey

from app.rate_limit import enforce_rate_limit

from redis.exceptions import ConnectionError as RedisConnectionError

from app import rate_limit
from app.rate_limit import RateLimitResult

import app.main as main
from app.providers.base import ModelNotFound, Provider, ProviderTimeout, ProviderUnavailable
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ChunkChoice,
    DeltaMessage,
    Usage,
)
client = TestClient(main.app)

BODY = {"model": "llama3.2:3b", "messages": [{"role": "user", "content": "hi"}]}


class FakeProvider(Provider):
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    async def chat(self, request):
        if self.error is not None:
            raise self.error
        return ChatCompletionResponse(
            id="chatcmpl-test",
            created=0,
            model=request.model,
            choices=[
                Choice(
                    index=0,
                    message=ChatMessage(role="assistant", content="fake reply"),
                    finish_reason="stop",
                )
            ],
            usage=Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
        )

    async def chat_stream(self, request):
        if self.error is not None:
            raise self.error
        yield ChatCompletionChunk(
            id="chatcmpl-test",
            created=0,
            model=request.model,
            choices=[ChunkChoice(index=0, delta=DeltaMessage(role="assistant", content="fake reply"))],
        )

class FakeLogger:
    def __init__(self) -> None:
        self.entries: list[LogEntry] = []

    async def log(self, entry: LogEntry) -> None:
        self.entries.append(entry)

FAKE_KEY = ApiKey(id=1, name="test", key_hash="x" * 64, key_prefix="sk-gw-test")


@pytest.fixture(autouse=True)
def authenticated():
    main.app.dependency_overrides[require_api_key] = lambda: FAKE_KEY
    main.app.dependency_overrides[enforce_rate_limit] = lambda: None
    yield
    main.app.dependency_overrides.clear()

@pytest.fixture(autouse=True)
def fake_logger(monkeypatch):
    logger = FakeLogger()
    monkeypatch.setattr(main, "request_logger", logger)
    return logger

def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_returns_provider_response(monkeypatch):
    monkeypatch.setattr(main, "provider", FakeProvider())

    response = client.post("/v1/chat/completions", json=BODY)

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "fake reply"


def test_missing_model_returns_422():
    response = client.post("/v1/chat/completions", json={"messages": []})

    assert response.status_code == 422


@pytest.mark.parametrize(
    "error, expected_status",
    [
        (ModelNotFound("Model 'x' not found"), 404),
        (ProviderTimeout("Ollama timed out"), 504),
        (ProviderUnavailable("Ollama is unavailable"), 502),
    ],
)
def test_provider_errors_map_to_status_codes(monkeypatch, error, expected_status):
    monkeypatch.setattr(main, "provider", FakeProvider(error=error))

    response = client.post("/v1/chat/completions", json=BODY)

    assert response.status_code == expected_status
    assert response.json()["detail"] == str(error)


STREAM_BODY = {**BODY, "stream": True}


def parse_sse(text: str) -> list[str]:
    return [event.removeprefix("data: ") for event in text.split("\n\n") if event]


class FailsMidStreamProvider(FakeProvider):
    async def chat_stream(self, request):
        yield ChatCompletionChunk(
            id="chatcmpl-test",
            created=0,
            model=request.model,
            choices=[ChunkChoice(index=0, delta=DeltaMessage(role="assistant", content="partial"))],
        )
        raise ProviderUnavailable("Ollama is unavailable")


def test_stream_returns_sse_chunks(monkeypatch):
    monkeypatch.setattr(main, "provider", FakeProvider())

    response = client.post("/v1/chat/completions", json=STREAM_BODY)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    first = json.loads(events[0])
    assert first["object"] == "chat.completion.chunk"
    assert first["choices"][0]["delta"]["content"] == "fake reply"
    assert events[-1] == "[DONE]"


def test_stream_error_before_first_chunk_returns_http_error(monkeypatch):
    monkeypatch.setattr(main, "provider", FakeProvider(error=ModelNotFound("Model 'x' not found")))

    response = client.post("/v1/chat/completions", json=STREAM_BODY)

    assert response.status_code == 404
    assert response.json()["detail"] == "Model 'x' not found"


def test_stream_error_mid_stream_sends_error_event(monkeypatch):
    monkeypatch.setattr(main, "provider", FailsMidStreamProvider())

    response = client.post("/v1/chat/completions", json=STREAM_BODY)

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert json.loads(events[0])["choices"][0]["delta"]["content"] == "partial"
    assert json.loads(events[-1])["error"]["message"] == "Ollama is unavailable"
    assert "[DONE]" not in events


def test_successful_chat_is_logged(fake_logger, monkeypatch):
    monkeypatch.setattr(main, "provider", FakeProvider())

    client.post("/v1/chat/completions", json=BODY)

    assert len(fake_logger.entries) == 1
    entry = fake_logger.entries[0]
    assert entry.model == "llama3.2:3b"
    assert entry.stream is False
    assert entry.status_code == 200
    assert entry.prompt_tokens == 1
    assert entry.completion_tokens == 2
    assert entry.error is None
    assert entry.api_key_id == 1


def test_provider_error_is_logged(fake_logger, monkeypatch):
    monkeypatch.setattr(main, "provider", FakeProvider(error=ProviderTimeout("Ollama timed out")))

    client.post("/v1/chat/completions", json=BODY)

    entry = fake_logger.entries[0]
    assert entry.status_code == 504
    assert entry.error == "Ollama timed out"


def test_stream_is_logged_without_tokens(fake_logger, monkeypatch):
    monkeypatch.setattr(main, "provider", FakeProvider())

    client.post("/v1/chat/completions", json=STREAM_BODY)

    entry = fake_logger.entries[0]
    assert entry.stream is True
    assert entry.status_code == 200
    assert entry.prompt_tokens is None
    assert entry.error is None


def test_mid_stream_error_is_logged(fake_logger, monkeypatch):
    monkeypatch.setattr(main, "provider", FailsMidStreamProvider())

    client.post("/v1/chat/completions", json=STREAM_BODY)

    entry = fake_logger.entries[0]
    assert entry.status_code == 200
    assert entry.error == "Ollama is unavailable"



RATE_LIMIT_BODY = {"model": "llama3.2:3b", "messages": [{"role": "user", "content": "Hi"}]}


def fake_check_rate_limit(result=None, error=None):
    async def fake(api_key_id, capacity, refill_per_minute):
        if error is not None:
            raise error
        return result
    return fake


class MustNotBeCalledProvider:
    async def chat(self, request):
        raise AssertionError("provider must not be called")

    def chat_stream(self, request):
        raise AssertionError("provider must not be called")


def test_allowed_request_has_rate_limit_headers(monkeypatch):
    main.app.dependency_overrides.pop(enforce_rate_limit)
    allowed = RateLimitResult(allowed=True, limit=10, remaining=7, retry_after=0)
    monkeypatch.setattr(rate_limit, "check_rate_limit", fake_check_rate_limit(result=allowed))
    monkeypatch.setattr(main, "provider", FakeProvider())

    response = TestClient(main.app).post("/v1/chat/completions", json=RATE_LIMIT_BODY)

    assert response.status_code == 200
    assert response.headers["X-RateLimit-Limit"] == "10"
    assert response.headers["X-RateLimit-Remaining"] == "7"


def test_empty_bucket_returns_429_without_calling_provider(monkeypatch):
    main.app.dependency_overrides.pop(enforce_rate_limit)
    refused = RateLimitResult(allowed=False, limit=10, remaining=0, retry_after=6)
    monkeypatch.setattr(rate_limit, "check_rate_limit", fake_check_rate_limit(result=refused))
    monkeypatch.setattr(main, "provider", MustNotBeCalledProvider())

    response = TestClient(main.app).post("/v1/chat/completions", json=RATE_LIMIT_BODY)

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "6"
    assert response.headers["X-RateLimit-Remaining"] == "0"


def test_redis_down_fails_open(monkeypatch, caplog):
    main.app.dependency_overrides.pop(enforce_rate_limit)
    monkeypatch.setattr(
        rate_limit, "check_rate_limit", fake_check_rate_limit(error=RedisConnectionError("down"))
    )
    monkeypatch.setattr(main, "provider", FakeProvider())

    response = TestClient(main.app).post("/v1/chat/completions", json=RATE_LIMIT_BODY)

    assert response.status_code == 200
    assert "X-RateLimit-Limit" not in response.headers
    assert "Rate limiter unavailable" in caplog.text