import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Depends, FastAPI, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.auth import require_api_key
from app.config import settings
from app.db import engine
from app.models import ApiKey
from app.providers.base import ModelNotFound, ProviderError, ProviderTimeout
from app.providers.ollama import OllamaProvider
from app.rate_limit import RateLimitResult, enforce_rate_limit, rate_limit_headers
from app.redis_client import redis
from app.request_log import LogEntry, RequestLogger
from app.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse
from app.cache import cache_key, get_cached, is_cacheable, set_cached

PROVIDER_NAME = "ollama"

provider = OllamaProvider(base_url=settings.ollama_url, timeout=settings.request_timeout)
request_logger = RequestLogger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await provider.close()
    await engine.dispose()
    await redis.aclose()


app = FastAPI(title="LLM Gateway", lifespan=lifespan)


class HealthResponse(BaseModel):
    status: str


@app.get("/health")
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


def elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def error_status(exc: ProviderError) -> int:
    if isinstance(exc, ModelNotFound):
        return 404
    if isinstance(exc, ProviderTimeout):
        return 504
    return 502


def format_sse(chunk: ChatCompletionChunk) -> str:
    return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"


async def sse_events(
    first_chunk: ChatCompletionChunk,
    chunks: AsyncIterator[ChatCompletionChunk],
    entry: LogEntry,
    start: float,
) -> AsyncIterator[str]:
    try:
        yield format_sse(first_chunk)
        async for chunk in chunks:
            yield format_sse(chunk)
        yield "data: [DONE]\n\n"
    except ProviderError as exc:
        entry.error = str(exc)
        error = {"error": {"message": str(exc), "type": "provider_error"}}
        yield f"data: {json.dumps(error)}\n\n"
    finally:
        entry.latency_ms = elapsed_ms(start)


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    background_tasks: BackgroundTasks,
    response: Response,
    api_key: ApiKey = Depends(require_api_key),
    rate_limit: RateLimitResult | None = Depends(enforce_rate_limit),
) -> ChatCompletionResponse | StreamingResponse | JSONResponse:
    start = time.perf_counter()
    headers = rate_limit_headers(rate_limit)
    response.headers.update(headers)
    entry = LogEntry(
        model=request.model,
        provider=PROVIDER_NAME,
        stream=request.stream,
        status_code=200,
        latency_ms=0,
        api_key_id=api_key.id,
    )
    background_tasks.add_task(request_logger.log, entry)
    try:
        if request.stream:
            chunks = provider.chat_stream(request)
            first_chunk = await anext(chunks)
            return StreamingResponse(
                sse_events(first_chunk, chunks, entry, start),
                media_type="text/event-stream",
                headers=headers,
            )

        redis_key = cache_key(api_key.id, request) if is_cacheable(request) else None
        if redis_key is not None:
            cached = await get_cached(redis_key)
            if cached is not None:
                entry.cache_hit = True
                entry.prompt_tokens = cached.usage.prompt_tokens
                entry.completion_tokens = cached.usage.completion_tokens
                entry.latency_ms = elapsed_ms(start)
                response.headers["X-Cache"] = "HIT"
                return cached
            response.headers["X-Cache"] = "MISS"

        result = await provider.chat(request)
        entry.prompt_tokens = result.usage.prompt_tokens
        entry.completion_tokens = result.usage.completion_tokens
        entry.latency_ms = elapsed_ms(start)
        if redis_key is not None:
            await set_cached(redis_key, result)
        return result
    except ProviderError as exc:
        entry.status_code = error_status(exc)
        entry.error = str(exc)
        entry.latency_ms = elapsed_ms(start)
        return JSONResponse(
            status_code=entry.status_code,
            content={"detail": str(exc)},
            headers=headers,
        )