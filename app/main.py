import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.config import settings
from app.providers.base import ModelNotFound, ProviderError, ProviderTimeout
from app.providers.ollama import OllamaProvider
from app.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse

provider = OllamaProvider(base_url=settings.ollama_url, timeout=settings.request_timeout)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await provider.close()


app = FastAPI(title="LLM Gateway", lifespan=lifespan)


class HealthResponse(BaseModel):
    status: str


@app.get("/health")
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


def to_http_error(exc: ProviderError) -> HTTPException:
    if isinstance(exc, ModelNotFound):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ProviderTimeout):
        return HTTPException(status_code=504, detail=str(exc))
    return HTTPException(status_code=502, detail=str(exc))


def format_sse(chunk: ChatCompletionChunk) -> str:
    return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"


async def sse_events(
    first_chunk: ChatCompletionChunk, chunks: AsyncIterator[ChatCompletionChunk]
) -> AsyncIterator[str]:
    yield format_sse(first_chunk)
    try:
        async for chunk in chunks:
            yield format_sse(chunk)
    except ProviderError as exc:
        error = {"error": {"message": str(exc), "type": "provider_error"}}
        yield f"data: {json.dumps(error)}\n\n"
        return
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse | StreamingResponse:
    if request.stream:
        chunks = provider.chat_stream(request)
        try:
            first_chunk = await anext(chunks)
        except ProviderError as exc:
            raise to_http_error(exc) from exc
        return StreamingResponse(sse_events(first_chunk, chunks), media_type="text/event-stream")

    try:
        return await provider.chat(request)
    except ProviderError as exc:
        raise to_http_error(exc) from exc