import time
import uuid

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    Usage,
)

from app.config import settings


app = FastAPI(title="LLM Gateway")


class HealthResponse(BaseModel):
    status: str


@app.get("/health")
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


def to_ollama_payload(request: ChatCompletionRequest) -> dict:
    options = {}
    if request.temperature is not None:
        options["temperature"] = request.temperature
    if request.max_tokens is not None:
        options["num_predict"] = request.max_tokens

    return {
        "model": request.model,
        "messages": [message.model_dump() for message in request.messages],
        "stream": False,
        "options": options,
    }


def from_ollama_response(data: dict, model: str) -> ChatCompletionResponse:
    prompt_tokens = data.get("prompt_eval_count", 0)
    completion_tokens = data.get("eval_count", 0)

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
        model=model,
        choices=[
            Choice(
                index=0,
                message=ChatMessage(role="assistant", content=data["message"]["content"]),
                finish_reason=data.get("done_reason", "stop"),
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse:
    payload = to_ollama_payload(request)

    try:
        async with httpx.AsyncClient(timeout=settings.request_timeout) as client:
            response = await client.post(f"{settings.ollama_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
    except httpx.ConnectError:
        raise HTTPException(status_code=502, detail="Ollama is unavailable")
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Ollama timed out")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise HTTPException(status_code=404, detail=f"Model '{request.model}' not found")
        raise HTTPException(
            status_code=502,
            detail=f"Ollama returned {exc.response.status_code}: {exc.response.text}",
        )

    return from_ollama_response(data, request.model)