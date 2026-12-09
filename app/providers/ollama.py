import json
import time
import uuid
from collections.abc import AsyncIterator

import httpx

from app.providers.base import (
    ModelNotFound,
    Provider,
    ProviderTimeout,
    ProviderUnavailable,
)
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ChunkChoice,
    DeltaMessage,
    Usage,
)


class OllamaProvider(Provider):
    def __init__(self, base_url: str, timeout: float) -> None:
        self.client = httpx.AsyncClient(base_url=base_url, timeout=timeout)

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        payload = self._to_ollama_payload(request)

        try:
            response = await self.client.post("/api/chat", json=payload)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise ProviderUnavailable("Ollama is unavailable") from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("Ollama timed out") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise ModelNotFound(f"Model '{request.model}' not found") from exc
            raise ProviderUnavailable(f"Ollama returned {exc.response.status_code}") from exc

        return self._from_ollama_response(response.json(), request.model)

    async def chat_stream(self, request: ChatCompletionRequest) -> AsyncIterator[ChatCompletionChunk]:
        payload = self._to_ollama_payload(request)
        payload["stream"] = True

        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        is_first = True

        try:
            async with self.client.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code == 404:
                    raise ModelNotFound(f"Model '{request.model}' not found")
                if response.status_code >= 400:
                    raise ProviderUnavailable(f"Ollama returned {response.status_code}")

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)

                    if data.get("done"):
                        yield self._chunk(
                            chunk_id, created, request.model, DeltaMessage(), data.get("done_reason", "stop")
                        )
                        break

                    delta = DeltaMessage(content=data["message"]["content"])
                    if is_first:
                        delta.role = "assistant"
                        is_first = False
                    yield self._chunk(chunk_id, created, request.model, delta, None)
        except httpx.ConnectError as exc:
            raise ProviderUnavailable("Ollama is unavailable") from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("Ollama timed out") from exc
     

    async def close(self) -> None:
        await self.client.aclose()

    @staticmethod
    def _to_ollama_payload(request: ChatCompletionRequest) -> dict:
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

    @staticmethod
    def _from_ollama_response(data: dict, model: str) -> ChatCompletionResponse:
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

    @staticmethod
    def _chunk(
        chunk_id: str, created: int, model: str, delta: DeltaMessage, finish_reason: str | None
    ) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id=chunk_id,
            created=created,
            model=model,
            choices=[ChunkChoice(index=0, delta=delta, finish_reason=finish_reason)],
        )