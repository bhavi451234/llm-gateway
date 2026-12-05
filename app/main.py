from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.config import settings
from app.providers.base import ModelNotFound, ProviderTimeout, ProviderUnavailable
from app.providers.ollama import OllamaProvider
from app.schemas import ChatCompletionRequest, ChatCompletionResponse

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


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse:
    try:
        return await provider.chat(request)
    except ModelNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ProviderTimeout as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except ProviderUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc