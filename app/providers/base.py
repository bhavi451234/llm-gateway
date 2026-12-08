from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from app.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse

class ProviderError(Exception):
    """Base class for errors raised by any provider."""


class ProviderUnavailable(ProviderError):
    """The provider could not be reached or returned a server error."""


class ProviderTimeout(ProviderError):
    """The provider took too long to respond."""


class ModelNotFound(ProviderError):
    """The requested model does not exist on this provider."""


class Provider(ABC):
    @abstractmethod
    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Send a chat request and return an OpenAI-format response."""

    @abstractmethod
    def chat_stream(self, request: ChatCompletionRequest) -> AsyncIterator[ChatCompletionChunk]:
        """Send a chat request and yield OpenAI-format chunks as they arrive."""

    async def close(self) -> None:
        """Release resources such as HTTP connections. Override if needed."""