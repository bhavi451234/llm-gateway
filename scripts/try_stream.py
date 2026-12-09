import asyncio

from app.providers.ollama import OllamaProvider
from app.schemas import ChatCompletionRequest


async def main() -> None:
    provider = OllamaProvider(base_url="http://localhost:11434", timeout=60.0)
    request = ChatCompletionRequest(
        model="llama3.2:3b",
        messages=[{"role": "user", "content": "Count from one to ten in words"}],
    )

    async for chunk in provider.chat_stream(request):
        print(chunk.choices[0].delta.content or "", end="", flush=True)
    print()

    await provider.close()


asyncio.run(main())