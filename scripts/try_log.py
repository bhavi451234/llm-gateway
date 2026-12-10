import asyncio

from app.db import engine
from app.request_log import LogEntry, RequestLogger


async def main() -> None:
    entry = LogEntry(
        model="llama3.2:3b",
        provider="ollama",
        stream=False,
        status_code=200,
        latency_ms=850,
        prompt_tokens=31,
        completion_tokens=8,
    )
    await RequestLogger().log(entry)
    await engine.dispose()
    print("done")


asyncio.run(main())