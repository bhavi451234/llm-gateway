import asyncio

import httpx

OLLAMA_URL = "http://localhost:11434"


async def main() -> None:
    payload = {
        "model": "llama3.2:3b",
        "messages": [{"role": "user", "content": "Say hi in 5 words"}],
        "stream": False,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        response.raise_for_status()
        data = response.json()

    print(data["message"]["content"])
    print("prompt tokens:", data["prompt_eval_count"])
    print("output tokens:", data["eval_count"])
    print(f"total time: {data['total_duration'] / 1e9:.2f}s")


asyncio.run(main())