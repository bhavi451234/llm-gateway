import asyncio

from app.cache import cache_key, get_cached, is_cacheable, set_cached
from app.redis_client import redis
from app.schemas import ChatCompletionRequest, ChatCompletionResponse

MESSAGES = [{"role": "user", "content": "Capital of France?"}]

FAKE_RESPONSE = ChatCompletionResponse.model_validate({
    "id": "chatcmpl-demo",
    "object": "chat.completion",
    "created": 1,
    "model": "llama3.2:3b",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
})


async def main() -> None:
    request = ChatCompletionRequest(model="llama3.2:3b", messages=MESSAGES, temperature=0)
    reordered = ChatCompletionRequest.model_validate(
        {"temperature": 0, "messages": MESSAGES, "model": "llama3.2:3b"}
    )
    hot = request.model_copy(update={"temperature": 0.9})

    print("1. cacheable (temp 0)?", is_cacheable(request))
    print("2. cacheable (temp 0.9)?", is_cacheable(hot))

    key = cache_key(999, request)
    print("3. key:", key)
    print("4. same key when fields are reordered?", key == cache_key(999, reordered))
    print("5. same key for another API key?", key == cache_key(1000, request))

    await redis.delete(key)
    print("6. before saving:", await get_cached(key))
    await set_cached(key, FAKE_RESPONSE)
    cached = await get_cached(key)
    print("7. after saving:", cached.choices[0].message.content)
    print("8. seconds left:", await redis.ttl(key))
    await redis.aclose()


asyncio.run(main())