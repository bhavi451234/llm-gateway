import asyncio

from redis.exceptions import ConnectionError as RedisConnectionError

from app import cache
from app.schemas import ChatCompletionRequest, ChatCompletionResponse

MESSAGES = [{"role": "user", "content": "Hi"}]

RESPONSE = ChatCompletionResponse.model_validate({
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 1,
    "model": "llama3.2:3b",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
})


def make_request(**overrides) -> ChatCompletionRequest:
    data = {"model": "llama3.2:3b", "messages": MESSAGES, "temperature": 0}
    data.update(overrides)
    return ChatCompletionRequest.model_validate(data)


def test_only_non_streaming_zero_temperature_is_cacheable():
    assert cache.is_cacheable(make_request())
    assert not cache.is_cacheable(make_request(temperature=0.9))
    assert not cache.is_cacheable(make_request(temperature=None))
    assert not cache.is_cacheable(make_request(stream=True))


def test_key_ignores_field_order_but_not_content():
    key = cache.cache_key(1, make_request())
    reordered = ChatCompletionRequest.model_validate(
        {"temperature": 0, "messages": MESSAGES, "model": "llama3.2:3b"}
    )
    assert key.startswith("cache:1:")
    assert key == cache.cache_key(1, reordered)
    assert key != cache.cache_key(1, make_request(max_tokens=5))


def test_key_is_per_api_key():
    assert cache.cache_key(1, make_request()) != cache.cache_key(2, make_request())


class BrokenRedis:
    async def get(self, key):
        raise RedisConnectionError("down")

    async def set(self, key, value, ex):
        raise RedisConnectionError("down")


def test_redis_down_lookup_counts_as_miss(monkeypatch, caplog):
    monkeypatch.setattr(cache, "redis", BrokenRedis())
    assert asyncio.run(cache.get_cached("cache:1:abc")) is None
    assert "Cache unavailable" in caplog.text


def test_redis_down_store_does_not_raise(monkeypatch, caplog):
    monkeypatch.setattr(cache, "redis", BrokenRedis())
    asyncio.run(cache.set_cached("cache:1:abc", RESPONSE))
    assert "Cache unavailable" in caplog.text