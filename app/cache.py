import hashlib
import json
import logging

from redis.exceptions import RedisError

from app.config import settings
from app.redis_client import redis
from app.schemas import ChatCompletionRequest, ChatCompletionResponse

logger = logging.getLogger(__name__)


def is_cacheable(request: ChatCompletionRequest) -> bool:
    return not request.stream and request.temperature == 0


def cache_key(api_key_id: int, request: ChatCompletionRequest) -> str:
    payload = request.model_dump(include={"model", "messages", "temperature", "max_tokens"})
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    return f"cache:{api_key_id}:{digest}"


async def get_cached(key: str) -> ChatCompletionResponse | None:
    try:
        data = await redis.get(key)
    except RedisError:
        logger.warning("Cache unavailable, skipping lookup", exc_info=True)
        return None
    if data is None:
        return None
    return ChatCompletionResponse.model_validate_json(data)


async def set_cached(key: str, response: ChatCompletionResponse) -> None:
    try:
        await redis.set(key, response.model_dump_json(), ex=settings.cache_ttl_seconds)
    except RedisError:
        logger.warning("Cache unavailable, response not stored", exc_info=True)