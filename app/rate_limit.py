import logging
from dataclasses import dataclass

from fastapi import Depends, HTTPException
from redis.exceptions import RedisError

from app.auth import require_api_key
from app.config import settings
from app.models import ApiKey
from app.redis_client import redis

logger = logging.getLogger(__name__)

TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])

local time = redis.call("TIME")
local now = tonumber(time[1]) + tonumber(time[2]) / 1000000

local bucket = redis.call("HMGET", key, "tokens", "ts")
local tokens = tonumber(bucket[1])
local ts = tonumber(bucket[2])

if tokens == nil or ts == nil then
  tokens = capacity
  ts = now
end

local elapsed = math.max(0, now - ts)
tokens = math.min(capacity, tokens + elapsed * refill_rate)

local allowed = 0
local retry_after = 0
if tokens >= 1 then
  tokens = tokens - 1
  allowed = 1
else
  retry_after = math.ceil((1 - tokens) / refill_rate)
end

redis.call("HSET", key, "tokens", tokens, "ts", now)
redis.call("EXPIRE", key, math.ceil(capacity / refill_rate) + 1)

return {allowed, math.floor(tokens), retry_after}
"""

token_bucket = redis.register_script(TOKEN_BUCKET_LUA)


@dataclass
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int


async def check_rate_limit(api_key_id: int, capacity: int, refill_per_minute: float) -> RateLimitResult:
    refill_rate = refill_per_minute / 60
    allowed, remaining, retry_after = await token_bucket(
        keys=[f"ratelimit:{api_key_id}"],
        args=[capacity, refill_rate],
    )
    return RateLimitResult(
        allowed=bool(allowed),
        limit=capacity,
        remaining=remaining,
        retry_after=retry_after,
    )


def rate_limit_headers(result: RateLimitResult | None) -> dict[str, str]:
    if result is None:
        return {}
    return {
        "X-RateLimit-Limit": str(result.limit),
        "X-RateLimit-Remaining": str(result.remaining),
    }


async def enforce_rate_limit(api_key: ApiKey = Depends(require_api_key)) -> RateLimitResult | None:
    try:
        result = await check_rate_limit(
            api_key_id=api_key.id,
            capacity=settings.rate_limit_capacity,
            refill_per_minute=settings.rate_limit_per_minute,
        )
    except RedisError:
        logger.warning("Rate limiter unavailable, allowing request", exc_info=True)
        return None
    if not result.allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={**rate_limit_headers(result), "Retry-After": str(result.retry_after)},
        )
    return result