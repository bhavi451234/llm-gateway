import asyncio

from app.rate_limit import check_rate_limit
from app.redis_client import redis


async def main() -> None:
    await redis.delete("ratelimit:999")
    for i in range(1, 13):
        result = await check_rate_limit(api_key_id=999, capacity=10, refill_per_minute=10)
        print(i, result)
    print("waiting 6 seconds...")
    await asyncio.sleep(6)
    print(13, await check_rate_limit(api_key_id=999, capacity=10, refill_per_minute=10))
    await redis.aclose()


asyncio.run(main())