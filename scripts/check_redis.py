import asyncio

from app.redis_client import redis


async def main() -> None:
    print("PING ->", await redis.ping())
    await redis.set("demo", "hello", ex=30)
    print("GET demo ->", await redis.get("demo"))
    print("INCR visits ->", await redis.incr("visits"))
    await redis.aclose()


asyncio.run(main())