import asyncio

from sqlalchemy import text

from app.db import engine


async def main() -> None:
    async with engine.connect() as conn:
        result = await conn.execute(text("SELECT version()"))
        print(result.scalar())
    await engine.dispose()


asyncio.run(main())