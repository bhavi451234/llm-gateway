import asyncio
import sys

from app.auth import generate_api_key, hash_api_key
from app.db import SessionLocal, engine
from app.models import ApiKey


async def main(name: str) -> None:
    key = generate_api_key()

    async with SessionLocal() as session:
        session.add(ApiKey(name=name, key_hash=hash_api_key(key), key_prefix=key[:10]))
        await session.commit()
    await engine.dispose()

    print(f"Created API key for '{name}':")
    print(key)
    print("Save it now. It will not be shown again.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m scripts.create_api_key <name>")
        sys.exit(1)
    asyncio.run(main(sys.argv[1]))