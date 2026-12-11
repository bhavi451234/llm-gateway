import hashlib
import secrets

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select

from app.db import SessionLocal
from app.models import ApiKey



KEY_PREFIX = "sk-gw-"

bearer_scheme = HTTPBearer(auto_error=False)


def generate_api_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


async def find_api_key(key: str) -> ApiKey | None:
    async with SessionLocal() as session:
        result = await session.execute(
            select(ApiKey).where(
                ApiKey.key_hash == hash_api_key(key),
                ApiKey.revoked_at.is_(None),
            )
        )
        return result.scalar_one_or_none()


async def require_api_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> ApiKey:
    if credentials is None:
        raise HTTPException(
            status_code=401, detail="Missing API key", headers={"WWW-Authenticate": "Bearer"}
        )

    try:
        api_key = await find_api_key(credentials.credentials)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Authentication is unavailable") from exc

    if api_key is None:
        raise HTTPException(
            status_code=401, detail="Invalid API key", headers={"WWW-Authenticate": "Bearer"}
        )
    return api_key