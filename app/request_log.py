import logging
from dataclasses import asdict, dataclass

from app.db import SessionLocal
from app.models import RequestLog

logger = logging.getLogger(__name__)


@dataclass
class LogEntry:
    model: str
    provider: str
    stream: bool
    status_code: int
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None
    api_key_id: int | None = None
    cache_hit: bool = False


class RequestLogger:
    async def log(self, entry: LogEntry) -> None:
        try:
            async with SessionLocal() as session:
                session.add(RequestLog(**asdict(entry)))
                await session.commit()
        except Exception:
            logger.exception("Failed to write request log")