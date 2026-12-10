import asyncio

import app.request_log as request_log
from app.request_log import LogEntry, RequestLogger


def broken_session():
    raise ConnectionError("database is down")


def test_log_failure_does_not_raise(monkeypatch, caplog):
    monkeypatch.setattr(request_log, "SessionLocal", broken_session)
    entry = LogEntry(model="m", provider="ollama", stream=False, status_code=200, latency_ms=5)

    asyncio.run(RequestLogger().log(entry))

    assert "Failed to write request log" in caplog.text