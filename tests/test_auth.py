from fastapi.testclient import TestClient

import app.auth as auth
import app.main as main
from app.auth import KEY_PREFIX, generate_api_key, hash_api_key

client = TestClient(main.app)

BODY = {"model": "llama3.2:3b", "messages": [{"role": "user", "content": "hi"}]}


def test_missing_key_returns_401():
    response = client.post("/v1/chat/completions", json=BODY)

    assert response.status_code == 401
    assert response.json()["detail"] == "Missing API key"


def test_invalid_key_returns_401(monkeypatch):
    async def no_matching_key(key):
        return None

    monkeypatch.setattr(auth, "find_api_key", no_matching_key)

    response = client.post(
        "/v1/chat/completions", json=BODY, headers={"Authorization": "Bearer sk-gw-wrong"}
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid API key"


def test_database_error_returns_503(monkeypatch):
    async def broken_lookup(key):
        raise ConnectionError("database is down")

    monkeypatch.setattr(auth, "find_api_key", broken_lookup)

    response = client.post(
        "/v1/chat/completions", json=BODY, headers={"Authorization": "Bearer sk-gw-anything"}
    )

    assert response.status_code == 503


def test_health_needs_no_key():
    assert client.get("/health").status_code == 200


def test_generated_keys_are_unique_and_prefixed():
    first = generate_api_key()
    second = generate_api_key()

    assert first != second
    assert first.startswith(KEY_PREFIX)


def test_hash_is_stable_and_64_chars():
    key = generate_api_key()

    assert hash_api_key(key) == hash_api_key(key)
    assert len(hash_api_key(key)) == 64
    assert hash_api_key(key) != hash_api_key(generate_api_key())