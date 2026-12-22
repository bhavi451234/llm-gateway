from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_url: str = "http://localhost:11434"
    request_timeout: float = 60.0
    database_url: str = "postgresql+asyncpg://gateway:change-me@localhost:5432/gateway"
    redis_url: str = "redis://localhost:6379/0"
    rate_limit_capacity: int = 10
    rate_limit_per_minute: float = 10.0
    cache_ttl_seconds: int = 3600


settings = Settings()