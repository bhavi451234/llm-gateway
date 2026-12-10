from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_url: str = "http://localhost:11434"
    request_timeout: float = 60.0
    database_url: str = "postgresql+asyncpg://gateway:change-me@localhost:5432/gateway"


settings = Settings()