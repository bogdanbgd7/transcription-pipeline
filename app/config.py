"""Application configuration loaded from environment / .env file."""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    mock_mode: bool = False
    storage_dir: Path = Path("./storage")
    database_url: str = "sqlite:///./jobs.db"
    max_upload_mb: int = 25
    chunk_length_seconds: int = 600
    max_retries: int = 3

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()
settings.storage_dir.mkdir(parents=True, exist_ok=True)
