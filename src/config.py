from typing import Optional

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, read from environment variables and an optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    OPENAI_API_KEY: Optional[SecretStr] = None
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_TEMPERATURE: float = Field(default=0.2, ge=0.0, le=2.0)
    LLM_MAX_TOKENS: Optional[int] = Field(default=None, gt=0)
    LLM_TIMEOUT_SECONDS: float = Field(default=60.0, gt=0)
    LLM_MAX_RETRIES: int = Field(default=2, ge=0)

    CHUNK_SIZE: int = Field(default=800, gt=0)
    CHUNK_OVERLAP: int = Field(default=150, ge=0)
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_BATCH_SIZE: int = Field(default=100, ge=1, le=2048)
    VECTOR_STORE_URL: str = "http://127.0.0.1:8000"
    VECTOR_STORE_COLLECTION: str = "career_documents"
    TOP_K: int = Field(default=5, ge=1)

    @model_validator(mode="after")
    def _check_chunk_overlap(self) -> "Settings":
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return self


settings = Settings()
