from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    chat_model_api_key: str = "ollama"
    chat_model: str = "qwen2.5:7b"
    chat_model_provider: str = "openai"
    chat_model_base_url: str = "http://127.0.0.1:11434/v1"
    llm_max_output_tokens: int = 2048
    llm_timeout: int = 300
    embedding_model: str = "nomic-embed-text"
    embedding_dimensions: int = 768
    database_url: str

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
