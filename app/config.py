from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    chat_model_api_key: str
    chat_model_provider: str = "openai"
    chat_model_base_url: str = "https://openrouter.ai/api/v1"
    chat_model: str = "nvidia/nemotron-3.5-lightning:free"
    llm_max_output_tokens: int = 2048
    embedding_model: str = "nvidia/nemotron-3.5-embed-1b:free"
    embedding_dimensions: int = 768
    database_url: str

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
