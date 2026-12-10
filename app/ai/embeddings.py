from functools import cache

from openai import OpenAI

from app.config import settings


@cache
def _client() -> OpenAI:
    return OpenAI(
        api_key=settings.chat_model_api_key,
        base_url=settings.chat_model_base_url,
    )


def embed(texts: list[str]) -> list[list[float]]:
    # Ollama и часть локальных моделей не принимают dimensions —
    # передаём параметр только если он реально нужен провайдеру.
    kwargs = {
        "model": settings.embedding_model,
        "input": texts,
    }
    if settings.embedding_dimensions and "openrouter.ai" in (
        settings.chat_model_base_url or ""
    ):
        kwargs["dimensions"] = settings.embedding_dimensions

    response = _client().embeddings.create(**kwargs)
    vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
    if vectors and len(vectors[0]) != settings.embedding_dimensions:
        raise ValueError(
            f"Embedding size {len(vectors[0])} != EMBEDDING_DIMENSIONS "
            f"{settings.embedding_dimensions}"
        )
    return vectors
