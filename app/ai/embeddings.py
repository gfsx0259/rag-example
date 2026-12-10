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
    response = _client().embeddings.create(
        model=settings.embedding_model,
        input=texts,
        dimensions=settings.embedding_dimensions,
    )
    return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
