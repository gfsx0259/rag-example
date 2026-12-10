# Agentic RAG example

Учебный агентский RAG на FastAPI: поиск по своим документам + LLM с вызовом тулов.

## Архитектура

```
app/
  ai/           # LLM, embeddings, prompts, agent + tools
  api/          # FastAPI роуты
  db/           # SQLAlchemy models/session
  repositories/ # доступ к таблице chunks
  schemas/      # Pydantic-схемы
  services/     # chat + knowledge
scripts/        # индексация документов
alembic/        # миграции
```

## Что делает

1. Берёт тексты из `data/docs/`
2. Строит эмбеддинги через OpenRouter
3. Кладёт их в Postgres с `pgvector`
4. Отвечает через LangChain:
   - `POST /ask` — обычный RAG-chain
   - `POST /agent` — агент с тулами (`search_base`, `get_weather`)

LLM поднимается через универсальный `init_chat_model`: провайдер задаётся
`CHAT_MODEL_PROVIDER` (у нас `openai` / OpenRouter).

## Стек

- FastAPI + Uvicorn
- SQLAlchemy + Alembic + `pgvector`
- `langchain` + `langchain-openai`
- Open-Meteo для прогноза погоды (без API-ключа)

## Запуск

1. Скопируй `.env.example` → `.env` и укажи `CHAT_MODEL_API_KEY`
2. Подними базу: `docker compose up -d`
3. Установи зависимости: `pip install -r requirements.txt`
4. Миграции: `alembic upgrade head`
5. Проиндексируй документы: `python scripts/index_documents.py`
6. Запусти API: `uvicorn app.main:app --reload`

Примеры:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Как отменить подписку?"}'

curl -X POST http://127.0.0.1:8000/agent \
  -H 'Content-Type: application/json' \
  -d '{"question":"Какая погода в Москве?"}'
```

## Тулы агента

- `search_base` — поиск по базе знаний
- `get_weather` — прогноз погоды для произвольного региона

Для reasoning-моделей (например Nemotron) держи `LLM_MAX_OUTPUT_TOKENS` повыше
(в `.env.example` стоит `2048`): иначе токены уходят в reasoning, а текст ответа
получается пустым (`finish_reason=length`).
