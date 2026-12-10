# Agentic RAG example

Учебный агентский RAG на Python: поиск по своим документам + LLM с вызовом тулов.

## Что делает

1. Берёт тексты из `data/docs/`
2. Строит эмбеддинги через OpenRouter
3. Кладёт их в Postgres с `pgvector`
4. Отвечает через LangChain:
   - обычный RAG-chain (контекст сразу в промпт)
   - или агент с тулами (`search_base`, `get_weather`)

## Стек

- `openai` + OpenRouter (chat + embeddings)
- `langchain` + `langchain-openai`
- Postgres 17 + `pgvector` через Docker Compose
- Open-Meteo для прогноза погоды (без API-ключа)

## Запуск

1. Скопируй `.env.example` → `.env` и укажи `LLM_API_KEY`
2. Подними базу: `docker compose up -d`
3. Установи зависимости: `pip install -r requirements.txt`
4. Проиндексируй документы: `python main.py index`
5. Режимы:
   - `python main.py` — обычный RAG через LangChain
   - `python main.py search` — показать найденные чанки + ответ
   - `python main.py agent` — агент с тулами

Для reasoning-моделей (например Nemotron) держи `LLM_MAX_OUTPUT_TOKENS` повыше
(в `.env.example` стоит `2048`): иначе токены уходят в reasoning, а текст ответа
получается пустым (`finish_reason=length`).

## Тулы агента

- `search_base` — поиск по базе знаний
- `get_weather` — прогноз погоды для произвольного региона

## Документы

Сейчас в `data/docs/`: отмена подписки, лимиты API, webhooks.

Минимальный end-to-end RAG без UI и без чанкинга: один файл = один вектор.
