# RAG example

Учебный RAG-пример на Python: поиск по своим документам + ответ LLM на основе найденного контекста.

## Что делает

1. Берёт тексты из `data/docs/`
2. Строит эмбеддинги через OpenRouter
3. Кладёт их в Postgres с `pgvector`
4. По вопросу ищет ближайшие чанки и просит модель ответить только по этому контексту

## Стек

- `openai` + OpenRouter (chat + embeddings)
- Postgres 17 + `pgvector` через Docker Compose
- `psycopg`, `python-dotenv`

## Запуск

1. Скопируй `.env.example` → `.env` и укажи `LLM_API_KEY`
2. Подними базу: `docker compose up -d`
3. Установи зависимости: `pip install -r requirements.txt`
4. Проиндексируй документы: `python main.py index`
5. Запусти Q&A: `python main.py`

## Документы

Сейчас в `data/docs/`: отмена подписки, лимиты API, webhooks.

Минимальный end-to-end RAG без UI и без чанкинга: один файл = один вектор.
