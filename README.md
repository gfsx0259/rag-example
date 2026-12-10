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
`CHAT_MODEL_PROVIDER` (сейчас локальная Ollama через OpenAI-compatible API).

## Стек

- FastAPI + Uvicorn
- SQLAlchemy + Alembic + `pgvector`
- `langchain` + `langchain-openai`
- Ollama: `qwen2.5:7b` + `nomic-embed-text`
- Open-Meteo для прогноза погоды (без API-ключа)

## Запуск

1. Убедись, что Ollama запущена (`ollama serve`) и есть модели:
   `ollama pull qwen2.5:7b` и `ollama pull nomic-embed-text`
2. Скопируй `.env.example` → `.env`
3. Подними базу: `docker compose up -d`
4. Установи зависимости: `pip install -r requirements.txt`
5. Миграции: `alembic upgrade head`
6. Проиндексируй документы: `python scripts/index_documents.py`
7. Запусти API: `uvicorn app.main:app --reload`

После смены embedding-модели очисти `chunks` и проиндексируй заново.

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

## Локальная Ollama без RTX 5080 (AMD / старое GPU)

Если нет свежей NVIDIA-карты, Ollama всё равно можно ускорить GPU.

Проверь, на чём сейчас крутится модель:

```bash
ollama ps
```

Если видишь `100% CPU` — модель на процессоре, ответы будут медленными и могут ловить `APITimeoutError`.

### AMD (например RX 570 / RX 580)

Для старых Polaris ROCm обычно не подходит. Рабочий путь — **Vulkan**.

1. Проверь, что GPU виден через Vulkan:

```bash
vulkaninfo --summary
```

Нужна строка вроде `AMD Radeon RX ... (RADV ...)`.

Пакеты (Ubuntu/Debian):

```bash
sudo apt install mesa-vulkan-drivers vulkan-tools
```

2. Пользователь сервиса `ollama` должен быть в группах `video` и `render`:

```bash
groups ollama
# при необходимости:
sudo usermod -aG video,render ollama
```

3. Включи Vulkan у сервиса Ollama:

```bash
sudo systemctl edit ollama.service
```

В override:

```ini
[Service]
Environment="OLLAMA_VULKAN=1"
```

4. Перезапусти и проверь:

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
ollama run qwen2.5:7b "привет"
ollama ps
```

Ожидаемо: `PROCESSOR` = `100% GPU` (или смесь GPU/CPU, если VRAM мало).

5. Для локальной Qwen на CPU/слабом GPU увеличь таймаут в `.env`:

```env
LLM_TIMEOUT=300
```

### Заметки

- `qwen2.5:7b` Q4 занимает ~4.5–5 GB — на 4–8 GB VRAM может влезть целиком или частично.
- Первый запрос после простоя дольше: модель ещё грузится в память.
- Если Vulkan капризничает, можно временно выключить: `Environment="OLLAMA_VULKAN=0"`.
