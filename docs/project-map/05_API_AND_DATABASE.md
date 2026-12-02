# 05 — API и базы данных

## Внешние API (исходящие)

### LLM (OpenAI-совместимый chat completions)

- Реализация: `core/llm/openai_compatible.py::OpenAICompatibleClient` (обёртка над
  `openai.AsyncOpenAI`).
- Метод: `POST {base_url}/chat/completions` (через клиент openai), с `tools`,
  `temperature`, `max_tokens`, `max_retries`, `timeout`.
- Адрес по умолчанию: `http://localhost:4000/v1` — LiteLLM Proxy. Поле `model`
  профиля — имя алиаса из `litellm_config.yaml`; ключ — `LITELLM_API_KEY`.
- В теле запроса передаётся `extra_body.metadata`: `task_id`, `session_id`,
  `source`, `interface`, `model_profile`, `call_purpose`, `step` (из
  `observability/context.py::gateway_metadata`). Прямые адреса провайдеров
  отклоняются `GatewayPolicy` при `resolve`/`check`/`add`.
- Вход: список сообщений (system/user/assistant/tool) + список `ToolSpec`.
- Выход: `LLMResponse(message, usage, model, reasoning)`.
- Профили моделей: `models.toml` (файловые) + SQLite (пользовательские). Ключи
  берутся из `api_key_env` или зашифрованного хранилища.
- Проверка модели: `core/models/validation.py::check_profile` — запрос с
  инструментом `ping` и проверка, что модель вызвала инструмент.

### Embedding API (OpenAI-совместимый)

- Реализация: `memory/embedder.py::OpenAICompatibleEmbedder` (httpx, запрос к шлюзу).
- Метод: `POST {base_url}/v1/embeddings`, заголовок `Authorization: Bearer <key>`,
  тело `{"model", "input": [texts], "metadata": {...}}`.
- Профили: `embeddings.toml` (`default = "bge_m3"`), `base_url` — корень шлюза
  `http://localhost:4000`, `model` — алиас из `litellm_config.yaml`. Префиксы
  query/document для моделей вроде `nomic-embed-text`. При старте адрес проверяется
  той же `GatewayPolicy`.

### Метрики и трассы шлюза

- `GET http://localhost:4000/metrics` — Prometheus-метрики LiteLLM (`litellm_*`).
  Включаются callback `prometheus`; внутренний scrape идёт из `prometheus.yml`
  job `litellm`, без авторизации внутри Docker-сети
  (`require_auth_for_metrics_endpoint: false`).
- OTLP-спаны шлюза уходят в `otel-collector:4318` (callback `otel`) с
  `service.name=litellm-proxy` и `openinference.project.name=litellm-gateway`,
  поэтому в Phoenix они лежат отдельно от клиентского проекта `ai-assistant`.
- Клиентские метрики `assistant_*` приходят через Collector (job `assistant`).

### Веб-поиск

- `web_search`: два провайдера в `tools_builtin/web.py::PROVIDERS`:
  - Bing: `GET https://www.bing.com/search?format=rss&adlt=strict&q=<query>` (RSS/XML).
  - Mwmbl: `GET https://api.mwmbl.org/api/v1/search/?s=<query>` (JSON).
- `web_read`: загрузка страниц (HTTP/HTTPS, только публичные адреса), ограничения в
  `tools_builtin/web_pages.py` (MAX_BYTES=1 МБ, MAX_REDIRECTS=4, media types
  text/html|application/xhtml+xml|text/plain).

### Telegram Bot API

- Реализация: `interfaces/telegram.py` на базе `aiogram` (`Bot`, `Dispatcher`,
  long polling). Inline-подтверждения через `callback_query` с `data="approval:<key>:yes|no"`.
- Требует `ASSISTANT_TELEGRAM_BOT_TOKEN` и `ASSISTANT_TELEGRAM_OWNER_ID`.
- `interfaces/telegram_smoke.py` — отдельный проверочный бот.

## Базы данных / хранилища (локальные)

Все пути — внутри `ASSISTANT_DATA_DIR` (по умолчанию `.assistant/`).

### 1. `sessions.db` — история диалогов (SQLite)

Реализация: `harness/sessions.py::SqliteSessionStore`.

```sql
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    payload TEXT NOT NULL          -- JSON сообщения Message
);
CREATE INDEX idx_messages_session ON messages(session_id, id);
```

Операции: `load(session_id)` (по `ORDER BY id`), `append`, `clear`.
Также есть `InMemorySessionStore` для тестов.

### 2. `models.db` — пользовательские профили моделей (SQLite)

Реализация: `core/models/stores.py::SqliteProfileStore`.

```sql
CREATE TABLE model_profiles (
    name TEXT PRIMARY KEY,
    payload TEXT NOT NULL,         -- JSON профиля ModelProfile
    api_key_encrypted TEXT         -- Fernet-шифрованный ключ (опционально)
);
CREATE TABLE registry_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL            -- например, default_model
);
```

Ключи шифруются `SecretBox` (Fernet) мастер-ключом `ASSISTANT_SECRET_KEY`.
Без мастер-ключа ключи не сохраняются (`MissingSecretKeyError`).

### 3. `chroma_memory/` — векторная память (ChromaDB)

Реализация: `memory/store.py::ChromaMemoryStore` (`chromadb.PersistentClient`).

- Коллекция: `agent_memory` (имя из `memory_collection_name`), метрика
  `hnsw:space = "cosine"`.
- Метаданные коллекции: `embedding_signature` — сигнатура embedding-модели; при
  смене модели — переиндексация.
- Записи: `id` (12 hex), `document` (текст факта), `embedding` (вектор),
  `metadata` (`category`, `instruction`, `tags` (JSON), `session_id`, `task_text`,
  `created_at`).
- ChromaDB — единственный источник истины памяти (нет дублирующего SQLite).

### 4. `traces/<task_id>.jsonl` — трейсы запусков

Реализация: `harness/tracing.py::JsonlTracer`. Каждая строка — JSON одного
`AgentEvent` (сериализация `AGENT_EVENT_ADAPTER`). Чтение — `read_trace(path)`.

## Локальная конфигурация

| Файл | Назначение |
|---|---|
| `.env` | секреты и настройки (не в git), префикс `ASSISTANT_` |
| `.env.example` | образец: ключи, `ASSISTANT_WEB_*` |
| `models.toml` | профили LLM (`default`, `[models.*]`) |
| `embeddings.toml` | профили эмбеддингов (`default`, `[embedders.*]`) |

Полный список переменных окружения — в `README.md` (раздел «Переменные
окружения») и в `config.py::Settings`.

## Схема данных (кратко)

```mermaid
erDiagram
    MESSAGES ||--o{ SESSION : "session_id"
    MODEL_PROFILES ||--o{ REGISTRY_SETTINGS : "default_model"
    CHROMA_MEMORY {
        string id PK
        string document
        float[] embedding
        string category
        string instruction
        string tags
        string session_id
        string task_text
        string created_at
    }
```
