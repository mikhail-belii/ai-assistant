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
- Профили: `embeddings.toml` (`default = "bge_m3"`), `model` — алиас из
  `litellm_config.yaml`. Адрес шлюза один для всех профилей
  (`ASSISTANT_GATEWAY_BASE_URL`, корень `http://localhost:4000` — `/v1` отбрасывается).
  Префиксы query/document для моделей вроде `nomic-embed-text`. При старте адрес
  проверяется той же `GatewayPolicy`.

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

- `web_search`: настроенные API имеют приоритет, резервные провайдеры заданы
  в `tools_builtin/web.py::PROVIDERS`.
  - Brave: `GET https://api.search.brave.com/res/v1/web/search`, авторизация
    через `X-Subscription-Token`, ответы `web.results`.
  - Tavily: `POST https://api.tavily.com/search`, авторизация через Bearer,
    ответы `results` в режиме `basic`.
  - Bing: `GET https://www.bing.com/search?format=rss&adlt=strict&q=<query>` (RSS/XML).
  - Mwmbl: `GET https://api.mwmbl.org/api/v1/search/?s=<query>` (JSON).
  - По умолчанию возвращает короткие выдержки из прочитанных страниц в `sources`.
    Режим `read_sources: false` возвращает только выдачу в `results`.
- `web_read`: загрузка страниц (HTTP/HTTPS, только публичные адреса), ограничения в
  `tools_builtin/web_pages.py` (MAX_BYTES=1 МБ, MAX_REDIRECTS=4, media types
  text/html|application/xhtml+xml|text/plain).

### Локальные MCP-серверы

`ASSISTANT_MCP_SERVERS` задаёт JSON-список серверов. `StdioMcpSession`
запускает команду на хосте и обменивается JSON-RPC через стандартные потоки.
При сборке реестра выполняется `tools/list`, для исполнения — `tools/call`.
Применяются схема аргументов и риск сервера (по умолчанию `dangerous`).
Настройка Docker для `run_command` не изолирует эти процессы.

### Поиск товаров

- `marketplace_search` использует общих провайдеров веб-поиска с запросом
  по домену Wildberries, Ozon или Яндекс Маркета и оставляет прямые
  ссылки на карточки. Площадки обрабатываются параллельно, на каждой читаются
  до двух отобранных карточек. Ответ 403 или распознанная капча приостанавливает
  чтение площадки на пять минут, ответ 429 учитывает `Retry-After` с запасной
  паузой в минуту. Пауза действует между задачами общего рантайма.
  Результаты индекса сохраняются. `open_in_store` содержит ссылку на найденную
  карточку или на поиск внутри площадки. CLI и Telegram выводят ссылки из
  результата инструмента.
- HTML читается с проверкой публичных адресов. Перенаправление проверяется
  по площадке и идентификатору карточки. Из разметки Product извлекаются
  цена, валюта и счётчики отзывов и оценок. Если метаданных нет, явно
  подписанные значения из поисковой выдачи помечаются отдельно.
  Предложения группируются для сравнения по GTIN или паре бренд и MPN,
  валюте и региону цены. Цены «от», по условной скидке и из индекса остаются
  в карточках. Для указанного города сравниваются цены с подтверждённым регионом.
- Поиск по артикулу начинается с официального адреса карточки Wildberries
  или Ozon либо с поиска на Яндекс Маркете. Сопоставляются ID в адресе и
  доступные метаданные SKU.
- Отметки площадки и рейтинг продавца читаются из выделенных блоков карточки
  и разметки предложения. Проверка отзывов подсчитывает упоминания оригинала
  и жалобы на возможную подделку в доступной выборке. При необходимости
  читается одна страница отзывов для первой карточки площадки.
- Опциональный `marketplace_reviews.py` запрашивает выборку отзывов Ozon по
  публичному ID карточки в MPSTATS Analytics API, если `ASSISTANT_MARKETPLACE_MPSTATS_TOKEN`
  задан и отзывов с витрины получить не удалось. Выборка помечается источником.

### Telegram Bot API

- Реализация: `interfaces/telegram.py` на базе `aiogram` (`Bot`, `Dispatcher`,
  long polling). Inline-подтверждения через `callback_query` с `data="approval:<key>:yes|no"`.
- Требует `ASSISTANT_TELEGRAM_BOT_TOKEN` и `ASSISTANT_TELEGRAM_OWNER_ID`.
- `interfaces/telegram_smoke.py` — отдельный проверочный бот.

### Google Calendar API

- `google_calendar.py` обращается к `/calendars/primary/events` и `/freeBusy`.
  Запрос списка ограничен диапазоном дат, поддерживает страницы и раскрывает
  повторяющиеся события в отдельные вхождения.
- Локальная авторизация использует OAuth 2.0 с PKCE. Для работы запрашиваются
  права `calendar.events.owned` и `calendar.freebusy`.
- Отмена проверяет выбранное событие повторным чтением и использует
  `If-Match` с версией события, чтобы исключить удаление изменённой записи.
  Для одного вхождения серии меняет его состояние на `cancelled`. При
  отмене всей серии удаляет родительскую запись после отдельной проверки.
- Создание серии передаёт правило `RRULE` и часовой пояс IANA. Google расширяет
  повторы в этом часовом поясе.

### GitHub MCP

- `AgentRuntime.submit` включает приватный режим при распознавании терминов Git
  или GitHub в запросе независимо от конфигурации клиента. Если интеграция
  недоступна, задача завершается подсказкой `/github status`. Короткие
  подтверждения и продолжения («подтверждаю», «продолжай», «слей», «опубликуй»)
  остаются в приватном режиме GitHub, пока в памяти есть свежая приватная
  история этой сессии.
- `github_mcp.py` подключается через Streamable HTTP к официальному серверу
  `https://api.githubcopilot.com/mcp/` с fine-grained токеном из
  `ASSISTANT_GITHUB_TOKEN`. Модели доступны ограниченные инструменты приложения
  `github_*`, а не произвольные инструменты сервера.
- `search_repositories`, `get_commit`, `get_repository_tree` и
  `get_file_contents` читают метаданные, дерево и файлы из зафиксированного
  коммита. Клиент проверяет тип файла и SHA содержимого.
- `list_issues`, `issue_read`, `list_pull_requests`, `pull_request_read` и
  `actions_list` читают задачи, PR и историю CI. `issue_write` и
  `create_pull_request` публикуют подтверждённые записи, затем клиент сверяет
  результат чтением через MCP.
- Для ревью `pull_request_read` читает изменения страницами и запрашивает
  проверки CI. Продолжение по страницам использует те же SHA обеих веток.
  `pull_request_review_write` публикует ревью для указанного коммита.
  `merge_pull_request` получает ожидаемый SHA исходной ветки после повторной
  сверки PR. Обе записи требуют отдельного подтверждения владельца.
- Публикация кода и шаблона CI использует `create_branch` и `push_files`.
  Клиент сверяет исходный SHA и новый указатель ветки. После создания ветки
  сбой публикации может оставить ветку без нового коммита.
- Для создания репозитория используются `get_me` и `create_repository`.
  `search_repositories` подтверждает имя и видимость перед сохранением доступа
  в `github_repositories.db`.
- История приватных запросов к GitHub доступна только в памяти процесса в
  пределах срока действия контекста для той же интеграции и профиля модели.

### ESPN MCP

- `espn.py` использует JSON-RPC через stdio с локальным `sportsdata-mcp@0.33.0`.
  Рантайм включает инструменты при `ASSISTANT_ESPN_ENABLED=true`. Если MCP
  установлен вне `PATH`, используется `ASSISTANT_ESPN_MCP_EXECUTABLE`.
- `espn_scoreboard` и `espn_standings` обращаются к публичным данным ESPN.
  Дочерний процесс запускается с группой `espn.scores` без ключей приложения.
  Период расписания запрашивается по дням в одной MCP-сессии. Инструмент
  сверяет даты событий с часовым поясом ассистента, убирает дубли и помечает
  частичную выдачу. В модель передаются ограниченные поля расписания,
  результатов и таблиц.

## Базы данных / хранилища (локальные)

Все пути — внутри `ASSISTANT_DATA_DIR` (по умолчанию — каталог пользователя
`ASSISTANT_CONFIG_DIR`; в исторической раскладке — `.assistant/` рядом с workdir).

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

Рядом лежит `sessions_index.json` (`harness/session_index.py::SessionIndex`) —
лёгкий индекс сессий по проектам: `id`, `workdir`, `title` (первое сообщение),
`model` (выбранная модель), `created`, `updated`. Он не дублирует историю, а
позволяет `--list`/`--resume`, продолжение последней сессии каталога, возврат к
выбранной модели и переключение командой `/chats`. Список чатов сортируется по
`created` (номера стабильны), а `latest()` — по `updated`, поэтому после
переключения и перезапуска открывается последний активный чат.

**Приватность заголовков.** CLI и Telegram вызывают `SessionIndex.record`
до `runtime.submit`. Пока заголовок пуст, туда попадают до 80 символов
первого поручения, включая возможный запрос к календарю или GitHub.
Файл индекса существует отдельно от `sessions.db`.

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

Реализация: `harness/tracing.py::JsonlTracer`. Для обычных задач `redact_event`
формирует JSON на каждое событие. По умолчанию содержимое сообщений и аргументы
скрываются. При наличии добавляются `trace_id` и `span_id`. Чтение — `read_trace(path)`.

### 5. `reminders.db` — напоминания (SQLite)

`reminders.py::ReminderStore` хранит отдельную запись на канал доставки.
Общий `group_id` объединяет записи одного напоминания для показа и отмены.
Срок следующего уведомления и повторные попытки сохраняются для каждого канала.

### 6. `credentials.google_calendar.key` — авторизация календаря

Токен обновления зашифрован мастер-ключом `ASSISTANT_SECRET_KEY`. Токен
доступа хранится в памяти процесса и обновляется по мере необходимости.
`/calendar` включает инструменты сразу после авторизации. Настройки клиента
и ключ из мастера импортируются в локальный `.env`.

Результаты приватных задач доступны в памяти для того же профиля модели
до 15 минут. Эти события не попадают в общую историю сообщений и JSONL.

### 7. `usage.db` — локальный учёт токенов и стоимости (SQLite)

Реализация: `observability/usage.py::UsageStore`; отчёт — команда `/usage`.

```sql
CREATE TABLE usage_events (
    task_id TEXT NOT NULL,
    at TEXT NOT NULL,              -- ISO 8601 UTC
    model TEXT NOT NULL,
    provider TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cached_tokens INTEGER NOT NULL,
    source TEXT NOT NULL,
    interface TEXT NOT NULL,
    purpose TEXT NOT NULL,         -- agent / summary / query / documents / embedding
    cost_usd REAL NOT NULL DEFAULT 0  -- оценка из x-litellm-response-cost
);
```

Старые БД без `cost_usd` мигрируются добавлением колонки со значением `0`;
устаревшая `cost_source` удаляется. Записи старше
`ASSISTANT_USAGE_RETENTION_DAYS` удаляются при записи.

### 8. `github_repositories.db` — доступ GitHub (SQLite)

`github_repositories.py::GitHubRepositoryStore` хранит подтверждённые имена
в таблице `repositories(name TEXT PRIMARY KEY COLLATE NOCASE NOT NULL)`.
Клиент объединяет их со списком из настроек. Токен хранится отдельно.

### 9. `sandbox.json` — образ Docker

`harness/sandbox_settings.py` сохраняет объект `{"image": "имя:тег"}`.
`build_sandbox` сначала читает этот файл, затем при отсутствии корректного
значения использует `Settings.sandbox_image`.

## Локальная конфигурация

| Файл | Назначение |
|---|---|
| `.env` | секреты и настройки (не в git), префикс `ASSISTANT_` |
| `.env.example` | образец: ключи, `ASSISTANT_WEB_*` |
| `models.toml` | профили LLM (`default`, `[models.*]`) |
| `embeddings.toml` | профили эмбеддингов (`default`, `[embedders.*]`) |

Настройки определены в `config.py::Settings`. Примеры приведены в [README](../../README.md#переменные-окружения).

## Сессии и память

Связь индекса JSON с сообщениями SQLite логическая. Внешнего ключа между
файлами нет. ChromaDB хранит воспоминания отдельно.

```mermaid
erDiagram
    SESSION_INDEX ||..o{ MESSAGES : "session_id"
    SESSION_INDEX {
        string id PK
        string workdir
        string title
        string model
    }
    MESSAGES {
        int id PK
        string session_id
        string payload
    }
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
