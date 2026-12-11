# 06 — Зависимости и интеграции

## Runtime-зависимости (из `pyproject.toml [project].dependencies`)

| Пакет | Ограничение | Где используется |
|---|---|---|
| `aiogram` | `>=3,<4` | Telegram-бот (`interfaces/telegram.py`, `telegram_smoke.py`) |
| `chromadb` | `>=1.0.0` | векторная память (`memory/store.py`) |
| `cryptography` | `>=50.0.2` | Fernet-шифрование ключей (`core/models/secrets.py`) |
| `openai` | `>=3.55.1` | OpenAI-совместимый LLM клиент (`core/llm/openai_compatible.py`) |
| `pydantic` | `>=2.14.4` | модели данных повсеместно |
| `pydantic-settings` | `>=2.16.3` | конфигурация (`config.py`) |
| `python-dotenv` | `>=1.2.4` | чтение `.env` (`app/bootstrap.py::_environment`) |
| `sentence-transformers` | `>=6.3.0` | объявлена; в коде `src/` прямых импортов нет (эмбеддинги идут через HTTP API) |
| `httpx` | `>=0.27.0` | веб-поиск, чтение страниц, embedding API |
| `jsonschema` | `>=4.26.0` | проверка схем и аргументов MCP stdio |
| `opentelemetry-api`, `opentelemetry-sdk` | `>=1.45.2` | спаны и метрики клиента |
| `opentelemetry-exporter-otlp-proto-http`, `opentelemetry-exporter-otlp-proto-grpc` | `>=1.45.2` | экспорт OTLP |
| `arize-phoenix-otel` | `>=0.17.3` | интеграция с Phoenix |
| `tzdata` | `>=2026.6`, Windows | часовые пояса IANA |

## Dev-зависимости (`[dependency-groups].dev`)

| Пакет | Назначение |
|---|---|
| `pyright` | строгая проверка типов (`typeCheckingMode = "strict"`) |
| `pytest` | тесты |
| `pytest-asyncio` | асинхронные тесты (`asyncio_mode = "auto"`) |
| `ruff` | линтер и форматтер |

## Внешние сервисы / интеграции

| Сервис | Протокол | Назначение | Конфигурация |
|---|---|---|---|
| LiteLLM Proxy | OpenAI-compat `/v1` | единая точка вызовов чата и эмбеддингов, бюджеты виртуальных ключей | `litellm_config.yaml`, `LITELLM_MASTER_KEY`, `LITELLM_API_KEY`, Docker Compose |
| Ollama | OpenAI-compat `/v1` | локальные LLM и эмбеддинги | `litellm_config.yaml` (алиасы), `embeddings.toml` |
| DeepSeek | OpenAI-compat API | облачная LLM | `litellm_config.yaml`, `DEEPSEEK_API_KEY` |
| Любой OpenAI-совместимый (Yandex AI Studio, vLLM, LM Studio) | OpenAI-compat API | LLM | алиас в LiteLLM, затем профиль в `models.toml` или `/add_provider` |
| OpenAI (эмбеддинги) | `/v1/embeddings` | эмбеддинги через алиас шлюза | `litellm_config.yaml`, `embeddings.toml`, `OPENAI_API_KEY` |
| Telegram | Bot API | интерфейс | `ASSISTANT_TELEGRAM_BOT_TOKEN`, `ASSISTANT_TELEGRAM_OWNER_ID` |
| Brave | Web Search API | веб-поиск | `ASSISTANT_WEB_BRAVE_API_KEY` |
| Tavily | Search API | веб-поиск | `ASSISTANT_WEB_TAVILY_API_KEY` |
| Bing | RSS search | веб-поиск | без ключа (`adlt=strict`) |
| Mwmbl | HTTP JSON API | веб-поиск | без ключа |
| Google Calendar | OAuth 2.0, REST | основной календарь владельца | `/calendar connect` в CLI |
| GitHub MCP | Streamable HTTP | доступ к выбранным репозиториям, PR и CI | `ASSISTANT_GITHUB_TOKEN`, `ASSISTANT_GITHUB_REPOSITORIES`, флаги записи |
| MPSTATS | HTTP | выборка отзывов Ozon | `ASSISTANT_MARKETPLACE_MPSTATS_TOKEN` |
| Локальные MCP-серверы | JSON-RPC через stdio | дополнительные инструменты | `ASSISTANT_MCP_SERVERS` |
| Docker | CLI | выполнение команд в контейнере | `ASSISTANT_SANDBOX_BACKEND=docker` |
| Phoenix, Prometheus, Grafana | OTLP и HTTP | трейсы и метрики клиента и шлюза | `docker-compose.yml`, `otel-collector-config.yaml`, `prometheus.yml` |
| ESPN | MCP stdio через `sportsdata-mcp@0.33.0` | спортивное расписание, результаты и таблицы | `ASSISTANT_ESPN_ENABLED`, ключ не требуется |

## Файлы конфигурации

| Файл | Формат | Назначение |
|---|---|---|
| `pyproject.toml` | TOML | проект, скрипт `assistant`, pyright, ruff, pytest |
| `uv.lock` | TOML | зафиксированные зависимости |
| `models.toml` | TOML | профили LLM (`default`, `[models.*]`), адрес шлюза и алиасы |
| `litellm_config.yaml` | YAML | алиасы чата и эмбеддингов, провайдеры LiteLLM Proxy |
| `embeddings.toml` | TOML | профили эмбеддингов через шлюз (`default`, `[embedders.*]`) |
| `.env` / `.env.example` | dotenv | секреты и настройки |
| `.python-version` | текст | `3.12` |

## Инструменты качества кода

| Инструмент | Команда | Конфигурация |
|---|---|---|
| pytest | `uv run pytest` | `testpaths=["tests"]`, `addopts="-m 'not llm'"`, marker `llm` |
| pyright | `uv run pyright` | `include=["src","tests"]`, `strict`, py3.12 |
| ruff | `uv run ruff check .` / `ruff format .` | `line-length=100`, select E,F,I,UP,B,ASYNC,RUF; ignore RUF001–3 |

## Правила подключения новых модулей

Точка расширения — `Plugins` (`app/bootstrap.py`):

- `tool_providers: list[ToolProvider]` — новые инструменты;
- `event_sinks: list[EventSink]` — новые потребители событий (отчёты и т.п.);
- `owner_approval` / `autonomous_approval: ApprovalHandler` — подтверждения;
- `policies: PolicySet` — политики доступа;
- `session_store`, `llm`, `models`, `skill_catalog`, `memory_store` — подменяемые
  реализации;
- `context_contributors: list[ContextContributor]` — секции системного промпта.

Также доступны `observability`, `reminder_deliveries`, `google_calendar`,
`github` и `espn`. Примеры подключения и подмены описаны в
[руководстве разработчика](07_DEVELOPMENT_GUIDE.md).
