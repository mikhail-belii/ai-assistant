# 01 — Структура директорий и файлов

Пути указаны относительно корня репозитория. Символ `→` означает «реэкспорт в
`__init__.py`» (публичное API пакета/модуля).

```
src/assistant/
├── __init__.py           # placeholder main() «Hello from assistant!» (не используется)
├── __main__.py           # python -m assistant → interfaces.cli:main
├── config.py             # Settings (pydantic-settings, префикс ASSISTANT_); резолв config_dir/workdir/data_dir
├── env_file.py           # write_env_values — атомарная запись настроек в пользовательский .env
├── first_run.py          # ensure_user_config — заполнение config_dir при первом запуске
├── calendar_privacy.py   # распознавание запросов и фильтрация истории
├── integration_privacy.py # PrivateHistory, явные запросы к интеграциям
├── google_calendar.py    # OAuth, клиент Google Calendar
├── github.py             # GitHubClient, маршрутизация запросов
├── github_mcp.py         # GitHub MCP через Streamable HTTP
├── github_repositories.py # разрешённые репозитории в SQLite
├── github_workflows.py   # шаблон CI
├── espn.py               # клиент sportsdata-mcp
├── reminders.py          # расписание и доставка напоминаний
├── defaults/             # поставляемые models.toml, embeddings.toml, skills/ (в wheel)
│
├── core/                 # ядро (логика агента, без UI)
│   ├── __init__.py       # пустой
│   ├── contracts/        # «общий язык»: модели данных и протоколы (Protocol)
│   │   ├── __init__.py   # → реэкспорт всего публичного API контрактов
│   │   ├── messages.py   # Role, Message, ToolCall, Usage, GenerationSettings, LLMResponse
│   │   ├── tasks.py      # Task, TaskSource, Budget
│   │   ├── tools.py      # Tool, ToolSpec, ToolResult, ToolContext, ToolError, RiskLevel, ToolProvider
│   │   ├── events.py     # AgentEvent (дискриминированный union), EventSink, AGENT_EVENT_ADAPTER
│   │   ├── llm.py        # LLMClient (Protocol), LLMError
│   │   ├── context.py    # ContextContributor, SkillCatalog, SkillMeta, MemoryItem, MemoryStore
│   │   ├── approvals.py  # ApprovalHandler (Protocol), Decision
│   │   ├── sandbox.py    # Sandbox (Protocol), CommandResult
│   │   └── sessions.py   # SessionStore (Protocol)
│   ├── agent/
│   │   ├── __init__.py   # → Agent, RunControl, RunCancelledError, repair_history
│   │   ├── loop.py       # Agent — агентный цикл (async generator событий)
│   │   └── control.py    # RunControl — отмена/прерывание асинхронных операций
│   ├── runtime/
│   │   ├── __init__.py   # → AgentRuntime, TaskHandle, RuntimeClosedError
│   │   └── runtime.py    # очередь задач, приоритет владельца, пауза/возобновление
│   ├── gateway.py        # GatewayPolicy, GatewayPolicyError — запрет прямых вызовов провайдеров
│   ├── security/
│   │   ├── __init__.py   # → InjectionScan, scan_injection, annotate_untrusted, normalize_text
│   │   └── injection.py  # эвристики prompt injection, пометка вывода инструментов
│   ├── context/
│   │   ├── __init__.py   # → ContextManager, contributors, summarizer, tokens
│   │   ├── manager.py    # ContextManager, ContextLimits, SummaryState, PreparedContext
│   │   ├── contributors.py # SkillsContributor, MemoryContributor, MemoryPolicyContributor, LoadSkillTool
│   │   ├── summarizer.py # LLMSummarizer, SummaryResult, render_transcript
│   │   └── tokens.py     # TokenCounter, estimate_tokens, raw_text_tokens
│   ├── models/
│   │   ├── __init__.py   # → ModelRegistry, ModelProfile, SecretBox, SqliteProfileStore, check_profile, ...
│   │   ├── profiles.py   # ModelProfile, ProfileInfo, mask_key
│   │   ├── registry.py   # ModelRegistry, ModelResolver, ResolvedModel, openai_client_factory
│   │   ├── stores.py     # SqliteProfileStore, ModelsFile, load_models_file
│   │   ├── secrets.py    # SecretBox (Fernet), generate_secret_key
│   │   ├── validation.py # check_profile, ValidationReport
│   │   └── embedders.py  # EmbedderProfile, load_embedders_file
│   ├── llm/
│   │   ├── __init__.py   # → OpenAICompatibleClient
│   │   └── openai_compatible.py # адаптер OpenAI-совместимого API
│   └── tools/
│       ├── __init__.py   # → ToolRegistry, StaticToolProvider, DuplicateToolError
│       ├── mcp_stdio.py  # конфигурация серверов, JSON-RPC, провайдер инструментов
│       └── registry.py   # ToolRegistry, StaticToolProvider
│
├── harness/              # «обвязка»: политики, подтверждения, песочница, хранилища, трейсинг
│   ├── __init__.py       # → ApprovalGate, AutoApprove, AutoDeny, DockerSandbox, Policy, PolicySet, LocalSandbox, SqliteSessionStore, JsonlTracer, ...
│   ├── approvals.py      # ApprovalGate, AutoApprove, AutoDeny, Verdict
│   ├── policy.py         # Policy, PolicySet
│   ├── sandbox.py        # LocalSandbox — команды оболочки
│   ├── docker_sandbox.py # DockerSandbox — изолированные команды в контейнере
│   ├── sandbox_settings.py # персистентность выбранного образа песочницы
│   ├── sessions.py       # SqliteSessionStore, InMemorySessionStore
│   ├── session_index.py  # SessionIndex — индекс сессий по проектам (sessions_index.json)
│   └── tracing.py        # JsonlTracer, read_trace, EventBroadcaster
│
├── app/
│   ├── __init__.py       # → build_runtime, build_context, Plugins, default_system_prompt
│   ├── asyncio_errors.py # фильтр ошибок транспорта Windows
│   └── bootstrap.py      # build_runtime — единственная точка сборки рантайма
│
├── interfaces/           # UI: консоль и Telegram
│   ├── __init__.py       # → ChatState, CommandHandler, Prompter, WizardCancelled
│   ├── cli.py            # консольный клиент (run_cli, console_loop, main)
│   ├── commands.py       # CommandHandler — команды /help /models /model /config /show ...
│   ├── approval_prompt.py # текст подтверждений
│   ├── google_calendar_auth.py # локальная авторизация календаря
│   ├── marketplace_links.py # ссылки на карточки для ручной проверки
│   ├── display.py        # OutputCategory, OutputFilter — категории системных выводов
│   ├── welcome.py        # приветственный экран: баннер, рамка, цвет, prompt_text
│   ├── telegram.py       # TelegramInterface — бот, inline-подтверждения
│   └── telegram_smoke.py # проверочный Telegram-бот
│
├── tools_builtin/        # встроенные инструменты агента
│   ├── __init__.py       # → ListFilesTool, ReadFileTool, RunCommandTool, RememberTool, ForgetTool, ClearAllTool
│   ├── filesystem.py     # list_files, read_file + защита путей/секретов
│   ├── calendar.py       # инструменты календаря и CalendarConnection
│   ├── github.py         # инструменты GitHub
│   ├── reminders.py      # создание, список и отмена напоминаний
│   ├── sports.py         # расписание и таблицы ESPN
│   ├── marketplace.py    # поиск и сравнение товаров
│   ├── marketplace_pages.py # разбор карточек
│   ├── marketplace_evidence.py # данные для сравнения и их источники
│   ├── marketplace_reviews.py # отзывы MPSTATS
│   ├── shell.py          # run_command (DANGEROUS)
│   ├── memory.py         # remember, forget, clear_all
│   ├── web.py            # web_search, web_read, поисковые провайдеры и кэш
│   ├── web_pages.py      # чтение страниц, HTML-парсер, защита от SSRF
│   └── web_safety.py     # WebSafetyPolicy — фильтрация веб-контента
│
├── skills/
│   ├── __init__.py       # → DirectorySkillCatalog
│   ├── catalog.py        # чтение skills/*/SKILL.md (frontmatter)
│   └── invocation.py     # skill_request, web_research_query
│
├── memory/
│   ├── __init__.py       # → ChromaMemoryStore, Embedder, OpenAICompatibleEmbedder
│   ├── store.py          # ChromaMemoryStore — векторная память
│   └── embedder.py       # Embedder (база), OpenAICompatibleEmbedder
│
├── observability/        # телеметрия: OTel-спаны/метрики, логи, учёт токенов
│   ├── __init__.py       # → Observability, ObservabilityConfig, configure_logging
│   ├── attributes.py     # атрибуты LLM-спанов, provider по base_url
│   ├── config.py         # ObservabilityConfig из переменных окружения
│   ├── context.py        # task_id / trace_id / span_id в контексте логирования
│   ├── cost.py           # стоимость из заголовков LiteLLM
│   ├── logging.py        # текстовые и JSON-логи
│   ├── metrics.py        # счётчики токенов, задач, ошибок, подтверждений, инструментов
│   ├── provider.py       # TracerProvider / MeterProvider, OTLP/HTTP или gRPC
│   ├── redaction.py      # маскировка секретов
│   ├── sampling.py       # адаптивная выборка трейсов
│   ├── sink.py           # события агента → спаны и метрики
│   └── usage.py          # локальный SQLite-учёт токенов
│
└── testing/
    ├── __init__.py       # → заглушки для тестов
    └── fakes.py          # FakeLLMClient, EchoTool, InMemoryMemoryStore, ...

skills/                   # тексты скиллов
├── grill-with-docs/SKILL.md # уточнение требований
├── plan-change/SKILL.md  # планирование сценариев
├── diagnose/SKILL.md     # диагностика сбоев
├── web-research/SKILL.md # поиск и проверка фактов
└── run-tests/SKILL.md    # как запускать тесты

tests/                    # тесты (pytest, asyncio auto)
├── test_*.py             # конфигурация, инструкции, память, инструменты и интеграции
├── core/                 # цикл, контекст, модели, шлюз, MCP, очередь, безопасность
├── harness/              # политики, подтверждения, трейсы, сессии, обе песочницы
├── app/                  # сборка и обработка ошибок asyncio
├── interfaces/           # CLI, Telegram, общие команды, настройки, сессии
└── observability/        # test_lifecycle, test_logging, test_redaction, test_retention,
                          # test_sampling, test_spans, test_tool_metrics, test_usage
```

## Файлы корня (инфраструктура)

- `AGENTS.md` и `CONTEXT.md` — правила и термины проекта. Дополнительные инструкции находятся в `tests/AGENTS.md` и `src/assistant/interfaces/AGENTS.md`.
- `otel-collector-config.yaml` — маршрутизация метрик и спанов.

- `litellm_config.yaml` — алиасы моделей, провайдеры LiteLLM Proxy и callbacks
  `otel`/`prometheus`; имена алиасов совпадают с полем `model` в `models.toml`.
- `docker-compose.yml` — сервисы `litellm`, `phoenix`, `otel-collector`,
  `prometheus`, `grafana`.
- `prometheus.yml` — два scrape job: `assistant` (метрики клиента через
  Collector) и `litellm` (метрики шлюза с `/metrics`).
- `grafana/dashboards/` — отдельные дашборды клиента (`assistant.json`) и шлюза
  (`litellm.json`).

## Конвенция импортов

- Модули зависят от `assistant.core.contracts` (протоколы/модели) — это нижний слой,
  он не импортирует никого из `core` выше себя (кроме одноранговых `messages`/`tasks`/`tools`).
- `core/*` импортирует `harness` только в одном месте: `agent/loop.py` использует
  `ApprovalGate` из `harness.approvals`. В остальном `harness` — слой выше `core`.
- `app/bootstrap.py` — точка композиции: импортирует и связывает всё.
- `interfaces/` импортируют `app`, `core`, `harness` — самый верхний слой.
- Публичное API модулей собирается в `__init__.py` через явные `__all__`.

## Генерируемые/исключаемые директории

Исключаются из анализа и из git: `.venv`, `__pycache__/`, `.assistant/`, `.idea/`,
`.pytest_cache/`, `.ruff_cache/`, `node_modules/`, `build/`, `dist/`.
