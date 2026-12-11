# 03 — Каталог модулей и компонентов

Для каждого модуля: файлы, ключевые классы/функции, ответственность.

## core/contracts — общий язык (модели данных и протоколы)

| Файл | Ключевые сущности | Назначение |
|---|---|---|
| `messages.py` | `Role`, `Message`, `ToolCall`, `Usage`, `GenerationSettings`, `LLMResponse` | сообщения диалога, использование токенов |
| `tasks.py` | `Task`, `TaskSource` (`owner`/`autonomous`), `Budget` | задача, лимиты и признаки приватных поручений календаря и GitHub |
| `tools.py` | `Tool`, `ToolSpec`, `ToolResult`, `ToolContext`, `ToolError`, `RiskLevel` (SAFE/WRITE/DANGEROUS), `ToolProvider` | контракт инструмента |
| `events.py` | `AgentEvent` (union с discriminator `type`), `EventSink`, `AGENT_EVENT_ADAPTER` | все события запуска |
| `llm.py` | `LLMClient` (Protocol), `LLMError` | контракт LLM-клиента |
| `context.py` | `ContextContributor`, `SkillCatalog`, `SkillMeta`, `MemoryItem`, `MemoryStore` | контекст, скиллы, память |
| `approvals.py` | `ApprovalHandler` (Protocol), `Decision` | подтверждение действий |
| `sandbox.py` | `Sandbox` (Protocol), `CommandResult` | выполнение команд |
| `sessions.py` | `SessionStore` (Protocol) | история сессий |

События (`events.py`): `TaskQueued`, `TaskPaused`, `TaskResumed`, `RunStarted`,
`ContextCompacted`, `LLMResponded`, `ToolCallStarted`, `ApprovalRequested`,
`ApprovalResolved`, `ToolCallFinished`, `InjectionDetected`, `RunFinished`, `RunFailed`.
`StopReason = completed | max_steps | token_budget | cancelled`.

## core/agent — агентный цикл

| Файл | Сущность | Ответственность |
|---|---|---|
| `loop.py` | `Agent` | `run()` — генератор событий: резолв модели, сборка промпта, цикл «запрос → инструменты → результат», бюджет, подтверждения, `response_filter`, `_guard_tool_output`, `_resolve_model`, `_execute`, `_budget_exceeded`, `repair_history` |
| `control.py` | `RunControl`, `RunCancelledError` | отмена/прерывание ожидающих операций через `guard()` |

## core/runtime — планирование задач

| Файл | Сущность | Ответственность |
|---|---|---|
| `runtime.py` | `AgentRuntime`, `TaskHandle`, `RuntimeClosedError` | очереди `owner`/`autonomous`/`paused`, `submit()`, `cancel()`, worker `_work()`, `_drive()` (пауза автономных при появлении поручения владельца), сохранение истории, рассылка событий |

## core/context — управление контекстом

| Файл | Сущность | Ответственность |
|---|---|---|
| `manager.py` | `ContextManager`, `ContextLimits`, `SummaryState`, `PreparedContext` | `build_system_prompt`, `build_memory_context`, `prepare` (summary/compact/truncate/drop), кэш сводок по сессиям, `initial_state`/`remember`/`forget` |
| `contributors.py` | `SkillsContributor`, `MemoryContributor`, `MemoryPolicyContributor`, `LoadSkillTool`, `StaticSection`, `DynamicSection` | секции системного промпта и отдельный блок найденной памяти |
| `summarizer.py` | `LLMSummarizer`, `SummaryResult`, `render_transcript` | пересказ истории моделью |
| `tokens.py` | `TokenCounter`, `estimate_tokens`, `raw_text_tokens` | оценка токенов (chars/3 + 4/сообщение) и калибровка по реальному usage |

## core/models — модели и провайдеры

| Файл | Сущность | Ответственность |
|---|---|---|
| `profiles.py` | `ModelProfile`, `ProfileInfo`, `mask_key` | профиль модели, валидация, `context_limits()` |
| `registry.py` | `ModelRegistry`, `ModelResolver`, `ResolvedModel`, `LimitOverrides`, `openai_client_factory` | объединение файловых и пользовательских профилей, `resolve`, `add`, `remove`, `set_default`, `check` |
| `stores.py` | `SqliteProfileStore`, `StoredProfile`, `ModelsFile`, `load_models_file` | SQLite-хранилище профилей и настроек |
| `secrets.py` | `SecretBox`, `generate_secret_key`, `SecretKeyError` | Fernet-шифрование ключей |
| `validation.py` | `check_profile`, `ValidationReport` | проверка модели (инструмент `ping`) |
| `embedders.py` | `EmbedderProfile`, `load_embedders_file` | профили embedding-моделей |

## core/gateway — политика шлюза

| Файл | Сущность | Ответственность |
|---|---|---|
| `gateway.py` | `GatewayPolicy`, `GatewayPolicyError`, `gateway_root` | проверка, что профиль указывает на LLM-шлюз, а не на провайдера напрямую |

## core/security — защита от prompt injection

| Файл | Сущность | Ответственность |
|---|---|---|
| `injection.py` | `InjectionScan`, `scan_injection`, `annotate_untrusted`, `log_detection`, `describe_reasons`, `normalize_text` | поиск указаний в недоверенном тексте (EN/RU, обфускация невидимыми символами), пометка вывода инструментов, структурированное событие `prompt_injection.detected`; используется агентом, памятью и `remember` |

## core/llm — адаптер LLM API

| Файл | Сущность | Ответственность |
|---|---|---|
| `openai_compatible.py` | `OpenAICompatibleClient`, `to_openai_message`, `to_openai_tool`, `from_openai_completion`, `parse_arguments` | вызов OpenAI-совместимого `chat.completions` через шлюз, метаданные задачи в `extra_body`, парсинг tool_calls/usage/reasoning |

## core/tools — реестр инструментов

| Файл | Сущность | Ответственность |
|---|---|---|
| `registry.py` | `ToolRegistry`, `StaticToolProvider`, `DuplicateToolError` | регистрация, `specs()`, `execute()` (валидация pydantic, таймаут, обрезка, ошибки) |

## harness — обвязка

| Файл | Сущность | Ответственность |
|---|---|---|
| `approvals.py` | `ApprovalGate`, `AutoApprove`, `AutoDeny`, `Verdict` | `evaluate()` → allow/deny/ask; `ask()` → owner/autonomous handler |
| `policy.py` | `Policy`, `PolicySet` | `approval_required_from` (по умолчанию DANGEROUS), `allowed_tools`, `denied_tools` |
| `sandbox.py` | `LocalSandbox` | `run()` через `asyncio.create_subprocess_shell`, таймаут, kill tree, обрезка |
| `docker_sandbox.py` | `DockerSandbox` | `run()` через `docker run` в изолированном контейнере (по умолчанию без сети, корень только для чтения, /work с записью), таймаут, kill, обрезка |
| `sandbox_settings.py` | `load_image`, `save_image` | персистентность выбранного образа песочницы в `<data>/sandbox.json` |
| `sessions.py` | `SqliteSessionStore`, `InMemorySessionStore` | история сообщений |
| `session_index.py` | `SessionIndex`, `SessionEntry` | индекс сессий по проектам в `sessions_index.json`: рабочий каталог, заголовок, выбранная модель, время |
| `tracing.py` | `JsonlTracer`, `read_trace`, `EventBroadcaster` | JSONL-трейсы, чтение трейсов, рассылка событий |

## Конфигурация и первый запуск

| Файл | Сущность | Ответственность |
|---|---|---|
| `config.py` | `Settings` | выбор .env, разрешение путей к профилям, скиллам и данным |
| `first_run.py` | `ensure_user_config` | копирование недостающих файлов из defaults и создание .env с мастер-ключом |
| `env_file.py` | `write_env_values` | атомарная запись настроек, проверка конфликтов с окружением |

## app — композиция

| Файл | Сущность | Ответственность |
|---|---|---|
| `bootstrap.py` | `build_runtime`, `build_context`, `build_model_registry`, `default_system_prompt`, `project_prompt`, `build_sandbox`, `Plugins`, `_explicit_web_search` | единственная точка сборки рантайма по `Settings` + `Plugins` |
| `asyncio_errors.py` | `install_transport_reset_filter`, `is_ignorable_connection_reset` | понижает до `debug` шум `WinError 10054` при закрытии сокета в `_call_connection_lost`; остальные ошибки loop остаются видимыми |

Порядок сборки в `build_runtime`: каталог скиллов → memory store (если включён и
есть embedder-профиль) → встроенные инструменты + `load_skill` + плагины + MCP stdio →
`ToolRegistry` → `ModelRegistry` → `Agent` (с `ApprovalGate`, `LocalSandbox` или `DockerSandbox`,
`ContextManager`, `web_safety`) → `SqliteSessionStore` + `JsonlTracer` →
`AgentRuntime`.

Если интерфейс передал каналы доставки, сборка регистрирует инструменты
напоминаний и подключает `ReminderService` к жизненному циклу рантайма.

## interfaces — UI

| Файл | Сущность | Ответственность |
|---|---|---|
| `cli.py` | `run_cli`, `console_loop`, `ConsoleRenderer`, `ConsolePrompter`, `ConsoleApprovalHandler`, `main`, `CliOptions`, `parse_cli_args`, `resolve_session` | консоль; флаги `-c/--continue -n/--new -r/--resume -l/--list`; сессии по проекту; при наличии Telegram-токена запускает и бота |
| `commands.py` | `CommandHandler`, `ChatState`, `Prompter`, `ConfigSetting`, `CONFIG_SETTINGS` | команды `/help /models /model /default /add_provider /remove_provider /check /new /clear /chats /skill /logs /config /usage /show /sandbox /calendar /github`; `/new` создаёт новую сессию (старая остаётся), `/clear` очищает текущую, `/chats` перечисляет сессии каталога и переключает `ChatState.session_id`; `/config` пишет настройки в `.env` (через `env_file.write_env_values`) и применяет на лету (`sandbox_backend`, `sandbox_image`, `ui_color`, `log_level`) |
| `display.py` | `OutputCategory`, `OutputFilter`, `parse_switch`, `DEFAULT_HIDDEN` | категории системных выводов; `prompt`/`memory`/`history`/`steps` скрыты по умолчанию, `security` видна (команда `/show`) |
| `welcome.py` | `render_welcome`, `prompt_text`, `resolve_accent`, `paint`, `supports_color` | приветственный экран: ASCII-баннер, рамка с проектом/моделью/сессией; акцент из `ASSISTANT_UI_COLOR` (имя/HEX/0–255), ASCII-фолбэк |
| `telegram.py` | `TelegramInterface`, `TelegramPrompter`, `send_text` | бот: обработка сообщений, inline-подтверждения (`approval:` callbacks) |
| `approval_prompt.py` | `format_approval` | общий текст запроса разрешения для консоли и Telegram |
| `google_calendar_auth.py` | `authorize_calendar`, `prepare_calendar_settings`, `revoke_calendar` | мастер `/calendar`, импорт Desktop JSON и локальный OAuth |
| `marketplace_links.py` | `marketplace_links`, `marketplace_link_label` | ссылки на товары для CLI и Telegram |
| `telegram_smoke.py` | `run`, `main` | проверочный бот (отвечает на `/start`) |

## tools_builtin — встроенные инструменты

| Инструмент | Файл | Риск | Назначение |
|---|---|---|---|
| `load_skill` | `core/context/contributors.py` | SAFE | загрузка полного текста скилла из каталога |
| `list_files` | `filesystem.py` | SAFE | список файлов, скрывает служебные |
| `read_file` | `filesystem.py` | SAFE | чтение файлов проекта, запрет доступа к секретам и данным ассистента |
| `run_command` | `shell.py` | DANGEROUS | команда оболочки в workdir |
| `remember` | `memory.py` | SAFE | сохранить факт в память |
| `forget` | `memory.py` | SAFE | удалить записи по тексту |
| `clear_all` | `memory.py` | DANGEROUS | очистить всю память (подтверждение фразой) |
| `web_search` | `web.py` | SAFE | поиск через Brave и Tavily при наличии ключей, резерв Bing RSS и Mwmbl, чтение верхних ссылок |
| `marketplace_search` | `marketplace.py`, `marketplace_pages.py`, `marketplace_evidence.py`, `marketplace_reviews.py` | SAFE | поиск по названию или артикулу, сравнение проверенных предложений, пауза при блокировке, ссылки для ручной проверки, опциональные отзывы Ozon через MPSTATS |
| `web_read` | `web.py` | SAFE | чтение страниц, извлечение фрагментов |
| `create_reminder`, `cancel_reminder` | `reminders.py` | WRITE | поставить или отменить напоминание владельца. При создании возвращает текст подтверждения для владельца |
| `list_reminders` | `reminders.py` | SAFE | получить активные напоминания владельца |
| `calendar_list_events`, `calendar_find_free_time`, `calendar_get_series` | `calendar.py` | SAFE | расписание, свободные интервалы и проверка серии владельца |
| `calendar_create_event`, `calendar_cancel_event` | `calendar.py` | DANGEROUS | создание события или серии, отмена одного события или всей серии |
| `github_list_repositories`, `github_list_items`, `github_get_item`, `github_list_runs` | `github.py` | SAFE | доступные репозитории, задачи, PR и запуски Actions |
| `github_allow_repository` | `github.py` | DANGEROUS | сохранить подтверждённый доступ к репозиторию |
| `github_create_issue`, `github_create_pull`, `github_create_draft_pull` | `github.py` | DANGEROUS | подтверждаемая запись при включённом режиме |
| `github_review_pull` | `github.py` | SAFE | страницы диффа PR, проверяемые SHA и статусы CI |
| `github_submit_pull_review`, `github_merge_pull` | `github.py` | DANGEROUS | подтверждаемая публикация ревью и слияние проверенного PR |
| `github_list_files`, `github_read_file` | `github.py` | SAFE | дерево ветки и текстовые файлы из зафиксированного коммита |
| `github_publish_commit` | `github.py` | DANGEROUS | публикация подтверждённого коммита в новой ветке |
| `github_create_repository` | `github.py` | DANGEROUS | личный или организационный репозиторий у настроенного владельца |
| `github_publish_workflow` | `github.py` | DANGEROUS | публикация нового CI из шаблона Python/uv |
| `list_sports_events`, `get_sports_standings` | `sports.py` | SAFE | расписание, результаты, текущие счета и турнирные таблицы лиг ESPN |
| — | `web_pages.py` | — | `read_page`, `WebPage`, HTML-парсер, SSRF-защита |
| — | `web_safety.py` | — | `WebSafetyPolicy`: профили, домены, скрытие секретов |

## google_calendar.py

`GoogleCalendar` работает с Calendar API через OAuth. `CalendarCredentials`
хранит токен обновления в файле, зашифрованном через существующий `SecretBox`.
`CalendarConnection` в `tools_builtin/calendar.py` включает инструменты
в общем реестре после подключения и убирает их при отзыве доступа.

## calendar_privacy.py

Распознаёт запросы календаря и фильтрует старые календарные реплики при
чтении истории. `integration_privacy.py` хранит недавние приватные обращения
для выбранной интеграции и профиля модели.

## github.py

`GitHubClient` обращается к GitHub MCP, проверяет репозиторий по локальному
списку и сводит ответ к данным, нужным для задачи. Для записей отдельно хранит
результат issue, PR или опубликованного ревью в рамках задачи, чтобы повтор
того же вызова не создавал дубликат. `github_intent(..., followup=True)`
распознаёт подтверждения и продолжения, чтобы ответ на приватный запрос остался
в том же режиме и получил временную историю.

## github_repositories.py

`GitHubRepositoryStore` хранит подтверждённые разрешения в локальной SQLite.
GitHub-клиент объединяет их с неизменяемым начальным списком из конфигурации.

## github_mcp.py

`GitHubMcpClient` подключается к официальному серверу через Streamable HTTP.
Предоставляет клиенту GitHub ограниченный набор MCP-операций для чтения и записи.

## github_workflows.py

`WorkflowOptions` собирает ограниченный шаблон CI. Подтверждение и клиент
используют один рендерер YAML. Доступны pytest, Ruff и сборка через uv.

## espn.py

`EspnClient` запускает локальный `sportsdata-mcp` с группой `espn.scores` и вызывает
`espn_scoreboard` или `espn_standings` в отдельной MCP-сессии.
При завершении запроса сессия закрывает процесс.

## skills — каталог скиллов

| Файл | Сущность | Ответственность |
|---|---|---|
| `catalog.py` | `DirectorySkillCatalog` | сканирование `skills/*/SKILL.md`, парсинг frontmatter, `list_skills`, `load` |
| `invocation.py` | `skill_request`, `web_research_query` | разбор `/skill <имя> [задача]`, выделение запроса web-research |

## memory — долговременная память

| Файл | Сущность | Ответственность |
|---|---|---|
| `store.py` | `ChromaMemoryStore`, `select_recall_items` | `recall` (embedding + cosine score), `remember`, `forget`, `forget_by_query`, `clear_all`, реиндексация при смене модели, word-recall fallback (при недоступных embeddings — короткое предупреждение один раз и кулдаун), лимит записей; `aclose` закрывает адаптер |
| `embedder.py` | `Embedder`, `OpenAICompatibleEmbedder` | эмбеддинги через `/v1/embeddings` шлюза, метаданные задачи, префиксы query/document; один `httpx.AsyncClient` на адаптер, закрывается через `aclose` |

## observability — телеметрия

По умолчанию выключена (`ASSISTANT_TRACING_ENABLED=false`); короткие CLI-запуски
пишут логи и JSONL-трейсы локально. При включении клиентские счётчики `assistant_*`
уходят через OTLP в OTel Collector, оттуда — в Prometheus и Grafana; спаны — в
Phoenix (проект `ai-assistant`).

Отдельно LiteLLM Proxy публикует метрики `litellm_*` на `/metrics` и отправляет
свои OTel-спаны в тот же Collector. Prometheus скрапит шлюз отдельным job
`litellm`, Grafana показывает его в отдельном дашборде, а Phoenix — в проекте
`litellm-gateway`. Так клиентская телеметрия (поведение агента) не смешивается с
телеметрией шлюза (провайдеры, задержки, стоимость).

| Файл | Сущность | Ответственность |
|---|---|---|
| `config.py` | `ObservabilityConfig` | флаги, endpoint, протокол, сэмплирование, ретенция из env |
| `provider.py` | `Observability` | настройка `TracerProvider` / `MeterProvider`, `force_flush`, `shutdown` |
| `sink.py` | `OtelEventSink` | события агента → спаны и метрики (`assistant.llm.tokens`, `assistant.llm.cost`, `assistant.tasks`, `assistant.errors`, `assistant.approvals`, `assistant.tools.calls`) |
| `metrics.py` | `record_event`, `record_usage` | накопительные счётчики с безопасными метками |
| `cost.py` | `response_cost_usd`, `format_cost_usd` | стоимость из заголовка `x-litellm-response-cost` и её формат для интерфейса |
| `logging.py`, `context.py` | `configure_logging`, `bind_task_context`, `gateway_metadata` | корреляция логов по `task_id` / `trace_id` / `span_id`; метаданные для LiteLLM |
| `sampling.py`, `redaction.py` | адаптивная выборка, `mask_secrets` | конфиденциальность: тексты не попадают в телеметрию по умолчанию |
| `usage.py` | `UsageStore` | локальный учёт токенов и стоимости в `<data>/usage.db` и команда `/usage` |

## testing — заглушки для тестов

| Файл | Сущность |
|---|---|
| `fakes.py` | `FakeLLMClient`, `ScriptedByTaskLLM`, `EchoTool`, `DangerousEchoTool`, `SleepTool`, `ScriptedApprovalHandler`, `RecordingEventSink`, `InMemoryMemoryStore`, хелперы `reply_text`, `reply_tool_calls`, `call` |

## MCP stdio

В `core/tools/mcp_stdio.py` описаны настройки `StdioMcpServer`, провайдер
`McpStdioToolProvider` и сессия `StdioMcpSession`. При сборке общего реестра
провайдер запрашивает страницы `tools/list` у серверов из `ASSISTANT_MCP_SERVERS`.
Имена инструментов получают префикс сервера, риск по умолчанию — `dangerous`.
Для вызова создаётся отдельный дочерний процесс. Клиент проверяет аргументы
по JSON Schema и завершает процесс после обмена.
