# 03 — Каталог модулей и компонентов

Для каждого модуля: файлы, ключевые классы/функции, ответственность.

## core/contracts — общий язык (модели данных и протоколы)

| Файл | Ключевые сущности | Назначение |
|---|---|---|
| `messages.py` | `Role`, `Message`, `ToolCall`, `Usage`, `GenerationSettings`, `LLMResponse` | сообщения диалога, использование токенов |
| `tasks.py` | `Task`, `TaskSource` (`owner`/`autonomous`), `Budget` | задача и лимиты |
| `tools.py` | `Tool`, `ToolSpec`, `ToolResult`, `ToolContext`, `ToolError`, `RiskLevel` (SAFE/WRITE/DANGEROUS), `ToolProvider` | контракт инструмента |
| `events.py` | `AgentEvent` (union с discriminator `type`), `EventSink`, `AGENT_EVENT_ADAPTER` | все события запуска |
| `llm.py` | `LLMClient` (Protocol), `LLMError` | контракт LLM-клиента |
| `context.py` | `ContextContributor`, `SkillCatalog`, `SkillMeta`, `MemoryItem`, `MemoryStore` | контекст, скиллы, память |
| `approvals.py` | `ApprovalHandler` (Protocol), `Decision` | подтверждение действий |
| `sandbox.py` | `Sandbox` (Protocol), `CommandResult` | выполнение команд |
| `sessions.py` | `SessionStore` (Protocol) | история сессий |

События (`events.py`): `TaskQueued`, `TaskPaused`, `TaskResumed`, `RunStarted`,
`ContextCompacted`, `LLMResponded`, `ToolCallStarted`, `ApprovalRequested`,
`ApprovalResolved`, `ToolCallFinished`, `RunFinished`, `RunFailed`.
`StopReason = completed | max_steps | token_budget | cancelled`.

## core/agent — агентный цикл

| Файл | Сущность | Ответственность |
|---|---|---|
| `loop.py` | `Agent` | `run()` — генератор событий: резолв модели, сборка промпта, цикл «запрос → инструменты → результат», бюджет, подтверждения, `response_filter`, `_resolve_model`, `_execute`, `_budget_exceeded`, `repair_history` |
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
| `docker_sandbox.py` | `DockerSandbox` | `run()` через `docker run` в изолированном контейнере (`--network none`, не-root, read-only, лимиты), таймаут, kill, обрезка |
| `sandbox_settings.py` | `load_image`, `save_image` | персистентность выбранного образа песочницы в `.assistant/sandbox.json` |
| `sessions.py` | `SqliteSessionStore`, `InMemorySessionStore` | история сообщений |
| `tracing.py` | `JsonlTracer`, `read_trace`, `EventBroadcaster` | JSONL-трейсы, чтение трейсов, рассылка событий |

## app — композиция

| Файл | Сущность | Ответственность |
|---|---|---|
| `bootstrap.py` | `build_runtime`, `build_context`, `build_model_registry`, `default_system_prompt`, `Plugins`, `_explicit_web_search` | единственная точка сборки рантайма по `Settings` + `Plugins` |

Порядок сборки в `build_runtime`: каталог скиллов → memory store (если включён и
есть embedder-профиль) → встроенные инструменты + `load_skill` + плагины →
`ToolRegistry` → `ModelRegistry` → `Agent` (с `ApprovalGate`, `LocalSandbox`,
`ContextManager`, `web_safety`) → `SqliteSessionStore` + `JsonlTracer` →
`AgentRuntime`.

## interfaces — UI

| Файл | Сущность | Ответственность |
|---|---|---|
| `cli.py` | `run_cli`, `console_loop`, `ConsoleRenderer`, `ConsolePrompter`, `ConsoleApprovalHandler`, `main` | консоль; единый стиль служебных выводов `[имя] … [/имя]`; при наличии Telegram-токена запускает и бота |
| `commands.py` | `CommandHandler`, `ChatState`, `Prompter` | команды `/help /models /model /default /add_provider /remove_provider /check /new /skill /logs /usage /show /sandbox` |
| `display.py` | `OutputCategory`, `OutputFilter`, `parse_switch` | категории системных выводов и их видимость (команда `/show`) |
| `telegram.py` | `TelegramInterface`, `TelegramPrompter`, `send_text` | бот: обработка сообщений, inline-подтверждения (`approval:` callbacks) |
| `telegram_smoke.py` | `run`, `main` | проверочный бот (отвечает на `/start`) |

## tools_builtin — встроенные инструменты

| Инструмент | Файл | Риск | Назначение |
|---|---|---|---|
| `list_files` | `filesystem.py` | SAFE | список файлов, скрывает служебные |
| `read_file` | `filesystem.py` | SAFE | чтение файла, запрет секретов, ограничение workdir |
| `run_command` | `shell.py` | DANGEROUS | команда оболочки в workdir |
| `remember` | `memory.py` | SAFE | сохранить факт в память |
| `forget` | `memory.py` | SAFE | удалить записи по тексту |
| `clear_all` | `memory.py` | DANGEROUS | очистить всю память (подтверждение фразой) |
| `web_search` | `web.py` | SAFE | поиск через Bing RSS + Mwmbl |
| `web_read` | `web.py` | SAFE | чтение страниц, извлечение фрагментов |
| — | `web_pages.py` | — | `read_page`, `WebPage`, HTML-парсер, SSRF-защита |
| — | `web_safety.py` | — | `WebSafetyPolicy`: профили, домены, скрытие секретов |

## skills — каталог скиллов

| Файл | Сущность | Ответственность |
|---|---|---|
| `catalog.py` | `DirectorySkillCatalog` | сканирование `skills/*/SKILL.md`, парсинг frontmatter, `list_skills`, `load` |
| `invocation.py` | `skill_request`, `web_research_query` | разбор `/skill <name> <arg>` |

## memory — долговременная память

| Файл | Сущность | Ответственность |
|---|---|---|
| `store.py` | `ChromaMemoryStore`, `select_recall_items` | `recall` (embedding + cosine score), `remember`, `forget`, `forget_by_query`, `clear_all`, реиндексация при смене модели, word-recall fallback, лимит записей |
| `embedder.py` | `Embedder`, `OpenAICompatibleEmbedder` | эмбеддинги через `/v1/embeddings` шлюза, метаданные задачи, префиксы query/document |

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
| `sink.py` | `OtelEventSink` | события агента → спаны и метрики (`assistant.llm.tokens`, `assistant.tasks`, `assistant.errors`, `assistant.approvals`, `assistant.tools.calls`) |
| `metrics.py` | `record_event`, `record_usage` | накопительные счётчики с безопасными метками |
| `logging.py`, `context.py` | `configure_logging`, `bind_task_context`, `gateway_metadata` | корреляция логов по `task_id` / `trace_id` / `span_id`; метаданные для LiteLLM |
| `sampling.py`, `redaction.py` | адаптивная выборка, `mask_secrets` | конфиденциальность: тексты не попадают в телеметрию по умолчанию |
| `usage.py` | `UsageStore` | локальный учёт токенов в `.assistant/usage.db` и команда `/usage` |

## testing — заглушки для тестов

| Файл | Сущность |
|---|---|
| `fakes.py` | `FakeLLMClient`, `ScriptedByTaskLLM`, `EchoTool`, `DangerousEchoTool`, `SleepTool`, `ScriptedApprovalHandler`, `RecordingEventSink`, `InMemoryMemoryStore`, хелперы `reply_text`, `reply_tool_calls`, `call` |
