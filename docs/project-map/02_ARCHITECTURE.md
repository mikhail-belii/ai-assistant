# 02 — Архитектура и связи компонентов

## Слоистая модель

```
┌────────────────────────────────────────────────────────────┐
│  interfaces/          CLI (консоль) + Telegram-бот          │  UI, ввод-вывод
├────────────────────────────────────────────────────────────┤
│  app/bootstrap.py     build_runtime — композиция (DI)       │  сборка
├────────────────────────────────────────────────────────────┤
│  harness/             политики, подтверждения, песочница,   │  обвязка
│                       хранение истории, трейсинг            │
├────────────────────────────────────────────────────────────┤
│  core/                agent, runtime, context, models,      │  ядро
│                       llm, tools                            │
│  tools_builtin/       встроенные инструменты                │  инструменты
│  memory/              векторная память (ChromaDB)           │  память
│  skills/              каталог скиллов                       │  скиллы
├────────────────────────────────────────────────────────────┤
│  core/contracts/      модели данных и протоколы             │  «общий язык»
└────────────────────────────────────────────────────────────┘
```

Направление зависимостей — **сверху вниз**: `interfaces → app → harness/core →
contracts`. Контракты ни от чего в проекте не зависят (кроме одноранговых
pydantic-моделей внутри `contracts/`), что позволяет подменять любую реализацию
на заглушку (см. `testing/fakes.py`).

## Ключевые компоненты и их связи

- **CLI и Telegram** передают обычный текст, вызовы скиллов и явные запросы
  интеграций в общий рантайм. Команды управления обрабатывает `CommandHandler`.
  Оба канала используют один `ChatState` с текущей сессией, моделью и фильтром
  вывода. `SessionIndex` хранит метаданные чатов по рабочим папкам. Только при
  пустом индексе и наличии старой истории возможен возврат к `console` при
  обычном запуске.
- **AgentRuntime** (`core/runtime/runtime.py`) — владеет `Agent`, `SessionStore`,
  списком `EventSink`, `ModelRegistry`. Принимает `Task`, ведёт две очереди
  (`owner` / `autonomous`) и очередь `paused`, выдаёт `TaskHandle`.
- **ReminderService** (`reminders.py`) — запускается вместе с `AgentRuntime`,
  читает расписание из SQLite и доставляет уведомления через консоль или Telegram.
  Канал по умолчанию берётся из `Task.interface`.
- **GoogleCalendar** (`google_calendar.py`) — обращается к основному календарю
  по OAuth. `tools_builtin/calendar.py` обрабатывает поручения владельца,
  а `ApprovalGate` запрашивает согласие перед любой записью.
  Команда `/calendar` в консоли запускает авторизацию и обновляет набор
  инструментов общего рантайма.
- **Приватный режим календаря** (`calendar_privacy.py`) — рантайм отмечает
  календарные поручения, а агент запрашивает согласие перед обращением к модели.
  В этом режиме разрешены только календарные инструменты, а контекст хранится
  временно в памяти и относится к одному профилю модели.
- **GitHubClient** (`github.py`) — обращается к официальному GitHub MCP через
  `GitHubMcpClient` и ограничивает запросы настроенным списком репозиториев. Запросы
  о GitHub и Git направляются в приватный режим до вызова модели. Агент
  допускает к выполнению только зарегистрированные инструменты GitHub.
  Поручения владельца используют механизм согласия и отдельный временный
  контекст. Подтверждённые репозитории сохраняет
  `GitHubRepositoryStore` в локальной SQLite. Создание ограничено настроенным
  владельцем. Отдельный инструмент CI публикует только шаблон
  `github_workflows.py` в новой ветке.
- **EspnClient** (`espn.py`) — подключает `sportsdata-mcp` через stdio.
  Каждый запрос расписания или таблицы ESPN использует отдельный процесс с
  группой `espn.scores`. Инструменты ограничивают период и поля ответа и
  применяют общий фильтр веб-источников.
- **Поиск товаров** (`tools_builtin/marketplace.py`) — отбирает карточки
  Wildberries, Ozon и Яндекс Маркета из веб-поиска и читает их разметку
  через общий загрузчик публичных страниц. Экземпляр инструмента хранит паузы
  по витринам в общем рантайме, а `interfaces/marketplace_links.py` извлекает
  ссылки ручной проверки для CLI и Telegram из результатов вызова.
  `tools_builtin/marketplace_reviews.py`
  дополняет отзывы Ozon через MPSTATS при наличии токена и разрешения на чтение.
- **Agent** (`core/agent/loop.py`) — агентный цикл. Владеет `ToolRegistry`,
  `ContextManager`, `ApprovalGate`, `Sandbox`, `MemoryStore`, `ModelResolver`,
  `response_filter`. `run(task, history, control)` — асинхронный генератор событий.
- **ContextManager** (`core/context/manager.py`) — сборка системного промпта из
  `ContextContributor` и подготовка списка сообщений (пересказ/обрезка/выкидывание).
- **ModelRegistry** (`core/models/registry.py`) — объединяет профили из
  `models.toml` и SQLite (`SqliteProfileStore`), разрешает модель в
  `ResolvedModel(client, settings, limits)`; через `GatewayPolicy` отклоняет
  прямые адреса провайдеров.
- **OpenAICompatibleClient** (`core/llm/openai_compatible.py`) — единый адаптер
  LLM API; добавляет в запрос метаданные задачи для логов шлюза.
- **LiteLLM Proxy** (`litellm_config.yaml`, Docker Compose) — LLM-шлюз перед
  провайдерами: алиасы чата и эмбеддингов, ключи провайдеров, виртуальные ключи
  с бюджетами, точка учёта вызовов. Публикует метрики `litellm_*` на `/metrics`
  и OTel-спаны в проект Phoenix `litellm-gateway`; клиентские `assistant_*` и
  трассы `ai-assistant` остаются отдельными источниками.
- **ToolRegistry** (`core/tools/registry.py`) — регистрация инструментов, валидация
  аргументов, таймауты, обрезка вывода, единая обработка ошибок.
- **McpStdioToolProvider** (`core/tools/mcp_stdio.py`) загружает описания
  инструментов доверенных локальных серверов при сборке реестра. Каждый вызов
  открывает отдельную stdio-сессию. GitHub использует собственный HTTP-клиент.
- **ApprovalGate + PolicySet** (`harness/approvals.py`, `harness/policy.py`) —
  решение allow/deny/ask по уровню риска и спискам разрешённых/запрещённых
  инструментов.
- **LocalSandbox** (`harness/sandbox.py`) — выполнение команд оболочки в workdir.
- **DockerSandbox** (`harness/docker_sandbox.py`) — выполнение команд в изолированном контейнере (опционально, `ASSISTANT_SANDBOX_BACKEND=docker`).
- **SqliteSessionStore** (`harness/sessions.py`) — история диалогов.
- **JsonlTracer** (`harness/tracing.py`) — запись событий в JSONL.
- **ChromaMemoryStore** (`memory/store.py`) — векторная память; **OpenAICompatibleEmbedder**
  (`memory/embedder.py`) — эмбеддинги через API шлюза.
- **DirectorySkillCatalog** (`skills/catalog.py`) — чтение скиллов.
- **build_runtime** (`app/bootstrap.py`) — собирает всё вместе по `Settings` и `Plugins`.

## Диаграмма компонентов (Mermaid)

```mermaid
flowchart TB
    subgraph UI["interfaces"]
        CLI["cli.py — консоль"]
        TG["telegram.py — бот"]
    end

    subgraph Core["core + harness"]
        RT["AgentRuntime<br/>очереди, приоритет, пауза/отмена"]
        AG["Agent<br/>агентный цикл"]
        CM["ContextManager<br/>промпт, пересказ, токены"]
        MR["ModelRegistry<br/>профили моделей"]
        TR["ToolRegistry<br/>схемы, проверка, таймауты"]
        GATE["ApprovalGate + PolicySet"]
        SB["LocalSandbox / DockerSandbox"]
        SS["SqliteSessionStore"]
    end

    subgraph Ext["Инструменты / память / скиллы"]
        TB["tools_builtin<br/>list_files, read_file, run_command,<br/>remember, forget, clear_all,<br/>web_search, web_read"]
        MEM["ChromaMemoryStore<br/>+ OpenAICompatibleEmbedder"]
        SK["DirectorySkillCatalog"]
        REM["ReminderService<br/>расписание в SQLite"]
        GC["GoogleCalendar<br/>OAuth и REST-клиент"]
        GH["GitHubClient<br/>список разрешённых репозиториев"]
        GHREPOS["GitHubRepositoryStore<br/>SQLite"]
        SPORTS["EspnClient<br/>sportsdata-mcp stdio"]
    end

    subgraph Out["Внешний мир"]
        GW["LiteLLM Proxy :4000<br/>алиасы, ключи, токены"]
        LLM["OpenAI-совместимые провайдеры<br/>(Ollama, DeepSeek, ...)"]
        EMB["Embedding API через шлюз"]
        WEB["Brave / Tavily<br/>резерв Bing RSS + Mwmbl"]
        TGAPI["Telegram Bot API"]
        GCAPI["Google Calendar API"]
        GHMCP["GitHub MCP"]
        ESPN["Публичные данные ESPN"]
    end

    CLI --- STATE["ChatState<br/>активный чат и модель"]
    TG --- STATE
    STATE --- IDX["SessionIndex<br/>sessions_index.json"]
    CLI -->|"Task"| RT
    TG -->|"Task"| RT
    RT --> AG
    RT --> SS
    RT --> REM
    AG --> CM
    AG --> MR
    AG --> GATE
    AG --> TR
    TB -->|run_command| SB
    TR --> MCP["MCP stdio"]
    AG --> MEM
    TR --> TB
    TB --> REM
    TB --> GC
    GC --> GCAPI
    TB --> GH
    GH --> GHREPOS
    GH -->|"MCP Streamable HTTP"| GHMCP
    TB --> SPORTS
    SPORTS --> ESPN
    CLI -->|"подключение через /calendar"| GC
    RT -->|"приватные поручения"| GC_CTX["PrivateHistory<br/>календарь или GitHub"]
    REM --> CLI
    REM --> TGAPI
    CM --> SK
    CM --> MEM
    MR --> GW
    MEM --> GW
    GW --> LLM
    GW --> EMB
    TB --> WEB
    TB --> SHOP["Поиск товаров"]
    SHOP --> WEB
    SHOP --> MARKETS["Wildberries, Ozon, Яндекс Маркет"]
    TG --> TGAPI
    RT -->|"события"| SINK["EventSink<br/>JsonlTracer, ..."]
```

## Границы и правила изоляции

- `core/contracts/` — **нельзя менять несовместимо**: существующие поля/методы не
  удаляются и не переименовываются, новые поля — со значениями по умолчанию
  (правило из README, раздел «Разработка»).
- `app/bootstrap.py::build_runtime` — единственная точка сборки; новые модули
  подключаются через `Plugins` (tool_providers, event_sinks, policies,
  session_store, llm, models, skill_catalog, memory_store, context_contributors).
- `list_files` и `read_file` проверяют пути относительно рабочей папки
  (`tools_builtin/filesystem.py`). У `run_command` другие границы. Локальная
  оболочка получает рабочий каталог и права процесса. Docker монтирует
  рабочую папку в `/work` с записью, корневая файловая система доступна только
  для чтения. Сеть по умолчанию отключена.
- Ключи провайдеров задаются на шлюзе. `SecretBox` с `ASSISTANT_SECRET_KEY`
  шифрует локальные ключи профилей и токен обновления календаря.

## Взаимосвязи по импортам (ключевые рёбра)

| Импортёр | Зависимость | Причина |
|---|---|---|
| `app/bootstrap.py` | `core.*`, `harness.*`, `skills`, `tools_builtin`, `memory` | композиция |
| `interfaces/cli.py` | `app`, `config`, `core.*`, `interfaces.commands`, `interfaces.telegram` | запуск и показ событий |
| `interfaces/commands.py` | `core.models`, `core.runtime`, `skills.invocation` | команды моделей |
| `interfaces/telegram.py` | `core.contracts`, `core.runtime`, `interfaces.commands` | бот |
| `core/agent/loop.py` | `core.context`, `core.contracts`, `core.models`, `core.tools`, `harness.approvals` | цикл |
| `core/context/contributors.py` | `core.contracts`, `skills.invocation` | сборка промпта |
| `core/models/registry.py` | `core.llm`, `core.context`, `core.models.*` | реестр моделей |
| `core/tools/registry.py` | `core.contracts` | реестр инструментов |
| `harness/approvals.py` | `core.contracts`, `harness.policy` | подтверждения |
| `memory/store.py` | `core.contracts`, `memory.embedder`, `chromadb` | память |
| `tools_builtin/web.py` | `core.contracts`, `tools_builtin.web_pages`, `tools_builtin.web_safety` | веб-поиск |

## MCP stdio tools

The runtime can register explicitly configured local MCP servers via `McpStdioToolProvider`. It uses newline-delimited JSON-RPC over subprocess stdin/stdout, retrieves paginated tool definitions during startup, then creates a fresh session per call to ensure process cleanup. This provider is configured from `Settings.mcp_servers` and included by `build_runtime` for both interfaces.
