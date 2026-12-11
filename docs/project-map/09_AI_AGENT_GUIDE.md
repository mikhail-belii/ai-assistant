# 09 — Руководство для ИИ-агента (AI AGENT GUIDE)

> Как пользоваться этой картой при работе над проектом. **Исходный код всегда
> имеет приоритет над документацией.** Если карта расходится с кодом — верь коду
> и обнови карту.

## Обязательная навигация перед задачей

1. Прочитай `00_PROJECT_OVERVIEW.md` — понять, что за проект.
2. Прочитай этот файл (`09_AI_AGENT_GUIDE.md`), особенно раздел WHERE TO LOOK.
3. Определи затрагиваемые модули.
4. Изучи только релевантные разделы карты (не перечитывай всё).
5. Проверь информацию по реальному исходному коду (grep/read по путям из карты).
6. Проследи зависимости и побочные эффекты (см. CHANGE IMPACT ANALYSIS).

## WHERE TO LOOK

| Что нужно изменить | Где искать | Связанные модули |
|---|---|---|
| Интерфейс (консоль/бот) | `src/assistant/interfaces/cli.py`, `commands.py`, `telegram.py` | `core.runtime`, `app.bootstrap`, `core.contracts.events` |
| Выбор и переключение чатов | `src/assistant/harness/session_index.py`, `src/assistant/interfaces/cli.py`, `src/assistant/interfaces/commands.py` | `ChatState`, `interfaces.telegram`, `tests/interfaces/test_telegram.py` |
| Первый запуск и пути | `src/assistant/first_run.py`, `src/assistant/config.py`, `src/assistant/env_file.py` | `src/assistant/defaults/`, `tests/test_config_paths.py`, `tests/test_first_run.py` |
| Инструкции проекта | `src/assistant/app/bootstrap.py` (`project_prompt`) | `AGENTS.md`, `tests/test_project_instructions.py` |
| Приватный контекст интеграций | `src/assistant/integration_privacy.py`, `src/assistant/calendar_privacy.py`, `src/assistant/github.py` | `core.runtime`, `core.agent.loop`, `tests/test_github_mcp.py`, `tests/test_google_calendar.py` |
| Дополнительные MCP-серверы | `src/assistant/core/tools/mcp_stdio.py` | `config`, `app.bootstrap`, `tests/core/test_mcp_stdio.py` |
| Агентный цикл | `src/assistant/core/agent/loop.py`, `control.py` | `core.context`, `core.tools`, `core.models`, `harness.approvals` |
| Планирование/очередь задач | `src/assistant/core/runtime/runtime.py` | `core.agent`, `core.contracts.sessions` |
| Напоминания и каналы доставки | `src/assistant/reminders.py`, `src/assistant/tools_builtin/reminders.py` | `core.runtime`, `app.bootstrap`, `interfaces.cli`, `Task.interface` |
| Google Calendar | `src/assistant/google_calendar.py`, `src/assistant/tools_builtin/calendar.py` | `app.bootstrap`, `interfaces.google_calendar_auth`, `interfaces.approval_prompt` |
| GitHub | `src/assistant/github.py`, `src/assistant/tools_builtin/github.py` | `app.bootstrap`, `integration_privacy.py`, `interfaces.commands`, `interfaces.approval_prompt` |
| Спортивное расписание и таблицы | `src/assistant/espn.py`, `src/assistant/tools_builtin/sports.py` | `app.bootstrap`, `core.tools.mcp_stdio`, `tools_builtin.web_safety` |
| Контекст/системный промпт/пересказ | `src/assistant/core/context/{manager,contributors,summarizer,tokens}.py` | `core.contracts.context`, `skills.catalog`, `memory.store` |
| Модели и провайдеры | `src/assistant/core/models/{profiles,registry,stores,secrets,validation,embedders}.py`, `models.toml` | `core.llm`, `config` |
| LLM-адаптер (API) | `src/assistant/core/llm/openai_compatible.py` | `core.contracts.llm`, `core.contracts.messages`, `observability.context` |
| Политика шлюза | `src/assistant/core/gateway.py` | `core.models.registry`, `app.bootstrap`, `config` |
| Prompt injection / недоверенные данные | `src/assistant/core/security/injection.py` | `core.agent.loop`, `core.context.contributors`, `tools_builtin.memory`, `app.bootstrap` |
| LLM-шлюз | `litellm_config.yaml`, `docker-compose.yml`, `prometheus.yml`, `models.toml`, `embeddings.toml`, `.env.example` | `core.gateway`, `core.models`, `core.llm`, `config`, `app.bootstrap` |
| Инструменты (схемы/валидация/таймауты) | `src/assistant/core/tools/registry.py`, `src/assistant/tools_builtin/*.py` | `core.contracts.tools` |
| Файловые инструменты/безопасность путей | `src/assistant/tools_builtin/filesystem.py` | `core.contracts.tools`, `harness.sandbox` |
| Команды оболочки/песочница | `src/assistant/tools_builtin/shell.py`, `src/assistant/harness/{sandbox,docker_sandbox,sandbox_settings}.py` | `core.contracts.sandbox`, `app.bootstrap.build_sandbox`, `interfaces.commands` |
| Память (ChromaDB) | `src/assistant/memory/{store,embedder}.py`, `tools_builtin/memory.py` | `core.contracts.context`, `embeddings.toml` |
| Веб-поиск/чтение страниц | `src/assistant/tools_builtin/{web,web_pages,web_safety}.py` | `core.contracts.tools`, `skills/invocation.py` |
| Поиск товаров | `src/assistant/tools_builtin/{marketplace,marketplace_pages,marketplace_evidence,marketplace_reviews}.py` | `app.bootstrap`, `tools_builtin/{web,web_pages,web_safety}.py` |
| Скиллы | `src/assistant/skills/{catalog,invocation}.py`, `skills/*/SKILL.md` | `core.context.contributors` |
| Подтверждения/политики | `src/assistant/harness/{approvals,policy}.py` | `core.contracts.approvals`, `core.agent.loop` |
| История сессий | `src/assistant/harness/sessions.py` | `core.contracts.sessions` |
| Трейсинг/события | `src/assistant/harness/tracing.py`, `core/contracts/events.py` | `core.runtime`, `interfaces.cli` |
| Наблюдаемость (метрики/спаны/логи) | `src/assistant/observability/*.py`, `otel-collector-config.yaml`, `prometheus.yml`, `grafana/dashboards/*.json` | `core.agent.loop`, `core.runtime`, `interfaces.*`, Docker-стек в корне репозитория |
| Сборка (DI) | `src/assistant/app/bootstrap.py` | всё перечисленное выше |
| Конфигурация | `src/assistant/config.py`, `.env.example` | `app.bootstrap`, `interfaces.*` |
| Контракты (общий язык) | `src/assistant/core/contracts/*.py` | весь проект (правило: без обратной несовместимости) |
| Тесты | `tests/` (core/harness/app/interfaces + верхний уровень) | `src/assistant/testing/fakes.py` |

Для изменений каналов прочитай [правила интерфейсов](../../src/assistant/interfaces/AGENTS.md)
и [правила тестов](../../tests/AGENTS.md). Сценарий переключения чата между
каналами описан в [руководстве разработчика](07_DEVELOPMENT_GUIDE.md#проверка-общей-сессии).

## CHANGE IMPACT ANALYSIS — перед редактированием файла

Для каждого изменяемого файла выясни:

1. **Кто использует этот файл?** — grep по импорту/имени класса/функции
   (`grep -r "имя" src tests`).
2. **Какие модули от него зависят?** — см. раздел «Взаимосвязи по импортам» в
   `02_ARCHITECTURE.md`.
3. **Какие API/интерфейсы он затрагивает?** — особенно если это `core/contracts/*`
   (правило несовместимости), сигнатура `Tool.run`, модель pydantic, событие.
4. **Какие тесты выполнить?** — сопоставь файл с `tests/`: например,
   `core/models/*` → `tests/core/test_models.py`, `harness/policy.py` →
   `tests/harness/test_policy.py`, `tools_builtin/filesystem.py` →
   `tests/test_filesystem_tools.py`.
5. **Может ли изменение нарушить существующую функциональность?** — проверь
   потребителей событий (`EventSink`), сборку (`bootstrap`), сериализацию
   (JSONL/трейсы, SQLite payload) и обратную совместимость хранилищ.

Особые зоны риска:
- **`core/contracts/`** — изменения ломают всё; только аддитивно, по согласованию.
- **`app/bootstrap.py`** — состав встроенных инструментов проверяется тестом
  `tests/app/test_bootstrap.py` (точный порядок инструментов).
- **События** — новые/изменённые поля событий меняют формат `traces/*.jsonl`.
- **Хранилища** — смена схемы SQLite/ChromaDB ломает совместимость с существующими
  `.assistant/` данными.

## Работа с изменениями (после задачи)

1. Проверь, повлияли ли изменения на архитектуру.
2. Обнови соответствующие разделы Project Map (только при необходимости).
3. Обнови каталог модулей при добавлении новых компонентов.
4. Обнови диаграммы (`PROJECT_DIAGRAM.md`, `02_ARCHITECTURE.md`) при изменении связей.
5. Проверь актуальность путей к файлам.

Не обновляй документы без необходимости — только когда код реально изменился.

## Правила навигации для больших проектов

- Иди от точек входа (`interfaces/cli.py`, `app/bootstrap.py`) вглубь.
- Используй grep по символам, импортам и вызовам, а не чтение «всего подряд».
- Веди промежуточные заметки, отмечай неисследованные области.
- Не объявляй анализ завершённым, пока важные части не изучены.
- Исключай `.venv`, `__pycache__`, `.assistant/`, `.git`, `node_modules` и т.п.
