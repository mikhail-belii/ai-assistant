# 00 — Обзор проекта

> Источник истины — код в `src/assistant/`. [Запуск и настройка](../../README.md) · [Навигация по коду](09_AI_AGENT_GUIDE.md)

## Назначение

**Assistant** выполняет поручения владельца из CLI и Telegram. Оба канала
используют один `AgentRuntime` и общий `ChatState`. Чаты привязаны к рабочему
каталогу. Рантайм поддерживает приоритет владельца над автономными задачами.
Планировщика автономной разработки и публикации отчётов в приложении нет.
Сервис напоминаний работает по собственному расписанию.

Проект использует готовые модели по API.

## Основные возможности

- агентный цикл: модель → вызовы инструментов → результаты → модель, с лимитами
  шагов и токенов;
- любой OpenAI-совместимый провайдер (Ollama, DeepSeek, Yandex AI Studio, vLLM,
  LM Studio), модели описаны профилями и переключаются на лету;
- LLM-шлюз LiteLLM Proxy в Docker Compose: все вызовы чата и эмбеддингов идут
  через единую точку, провайдеры и их ключи описаны в `litellm_config.yaml`;
  профили с прямыми адресами провайдеров запрещены;
- инструменты с проверкой аргументов, таймаутами, уровнями риска и подтверждением
  опасных действий;
- защита от prompt injection: вывод инструментов и найденная память проверяются на
  типовые указания и помечаются как данные, а опасные записи в память отклоняются;
- рантайм с очередью задач: поручения владельца вытесняют автономную работу;
- история обычных диалогов в SQLite, индекс чатов в JSON, события в JSONL;
- опциональная наблюдаемость: клиентские OTel-метрики и спаны (`assistant_*`,
  проект Phoenix `ai-assistant`), отдельные метрики шлюза (`litellm_*`, проект
  `litellm-gateway`), Phoenix, Prometheus, Grafana и локальный учёт токенов и стоимости;
- контекст: системный промпт собирается из частей, длинная история пересказывается
  моделью, подсчёт токенов калибруется под модель; найденная память передаётся
  отдельным сообщением, а не смешивается с инструкциями;
- долговременная память через векторный поиск (ChromaDB + эмбеддинги);
- консольный клиент и Telegram-бот с напоминаниями по расписанию и доступом
  к личному Google Calendar и выбранным репозиториям GitHub после подключения,
  а также к спортивному расписанию, результатам и таблицам через ESPN MCP.

## Ключевые факты

| Параметр | Значение |
|---|---|
| Язык | Python 3.12 (см. `.python-version`) |
| Менеджер зависимостей | uv (`pyproject.toml`, `uv.lock`) |
| Пакет | `assistant` (исходники в `src/assistant/`) |
| Точка входа CLI | `assistant = assistant.interfaces.cli:main` |
| Модульный запуск | `python -m assistant` → `assistant.interfaces.cli:main` |
| Проверка типов | pyright, режим `strict` |
| Линтер/форматтер | ruff |
| Тесты | pytest + pytest-asyncio (`asyncio_mode = "auto"`) |
| Асинхронность | asyncio повсеместно |

## Технологический стек (кратко)

- **Pydantic v2 / pydantic-settings** — модели данных и конфигурация.
- **openai** — адаптер к OpenAI-совместимым LLM API (AsyncOpenAI).
- **LiteLLM Proxy** — LLM-шлюз в Docker Compose: алиасы чат-моделей и эмбеддингов,
  ключи провайдеров, виртуальные ключи с бюджетами, единая точка вызовов.
- **httpx** — HTTP для веб-поиска, чтения страниц и embedding API.
- **chromadb** — векторное хранилище долговременной памяти.
- **cryptography (Fernet)** — шифрование ключей профилей и токена обновления календаря.
- **aiogram** — Telegram-бот.
- **python-dotenv** — чтение `.env`.

## Точки входа

| Вход | Файл | Назначение |
|---|---|---|
| `uv run assistant` | `src/assistant/interfaces/cli.py::main` | основной консольный клиент |
| `python -m assistant` | `src/assistant/__main__.py` | перенаправляет в `cli.main` |
| Telegram smoke-тест | `src/assistant/interfaces/telegram_smoke.py::main` | отдельный проверочный бот |

## Структура верхнего уровня

```
.
├── src/assistant/        # исходный код пакета
│   └── defaults/         # профили и скиллы для первого запуска
├── skills/               # пять скиллов, включая web-research и run-tests
├── tests/                # тесты (core/, harness/, app/, interfaces/, observability/ + верхний уровень)
├── docs/project-map/     # эта карта знаний
├── models.toml           # профили LLM-моделей (общие для команды)
├── embeddings.toml       # профили embedding-моделей
├── litellm_config.yaml   # алиасы и провайдеры LLM-шлюза
├── docker-compose.yml    # LiteLLM Proxy и стек наблюдаемости
├── .env.example          # образец переменных окружения
├── .python-version       # 3.12
├── pyproject.toml        # зависимости, точки входа, линтеры, pytest
├── uv.lock               # зафиксированные зависимости
└── README.md             # подробная пользовательская документация
```

## Что генерируется во время работы (не в git)

CLI создаёт недостающие файлы конфигурации в `ASSISTANT_CONFIG_DIR`
(по умолчанию `~/.assistant` или `%APPDATA%\assistant`). Данные хранятся
в `ASSISTANT_DATA_DIR`, иначе в существующей `.assistant/` рабочей папки,
иначе в каталоге конфигурации. Часть файлов появляется при подключении функций.

```
<data>/
├── sessions_index.json   # каталоги, заголовки чатов, модели и время активности
├── usage.db              # токены и стоимость вызовов
├── github_repositories.db # подтверждённые репозитории
├── credentials.google_calendar.key # зашифрованный токен обновления
├── sessions.db           # история чатов (SQLite)
├── models.db             # добавленные модели + зашифрованные ключи (SQLite)
├── reminders.db          # расписание и попытки доставки напоминаний (SQLite)
├── chroma_memory/        # векторы, тексты и метаданные памяти (ChromaDB)
├── sandbox.json          # выбранный образ Docker-песочницы
└── traces/<task_id>.jsonl# трейсы обычных задач
```

## Следующие разделы

1. [01_PROJECT_STRUCTURE.md](01_PROJECT_STRUCTURE.md) — структура директорий и файлов.
2. [02_ARCHITECTURE.md](02_ARCHITECTURE.md) — архитектура и связи.
3. [03_MODULES_AND_COMPONENTS.md](03_MODULES_AND_COMPONENTS.md) — каталог модулей.
4. [04_DATA_FLOW.md](04_DATA_FLOW.md) — потоки данных.
5. [05_API_AND_DATABASE.md](05_API_AND_DATABASE.md) — API и базы данных.
6. [06_DEPENDENCIES.md](06_DEPENDENCIES.md) — зависимости и интеграции.
7. [07_DEVELOPMENT_GUIDE.md](07_DEVELOPMENT_GUIDE.md) — руководство разработчика.
8. [08_KNOWN_ISSUES_AND_TECH_DEBT.md](08_KNOWN_ISSUES_AND_TECH_DEBT.md) — проблемы и техдолг.
9. [09_AI_AGENT_GUIDE.md](09_AI_AGENT_GUIDE.md) — навигация для ИИ-агента (WHERE TO LOOK).

[Диаграммы](PROJECT_DIAGRAM.md) · [Правила обновления](MAINTENANCE_RULES.md)
