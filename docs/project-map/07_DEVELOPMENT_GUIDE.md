# 07 — Руководство разработчика

## Быстрый старт

```bash
git clone <адрес репозитория>
cd assistant
uv sync
```

1. Создать `.env` по образцу `.env.example`.
2. Сгенерировать мастер-ключ:
   ```bash
   uv run python -c "from assistant.core.models import generate_secret_key; print(generate_secret_key())"
   ```
   и записать его в `ASSISTANT_SECRET_KEY`.
3. Для памяти — Ollama с эмбеддингами: `ollama pull bge-m3` (для России — импорт
   GGUF с Hugging Face, см. README).
4. Для локальной LLM — Ollama с `OLLAMA_CONTEXT_LENGTH` из `models.toml`.
5. Запустить шлюз: `docker compose up -d litellm` (`LITELLM_MASTER_KEY` из `.env`).
6. Запуск: `uv run assistant` (в обычном терминале, не во встроенной консоли
   PyCharm — там ввод ключа при `/add_provider` виден на экране).

## Команды разработчика

```bash
uv run pytest          # все тесты (без сети и настоящей модели)
uv run pyright         # строгая проверка типов
uv run ruff check .    # линтер
uv run ruff format .   # форматирование
```

Запуск одного теста:
`uv run pytest tests/core/test_agent.py::test_text_answer_finishes_in_one_step -q`.

## Консольные команды ассистента

`/help`, `/models`, `/model <имя>`, `/default <имя>`, `/add_provider`,
`/remove_provider <имя>`, `/check [имя]`, `/new`, `/clear`, `/chats [номер|ID]`,
`/logs [уровень]`, `/skill web-research <запрос>`,
`/sandbox [<образ>|check|suggest]`, `/exit`.

## Конвенции и правила

- **Ветка `main` защищена** — изменения только через pull request.
- **`src/assistant/core/contracts/`** — изменения затрагивают всю команду:
  - только через PR с ревью;
  - существующие поля и методы не удаляются и не переименовываются;
  - новые поля — со значениями по умолчанию.
- **Тесты** пишутся на заглушках из `assistant.testing`; тесты с настоящей моделью
  помечаются `@pytest.mark.llm` и по умолчанию не запускаются.
- **Логирование** через `logging`, не `print` (кроме консольного клиента).
- Код на русском в сообщениях пользователю; комментарии — русский/английский.
- Python 3.12: используются `match`/`case`, generics PEP 695 (`class Foo[T]`).

## Как добавить инструмент

1. Создать класс `Tool[ArgsModel]` (pydantic-модель аргументов), определить
   `name`, `description`, `risk`, `args_model`, `async def run(args, ctx)`.
2. Зарегистрировать: либо в `app/bootstrap.py::build_runtime` (встроенные), либо
   через `Plugins.tool_providers` (плагины).
3. Добавить тесты с `EchoTool`-подобной заглушкой из `testing/fakes.py`.

## Как добавить скилл

1. Создать папку `skills/<имя>/SKILL.md` с frontmatter:
   ```markdown
   ---
   name: <имя>
   description: <краткое описание>
   ---
   <текст инструкции>
   ```
2. Каталог подхватывается автоматически (`DirectorySkillCatalog`), в системный
   промпт попадает список, полный текст — через инструмент `load_skill`.

## Как добавить модель

- Алиас шлюза: добавить `model_name` и `litellm_params` в `litellm_config.yaml`,
  затем профиль в `models.toml` с `model` = имя алиаса. Адрес шлюза в профиле не
  указывается: он один для всех моделей (`ASSISTANT_GATEWAY_BASE_URL`).
- Файловый профиль: добавить `[models.<имя>]` в `models.toml`.
- Пользовательская модель: команда `/add_provider` (интерактивный мастер с
  проверкой tool calling). Мастер запрашивает только имя профиля и алиас шлюза;
  адрес и ключ берутся от шлюза. Профиль хранится в `.assistant/models.db`.
  Прямой адрес провайдера отклоняется.
- Бюджет в USD задаётся виртуальным ключом LiteLLM (`POST /key/generate` с
  `max_budget`), затем ключ записывается в `LITELLM_API_KEY`.
- Цены для оценки в `/usage` LiteLLM берёт из каталога
  `model_prices_and_context_window.json`: он обновляется вместе с пакетом,
  подтягивается с GitHub при старте шлюза и учитывает off-peak тарифы. Поэтому
  цены облачных моделей в `litellm_config.yaml` не дублируются. Для локальных
  моделей задавайте явные нули в `model_info`: их нет в каталоге, а без цены
  LiteLLM не вернёт `x-litellm-response-cost`, и вызов будет учтён как нулевой.
  Обновить каталог без перезапуска:
  `curl -X POST http://localhost:4000/reload/model_cost_map -H "Authorization: Bearer $LITELLM_MASTER_KEY"`.

## Песочница (Docker)

Песочница выбирается настройкой `ASSISTANT_SANDBOX_BACKEND`:

- `local` (по умолчанию) — `LocalSandbox`, команды на хосте;
- `docker` — `DockerSandbox`, команды в изолированном контейнере
  (`--network none`, не-root, read-only, лимиты ресурсов).

Дополнительные настройки: `ASSISTANT_SANDBOX_IMAGE` (образ),
`ASSISTANT_SANDBOX_DOCKER_USER/MEMORY/CPUS/PIDS_LIMIT`, `ASSISTANT_SANDBOX_NETWORK`
(`none` — изоляция по умолчанию, `bridge` — сеть, если агенту нужно ставить
зависимости). Требуется установленный Docker. Образ выбирает пользователь под
стек проекта и должен содержать его инструментарий; по умолчанию
(`python:3.12-slim`) есть только `python` и `sh`. В консоли команда `/sandbox`
показывает/меняет образ (выбор сохраняется в `.assistant/sandbox.json`),
`/sandbox check` проверяет его наличие, `/sandbox suggest` предлагает образ по
структуре проекта (моделью).

## Как подменить реализацию

Любой контракт из `core/contracts` (`LLMClient`, `SessionStore`, `MemoryStore`,
`Sandbox`, `ApprovalHandler`, `EventSink`, `SkillCatalog`, `ContextContributor`,
`ToolProvider`) можно подменить в `build_runtime(settings, Plugins(...))`. Это
основной механизм для тестов и расширений.

## Структура тестов

```
tests/
├── core/          # agent, context, models, runtime, openai_compatible,
│                  # registry, summarization, cancellation
├── harness/       # policy, approvals, tracing, sessions, sandbox
├── app/           # bootstrap (сборка рантайма)
├── interfaces/    # commands, telegram
└── test_*.py      # filesystem_tools, memory_store, memory_precision,
                   # skills, web_research
```

Тесты используют `tmp_path` (временная workdir), `InMemorySessionStore`,
`InMemoryMemoryStore`, `FakeLLMClient` — без сети и реальной модели.
