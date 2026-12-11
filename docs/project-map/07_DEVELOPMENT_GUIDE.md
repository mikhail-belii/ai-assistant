# 07 — Руководство разработчика

## Быстрый старт

```bash
git clone <адрес репозитория> ai-assistant
cd ai-assistant
uv sync
```

1. Создать `.env` по [минимальному примеру](../../README.md#быстрый-старт). Если используете `.env.example`, удалите незаполненные строки, включая пустой `ASSISTANT_TELEGRAM_OWNER_ID`.
2. Сгенерировать мастер-ключ:
   ```bash
   uv run python -c "from assistant.core.models import generate_secret_key; print(generate_secret_key())"
   ```
   и записать его в `ASSISTANT_SECRET_KEY`.
3. Задать в `.env` административный ключ `LITELLM_MASTER_KEY` и клиентский
   `LITELLM_API_KEY`. Оба штатных файла профилей используют клиентский ключ.
4. Для локального профиля запустить Ollama с `OLLAMA_CONTEXT_LENGTH=8192`
   и загрузить `ollama pull qwen3:14b`. Память по умолчанию использует
   `ollama pull bge-m3`. Отключается через `ASSISTANT_MEMORY_ENABLED=false`.
5. Запустить `docker compose up -d litellm`, затем `uv run assistant`.
   Команда `/check local` проверяет вызов инструмента у выбранной модели.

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

Список команд доступен через `/help` в каждом канале и в [README](../../README.md#команды-консольного-клиента).
Команды интерфейса обрабатывает `CommandHandler`. Вызовы скиллов,
`/calendar ask` и `/github ask` передаются рантайму как поручения.

### Проверка общей сессии

Создайте чат через `/new` в консоли и отправьте нейтральное сообщение.
В Telegram создайте второй чат, затем вернитесь к первому через `/chats <ID>`.
Следующий вопрос в консоли должен продолжить первый диалог. Автоматическая
проверка с подменой модели и транспорта выполняется командой
`uv run pytest tests/interfaces/test_telegram.py::test_chat_switch_is_shared_between_cli_and_telegram -q`.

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
   промпт попадает список. Полный текст добавляется при явном вызове
   `/skill <имя> [задача]` или загружается инструментом `load_skill`.
3. Для поставки вместе с пакетом добавьте файл в `src/assistant/defaults/skills/`.
   При запуске `ensure_user_config` копирует только отсутствующие файлы.
   Локальный каталог скиллов имеет приоритет над пользовательским целиком.

## Как добавить модель

- Алиас шлюза: добавить `model_name` и `litellm_params` в `litellm_config.yaml`,
  затем профиль в `models.toml` с `model` = имя алиаса. Адрес шлюза в профиле не
  указывается: он один для всех моделей (`ASSISTANT_GATEWAY_BASE_URL`).
- Файловый профиль: добавить `[models.<имя>]` в `models.toml`.
- Пользовательская модель: команда `/add_provider` (интерактивный мастер с
  проверкой tool calling). Мастер запрашивает имя профиля, алиас шлюза
  и размер окна контекста. Профиль ссылается на `LITELLM_API_KEY`. Профиль хранится в `<data>/models.db`.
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
  (по умолчанию без сети, пользователь `1000:1000`, лимиты ресурсов).

Дополнительные настройки: `ASSISTANT_SANDBOX_IMAGE` (образ),
`ASSISTANT_SANDBOX_DOCKER_USER/MEMORY/CPUS/PIDS_LIMIT`, `ASSISTANT_SANDBOX_DOCKER_NETWORK`
(`none` — изоляция по умолчанию, `bridge` — сеть, если агенту нужно ставить
зависимости). Требуется установленный Docker. Образ выбирает пользователь под
стек проекта и должен содержать его инструментарий; по умолчанию
(`python:3.12-slim`) есть только `python` и `sh`. В консоли команда `/sandbox`
показывает/меняет образ (выбор сохраняется в `<data>/sandbox.json`),
`/sandbox check` проверяет его наличие, `/sandbox suggest` предлагает образ по
структуре проекта и сохраняет распознанное имя. Корень контейнера доступен только для чтения, рабочая папка смонтирована в `/work` с записью.

## Как подменить реализацию

В `build_runtime(settings, Plugins(...))` передаются заглушки модели, истории,
памяти, подтверждений и интеграций. Полный список полей приведён в
[разделе о зависимостях](06_DEPENDENCIES.md). Песочницу собирает `build_sandbox`
из настроек. Её можно заменить методом `runtime.agent.set_sandbox(...)`.

## Структура тестов

Проверки распределены между `tests/core/`, `tests/harness/`, `tests/app/`,
`tests/interfaces/` и `tests/observability/`. В корне `tests/` находятся
сценарии интеграций, памяти, скиллов и настроек. См. [инструкции тестов](../../tests/AGENTS.md).

Тесты используют `tmp_path` (временная workdir), `InMemorySessionStore`,
`InMemoryMemoryStore`, `FakeLLMClient` — без сети и реальной модели.
