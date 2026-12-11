# 04 — Потоки данных

## 1. Жизненный цикл задачи

CLI выбирает чат через `resolve_session`. Флаг `-n` создаёт чат, `-r` задаёт ID,
без флагов открывается последняя активная сессия рабочей папки. При совместном
запуске консоль и бот получают один `ChatState`. Команды `/new` и `/chats`
меняют активный чат в обоих каналах. `/clear` очищает историю текущей сессии.

`CommandHandler.is_command` отделяет команды интерфейса от поручений.
`/skill <имя> [задача]`, `/calendar ask <вопрос>` и `/github ask <вопрос>`
проходят через `submit`. До вызова рантайма канал обновляет `SessionIndex`.

### Обычное поручение

```
Интерфейс (CLI/Telegram)
  │  text → Task(text, session_id, model, interface, source, budget)
  ▼
runtime.submit(task) ──→ TaskHandle
  │  задача ставится в очередь (owner|autonomous)
  │  emit TaskQueued
  ▼
AgentRuntime._work() → _execute_job() → _drive() → _run_job()
  │  загрузка истории: sessions.load(session_id)
  ▼
Agent.run(task, history, control)  ── асинхронный генератор AgentEvent
  │
  ├─ resolve model → ResolvedModel(client, settings, limits)
  ├─ build_system_prompt (база + contributors)
  ├─ messages = [system, *history, user]
  ├─ цикл по шагам (max_steps, max_total_tokens):
  │    ├─ ContextManager.prepare → summary | compact | truncate | drop
  │    │     └─ emit ContextCompacted (если изменилось)
  │    ├─ _inject_memory_context → отдельное system-сообщение перед вопросом
  │    ├─ client.complete(prepared_messages, specs, settings)
  │    │     ├─ metadata: task_id, session_id, source, interface, call_purpose
  │    │     ├─ POST http://localhost:4000/v1/chat/completions → LiteLLM Proxy → провайдер
  │    │     └─ emit LLMResponded; калибровка TokenCounter
  │    ├─ если нет tool_calls → emit RunFinished, выход
  │    └─ иначе для каждого вызова:
  │          ├─ emit ToolCallStarted
  │          ├─ gate.evaluate → allow | deny | ask
  │          │     ├─ deny  → emit ApprovalResolved(deny, policy)
  │          │     └─ ask   → emit ApprovalRequested → gate.ask → emit ApprovalResolved
  │          ├─ ToolRegistry.execute (параллельно через asyncio.gather)
  │          │     └─ (опционально) sandbox.run / memory.remember / httpx
  │          ├─ emit InjectionDetected (если в выводе нашли инъекцию)
  │          └─ emit ToolCallFinished
  ▼
RunFinished/RunFailed
  │  runtime._save_history → sessions.append(new_messages)
  │  runtime._emit → handle.deliver + каждый sink.handle (JsonlTracer)
  ▼
интерфейс показывает ответ; трейс записан в <data>/traces/<task_id>.jsonl
```

### Приватное поручение

`submit` сначала разбирает явные команды интеграций, затем проверяет признаки
запроса в обычном тексте и продолжения недавнего диалога. Рантайм выбирает
модель и ищет `PrivateHistory` по паре «сессия, интеграция». Предыдущие сообщения
доступны при совпадении имени профиля, адреса шлюза и имени модели. Буфер хранит
до трёх последних обменов, срок действия — 15 минут с последнего добавления.

Агент проверяет доступность интеграции и запрашивает согласие на обработку
моделью. Используются отдельный промпт и набор инструментов. Общая история,
поиск по памяти, скиллы и пересказ моделью исключены. Для опасной записи
нужно отдельное подтверждение. Новые сообщения `RunFinished` остаются в буфере
процесса. Заголовок в индексе чатов обрабатывается отдельно, см. [хранилища](05_API_AND_DATABASE.md).

## 2. Поток событий

Все события — `AgentEvent` (pydantic, дискриминатор `type`). Источник — `Agent.run`
и `AgentRuntime`. Потребители — `TaskHandle.events()` (интерфейс) и `EventSink`
(`JsonlTracer`, опциональный `OtelEventSink`, подписчики из `Plugins.event_sinks`).
Для приватных задач `_emit` завершает работу сразу после `handle.deliver`.

`InjectionDetected` интерфейсы показывают системной строкой `[защита]` (категория
`security`); в Telegram — сообщением «Защита: …». Событие не заменяет
предупреждение в тексте инструмента и запись в лог.

Обычный запуск начинается с `task_queued` и `run_started`. Если контекст
изменился, `context_compacted` предшествует `llm_responded`. Вызов инструмента
даёт `tool_call_started`, при необходимости события подтверждения и проверки
вывода, затем `tool_call_finished`. Цикл продолжается до `run_finished` или
`run_failed`. Для `/skill web-research` начальный вызов может предшествовать
первому ответу модели. Автономная задача может получить `task_paused` и `task_resumed`.

## 3. Поток контекста (системный промпт и память)

```
ContextManager.build_system_prompt(base, task)
  base = settings.system_prompt | default_system_prompt(workdir)
  + project_prompt           → непустой AGENTS.md в корне workdir при сборке
  + SkillsContributor        → «## Скиллы» (список + полный текст вызванного скилла)
  + [plugins.context_contributors]
  + DynamicSection           → ESPN и напоминания, если подключены
  + MemoryPolicyContributor  → «## Долговременная память» (правила remember/forget)

ContextManager.build_memory_context(task)
  + MemoryContributor        → «## Что ты помнишь» (recall по тексту задачи)
```

`MemoryContributor.contribute` вызывает `MemoryStore.recall` и берёт до `memory_recall_limit` записей с score не ниже
`memory_recall_threshold`; в текст для модели score не попадает. Результат уходит
модели отдельным system-сообщением перед текущей репликой пользователя и не
сохраняется в истории сессии.

## 4. Поток памяти (ChromaDB)

```
remember(text, instruction, category, tags)
  → MemoryItem
  → ChromaMemoryStore.remember
      ├─ нормализация текста, проверка дубликатов
      ├─ embedder.embed_documents([text]) → вектор
      ├─ collection.upsert(id, embedding, document, metadata)
      └─ enforce max_items (удаление самых старых)

recall(query)
  → embedder.embed_query(query) → POST http://localhost:4000/v1/embeddings (алиас шлюза) → вектор
  → collection.query(n_results=min(limit*2, max_items), distances)
  → score = max(0, 1 - distance)  (cosine similarity)
  → select_recall_items(limit, threshold)
  → список MemoryItem (текст + instruction + tags + score)
```

Fallback: при сбое embeddings/Chroma — `word_recall` (совпадение слов). При смене
embedding-модели (`signature` в метаданных коллекции) — автоматическая
переиндексация в новую коллекцию.

## 5. Поток веб-поиска

```
web_search(query, limit, read_sources)
  → WebSafetyPolicy.permits_query → иначе BLOCKED_QUERY
  → Brave / Tavily по очереди до двух подходящих доменов, для списка ссылок параллельно
  → при отсутствии ключей или пригодных ссылок: Bing RSS + Mwmbl
  → парсинг, дедупликация по _source_key, фильтр URL и заголовков
  → при разрешённом чтении до двух пар страниц, отбор двух разных текстов по теме
  → AgentLoop ограничивает web_search и web_read общим лимитом на задачу
  → JSON {providers, sources, results, hidden_results}; кэш на 60 с

web_read(urls, query)
  → WebSafetyPolicy.permits_url (и редиректы)
  → SSRF-защита: только публичные IP, без credentials, стандартный порт HTTP или HTTPS
  → загрузка до 1 МБ, HTML-парсер → блоки текста
  → _passages: чанки, ранжирование по совпадению слов, до 4 фрагментов
  → WebPage(requested_url, url, title, published_at, passages, filtered, error)
```

## 6. Поток подтверждений (approval)

```
Agent: gate.evaluate(task, call, risk)
  policy = PolicySet.for_task(task)        # owner | autonomous
  ├─ denied_tools/allowed_tools → deny
  ├─ risk.at_least(approval_required_from) → ask
  └─ иначе allow

gate.ask(task, call, risk)
  → handler = owner_handler | autonomous_handler
  → Decision.approve() | Decision.deny(reason)
```

CLI: `ConsoleApprovalHandler` спрашивает в консоли. Telegram: `TelegramInterface`
шлёт inline-клавиатуру `approval:<key>:yes|no` (таймаут 120 с). Автономный режим
по умолчанию: `AutoDeny("в автономном режиме опасные действия запрещены")`.

Пока поручение CLI ждёт решения владельца, рантайм может взять из общей очереди
одно поручение Telegram. Его подтверждения приходят в Telegram. Оба поручения
сохраняют свои сообщения в общей истории по мере завершения. Бот читает события
своего `TaskHandle` и сообщает о начале работы, вызовах инструментов и результате.

## 7. Поток телеметрии (клиент и шлюз)

```
Клиент (ai-assistant)
  → OTLP/HTTP :4318 → OTel Collector
      ├─ metrics → Prometheus job "assistant" → Grafana «AI Assistant — токены и задачи»
      └─ traces  → Phoenix project "ai-assistant"

LiteLLM Proxy
  ├─ /metrics (callback prometheus) → Prometheus job "litellm" → Grafana «AI Assistant — шлюз LiteLLM»
  └─ OTLP/HTTP :4318 (callback otel) → OTel Collector → Phoenix project "litellm-gateway"
```

Клиентские метрики называются `assistant_*` и описывают поведение агента;
метрики шлюза — `litellm_*` и описывают запросы, провайдеров, токены, задержки и
стоимость. Разделение обеспечивается разными Prometheus job, разными дашбордами
Grafana и разными проектами Phoenix.

Клиент не считает цену сам: он читает `x-litellm-response-cost` из ответа шлюза,
добавляет её в `Usage.cost_usd`, локальный `usage_events.cost_usd` и счётчик
`assistant.llm.cost`. Цену считает LiteLLM по каталогу
`model_prices_and_context_window.json`, который подтягивается с GitHub при старте
шлюза и учитывает off-peak тарифы. В `litellm_config.yaml` цены облачных моделей
не дублируются; явные нули заданы только локальным Ollama-моделям, которых в
каталоге нет, — иначе шлюз не отдаст заголовок и вызов будет учтён как нулевой.
