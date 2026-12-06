# PROJECT_DIAGRAM — Mermaid-диаграммы

Диаграммы соответствуют коду на момент анализа. При изменении связей обновляй их.

## 1. Общая архитектура (поток задачи)

```mermaid
flowchart TB
    owner["Интерфейс владельца<br/>консоль, Telegram-бот"] -->|"submit(Task)"| runtime
    scheduler["Автономный режим<br/>(точка расширения, планировщик не реализован)"] -->|"submit(Task, source=autonomous)"| runtime

    subgraph core["Ядро и харнесс"]
        runtime["AgentRuntime<br/>очередь, приоритет владельца, пауза, отмена"]
        agent["Agent<br/>агентный цикл"]
        context["ContextManager<br/>сборка промпта, пересказ, подсчёт токенов"]
        models["ModelRegistry<br/>профили моделей"]
        registry["ToolRegistry<br/>схемы, проверка, таймауты"]
        gate["ApprovalGate + Policy<br/>подтверждение опасных действий"]
        sandbox["LocalSandbox / DockerSandbox<br/>команды оболочки"]
        sessions["SessionStore<br/>история в SQLite"]
        runtime --> agent
        runtime --> sessions
        agent --> context
        agent --> models
        agent --> gate
        agent --> registry
        registry --> sandbox
    end

    runtime -->|"события"| sinks["EventSink<br/>JsonlTracer, отчёты, бот"]
    runtime -->|"запуск и остановка"| reminders["ReminderService<br/>расписание в SQLite"]
    runtime -->|"приватный режим"| privateContext["Отдельный временный контекст интеграции"]
    reminders -->|"уведомление"| owner
    sinks -->|"при включении"| otel["Observability<br/>OTel: спаны, метрики, логи"]
    otel --> collector["OTel Collector"]
    collector --> phoenix["Phoenix (трейсы)"]
    collector --> prom["Prometheus → Grafana<br/>assistant_* и litellm_*"]
    models --> gateway["LiteLLM Proxy :4000<br/>алиасы, ключи, токены"]
    gateway -->|"/metrics (prometheus)"| prom
    gateway -->|"OTel-спаны"| collector
    memory -->|эмбеддинги| gateway
    gateway --> llm["LLM-провайдеры<br/>Ollama, DeepSeek, ..."]
    tools["Инструменты<br/>tools_builtin + MCP"] -->|ToolProvider| registry
    tools --> calendar["GoogleCalendar<br/>OAuth-токены и REST-клиент"]
    owner -->|"локальная команда /calendar"| calendar
    calendar --> google["Google Calendar API"]
    tools --> github["GitHubClient<br/>настроенные репозитории"]
    github --> githubRepos["GitHubRepositoryStore<br/>SQLite"]
    github -->|"MCP Streamable HTTP"| githubMcp["GitHub MCP"]
    github --> githubWorkflow["github_workflows.py<br/>шаблон CI"]
    tools --> sports["Спортивное расписание и таблицы"]
    tools --> shops["Поиск товаров"]
    shops --> retailers["Карточки маркетплейсов"]
    sports -->|MCP stdio| sportsdata["sportsdata-mcp<br/>группа espn.scores"]
    sportsdata --> espn["Публичные данные ESPN"]
    skills["Скиллы<br/>skills/*/SKILL.md"] -->|SkillCatalog| context
    memory["Память<br/>ChromaMemoryStore"] -->|MemoryStore| context
```

## 2. Жизненный цикл задачи (sequence)

```mermaid
sequenceDiagram
    participant UI as Интерфейс (CLI/Telegram)
    participant RT as AgentRuntime
    participant AG as Agent
    participant CM as ContextManager
    participant MR as ModelRegistry
    participant LLM as LiteLLM Proxy → LLM API
    participant TR as ToolRegistry
    participant G as ApprovalGate
    participant SK as EventSink

    UI->>RT: submit(Task)
    RT->>UI: TaskHandle
    RT->>AG: run(task, history, control)
    AG->>MR: resolve(model) → ResolvedModel
    AG->>CM: build_system_prompt(base, task)
    AG->>CM: build_memory_context(task)
    loop по шагам (max_steps/tokens)
        AG->>CM: prepare(messages) → summary/compact/truncate/drop
        AG->>LLM: complete(messages, specs, settings) + metadata(task_id, session_id, ...)
        LLM-->>AG: LLMResponse (text | tool_calls)
        alt tool_calls
            AG->>G: evaluate → allow/deny/ask
            opt ask
                G-->>UI: запрос подтверждения
                UI-->>G: Decision
            end
            AG->>TR: execute(call, ctx)
            TR-->>AG: ToolResult
        else без tool_calls
            AG-->>RT: RunFinished
        end
        AG-->>SK: события (run_started, llm_responded, tool_call_*, ...)
    end
    alt обычная задача
        RT->>RT: sessions.append(new_messages)
    else приватный календарь или GitHub
        RT->>RT: сохранить временный контекст интеграции и профиля модели
    end
    RT-->>UI: RunFinished/RunFailed
```

## 3. Поток долговременной памяти

```mermaid
flowchart LR
    A["remember(text)"] --> B["MemoryItem"]
    B --> C["OpenAICompatibleEmbedder<br/>embed_documents"]
    C --> D["ChromaMemoryStore.upsert"]
    D --> E[("chroma_memory/ (ChromaDB)")]
    Q["recall(query)"] --> C2["embed_query"]
    C2 --> F["collection.query (cosine)"]
    F --> G["select_recall_items<br/>threshold + near-max window"]
    G --> H["«## Что ты помнишь» в промпт"]
```

## 4. Поток веб-поиска

```mermaid
flowchart LR
    Q["web_search(query)"] --> S{"WebSafetyPolicy<br/>permits_query"}
    S -- нет --> X["BLOCKED_QUERY"]
    S -- да --> P["Настроенные Brave / Tavily<br/>резерв Bing RSS + Mwmbl"]
    P --> D["дедупликация, фильтр URL/текста"]
    D --> R["Ранжирование и выбор ссылок"]
    R --> W["Чтение страниц<br/>общее с web_read(urls)"]
    W --> SSRF{"публичный адрес?"}
    SSRF --> PG["HTML-парсер → блоки → фрагменты"]
    PG --> OUT["JSON: providers, sources, results, hidden_results"]
```

```mermaid
flowchart LR
    M["marketplace_search"] --> I["Поисковый индекс<br/>ссылки на карточки"]
    I --> G{"Пауза витрины активна?"}
    G -- нет --> C["Витрины WB, Ozon, Яндекс Маркета<br/>до двух карточек каждой"]
    G -- да --> Q["Карточки с источниками данных<br/>группы сравнимых предложений"]
    C -->|данные карточки или отказ| Q
    C -->|отзывы Ozon недоступны и задан токен| D["MPSTATS<br/>отзывы по ID Ozon"]
    D -->|выборка отзывов| Q
    Q -->|ссылки ручной проверки| UI["CLI и Telegram"]
```

## 5. Реестр моделей и хранилища

```mermaid
flowchart TB
    subgraph Sources["Источники профилей"]
        MT["models.toml<br/>(file profiles)"]
        DB["models.db<br/>(user profiles, SQLite)"]
    end
    MT --> MR["ModelRegistry"]
    DB --> MR
    GP["GatewayPolicy<br/>единый адрес из env"] -->|проверка и подстановка base_url| MR
    MR -->|resolve| RM["ResolvedModel<br/>client + settings + limits"]
    RM --> CL["OpenAICompatibleClient"]
    CL --> GW["LiteLLM Proxy :4000"]
    GW --> API["OpenAI-compat API"]
    KEY["ASSISTANT_SECRET_KEY"] --> SB["SecretBox (Fernet)"]
    SB --> DB
```

## 6. Слои пакета (зависимости)

```mermaid
flowchart BT
    C["core/contracts"] --> M["core/{agent,runtime,context,models,llm,tools}"]
    M --> H["harness"]
    H --> A["app/bootstrap"]
    A --> I["interfaces"]
    TB["tools_builtin, memory, skills"] --> M
```
