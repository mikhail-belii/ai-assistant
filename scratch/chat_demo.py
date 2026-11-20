import asyncio
import json
import os
import platform
import sys
from pathlib import Path

from dotenv import load_dotenv

from assistant.core.agent import Agent
from assistant.core.contracts import (
    AgentEvent,
    ApprovalResolved,
    Decision,
    GenerationSettings,
    LLMResponded,
    RiskLevel,
    RunFailed,
    RunFinished,
    Task,
    ToolCall,
    ToolCallFinished,
    ToolCallStarted,
)
from assistant.core.llm import OpenAICompatibleClient
from assistant.core.tools import ToolRegistry
from assistant.harness import (
    ApprovalGate,
    EventBroadcaster,
    JsonlTracer,
    LocalSandbox,
    SqliteSessionStore,
)
from assistant.tools_builtin import ListFilesTool, ReadFileTool, RunCommandTool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / ".assistant"
SESSION_ID = "console"
SHELL = "cmd.exe (Windows)" if sys.platform == "win32" else "sh"
SYSTEM_PROMPT = (
    "Ты ассистент-разработчик. У тебя есть доступ к файлам проекта и к командной строке "
    "через инструменты. Не выдумывай содержимое файлов — сначала посмотри их инструментами. "
    f"Операционная система: {platform.system()}. Команды выполняются через {SHELL}, "
    "используй синтаксис этой оболочки. Отвечай по-русски, кратко."
)


class ConsoleApprovalHandler:
    async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
        args = json.dumps(call.arguments, ensure_ascii=False)
        print(f"\n  ⚠ Агент хочет выполнить {call.name}({args}) [риск: {risk}]")
        answer = await asyncio.to_thread(input, "  Разрешить? [y — да / иначе причина отказа]: ")
        if answer.strip().lower() in {"y", "yes", "д", "да"}:
            return Decision.approve()
        return Decision.deny(answer.strip())


def show(event: AgentEvent) -> None:
    match event:
        case LLMResponded():
            print(
                f"  [шаг {event.step}] {event.usage.input_tokens}→{event.usage.output_tokens} ток."
            )
        case ToolCallStarted():
            print(f"  → {event.call.name}({event.call.arguments})")
        case ApprovalResolved() if not event.approved:
            print(f"  ✗ отклонено ({event.decided_by}): {event.reason or 'без причины'}")
        case ToolCallFinished():
            mark = "ошибка" if event.result.is_error else "ок"
            preview = event.result.content[:120].replace("\n", " | ")
            print(f"  ← [{mark}, {event.duration_ms} мс] {preview}")
        case RunFinished():
            note = "" if event.stop_reason == "completed" else f" (остановлен: {event.stop_reason})"
            print(f"\nАссистент{note}: {event.answer}")
            print(f"  [шагов: {event.steps}, токенов: {event.usage.total_tokens}]")
        case RunFailed():
            print(f"\nОшибка: {event.error}")
        case _:
            pass


async def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    sessions = SqliteSessionStore(DATA_DIR / "sessions.db")
    tracer = JsonlTracer(DATA_DIR / "traces")
    broadcaster = EventBroadcaster([tracer])
    agent = Agent(
        llm=OpenAICompatibleClient(
            base_url=os.environ["OPENAI_BASE_URL"],
            api_key=os.environ["OPENAI_API_KEY"],
        ),
        tools=ToolRegistry([ListFilesTool(), ReadFileTool(), RunCommandTool()]),
        settings=GenerationSettings(model=os.environ["MODEL"], temperature=0),
        system_prompt=SYSTEM_PROMPT,
        workdir=PROJECT_ROOT,
        gate=ApprovalGate(owner_handler=ConsoleApprovalHandler()),
        sandbox=LocalSandbox(PROJECT_ROOT, default_timeout_s=120),
    )

    history = await sessions.load(SESSION_ID)
    print(f"Сессия '{SESSION_ID}': в истории {len(history)} сообщений.")
    print("Команды: /new — начать заново, /exit — выход.\n")

    while True:
        text = (await asyncio.to_thread(input, "Вы: ")).strip()
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/new":
            await sessions.clear(SESSION_ID)
            print("История очищена.\n")
            continue

        task = Task(text=text, session_id=SESSION_ID)
        history = await sessions.load(SESSION_ID)
        async for event in agent.run(task, history):
            await broadcaster.publish(event)
            show(event)
            if isinstance(event, RunFinished):
                await sessions.append(SESSION_ID, event.new_messages)
        print(f"  [трейс: {tracer.path_for(task.id).relative_to(PROJECT_ROOT)}]\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, EOFError):
        print()
