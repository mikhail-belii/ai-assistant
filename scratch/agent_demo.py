import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from assistant.core.agent import Agent
from assistant.core.contracts import (
    GenerationSettings,
    LLMResponded,
    RunFailed,
    RunFinished,
    Task,
    ToolCallFinished,
    ToolCallStarted,
)
from assistant.core.llm import OpenAICompatibleClient
from assistant.core.tools import ToolRegistry
from assistant.tools_builtin import ListFilesTool, ReadFileTool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (
    "Ты ассистент-разработчик. У тебя есть доступ к файлам проекта через инструменты. "
    "Не выдумывай содержимое файлов — сначала посмотри их инструментами. Отвечай по-русски."
)


async def main(question: str) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    agent = Agent(
        llm=OpenAICompatibleClient(
            base_url=os.environ["OPENAI_BASE_URL"],
            api_key=os.environ["OPENAI_API_KEY"],
        ),
        tools=ToolRegistry([ListFilesTool(), ReadFileTool()]),
        settings=GenerationSettings(model=os.environ["MODEL"], temperature=0),
        system_prompt=SYSTEM_PROMPT,
        workdir=PROJECT_ROOT,
    )

    async for event in agent.run(Task(text=question)):
        match event:
            case LLMResponded():
                print(
                    f"\n[шаг {event.step}] токены: {event.usage.input_tokens} вход / "
                    f"{event.usage.output_tokens} выход"
                )
                if event.reasoning:
                    print(f"  думает: {event.reasoning.strip()[:200]}")
            case ToolCallStarted():
                print(f"  → {event.call.name}({event.call.arguments})")
            case ToolCallFinished():
                mark = "ошибка" if event.result.is_error else "ок"
                preview = event.result.content[:120].replace("\n", " | ")
                print(f"  ← [{mark}, {event.duration_ms} мс] {preview}")
            case RunFinished():
                print(
                    f"\n=== Ответ ({event.stop_reason}, шагов: {event.steps}, "
                    f"токенов: {event.usage.total_tokens}) ===\n{event.answer}"
                )
            case RunFailed():
                print(f"\n=== Ошибка ===\n{event.error}")
            case _:
                pass


if __name__ == "__main__":
    default = "Найди файл с зависимостями проекта и перечисли их, включая dev-зависимости."
    asyncio.run(main(" ".join(sys.argv[1:]) or default))
