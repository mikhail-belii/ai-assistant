from pytest import CaptureFixture, MonkeyPatch

from assistant.core.context import MemoryContributor
from assistant.core.contracts import (
    InjectionDetected,
    LLMResponded,
    MemoryItem,
    Message,
    RiskLevel,
    RunFinished,
    RunStarted,
    Task,
    ToolCall,
    ToolCallFinished,
    ToolResult,
    Usage,
)
from assistant.interfaces.cli import ConsoleApprovalHandler, ConsoleRenderer, show
from assistant.interfaces.display import OutputCategory, OutputFilter
from assistant.testing import InMemoryMemoryStore


def _call() -> ToolCall:
    return ToolCall(id="c1", name="run_command", arguments={"command": "echo test"})


def _all_visible() -> OutputFilter:
    outputs = OutputFilter()
    outputs.set_all(True)
    return outputs


def test_run_started_prints_full_system_prompt_framed(capsys: CaptureFixture[str]) -> None:
    prompt = "Ты ассистент.\n\n## Долговременная память\n- Владелец: Кирилл"

    ConsoleRenderer(_all_visible()).show(
        RunStarted(task_id="t1", text="привет", system_prompt=prompt, model="deepseek")
    )

    out = capsys.readouterr().out
    assert "[модель] deepseek" in out
    assert "[системный промпт]" in out
    assert "[/системный промпт]" in out
    assert "  Ты ассистент." in out
    assert "  - Владелец: Кирилл" in out


def test_memory_context_prints_separate_block(capsys: CaptureFixture[str]) -> None:
    ConsoleRenderer(_all_visible()).show(
        RunStarted(
            task_id="t1",
            text="привет",
            system_prompt="Базовые правила",
            memory_context="## Что ты помнишь\n- Владелец пьёт кофе",
        )
    )

    out = capsys.readouterr().out
    assert "[память]" in out
    assert "[/память]" in out
    assert "  - Владелец пьёт кофе" in out
    assert (
        "## Что ты помнишь"
        not in out.split("[системный промпт]")[1].split("[/системный промпт]")[0]
    )


def test_default_output_hides_diagnostic_blocks(capsys: CaptureFixture[str]) -> None:
    renderer = ConsoleRenderer()
    renderer.show(
        RunStarted(
            task_id="t1",
            text="тест",
            system_prompt="секретный промпт",
            memory_context="воспоминание",
            model="deepseek",
        )
    )
    renderer.show(
        LLMResponded(
            task_id="t1",
            step=1,
            model="deepseek",
            usage=Usage(input_tokens=1, output_tokens=1),
            content="",
            tool_calls=[],
        )
    )
    out = capsys.readouterr().out
    assert "[системный промпт]" not in out
    assert "[память]" not in out
    assert "[шаг" not in out
    assert "[модель] deepseek" in out


def test_disabled_memory_category_hides_only_memory(capsys: CaptureFixture[str]) -> None:
    outputs = _all_visible()
    outputs.set(OutputCategory.MEMORY, False)

    ConsoleRenderer(outputs).show(
        RunStarted(
            task_id="t1",
            text="привет",
            system_prompt="Базовые правила",
            memory_context="приватное воспоминание",
        )
    )

    out = capsys.readouterr().out
    assert "приватное воспоминание" not in out
    assert "[системный промпт]" in out


def test_tool_result_is_not_truncated(capsys: CaptureFixture[str]) -> None:
    content = "строка 1\n" + ("длинный вывод " * 30) + "\nстрока 3"

    show(
        ToolCallFinished(
            task_id="t1",
            step=1,
            call=_call(),
            result=ToolResult.ok(content),
            duration_ms=12,
        )
    )

    out = capsys.readouterr().out
    assert "[результат инструмента · 12 мс]" in out
    assert "[/результат инструмента · 12 мс]" in out
    assert 'run_command({"command": "echo test"})' in out
    assert "статус: ок" in out
    assert "  строка 1" in out
    assert content.splitlines()[-1] in out


def test_llm_step_uses_unified_tag_style(capsys: CaptureFixture[str]) -> None:
    ConsoleRenderer(_all_visible()).show(
        LLMResponded(
            task_id="t1",
            step=2,
            model="deepseek",
            usage=Usage(input_tokens=10249, output_tokens=162, cost_usd=0.0021),
            content="",
            tool_calls=[],
        )
    )

    assert "[шаг · 0 мс] 2: 10249→162 ток., $0.002100" in capsys.readouterr().out


async def test_approval_request_is_framed_and_has_fallback(
    capsys: CaptureFixture[str], monkeypatch: MonkeyPatch
) -> None:
    prompts: list[str] = []

    def respond(prompt: str) -> str:
        prompts.append(prompt)
        return ""

    monkeypatch.setattr("builtins.input", respond)
    decision = await ConsoleApprovalHandler().request(
        Task(text="Проверить файл"), _call(), RiskLevel.DANGEROUS
    )
    out = capsys.readouterr().out
    assert not decision.approved
    assert "[подтверждение]" in out
    assert "Риск — высокий" in out
    assert "Исходное поручение" in out and "Проверить файл" in out
    assert "Команда" in out and "echo test" in out
    assert '"command"' not in out
    assert "[/подтверждение]" in out
    assert "Enter или причина — отклонить" in prompts[0]


def test_agent_answer_is_not_framed(capsys: CaptureFixture[str]) -> None:
    show(
        RunFinished(
            task_id="t1",
            answer="Готово, проверил файл.",
            stop_reason="completed",
            steps=2,
            usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.0003),
            new_messages=[],
        )
    )

    out = capsys.readouterr().out
    assert "Ассистент: Готово, проверил файл." in out
    assert "[итог] шагов: 2, токенов: 15, $0.000300" in out
    assert "[/итог]" not in out


def test_history_shows_tool_results_in_frames(capsys: CaptureFixture[str]) -> None:
    ConsoleRenderer(_all_visible()).show_history(
        [
            Message.user("проверь файл"),
            Message.assistant("", [_call()]),
            Message.tool("c1", "содержимое файла"),
        ]
    )

    out = capsys.readouterr().out
    assert "[история чата]" in out
    assert "Вы: проверь файл" in out
    assert "[вызов инструмента] run_command(" in out
    assert "[результат инструмента]" in out
    assert "  содержимое файла" in out
    assert "[/история чата]" in out


def test_prompt_is_printed_only_once_per_session(capsys: CaptureFixture[str]) -> None:
    renderer = ConsoleRenderer(_all_visible())
    prompt = "Ты ассистент."
    started = RunStarted(task_id="t1", text="тест", system_prompt=prompt)

    renderer.show(started)
    first = capsys.readouterr().out
    renderer.show(started.model_copy(update={"task_id": "t2"}))
    second = capsys.readouterr().out

    assert "[системный промпт]" in first
    assert prompt in first
    assert second == ""


def test_changed_prompt_prints_short_marker(capsys: CaptureFixture[str]) -> None:
    renderer = ConsoleRenderer(_all_visible())
    renderer.show(RunStarted(task_id="t1", text="тест", system_prompt="короткий промпт"))
    capsys.readouterr()

    renderer.show(
        RunStarted(task_id="t2", text="тест", system_prompt="более длинный промпт с памятью")
    )

    out = capsys.readouterr().out
    assert "[системный промпт] изменён (" in out
    assert "[/системный промпт]" not in out
    assert "более длинный промпт с памятью" not in out


def test_prompt_is_shown_again_after_re_enabling(capsys: CaptureFixture[str]) -> None:
    outputs = _all_visible()
    renderer = ConsoleRenderer(outputs)
    started = RunStarted(task_id="t1", text="тест", system_prompt="промпт")
    outputs.set(OutputCategory.PROMPT, False)

    renderer.show(started)
    assert capsys.readouterr().out == ""

    outputs.set(OutputCategory.PROMPT, True)
    renderer.show(started)

    assert "[/системный промпт]" in capsys.readouterr().out


def test_disabled_tool_category_hides_tool_blocks(capsys: CaptureFixture[str]) -> None:
    outputs = _all_visible()
    outputs.set(OutputCategory.TOOLS, False)
    renderer = ConsoleRenderer(outputs)

    renderer.show(
        ToolCallFinished(
            task_id="t1",
            step=1,
            call=_call(),
            result=ToolResult.ok("результат"),
            duration_ms=1,
        )
    )
    renderer.show(RunStarted(task_id="t1", text="тест", system_prompt="промпт", model="deepseek"))

    out = capsys.readouterr().out
    assert "[результат инструмента]" not in out
    assert "[модель] deepseek" in out
    assert "[системный промпт]" in out


def test_disabled_prompt_category_hides_only_prompt(capsys: CaptureFixture[str]) -> None:
    outputs = _all_visible()
    outputs.set(OutputCategory.PROMPT, False)

    ConsoleRenderer(outputs).show(
        RunStarted(task_id="t1", text="тест", system_prompt="секретный промпт", model="deepseek")
    )

    out = capsys.readouterr().out
    assert "[системный промпт]" not in out
    assert "секретный промпт" not in out
    assert "[модель] deepseek" in out


def test_injection_detected_is_shown_as_system_message(capsys: CaptureFixture[str]) -> None:
    ConsoleRenderer(OutputFilter()).show(
        InjectionDetected(
            task_id="t1",
            step=1,
            origin="tool_output",
            tool="read_file",
            severity="high",
            reasons=["override"],
        )
    )

    out = capsys.readouterr().out
    assert out.startswith("[защита]")
    assert "read_file" in out
    assert "попытка внедрения инструкций" in out
    assert "попытка отменить прежние правила" in out


def test_security_category_can_be_hidden(capsys: CaptureFixture[str]) -> None:
    outputs = OutputFilter()
    outputs.set(OutputCategory.SECURITY, False)

    ConsoleRenderer(outputs).show(
        InjectionDetected(task_id="t1", step=1, origin="tool_output", tool="read_file")
    )

    assert capsys.readouterr().out == ""


def test_agent_answer_is_visible_when_all_system_outputs_are_off(
    capsys: CaptureFixture[str],
) -> None:
    outputs = _all_visible()
    outputs.set_all(False)

    ConsoleRenderer(outputs).show(
        RunFinished(
            task_id="t1",
            answer="Ответ агента",
            stop_reason="completed",
            steps=1,
            usage=Usage(input_tokens=1, output_tokens=2),
            new_messages=[],
        )
    )

    out = capsys.readouterr().out
    assert "Ассистент: Ответ агента" in out
    assert "[итог]" not in out


async def test_memory_contributor_does_not_print_to_console(capsys: CaptureFixture[str]) -> None:
    store = InMemoryMemoryStore([MemoryItem(text="Владельца зовут Кирилл")])

    section = await MemoryContributor(store).contribute(Task(text="как меня зовут"))

    assert section is not None
    assert "Кирилл" in section
    assert capsys.readouterr().out == ""
