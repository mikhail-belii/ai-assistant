from pathlib import Path

import pytest

from assistant.core.context import LoadSkillTool, MemoryContributor, SkillsContributor
from assistant.core.contracts import MemoryItem, Task, ToolCall, ToolContext
from assistant.core.tools import ToolRegistry
from assistant.skills import DirectorySkillCatalog
from assistant.testing import InMemoryMemoryStore


def load_skill(skill: str) -> ToolCall:
    return ToolCall(id="c1", name="load_skill", arguments={"name": skill})


@pytest.fixture
def skills_root(tmp_path: Path) -> Path:
    root = tmp_path / "skills"
    (root / "with-meta").mkdir(parents=True)
    (root / "with-meta" / "SKILL.md").write_text(
        "---\nname: release\ndescription: Как выпускать релиз\n---\n\n# Релиз\n\nШаги релиза.",
        encoding="utf-8",
    )
    (root / "plain").mkdir()
    (root / "plain" / "SKILL.md").write_text(
        "# Код-ревью\n\nПроверяй стиль и тесты.\n\nПодробности ниже.", encoding="utf-8"
    )
    (root / "not-a-skill").mkdir()
    return root


def test_catalog_reads_frontmatter_and_falls_back_to_folder_name(skills_root: Path) -> None:
    skills = {s.name: s.description for s in DirectorySkillCatalog(skills_root).list_skills()}

    assert skills == {
        "release": "Как выпускать релиз",
        "plain": "Код-ревью",
    }


def test_catalog_load_strips_frontmatter(skills_root: Path) -> None:
    text = DirectorySkillCatalog(skills_root).load("release")

    assert text == "# Релиз\n\nШаги релиза."


def test_catalog_without_folder_is_empty(tmp_path: Path) -> None:
    assert DirectorySkillCatalog(tmp_path / "nope").list_skills() == []


def test_catalog_unknown_skill(skills_root: Path) -> None:
    with pytest.raises(KeyError):
        DirectorySkillCatalog(skills_root).load("missing")


async def test_skills_section_lists_skills(skills_root: Path) -> None:
    section = await SkillsContributor(DirectorySkillCatalog(skills_root)).contribute(Task(text="x"))

    assert section is not None
    assert "load_skill" in section
    assert "- release: Как выпускать релиз" in section


async def test_skills_section_is_empty_without_skills(tmp_path: Path) -> None:
    contributor = SkillsContributor(DirectorySkillCatalog(tmp_path))

    assert await contributor.contribute(Task(text="x")) is None


async def test_load_skill_tool(skills_root: Path, tmp_path: Path) -> None:
    registry = ToolRegistry([LoadSkillTool(DirectorySkillCatalog(skills_root))])
    ctx = ToolContext(task=Task(text="x"), workdir=tmp_path)

    ok = await registry.execute(load_skill("release"), ctx)
    missing = await registry.execute(load_skill("deploy"), ctx)

    assert ok.content.startswith("# Релиз")
    assert missing.is_error
    assert "plain, release" in missing.content


async def test_memory_section_contains_relevant_items() -> None:
    store = InMemoryMemoryStore(
        [
            MemoryItem(text="Владельца зовут Миша"),
            MemoryItem(text="Проект пишется на Python 3.12"),
        ]
    )

    section = await MemoryContributor(store).contribute(Task(text="На каком Python проект?"))

    assert section is not None
    assert "Python 3.12" in section
    assert "Миша" not in section


async def test_memory_section_is_empty_when_nothing_relevant() -> None:
    contributor = MemoryContributor(InMemoryMemoryStore())

    assert await contributor.contribute(Task(text="что угодно")) is None
