from __future__ import annotations

from pathlib import Path

from assistant.core.contracts import SkillMeta

SKILL_FILE = "SKILL.md"


class DirectorySkillCatalog:
    def __init__(self, root: Path) -> None:
        self._root = root

    def list_skills(self) -> list[SkillMeta]:
        return [meta for meta, _ in self._scan()]

    def load(self, name: str) -> str:
        for meta, file in self._scan():
            if meta.name == name:
                return _strip_frontmatter(file.read_text(encoding="utf-8"))
        raise KeyError(name)

    def _scan(self) -> list[tuple[SkillMeta, Path]]:
        if not self._root.is_dir():
            return []
        found: list[tuple[SkillMeta, Path]] = []
        for folder in sorted(self._root.iterdir()):
            file = folder / SKILL_FILE
            if folder.is_dir() and file.is_file():
                found.append((_read_meta(folder.name, file.read_text(encoding="utf-8")), file))
        return found


def _read_meta(folder_name: str, text: str) -> SkillMeta:
    fields = _parse_frontmatter(text)
    description = fields.get("description") or _first_paragraph(_strip_frontmatter(text))
    return SkillMeta(name=fields.get("name") or folder_name, description=description)


def _parse_frontmatter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    fields: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return fields
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip().strip("\"'")
    return {}


def _strip_frontmatter(text: str) -> str:
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        for index, line in enumerate(lines[1:], start=1):
            if line.strip() == "---":
                return "\n".join(lines[index + 1 :]).strip()
    return text.strip()


def _first_paragraph(text: str) -> str:
    for block in text.split("\n\n"):
        cleaned = " ".join(
            line.strip().lstrip("#").strip() for line in block.splitlines() if line.strip()
        )
        if cleaned:
            return cleaned[:200]
    return "без описания"
