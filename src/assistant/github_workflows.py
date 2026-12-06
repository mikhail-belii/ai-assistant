from __future__ import annotations

import re
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

WORKFLOW_PATH = ".github/workflows/assistant-ci.yml"
WORKFLOW_MESSAGE = "Add Assistant CI workflow"
_PUSH_BRANCH = re.compile(r"[a-zA-Z0-9_./-]+")
_CHECKOUT = "3d3c42e5aac5ba805825da76410c181273ba90b1"
_SETUP_UV = "68559e99cc807c1eb7e9238fd43a15bba460eec2"

type Check = Literal["tests", "lint", "build"]
_STEPS: dict[Check, str] = {
    "tests": "      - run: uv run --locked pytest",
    "lint": "      - run: uv run --locked ruff check .",
    "build": "      - run: uv build --no-sources",
}


class WorkflowOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    checks: tuple[Check, ...] = Field(default=("tests",), min_length=1, max_length=3)
    trigger: Literal["manual", "default-branch-push"] = "manual"

    @model_validator(mode="after")
    def _unique_checks(self) -> Self:
        if len(set(self.checks)) != len(self.checks):
            raise ValueError("Каждую проверку можно выбрать один раз.")
        return self

    def render(self, base: str) -> str:
        events = "  workflow_dispatch:\n"
        if self.trigger == "default-branch-push":
            if not _PUSH_BRANCH.fullmatch(base):
                raise ValueError("Для этой ветки доступен только ручной запуск.")
            events += f"  push:\n    branches: ['{base}']\n"

        # The model selects checks, but cannot supply commands, Actions or YAML.
        steps = "\n".join(_STEPS[check] for check in self.checks)
        return (
            "name: Assistant CI\n"
            "'on':\n"
            f"{events}"
            "permissions:\n"
            "  contents: read\n"
            "jobs:\n"
            "  ci:\n"
            "    runs-on: ubuntu-24.04\n"
            "    timeout-minutes: 15\n"
            "    steps:\n"
            f"      - uses: actions/checkout@{_CHECKOUT}\n"
            "        with:\n"
            "          persist-credentials: false\n"
            f"      - uses: astral-sh/setup-uv@{_SETUP_UV}\n"
            "        with:\n"
            "          version: latest-known\n"
            "          enable-cache: false\n"
            f"{steps}\n"
        )
