"""Общая изоляция пользовательских путей для всех тестов.

По умолчанию конфигурация и данные ассистента лежат в каталоге пользователя
(``~/.assistant``). Чтобы тесты не читали и не меняли реальные данные, направляем
``ASSISTANT_CONFIG_DIR`` во временный каталог, а ``ASSISTANT_DATA_DIR`` оставляем
относительным (``.assistant``) — так существующие тесты продолжают видеть данные
в ``<workdir>/.assistant``.
"""

from pathlib import Path

import pytest
from pytest import MonkeyPatch


@pytest.fixture(autouse=True)
def _hermetic_paths(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("ASSISTANT_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("ASSISTANT_DATA_DIR", ".assistant")
