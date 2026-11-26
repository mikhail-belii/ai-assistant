from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast


def load_image(path: Path) -> str | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    value = cast(dict[str, Any], data).get("image")
    return value if isinstance(value, str) and value.strip() else None


def save_image(path: Path, image: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"image": image}, ensure_ascii=False), encoding="utf-8")
