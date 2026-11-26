from __future__ import annotations


def skill_request(text: str) -> tuple[str, str] | None:
    parts = text.split(maxsplit=2)
    if not parts or parts[0].split("@", 1)[0].lower() != "/skill":
        return None
    name = parts[1].lower() if len(parts) > 1 else ""
    argument = parts[2].strip() if len(parts) > 2 else ""
    return name, argument


def web_research_query(text: str) -> str | None:
    request = skill_request(text)
    if request is None:
        return None
    name, query = request
    return query if name == "web-research" and 0 < len(query) <= 400 else None
