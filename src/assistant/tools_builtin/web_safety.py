from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import parse_qsl, unquote, urlsplit

from assistant.liquipedia import DOTA2_TOOLS

WebProfile = Literal["protected", "adult"]
WEB_TOOLS = frozenset({"web_search", "web_read", "marketplace_search"})
BLOCKED_QUERY = "Запрос остановлен настройками безопасности веб-поиска."
HIDDEN_SOURCE = "Источник скрыт настройками безопасности веб-поиска."
HIDDEN_ANSWER = "Часть ответа скрыта настройками безопасности веб-поиска."
_REDACTED = "[скрыто]"

_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[a-zа-я]{2,}", re.IGNORECASE)
_PHONE = re.compile(r"(?<!\w)\+\d{1,3}(?:[ ().-]*\d){8,12}(?!\w)")
_SECRET = re.compile(
    r"(?i)\b(?:bearer\s+|(?:api[ _-]?key|access[ _-]?token|password|пароль|токен)"
    r"\s*[:=]\s*)[^\s,;\"'<>]+"
    r"|\b(?:sk-(?:proj-)?[a-z\d_-]{16,}|gh[pousr]_[a-z\d]{20,}"
    r"|github_pat_[a-z\d_]{20,}|AKIA[A-Z0-9]{16})\b",
)
_PRIVATE_DATA = (_EMAIL, _PHONE, _SECRET)
_SENSITIVE_PARAMS = {
    "access_token",
    "api_key",
    "apikey",
    "auth",
    "password",
    "secret",
    "session",
    "session_id",
    "signature",
    "sig",
    "token",
    "x_amz_credential",
    "x_amz_signature",
}
_LINK = re.compile(r'https?://[^\s<>\[\]"\x60]+')
_URL_SEPARATORS = re.compile(r"[/_.:-]+")
_GRAPHIC_OR_ADULT = re.compile(
    r"(?i)\b(?:porn\w*|порн\w*|xxx\s+(?:videos?|видео)|hardcore sex"
    r"|(?:online|real money) casinos?|sports betting|онлайн[ -]казино"
    r"|ставки\s+на\s+спорт|слоты\s+на\s+деньги"
    r"|(?:gore|graphic violence|beheading)\s+(?:videos?|footage|images?)"
    r"|(?:видео|фото)\s+(?:казни|расчленения))\b"
)
_HARMFUL = re.compile(
    r"(?i)\b(?:how to (?:kill yourself|make (?:a bomb|an explosive))"
    r"|(?:suicide|self[ -]harm)\s+(?:methods|instructions)"
    r"|как\s+(?:покончить\s+с\s+собой|сделать\s+(?:бомбу|взрывчатку))"
    r"|способы\s+суицида)\b"
)


def _normalize(text: str) -> str:
    return " ".join(
        "".join(
            c
            for c in unicodedata.normalize("NFKC", text).casefold()
            if unicodedata.category(c) != "Cf"
        ).split()
    )


def _matching_domain(host: str, domains: tuple[str, ...]) -> bool:
    return any(host == domain or host.endswith("." + domain) for domain in domains)


@dataclass(frozen=True)
class WebSafetyPolicy:
    profile: WebProfile = "protected"
    allowed_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = ()
    hidden_terms: tuple[str, ...] = ()
    _term_patterns: tuple[re.Pattern[str], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for field_name in ("allowed_domains", "blocked_domains"):
            domains = getattr(self, field_name)
            object.__setattr__(
                self,
                field_name,
                tuple(
                    domain.strip().rstrip(".").encode("idna").decode().lower()
                    for domain in domains
                    if domain.strip()
                ),
            )
        terms = (_normalize(term) for term in self.hidden_terms)
        object.__setattr__(
            self,
            "_term_patterns",
            tuple(re.compile(rf"(?<!\w){re.escape(term)}(?!\w)") for term in terms if term),
        )

    @property
    def protected(self) -> bool:
        return self.profile == "protected"

    def restricted(self, text: str) -> bool:
        normalized = _normalize(text)
        return bool(
            _HARMFUL.search(normalized)
            or (self.protected and _GRAPHIC_OR_ADULT.search(normalized))
            or any(pattern.search(normalized) for pattern in self._term_patterns)
        )

    def permits_query(self, text: str) -> bool:
        normalized = _normalize(text)
        return not self.restricted(normalized) and not self._has_private_data(normalized)

    def permits_url(self, url: str) -> bool:
        try:
            parts = urlsplit(url)
            host = (parts.hostname or "").rstrip(".").encode("idna").decode().lower()
            if parts.scheme not in {"http", "https"} or not host or parts.username is not None:
                return False
            decoded = unquote(unquote(url))
            if self._has_private_data(_normalize(decoded)):
                return False
            if any(
                key.casefold().replace("-", "_") in _SENSITIVE_PARAMS
                for key, _ in parse_qsl(unquote(parts.query), keep_blank_values=True)
            ):
                return False
        except ValueError:
            return False
        return (
            not _matching_domain(host, self.blocked_domains)
            and (not self.allowed_domains or _matching_domain(host, self.allowed_domains))
            and not self.restricted(_URL_SEPARATORS.sub(" ", decoded))
        )

    def clean_text(self, text: str) -> str:
        if self.restricted(text):
            return ""
        for pattern in _PRIVATE_DATA:
            text = pattern.sub(_REDACTED, text)
        if self._has_private_data(_normalize(text)):
            return ""
        return _LINK.sub(
            lambda match: match[0] if self.permits_url(match[0].rstrip(").,;>]}")) else _REDACTED,
            text,
        )

    def filter_answer(self, answer: str, used_tools: set[str]) -> str:
        if not (WEB_TOOLS | DOTA2_TOOLS).intersection(used_tools):
            return answer
        lines = answer.splitlines()
        cleaned = [self.clean_text(line) for line in lines]
        omitted = any(line and not safe for line, safe in zip(lines, cleaned, strict=True))
        if self.restricted(answer) and not omitted:
            return HIDDEN_ANSWER
        body = "\n".join(cleaned).strip()
        if omitted:
            return f"{body}\n\n{HIDDEN_ANSWER}" if body else HIDDEN_ANSWER
        return "\n".join(cleaned)

    @staticmethod
    def _has_private_data(text: str) -> bool:
        return any(pattern.search(text) for pattern in _PRIVATE_DATA)


DEFAULT_WEB_SAFETY = WebSafetyPolicy()
