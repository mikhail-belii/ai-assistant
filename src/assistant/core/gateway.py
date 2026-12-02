"""Политика обязательной маршрутизации вызовов моделей через LLM-шлюз."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit


class GatewayPolicyError(ValueError):
    """Профиль обращается к провайдеру напрямую, минуя шлюз."""


def gateway_root(url: str) -> str:
    """Приводит адрес шлюза к виду ``scheme://host:port`` без ``/v1``."""
    parts = urlsplit(url.strip().rstrip("/"))
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[: -len("/v1")]
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, "", ""))


@dataclass(frozen=True)
class GatewayPolicy:
    """Разрешённый адрес шлюза.

    Профили с любым другим ``base_url`` отклоняются: прямые вызовы API в обход
    шлюза запрещены.
    """

    base_url: str

    def check(self, target: str, *, kind: str = "профиль") -> None:
        if gateway_root(target) != gateway_root(self.base_url):
            raise GatewayPolicyError(
                f"{kind} с адресом {target} обращается напрямую к провайдеру; "
                f"разрешён только шлюз {self.base_url}"
            )
