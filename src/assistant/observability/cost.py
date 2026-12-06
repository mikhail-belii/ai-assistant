"""Оценка стоимости вызовов моделей по данным шлюза LiteLLM."""

from __future__ import annotations

import math
from collections.abc import Mapping

# LiteLLM Proxy возвращает стоимость запроса в этом заголовке (USD).
# Для моделей без известной цены заголовка нет; для локальных моделей
# в litellm_config.yaml явно заданы нулевые тарифы, поэтому приходит 0.0.
RESPONSE_COST_HEADER = "x-litellm-response-cost"


def response_cost_usd(headers: Mapping[str, str]) -> float:
    """Читает стоимость запроса из заголовков ответа шлюза."""
    raw = headers.get(RESPONSE_COST_HEADER)
    if raw is None:
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) and value > 0 else 0.0


def format_cost_usd(value: float) -> str:
    """Короткий формат для интерфейса: мелкие суммы показываем точнее."""
    if value <= 0:
        return "$0.00"
    if value < 0.01:
        return f"${value:.6f}"
    return f"${value:.4f}"
