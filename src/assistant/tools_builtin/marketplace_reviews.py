from __future__ import annotations

import asyncio

import httpx
from pydantic import JsonValue, SecretStr, TypeAdapter

from assistant.tools_builtin.marketplace_evidence import AuthenticityReviews, review_signals
from assistant.tools_builtin.marketplace_pages import MARKETPLACE_ID
from assistant.tools_builtin.web_safety import WebSafetyPolicy

_JSON = TypeAdapter(JsonValue)


async def mpstats_ozon_reviews(
    product_id: str, token: SecretStr, safety: WebSafetyPolicy
) -> AuthenticityReviews | None:
    if not MARKETPLACE_ID.fullmatch(product_id) or not token.get_secret_value().strip():
        return None
    url = f"https://mpstats.io/api/analytics/v1/oz/items/{product_id}/comments"
    if not safety.permits_url(url):
        return None
    try:
        async with (
            asyncio.timeout(6),
            httpx.AsyncClient(follow_redirects=False, trust_env=False, timeout=4) as client,
            client.stream(
                "GET", url, headers={"X-Mpstats-TOKEN": token.get_secret_value()}
            ) as response,
        ):
            if response.status_code != 200:
                return None
            body = bytearray()
            async for chunk in response.aiter_bytes(16_384):
                body.extend(chunk)
                if len(body) > 512_000:
                    return None
            reviews = _JSON.validate_json(body)
    except (httpx.HTTPError, TimeoutError, ValueError):
        return None
    if not isinstance(reviews, list):
        return None
    texts = tuple(
        text[:1000]
        for review in reviews[:12]
        if isinstance(review, dict) and isinstance((text := review.get("text")), str)
    )
    return review_signals(texts, url)
