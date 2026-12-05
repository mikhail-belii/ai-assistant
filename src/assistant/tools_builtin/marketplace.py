from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Literal, cast
from unicodedata import category

import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from assistant.core.contracts import Tool, ToolContext, ToolResult
from assistant.harness.policy import PolicySet
from assistant.observability.redaction import mask_secrets
from assistant.tools_builtin.marketplace_pages import (
    MARKETPLACES,
    MarketName,
    ProductLink,
    ProductPrice,
    indexed_product,
    product_link,
    read_product,
)
from assistant.tools_builtin.web import SearchHit, WebReadTool, WebSearchArgs, WebSearchTool
from assistant.tools_builtin.web_pages import PageError, fetch_document, search_terms
from assistant.tools_builtin.web_safety import BLOCKED_QUERY, WebSafetyPolicy


class MarketplaceSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=2, max_length=250)
    ] = Field(description="Название товара, производителя или модели и нужная комплектация")
    marketplaces: list[MarketName] = Field(
        default_factory=lambda: list(MARKETPLACES), min_length=1, max_length=3
    )


class ProductCard(BaseModel):
    marketplace: str
    title: str
    url: str
    price: ProductPrice | None = None
    reviews: int | None = None
    reviews_source: Literal["page", "search_result"] | None = None
    ratings: int | None = None
    available: bool | None = None
    source: Literal["page", "search_result"]


class MarketplaceResults(BaseModel):
    checked_at: datetime
    cards: list[ProductCard]
    marketplaces: dict[str, str]


class MarketplaceSearchTool(Tool[MarketplaceSearchArgs]):
    name = "marketplace_search"
    args_model = MarketplaceSearchArgs
    description = (
        "Найти товары на Wildberries, Ozon и Яндекс Маркете и сравнить предложения. "
        "Используй для запросов о покупке, ценах и отзывах о товаре. Передай модель и "
        "нужный размер, объём или комплектацию. Предложи карточки с названием, площадкой, "
        "ценой, числом отзывов и прямыми ссылками. Сравнивай только одинаковые варианты "
        "в одной валюте. Цена kind=from означает «от», kind=search_result — цену из "
        "индекса. Источник числа отзывов указан в reviews_source. Покажи, если данных "
        "нет. ratings — число оценок."
    )

    def __init__(
        self, searcher: WebSearchTool, safety: WebSafetyPolicy, policies: PolicySet | None = None
    ) -> None:
        self._searcher = searcher
        self._safety = safety
        self._policies = policies or PolicySet()

    async def run(self, args: MarketplaceSearchArgs, ctx: ToolContext) -> ToolResult:
        if not self._safety.permits_query(args.query) or args.query != mask_secrets(args.query):
            return ToolResult.error(BLOCKED_QUERY)
        policy = self._policies.for_task(ctx.task)
        if not policy.is_tool_permitted(WebSearchTool.name) or policy.needs_approval(
            WebSearchTool.risk
        ):
            return ToolResult.error("Поиск по маркетплейсам ограничен политикой инструментов.")
        can_read = policy.is_tool_permitted(WebReadTool.name) and not policy.needs_approval(
            WebReadTool.risk
        )
        markets = list(dict.fromkeys(args.marketplaces))
        results = await asyncio.gather(
            *(self._find_products(market, args.query, can_read) for market in markets)
        )
        cards = [card for found, _ in results for card in found]
        terms = search_terms(args.query)
        cards.sort(key=lambda card: _order(card, terms))
        payload = MarketplaceResults(
            checked_at=datetime.now(UTC),
            cards=cards,
            marketplaces={
                MARKETPLACES[market].title: status
                for market, (_, status) in zip(markets, results, strict=True)
            },
        )
        return ToolResult(content=payload.model_dump_json(), is_error=not cards)

    async def _find_products(
        self, market: MarketName, query: str, can_read: bool
    ) -> tuple[list[ProductCard], str]:
        site = MARKETPLACES[market]
        if not any(
            self._safety.permits_url(f"https://{host}/")
            for host in (site.domain, f"www.{site.domain}")
        ):
            return [], "Источник ограничен настройками веб-поиска."

        def accepts(url: str) -> bool:
            return product_link(market, url) is not None

        search = WebSearchArgs(
            query=f"{query} site:{site.domain}{site.search_path}", limit=6, read_sources=False
        )
        _, ranked, status = await self._searcher.discover(search, accepts=accepts)
        candidates: dict[tuple[MarketName, str, str | None], tuple[ProductLink, SearchHit]] = {}
        terms = search_terms(query)
        ranked.sort(key=lambda hit: -len(terms & search_terms(hit.title)))
        for hit in ranked:
            link = product_link(market, hit.url)
            if link is not None and self._safety.permits_url(link.url):
                candidates.setdefault(link.key, (link, hit))
            if len(candidates) >= 2:
                break
        if not candidates:
            providers = cast(dict[str, str] | None, status.get("providers"))
            if providers and all(
                value.startswith("HTTP ") or "недоступен" in value or "разобрать" in value
                for value in providers.values()
            ):
                return [], "Поисковики недоступны."
            return [], "Карточки в поисковой выдаче не найдены."
        loaded = await asyncio.gather(
            *(self._card(link, hit, can_read) for link, hit in candidates.values())
        )
        cards = [card for card in loaded if card is not None]
        if not cards:
            return [], "Карточки скрыты настройками веб-поиска."
        if not can_read:
            return cards, "Чтение карточек ограничено политикой инструментов."
        if any(card.source == "search_result" for card in cards):
            return cards, "Часть карточек доступна только в поисковой выдаче."
        return cards, "Карточки прочитаны."

    async def _card(self, link: ProductLink, hit: SearchHit, read: bool) -> ProductCard | None:
        details = None
        if read:

            def same_card(url: str) -> bool:
                candidate = product_link(link.market, url)
                return (
                    url.startswith("https://")
                    and candidate is not None
                    and candidate.key == link.key
                )

            try:
                page = await fetch_document(link.url, self._safety, accepts=same_card)
                if page.media_type != "text/plain":
                    details = read_product(page.text, link)
            except (PageError, httpx.HTTPError, TimeoutError, ValueError, LookupError):
                pass
        source = "page" if details is not None else "search_result"
        indexed = indexed_product(hit.title, hit.snippet)
        details = details or indexed
        reviews_source = source if details.reviews is not None else None
        if reviews_source is None and indexed.reviews is not None:
            reviews_source = "search_result"
        title = _safe_title(details.name or hit.title, self._safety)
        if not title:
            return None
        return ProductCard(
            marketplace=MARKETPLACES[link.market].title,
            title=title,
            url=link.url,
            price=(details.price or indexed.price) if details.available is not False else None,
            reviews=details.reviews if details.reviews is not None else indexed.reviews,
            reviews_source=reviews_source,
            ratings=details.ratings,
            available=details.available,
            source=source,
        )


def _order(card: ProductCard, terms: set[str]) -> tuple[bool, int, int, Decimal, int]:
    price = card.price
    is_ruble = price is not None and price.currency == "RUB"
    price_rank = {"offer": 0, "from": 1, "search_result": 2}
    return (
        card.available is False,
        -len(terms & search_terms(card.title)),
        price_rank[price.kind] if is_ruble and price is not None else len(price_rank),
        price.amount if is_ruble and price is not None else Decimal(0),
        -card.reviews if card.reviews is not None else 1,
    )


def _safe_title(title: str, safety: WebSafetyPolicy) -> str:
    visible = "".join(char for char in title if category(char) not in {"Cc", "Cf"})
    return " ".join(safety.clean_text(mask_secrets(visible)).split())[:220]
