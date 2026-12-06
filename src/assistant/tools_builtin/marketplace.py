from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Literal, Self, cast
from unicodedata import category
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from assistant.core.contracts import Tool, ToolContext, ToolResult
from assistant.harness.policy import PolicySet
from assistant.observability.redaction import mask_secrets
from assistant.tools_builtin.marketplace_evidence import (
    AuthenticityReviews,
    Badge,
    SellerRating,
    review_signals,
)
from assistant.tools_builtin.marketplace_pages import (
    MARKETPLACE_ID,
    MARKETPLACES,
    MarketName,
    ProductDetails,
    ProductLink,
    ProductPrice,
    article_matches,
    article_url,
    indexed_product,
    product_link,
    product_links,
    read_product,
    review_page,
    reviews_url,
)
from assistant.tools_builtin.web import SearchHit, WebReadTool, WebSearchArgs, WebSearchTool
from assistant.tools_builtin.web_pages import PageError, WebDocument, fetch_document, search_terms
from assistant.tools_builtin.web_safety import BLOCKED_QUERY, WebSafetyPolicy


class MarketplaceSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=250)]
        | None
    ) = Field(default=None, description="Название товара, модель и нужная комплектация")
    article: (
        Annotated[
            str,
            StringConstraints(
                strip_whitespace=True, pattern=r"^[A-Za-zА-Яа-яЁё0-9][A-Za-zА-Яа-яЁё0-9._-]{1,63}$"
            ),
        ]
        | None
    ) = Field(default=None, description="Точный артикул или ID карточки на площадке")
    marketplaces: list[MarketName] = Field(
        default_factory=lambda: list(MARKETPLACES), min_length=1, max_length=3
    )

    @model_validator(mode="after")
    def _has_search_target(self) -> Self:
        if self.query is None and self.article is None:
            raise ValueError("Укажите название товара или артикул.")
        return self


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
    article: str
    seller: str | None = None
    seller_rating: SellerRating | None = None
    marketplace_badge: Badge | None = None
    authenticity_reviews: AuthenticityReviews | None = None


class MarketplaceResults(BaseModel):
    checked_at: datetime
    cards: list[ProductCard]
    marketplaces: dict[str, str]
    article_links: dict[str, str] = Field(default_factory=dict)


class MarketplaceSearchTool(Tool[MarketplaceSearchArgs]):
    name = "marketplace_search"
    args_model = MarketplaceSearchArgs
    description = (
        "Найти товары на Wildberries, Ozon и Яндекс Маркете и сравнить предложения. "
        "Используй для запросов о покупке, ценах и отзывах о товаре. Передай модель и "
        "нужный размер, объём или комплектацию. Предложи карточки с названием, площадкой, "
        "ценой, числом отзывов и прямыми ссылками. Сравнивай только одинаковые варианты "
        "в одной валюте. Цена kind=from означает «от», kind=search_result — цену из "
        "индекса. При поиске по артикулу передай article и указанную пользователем площадку. "
        "Одинаковые номера на разных площадках могут обозначать разные товары. Покажи "
        "seller_rating отдельно от оценок товара. Для оригинальности укажи отметку площадки "
        "(marketplace_badge) и число жалоб в доступной выборке отзывов (authenticity_reviews). "
        "Значок относится к карточке. Отзывы о товаре могут объединять варианты и магазины. "
        "Отзывы и рейтинг продавца не доказывают подлинность. "
        "Если данных нет, "
        "скажи об этом. article_links — ссылки для ручной проверки, если карточка недоступна."
    )

    def __init__(
        self, searcher: WebSearchTool, safety: WebSafetyPolicy, policies: PolicySet | None = None
    ) -> None:
        self._searcher = searcher
        self._safety = safety
        self._policies = policies or PolicySet()

    async def run(self, args: MarketplaceSearchArgs, ctx: ToolContext) -> ToolResult:
        query = args.query or args.article or ""
        article = args.article or (query if MARKETPLACE_ID.fullmatch(query) else None)
        if any(
            not self._safety.permits_query(value) or value != mask_secrets(value)
            for value in (query, article)
            if value is not None
        ):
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
            *(self._find_products(market, query, can_read, article) for market in markets)
        )
        cards = [card for found, _ in results for card in found]
        terms = search_terms(query)
        cards.sort(key=lambda card: _order(card, terms))
        payload = MarketplaceResults(
            checked_at=datetime.now(UTC),
            cards=cards,
            marketplaces={
                MARKETPLACES[market].title: status
                for market, (_, status) in zip(markets, results, strict=True)
            },
            article_links={
                MARKETPLACES[market].title: url
                for market, (found, _) in zip(markets, results, strict=True)
                if article is not None
                and not found
                and self._safety.permits_url(url := article_url(market, article))
            },
        )
        return ToolResult(content=payload.model_dump_json(), is_error=not cards)

    async def _find_products(
        self, market: MarketName, query: str, can_read: bool, article: str | None
    ) -> tuple[list[ProductCard], str]:
        site = MARKETPLACES[market]
        if not any(
            self._safety.permits_url(f"https://{host}/")
            for host in (site.domain, f"www.{site.domain}")
        ):
            return [], "Источник ограничен настройками веб-поиска."

        if article is not None and can_read:
            if card := await self._article_card(market, article):
                return [card], "Карточка найдена по артикулу."

        def accepts(url: str) -> bool:
            link = product_link(market, url)
            return link is not None and (
                article is None
                or not MARKETPLACE_ID.fullmatch(article)
                or article_matches(link, article)
            )

        term = f'"{article}"' if article is not None else query
        search = WebSearchArgs(
            query=f"{term} site:{site.domain}{site.search_path}", limit=6, read_sources=False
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
            *(
                self._card(link, hit, read=can_read, article=article, read_reviews=index == 0)
                for index, (link, hit) in enumerate(candidates.values())
            )
        )
        cards = [card for card in loaded if card is not None]
        if not cards:
            return [], "Не удалось подтвердить карточку по артикулу." if article else (
                "Карточки скрыты настройками веб-поиска."
            )
        if not can_read:
            return cards, "Чтение карточек ограничено политикой инструментов."
        if any(card.source == "search_result" for card in cards):
            return cards, "Часть карточек доступна только в поисковой выдаче."
        return cards, "Карточки прочитаны."

    async def _article_card(self, market: MarketName, article: str) -> ProductCard | None:
        start = article_url(market, article)
        store_search = product_link(market, start) is None

        def exact_article(url: str) -> bool:
            candidate = product_link(market, url)
            return url == start or (
                url.startswith("https://")
                and candidate is not None
                and (store_search or article_matches(candidate, article))
            )

        page = await self._fetch(start, exact_article)
        if page is None:
            return None
        if link := product_link(market, page.url):
            return await self._card(link, None, read=False, article=article, page=page)
        links = product_links(market, page.url, page.text)
        candidate = next((link for link in links if article_matches(link, article)), None)
        if candidate is None and store_search and len({link.key for link in links}) == 1:
            candidate = links[0]
        if candidate is not None:
            return await self._card(candidate, None, read=True, article=article)
        return None

    async def _fetch(self, url: str, accepts: Callable[[str], bool]) -> WebDocument | None:
        try:
            page = await fetch_document(url, self._safety, accepts=accepts)
        except (PageError, httpx.HTTPError, TimeoutError, ValueError, LookupError):
            return None
        return page if page.media_type != "text/plain" else None

    async def _card(
        self,
        link: ProductLink,
        hit: SearchHit | None,
        *,
        read: bool,
        article: str | None = None,
        page: WebDocument | None = None,
        read_reviews: bool = True,
    ) -> ProductCard | None:
        if read:

            def same_card(url: str) -> bool:
                candidate = product_link(link.market, url)
                return (
                    url.startswith("https://")
                    and candidate is not None
                    and candidate.key == link.key
                )

            page = await self._fetch(link.url, same_card)
        if page is not None and (resolved := product_link(link.market, page.url)) is not None:
            link = resolved
        details = read_product(page.text, link) if page is not None else None
        if (
            article
            and not article_matches(link, article)
            and (details is None or details.sku != article)
        ):
            return None
        if details is None and hit is None:
            return None
        source = "page" if details is not None else "search_result"
        indexed = indexed_product(hit.title, hit.snippet) if hit else indexed_product("", "")
        details = details or indexed
        reviews_source = source if details.reviews is not None else None
        if reviews_source is None and indexed.reviews is not None:
            reviews_source = "search_result"
        title = _safe_title(details.name or indexed.name, self._safety)
        if not title:
            return None
        reviews = (
            await self._authenticity_reviews(link, details, read_reviews)
            if source == "page"
            else None
        )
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
            article=link.sku or link.product_id,
            seller=_safe_title(details.seller or "", self._safety) or None,
            seller_rating=details.seller_rating,
            marketplace_badge=details.badge,
            authenticity_reviews=reviews,
        )

    async def _authenticity_reviews(
        self, link: ProductLink, details: ProductDetails, allow_fetch: bool
    ) -> AuthenticityReviews | None:
        if details.review_texts:
            return review_signals(details.review_texts, link.url)
        if not allow_fetch or details.reviews == 0:
            return None
        url = details.reviews_url
        if url is None and link.market != "wildberries":
            parts = urlsplit(link.url)
            url = urlunsplit(parts._replace(path=parts.path.rstrip("/") + "/reviews/"))
        if url is None:
            return None
        page = await self._fetch(url, lambda address: reviews_url(link, address) is not None)
        if page is None:
            return None
        return review_signals(review_page(link, page.text), reviews_url(link, page.url) or url)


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
