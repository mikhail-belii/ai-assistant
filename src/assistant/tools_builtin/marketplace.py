from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from email.utils import parsedate_to_datetime
from math import ceil
from time import monotonic
from typing import Annotated, Literal, Self, cast
from unicodedata import category
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints, model_validator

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
    is_store_challenge,
    product_link,
    product_links,
    read_product,
    review_page,
    reviews_url,
    store_search_url,
)
from assistant.tools_builtin.marketplace_reviews import mpstats_ozon_reviews
from assistant.tools_builtin.web import SearchHit, WebReadTool, WebSearchArgs, WebSearchTool
from assistant.tools_builtin.web_pages import PageError, WebDocument, fetch_document, search_terms
from assistant.tools_builtin.web_safety import BLOCKED_QUERY, WebSafetyPolicy

type StoreRestriction = Literal["blocked", "rate_limited", "challenge_required"]

_RESTRICTION_MESSAGES: dict[StoreRestriction, str] = {
    "blocked": "Площадка ограничила чтение карточек.",
    "rate_limited": "Площадка ограничила частоту запросов.",
    "challenge_required": "Площадка запрашивает проверку в браузере.",
}
_ACCESS_PAUSE_S = 300
_RATE_LIMIT_PAUSE_S = 60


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
    region: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=80)] | None
    ) = Field(default=None, description="Город покупателя, если указан в запросе")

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
    card_status: StoreRestriction | Literal["unavailable", "missing_metadata", "policy"] | None = (
        None
    )
    found_by: list[str] = Field(default_factory=list)
    gtin: str | None = None
    brand: str | None = None
    mpn: str | None = None
    price_region: str | None = None
    conditional_price: bool = False
    review_provider: Literal["mpstats"] | None = None


class ComparableOffers(BaseModel):
    matched_by: Literal["gtin", "brand_mpn"]
    currency: str
    urls: list[str]
    region: str | None = None


class OpenInStoreLink(BaseModel):
    market: MarketName
    url: str
    restriction: StoreRestriction | None = None
    retry_after_seconds: int | None = None


class MarketplaceResults(BaseModel):
    checked_at: datetime
    cards: list[ProductCard]
    marketplaces: dict[str, str]
    article_links: dict[str, str] = Field(default_factory=dict)
    requested_region: str | None = None
    comparable_offers: list[ComparableOffers] = Field(default_factory=list[ComparableOffers])
    open_in_store: list[OpenInStoreLink] = Field(default_factory=list[OpenInStoreLink])


@dataclass(frozen=True)
class _StoreCooldown:
    reason: StoreRestriction
    until: float


@dataclass
class _StoreAccess:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cooldown: _StoreCooldown | None = None

    def active_cooldown(self) -> _StoreCooldown | None:
        if self.cooldown is not None and self.cooldown.until <= monotonic():
            self.cooldown = None
        return self.cooldown


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    if value.isascii() and value.isdigit() and len(value) <= 12:
        return float(value)
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is not None:
            return max(0.0, (date - datetime.now(UTC)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        pass
    return None


@dataclass
class _MarketplaceReads:
    safety: WebSafetyPolicy
    enabled: bool
    access: _StoreAccess
    restriction: _StoreCooldown | None = None
    pages: dict[str, WebDocument | None] = field(default_factory=dict[str, WebDocument | None])

    def _pause(self, reason: StoreRestriction, retry_after: str | None = None) -> None:
        seconds = _retry_after_seconds(retry_after)
        if seconds is None:
            seconds = _RATE_LIMIT_PAUSE_S if reason == "rate_limited" else _ACCESS_PAUSE_S
        cooldown = _StoreCooldown(reason, monotonic() + seconds)
        self.access.cooldown = self.restriction = cooldown

    async def fetch(self, url: str, accepts: Callable[[str], bool]) -> WebDocument | None:
        if url in self.pages:
            page = self.pages[url]
            return page if page is not None and accepts(page.url) else None
        if not self.enabled or self.restriction is not None:
            return None
        async with self.access.lock:
            self.restriction = self.access.active_cooldown()
            if self.restriction is not None:
                return None
            page = None
            try:
                value = await fetch_document(url, self.safety, accepts=accepts)
                if value.media_type != "text/plain":
                    if is_store_challenge(value.text):
                        self._pause("challenge_required")
                    else:
                        page = value
            except PageError as exc:
                if exc.challenge_required:
                    self._pause("challenge_required", exc.retry_after)
                elif exc.status_code == 429:
                    self._pause("rate_limited", exc.retry_after)
                elif exc.status_code == 403:
                    self._pause("blocked")
            except (httpx.HTTPError, TimeoutError, ValueError, LookupError):
                pass
            self.pages[url] = page
            return page


class MarketplaceSearchTool(Tool[MarketplaceSearchArgs]):
    name = "marketplace_search"
    args_model = MarketplaceSearchArgs
    description = (
        "Найти товары на Wildberries, Ozon и Яндекс Маркете и сравнить предложения. "
        "Используй для запросов о покупке, ценах и отзывах о товаре. Передай модель и "
        "нужный размер, объём или комплектацию. Передай region, если пользователь назвал город. "
        "Предложи карточки с названием, площадкой, ценой, числом отзывов и прямыми ссылками. "
        "Сравнивай опубликованные цены только внутри comparable_offers. "
        "Ссылки там упорядочены по цене. "
        "Если сравнимых предложений нет, покажи цены по отдельности. "
        "Цена kind=from означает «от», kind=search_result — неподтверждённую цену из "
        "индекса. Для цены с conditional_price укажи, что действуют условия площадки. "
        "Укажи регион, если он подтверждён в price_region. checked_at — время проверки, "
        "свежесть цен из индекса неизвестна. "
        "При поиске по артикулу передай article и указанную пользователем площадку. "
        "Одинаковые номера на разных площадках могут обозначать разные товары. Покажи "
        "seller_rating отдельно от оценок товара. Для оригинальности укажи отметку площадки "
        "(marketplace_badge) и число жалоб в доступной выборке отзывов (authenticity_reviews). "
        "Значок относится к карточке. Отзывы о товаре могут объединять варианты и магазины. "
        "Отзывы и рейтинг продавца не доказывают подлинность. "
        "Если данных нет, скажи об этом. Отзывы с review_provider=mpstats получены из MPSTATS. "
        "Укажи, какая площадка ограничила доступ. Статусы blocked, rate_limited и "
        "challenge_required описывают отказ, лимит и проверку в браузере. "
        "open_in_store содержит ссылки для ручной проверки. Если данных не хватило, "
        "покажи найденное и предложи открыть магазин без повторных запросов к витрине."
    )

    def __init__(
        self,
        searcher: WebSearchTool,
        safety: WebSafetyPolicy,
        policies: PolicySet | None = None,
        *,
        mpstats_token: SecretStr | None = None,
    ) -> None:
        self._searcher = searcher
        self._safety = safety
        self._policies = policies or PolicySet()
        self._mpstats_token = mpstats_token
        self._store_access = {market: _StoreAccess() for market in MARKETPLACES}

    async def run(self, args: MarketplaceSearchArgs, ctx: ToolContext) -> ToolResult:
        query = args.query or args.article or ""
        article = args.article or (query if MARKETPLACE_ID.fullmatch(query) else None)
        if any(
            not self._safety.permits_query(value) or value != mask_secrets(value)
            for value in (query, article, args.region)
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
        reads = {
            market: _MarketplaceReads(self._safety, can_read, self._store_access[market])
            for market in markets
        }
        results = await asyncio.gather(
            *(self._find_products(market, query, reads[market], article) for market in markets)
        )
        cards = [card for found, _ in results for card in found]
        terms = search_terms(query)
        cards.sort(key=lambda card: _order(card, terms))
        manual_links: list[OpenInStoreLink] = []
        for market, (found, _) in zip(markets, results, strict=True):
            if link := self._manual_link(market, query, article, found, reads[market].restriction):
                manual_links.append(link)
        payload = MarketplaceResults(
            checked_at=datetime.now(UTC),
            cards=cards,
            requested_region=args.region,
            comparable_offers=_comparable_offers(cards, args.region),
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
            open_in_store=manual_links,
        )
        return ToolResult(content=payload.model_dump_json(), is_error=not cards)

    def _manual_link(
        self,
        market: MarketName,
        query: str,
        article: str | None,
        cards: list[ProductCard],
        restriction: _StoreCooldown | None,
    ) -> OpenInStoreLink | None:
        url = next((card.url for card in cards if card.source == "search_result"), "")
        if restriction is None and cards and not url:
            return None
        if not url:
            if cards:
                url = cards[0].url
            else:
                url = article_url(market, article) if article else store_search_url(market, query)
        if not self._safety.permits_url(url):
            return None
        return OpenInStoreLink(
            market=market,
            url=url,
            restriction=restriction.reason if restriction else None,
            retry_after_seconds=max(0, ceil(restriction.until - monotonic()))
            if restriction
            else None,
        )

    async def _find_products(
        self, market: MarketName, query: str, reads: _MarketplaceReads, article: str | None
    ) -> tuple[list[ProductCard], str]:
        site = MARKETPLACES[market]
        if not any(
            self._safety.permits_url(f"https://{host}/")
            for host in (site.domain, f"www.{site.domain}")
        ):
            return [], "Источник ограничен настройками веб-поиска."

        if reads.enabled:
            reads.restriction = reads.access.active_cooldown()
        if article is not None and reads.enabled:
            if card := await self._article_card(market, article, reads):
                status = (
                    _RESTRICTION_MESSAGES[reads.restriction.reason]
                    if reads.restriction
                    else "Карточка найдена по артикулу."
                )
                return [card], status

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
            if reads.restriction:
                return [], _RESTRICTION_MESSAGES[reads.restriction.reason]
            providers = cast(dict[str, str] | None, status.get("providers"))
            if providers and all(
                value.startswith("HTTP ") or "недоступен" in value or "разобрать" in value
                for value in providers.values()
            ):
                return [], "Поисковики недоступны."
            return [], "Карточки в поисковой выдаче не найдены."
        cards: list[ProductCard] = []
        for link, hit in candidates.values():
            card = await self._card(link, hit, reads, article=article, read_reviews=not cards)
            if card is not None:
                cards.append(card)
        if reads.restriction:
            return cards, _RESTRICTION_MESSAGES[reads.restriction.reason]
        if not cards:
            return [], "Не удалось подтвердить карточку по артикулу." if article else (
                "Карточки скрыты настройками веб-поиска."
            )
        if not reads.enabled:
            return cards, "Чтение карточек ограничено политикой инструментов."
        if any(card.source == "search_result" for card in cards):
            return cards, "Часть карточек доступна только в поисковой выдаче."
        return cards, "Карточки прочитаны."

    async def _article_card(
        self, market: MarketName, article: str, reads: _MarketplaceReads
    ) -> ProductCard | None:
        start = article_url(market, article)
        store_search = product_link(market, start) is None

        def exact_article(url: str) -> bool:
            candidate = product_link(market, url)
            return url == start or (
                url.startswith("https://")
                and candidate is not None
                and (store_search or article_matches(candidate, article))
            )

        page = await reads.fetch(start, exact_article)
        if page is None:
            return None
        if link := product_link(market, page.url):
            return await self._card(link, None, reads, article=article, page=page)
        links = product_links(market, page.url, page.text)
        candidate = next((link for link in links if article_matches(link, article)), None)
        if candidate is None and store_search and len({link.key for link in links}) == 1:
            candidate = links[0]
        if candidate is not None:
            return await self._card(candidate, None, reads, article=article)
        return None

    async def _card(
        self,
        link: ProductLink,
        hit: SearchHit | None,
        reads: _MarketplaceReads,
        *,
        article: str | None = None,
        page: WebDocument | None = None,
        read_reviews: bool = True,
    ) -> ProductCard | None:
        if page is None:

            def same_card(url: str) -> bool:
                candidate = product_link(link.market, url)
                return (
                    url.startswith("https://")
                    and candidate is not None
                    and candidate.key == link.key
                )

            page = await reads.fetch(link.url, same_card)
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
        status = (
            None
            if details is not None
            else "policy"
            if not reads.enabled
            else reads.restriction.reason
            if reads.restriction
            else "missing_metadata"
            if page is not None
            else "unavailable"
        )
        indexed = indexed_product(hit.title, hit.snippet) if hit else indexed_product("", "")
        details = details or indexed
        reviews_source = source if details.reviews is not None else None
        if reviews_source is None and indexed.reviews is not None:
            reviews_source = "search_result"
        title = _safe_title(details.name or indexed.name, self._safety)
        if not title:
            return None
        reviews = (
            await self._authenticity_reviews(link, details, reads, read_reviews)
            if source == "page"
            else None
        )
        review_provider = None
        if (
            reviews is None
            and reads.enabled
            and read_reviews
            and details.reviews != 0
            and link.market == "ozon"
            and self._mpstats_token is not None
        ):
            reviews = await mpstats_ozon_reviews(link.product_id, self._mpstats_token, self._safety)
            if reviews is not None:
                review_provider = "mpstats"
        price = (details.price or indexed.price) if details.available is not False else None
        price_on_page = price is not None and price.kind != "search_result"
        price_region = (
            _safe_title(details.price_region or "", self._safety) if price_on_page else ""
        )
        return ProductCard(
            marketplace=MARKETPLACES[link.market].title,
            title=title,
            url=link.url,
            price=price,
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
            card_status=status,
            found_by=hit.found_by if hit else [],
            gtin=details.gtin,
            brand=_safe_title(details.brand or "", self._safety) or None,
            mpn=_safe_title(details.mpn or "", self._safety) or None,
            price_region=price_region or None,
            conditional_price=price_on_page
            and (
                details.conditional_price or (details.price_region is not None and not price_region)
            ),
            review_provider=review_provider,
        )

    async def _authenticity_reviews(
        self,
        link: ProductLink,
        details: ProductDetails,
        reads: _MarketplaceReads,
        allow_fetch: bool,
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
        page = await reads.fetch(url, lambda address: reviews_url(link, address) is not None)
        if page is None:
            return None
        return review_signals(review_page(link, page.text), reviews_url(link, page.url) or url)


def _comparable_offers(cards: list[ProductCard], region: str | None) -> list[ComparableOffers]:
    groups: dict[
        tuple[Literal["gtin", "brand_mpn"], tuple[str, ...], str, str | None],
        list[tuple[Decimal, ProductCard]],
    ] = {}
    for card in cards:
        price = card.price
        price_region = card.price_region.casefold() if card.price_region else None
        if (
            price is None
            or price.kind != "offer"
            or card.conditional_price
            or card.available is False
            or (region is not None and price_region != region.casefold())
        ):
            continue
        if card.gtin:
            kind, identifier = "gtin", (card.gtin,)
        elif card.brand and card.mpn:
            kind, identifier = "brand_mpn", (card.brand.casefold(), card.mpn)
        else:
            continue
        groups.setdefault((kind, identifier, price.currency, price_region), []).append(
            (price.amount, card)
        )
    return [
        ComparableOffers(
            matched_by=kind,
            currency=currency,
            region=offers[0][1].price_region,
            urls=[card.url for _, card in sorted(offers, key=lambda offer: offer[0])],
        )
        for (kind, _, currency, _), offers in groups.items()
        if len({card.marketplace for _, card in offers}) >= 2
    ]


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
