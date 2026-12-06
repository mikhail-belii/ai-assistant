import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from assistant.app import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import RunFinished, Task, ToolContext
from assistant.harness import Policy, PolicySet
from assistant.testing import FakeLLMClient, call, reply_text, reply_tool_calls
from assistant.tools_builtin import marketplace, marketplace_reviews, web
from assistant.tools_builtin.marketplace import MarketplaceSearchArgs, MarketplaceSearchTool
from assistant.tools_builtin.marketplace_pages import (
    article_url,
    indexed_product,
    product_link,
    read_product,
)
from assistant.tools_builtin.web_pages import PageError, WebDocument
from assistant.tools_builtin.web_safety import DEFAULT_WEB_SAFETY, WebSafetyPolicy

WB = "https://www.wildberries.ru/catalog/12345/detail.aspx"
OZON = "https://www.ozon.ru/product/smartfon-pixel-9-54321/"
MARKET = "https://market.yandex.ru/card/pixel-9/10101"
TITLE = "Google Pixel 9 128 GB"


def _json_ld(value: object) -> str:
    return f'<script type="application/ld+json">{json.dumps(value)}</script>'


def test_product_url_keeps_variant_and_discards_tracking() -> None:
    assert product_link("ozon", f"{OZON}?utm_source=ads#reviews") == product_link("ozon", OZON)
    assert (
        product_link("wildberries", "https://wildberries.ru.evil.test/catalog/123/detail.aspx")
        is None
    )
    assert product_link("ozon", "https://ozon.ru/search/?text=Pixel") is None
    card = product_link("yandex_market", f"{MARKET}?sku=4321&utm_campaign=ads")
    assert card is not None and card.url == f"{MARKET}?sku=4321"


def test_product_metadata_ignores_other_cards_prices_and_rating_counts() -> None:
    card = product_link("wildberries", WB)
    assert card is not None
    product = {
        "@type": "Product",
        "url": WB,
        "name": TITLE,
        "offers": [
            {
                "price": "48000",
                "priceCurrency": "RUB",
                "availability": "https://schema.org/OutOfStock",
            },
            {
                "price": "52100.50",
                "priceCurrency": "RUB",
                "availability": "https://schema.org/InStock",
            },
        ],
        "aggregateRating": {"ratingCount": "1\u202f250", "reviewCount": "85"},
    }
    data = read_product(
        _json_ld(
            {
                "@graph": [
                    {**product, "url": WB.replace("12345", "99999"), "name": "Чехол"},
                    product,
                ]
            }
        ),
        card,
    )
    assert data is not None
    assert data.name == TITLE and data.available is True
    assert data.price is not None and data.price.amount == Decimal("52100.50")
    assert data.reviews == 85 and data.ratings == 1250
    assert indexed_product(TITLE, "Цена 50 000 ₽. Цена 51 000 ₽. 72 оценки.").price is None
    assert indexed_product(TITLE, "72 оценки.").reviews is None


def _install_search_fixture(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    requests: list[str] = []

    async def search(
        client: httpx.AsyncClient,
        provider: web.SearchProvider,
        args: web.WebSearchArgs,
        safety: WebSafetyPolicy,
    ) -> web.ProviderResult:
        _ = client, provider, safety
        requests.append(args.query)
        if "site:wildberries.ru" in args.query:
            return [(WB + "?foo=bar", TITLE), (WB, TITLE)], None, 0
        if "site:ozon.ru" in args.query:
            return [(OZON, TITLE, "Цена 49 000 ₽. 170 отзывов.")], None, 0
        return (
            [
                ("https://market.yandex.ru/search?text=Pixel", TITLE),
                (MARKET, TITLE),
            ],
            None,
            0,
        )

    monkeypatch.setattr(web, "_search_provider", search)
    return requests


async def test_marketplace_search_uses_three_sites_from_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = _install_search_fixture(monkeypatch)
    loaded: list[str] = []

    async def fetch(
        url: str,
        safety: WebSafetyPolicy,
        *,
        accepts: Callable[[str], bool] | None = None,
    ) -> WebDocument:
        _ = safety
        assert accepts is not None and accepts(url) and not accepts("https://example.com/")
        assert not accepts(url.replace("https://", "http://"))
        loaded.append(url)
        if url == OZON:
            raise PageError("Источник недоступен")
        if url == f"{MARKET}/reviews/":
            return WebDocument(
                url, '<p itemprop="reviewBody">Мне прислали подделку.</p>', "text/html"
            )
        amount = "55000" if url == WB else "51000"
        ratings = {"reviewCount": 85} if url == WB else {"ratingCount": 94}
        product = {
            "@type": "Product",
            "name": TITLE,
            "url": url,
            "gtin13": "4006381333931",
            "offers": {"price": amount, "priceCurrency": "RUB"},
            "aggregateRating": ratings,
        }
        return WebDocument(url, _json_ld(product), "text/html")

    monkeypatch.setattr(marketplace, "fetch_document", fetch)
    llm = FakeLLMClient(
        [
            reply_tool_calls(call("marketplace_search", query=TITLE)),
            reply_text("Нашёл карточки на трёх площадках."),
        ]
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False), Plugins(llm=llm)
    )
    async with runtime:
        result = await (await runtime.submit(Task(text=f"Найди {TITLE} на маркетплейсах"))).result()
    assert isinstance(result, RunFinished)
    assert {q.split("site:")[1] for q in requests} == {
        "wildberries.ru/catalog/",
        "ozon.ru/product/",
        "market.yandex.ru",
    }
    assert sorted(loaded) == sorted([WB, OZON, MARKET, f"{MARKET}/reviews/"])
    payload: dict[str, Any] = json.loads(
        next(msg.content for msg in llm.requests[1].messages if msg.role == "tool")
    )
    cards = payload["cards"]
    assert [card["url"] for card in cards] == [MARKET, WB, OZON]
    assert cards[0]["price"] == {"amount": "51000", "currency": "RUB", "kind": "offer"}
    assert cards[0]["reviews"] is None and cards[0]["ratings"] == 94
    assert cards[0]["authenticity_reviews"] == {
        "inspected": 1,
        "complaints": 1,
        "positive_mentions": 0,
        "url": f"{MARKET}/reviews/",
    }
    assert cards[1]["reviews"] == 85 and cards[1]["reviews_source"] == "page"
    assert cards[2]["price"]["kind"] == "search_result"
    assert cards[2]["reviews"] == 170 and cards[2]["reviews_source"] == "search_result"
    assert payload["comparable_offers"] == [
        {"matched_by": "gtin", "currency": "RUB", "urls": [MARKET, WB], "region": None}
    ]


@pytest.mark.parametrize(
    ("status", "reason", "retry_after", "pause"),
    [
        (403, "blocked", None, 300),
        (429, "rate_limited", "135", 135),
        (429, "rate_limited", "Sun, 06 Dec 2026 10:02:15 GMT", 135),
        (429, "rate_limited", "bad", 60),
    ],
)
async def test_marketplace_keeps_index_and_stops_reading_blocked_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    reason: str,
    retry_after: str | None,
    pause: int,
) -> None:
    second = WB.replace("12345", "45678")
    loaded: list[str] = []
    now = 100.0
    monkeypatch.setattr(marketplace, "monotonic", lambda: now)

    def fixed_date(_tz: object) -> datetime:
        return datetime(2026, 12, 6, 10, tzinfo=UTC)

    monkeypatch.setattr(marketplace, "datetime", SimpleNamespace(now=fixed_date))

    async def discover(
        *args: object, **kwargs: object
    ) -> tuple[list[web.SearchHit], list[web.SearchHit], dict[str, object]]:
        hits = [
            web.SearchHit(url=url, title=TITLE, snippet="Цена 49 000 ₽.", found_by=["Brave"])
            for url in (WB, second)
        ]
        return hits, hits, {}

    async def fetch(url: str, *args: object, **kwargs: object) -> WebDocument:
        loaded.append(url)
        await asyncio.sleep(0)
        raise PageError("Площадка ограничила чтение", status_code=status, retry_after=retry_after)

    monkeypatch.setattr(web.WebSearchTool, "discover", discover)
    monkeypatch.setattr(marketplace, "fetch_document", fetch)
    tool = MarketplaceSearchTool(web.WebSearchTool(), DEFAULT_WEB_SAFETY)
    args = MarketplaceSearchArgs(query=TITLE, marketplaces=["wildberries"])
    context = ToolContext(task=Task(text="Найди товары"), workdir=tmp_path)
    result, concurrent = await asyncio.gather(tool.run(args, context), tool.run(args, context))
    assert not result.is_error and loaded == [WB]
    payload = marketplace.MarketplaceResults.model_validate_json(result.content)
    concurrent_payload = marketplace.MarketplaceResults.model_validate_json(concurrent.content)
    assert [card.url for card in payload.cards] == [WB, second]
    assert payload.comparable_offers == []
    assert all(card.card_status == reason and card.found_by == ["Brave"] for card in payload.cards)
    assert all(
        card.marketplace_badge is None and card.seller_rating is None for card in payload.cards
    )
    assert len(payload.open_in_store) == 1
    assert payload.open_in_store[0].url == WB and payload.open_in_store[0].restriction == reason
    assert payload.open_in_store[0].retry_after_seconds == pause
    assert concurrent_payload.open_in_store == payload.open_in_store
    now += pause - 1
    next_result = await tool.run(args, context)
    next_payload = marketplace.MarketplaceResults.model_validate_json(next_result.content)
    assert loaded == [WB] and next_payload.open_in_store[0].retry_after_seconds == 1
    now += 1
    await tool.run(args, context)
    assert loaded == [WB, WB]


async def test_comparison_respects_region_variant_and_offer_terms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_search_fixture(monkeypatch)

    async def fetch(url: str, *args: object, **kwargs: object) -> WebDocument:
        offer = {
            "price": 10_000 if url == MARKET else 55_000,
            "priceCurrency": "RUB",
            "eligibleRegion": "Томск" if url != OZON else "Москва",
        }
        if url == MARKET:
            offer["validForMemberTier"] = "premium"
        return WebDocument(
            url,
            _json_ld(
                {
                    "@type": "Product",
                    "name": TITLE,
                    "url": url,
                    "brand": {"name": "Google"},
                    "mpn": "PX9-128" if url != MARKET else "PX9-256",
                    "aggregateRating": {"reviewCount": 0},
                    "offers": offer,
                }
            ),
            "text/html",
        )

    monkeypatch.setattr(marketplace, "fetch_document", fetch)
    tool = MarketplaceSearchTool(web.WebSearchTool(), DEFAULT_WEB_SAFETY)
    result = await tool.run(
        MarketplaceSearchArgs(query=TITLE, region="Томск"),
        ToolContext(task=Task(text="Сравни цены в Томске"), workdir=tmp_path),
    )
    payload = marketplace.MarketplaceResults.model_validate_json(result.content)
    cards = {card.url: card for card in payload.cards}
    assert payload.requested_region == "Томск" and payload.comparable_offers == []
    assert cards[WB].price_region == "Томск" and cards[OZON].price_region == "Москва"
    assert cards[MARKET].conditional_price and cards[MARKET].mpn == "PX9-256"


async def test_ozon_review_fallback_uses_public_id_and_labels_mpstats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_search_fixture(monkeypatch)

    async def fetch(*args: object, **kwargs: object) -> WebDocument:
        raise PageError("Площадка ограничила чтение", status_code=403)

    def handle(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://mpstats.io/api/analytics/v1/oz/items/54321/comments"
        assert request.headers["X-Mpstats-TOKEN"] == "fixture"
        return httpx.Response(200, json=[{"text": "Получил подделку."}])

    client = httpx.AsyncClient

    def with_transport(**kwargs: Any) -> httpx.AsyncClient:
        return client(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(marketplace, "fetch_document", fetch)
    monkeypatch.setattr(marketplace_reviews.httpx, "AsyncClient", with_transport)
    tool = MarketplaceSearchTool(
        web.WebSearchTool(), DEFAULT_WEB_SAFETY, mpstats_token=SecretStr("fixture")
    )
    result = await tool.run(
        MarketplaceSearchArgs(query=TITLE, marketplaces=["ozon"]),
        ToolContext(task=Task(text="Найди товары"), workdir=tmp_path),
    )
    payload = marketplace.MarketplaceResults.model_validate_json(result.content)
    card = payload.cards[0]
    assert card.card_status == "blocked" and card.review_provider == "mpstats"
    assert card.authenticity_reviews is not None and card.authenticity_reviews.complaints == 1
    assert card.reviews_source == "search_result" and card.marketplace_badge is None


async def test_marketplace_obeys_source_and_read_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = _install_search_fixture(monkeypatch)
    safety = WebSafetyPolicy(blocked_domains=("market.yandex.ru",))
    policies = PolicySet(owner=Policy(denied_tools=frozenset({"web_read"})))
    tool = MarketplaceSearchTool(web.WebSearchTool(safety), safety, policies)
    ctx = ToolContext(task=Task(text="Найди товары"), workdir=tmp_path)

    async def unexpected_read(*args: object, **kwargs: object) -> None:
        pytest.fail("Политика запрещает чтение карточек")

    monkeypatch.setattr(marketplace, "fetch_document", unexpected_read)
    data = await tool.run(MarketplaceSearchArgs(query=TITLE), ctx)
    assert not data.is_error
    assert all("market.yandex.ru" not in request for request in requests)
    assert "Чтение карточек ограничено политикой инструментов" in data.content
    assert "market.yandex.ru" not in data.content
    assert DEFAULT_WEB_SAFETY.filter_answer("Публичная ссылка", {tool.name}) == "Публичная ссылка"


async def test_marketplace_passes_domain_filter_to_tavily(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.host == "api.tavily.com"
        assert body["query"] == TITLE and body["include_domains"] == ["ozon.ru"]
        return httpx.Response(
            200,
            json={"results": [{"url": OZON, "title": TITLE, "content": "Цена 49 000 ₽."}]},
        )

    client = httpx.AsyncClient

    def with_transport(**kwargs: Any) -> httpx.AsyncClient:
        return client(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(web.httpx, "AsyncClient", with_transport)
    providers = web.configured_search_providers(None, SecretStr("fake-key"))
    tool = MarketplaceSearchTool(
        web.WebSearchTool(providers=providers),
        DEFAULT_WEB_SAFETY,
        PolicySet(owner=Policy(denied_tools=frozenset({"web_read"}))),
    )
    result = await tool.run(
        MarketplaceSearchArgs(query=TITLE, marketplaces=["ozon"]),
        ToolContext(task=Task(text="Найди товары"), workdir=tmp_path),
    )
    assert not result.is_error
    data = json.loads(result.content)
    assert data["cards"][0]["price"] == {
        "amount": "49000",
        "currency": "RUB",
        "kind": "search_result",
    }


@pytest.mark.parametrize(
    ("market", "article", "expected", "badge"),
    [
        ("wildberries", "12345", WB, "Оригинал"),
        ("ozon", "54321", OZON, "Бренд проверен"),
        ("yandex_market", "10101", MARKET, "Оригинал"),
    ],
)
async def test_article_lookup_reads_the_official_card_before_search_indexes(
    market: marketplace.MarketName,
    article: str,
    expected: str,
    badge: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = article_url(market, article)
    loaded: list[str] = []

    async def fetch(
        url: str,
        safety: WebSafetyPolicy,
        *,
        accepts: Callable[[str], bool] | None = None,
    ) -> WebDocument:
        _ = safety
        loaded.append(url)
        assert (
            accepts is not None and accepts(url) and not accepts("https://example.com/card/10101")
        )
        if market == "yandex_market" and url == start:
            return WebDocument(url, f'<a href="{expected}">Карточка</a>', "text/html")
        assert accepts(expected)
        product = {
            "@type": "Product",
            "name": TITLE,
            "url": expected,
            "offers": {
                "@type": "Offer",
                "price": "48000",
                "priceCurrency": "RUB",
                "seller": {
                    "name": "Телефон Store",
                    "aggregateRating": {"ratingValue": "4.7", "ratingCount": "105"},
                },
            },
            "aggregateRating": {"ratingValue": 5, "reviewCount": 92},
            "review": [
                {"@type": "Review", "reviewBody": "Пришла подделка."},
                {"@type": "Review", "reviewBody": "Проверил: товар оригинальный."},
                {"@type": "Review", "reviewBody": "Это не подделка, мне понравилось."},
            ],
        }
        html = _json_ld(product) + f'<span data-testid="original-badge">{badge}</span>'
        return WebDocument(expected, html, "text/html")

    async def unexpected_search(*args: object, **kwargs: object) -> None:
        pytest.fail("Карточка подтвердилась на площадке, поисковик не нужен")

    monkeypatch.setattr(marketplace, "fetch_document", fetch)
    monkeypatch.setattr(web.WebSearchTool, "discover", unexpected_search)
    tool = MarketplaceSearchTool(web.WebSearchTool(), DEFAULT_WEB_SAFETY)
    args = MarketplaceSearchArgs(article=article, marketplaces=[market])
    data = await tool.run(args, ToolContext(task=Task(text="Найди по артикулу"), workdir=tmp_path))
    assert loaded == ([start, expected] if market == "yandex_market" else [start])
    assert not data.is_error
    card = json.loads(data.content)["cards"][0]
    assert card["url"] == expected and card["article"] == article
    assert card["marketplace_badge"] == badge
    assert card["seller"] == "Телефон Store"
    assert card["seller_rating"] == {"value": "4.7", "scale": "5", "ratings": 105}
    assert card["authenticity_reviews"] == {
        "inspected": 3,
        "complaints": 1,
        "positive_mentions": 1,
        "url": expected,
    }


def test_originality_does_not_use_titles_reviews_or_other_sellers_as_badges() -> None:
    link = product_link("ozon", OZON)
    assert link is not None
    product = {
        "@type": "Product",
        "name": "Оригинал в заголовке",
        "url": OZON,
        "aggregateRating": {"ratingValue": "5"},
        "offers": [
            {"price": "50000", "priceCurrency": "RUB", "seller": {"name": "Store 1"}},
            {
                "price": "55000",
                "priceCurrency": "RUB",
                "seller": {"aggregateRating": {"ratingValue": "4.8"}},
            },
        ],
    }
    html = (
        _json_ld(product)
        + '<p itemprop="reviewBody"><span class="original-badge">Оригинал</span></p>'
        + '<div data-widget="recommendations"><span class="original-badge">Оригинал</span></div>'
        + '<div data-widget="webCurrentSeller">Рейтинг продавца: 4,9 из 5</div>'
    )
    details = read_product(html, link)
    assert details is not None and details.badge is None
    assert details.seller == "Store 1" and details.seller_rating is None

    one_offer = _json_ld({**product, "offers": {"price": "50000", "priceCurrency": "RUB"}})
    labelled = read_product(
        one_offer + '<div data-widget="webCurrentSeller">Рейтинг продавца: 4,9 из 5</div>',
        link,
    )
    assert labelled is not None and labelled.seller_rating is not None
    assert labelled.seller_rating.value == Decimal("4.9")


async def test_article_search_does_not_return_nearby_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_search_fixture(monkeypatch)

    async def blocked(*args: object, **kwargs: object) -> WebDocument:
        raise PageError("Страница недоступна")

    monkeypatch.setattr(marketplace, "fetch_document", blocked)
    tool = MarketplaceSearchTool(web.WebSearchTool(), DEFAULT_WEB_SAFETY)
    data = await tool.run(
        MarketplaceSearchArgs(query="1234", marketplaces=["wildberries"]),
        ToolContext(task=Task(text="Найди артикул 1234"), workdir=tmp_path),
    )
    assert data.is_error
    result = json.loads(data.content)
    assert result["cards"] == []
    assert result["article_links"] == {
        "Wildberries": "https://www.wildberries.ru/catalog/1234/detail.aspx",
    }


@pytest.mark.parametrize(("sku", "found"), [("PX-128", True), ("px-128", False)])
async def test_seller_article_requires_exact_card_metadata(
    sku: str, found: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_search_fixture(monkeypatch)

    async def fetch(
        url: str,
        safety: WebSafetyPolicy,
        *,
        accepts: Callable[[str], bool] | None = None,
    ) -> WebDocument:
        _ = url, safety
        assert accepts is not None and accepts(OZON)
        html = _json_ld(
            {
                "@type": "Product",
                "name": TITLE,
                "url": OZON,
                "sku": sku,
                "aggregateRating": {"reviewCount": 0},
            }
        )
        return WebDocument(OZON, html, "text/html")

    monkeypatch.setattr(marketplace, "fetch_document", fetch)
    tool = MarketplaceSearchTool(web.WebSearchTool(), DEFAULT_WEB_SAFETY)
    result = await tool.run(
        MarketplaceSearchArgs(article="PX-128", marketplaces=["ozon"]),
        ToolContext(task=Task(text="Найди артикул продавца"), workdir=tmp_path),
    )
    assert (not result.is_error) == found
