import json
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from assistant.app import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import RunFinished, Task, ToolContext
from assistant.harness import Policy, PolicySet
from assistant.testing import FakeLLMClient, call, reply_text, reply_tool_calls
from assistant.tools_builtin import marketplace, web
from assistant.tools_builtin.marketplace import MarketplaceSearchArgs, MarketplaceSearchTool
from assistant.tools_builtin.marketplace_pages import indexed_product, product_link, read_product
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
        amount = "55000" if url == WB else "51000"
        ratings = {"reviewCount": 85} if url == WB else {"ratingCount": 94}
        product = {
            "@type": "Product",
            "name": TITLE,
            "url": url,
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
    assert sorted(loaded) == sorted([WB, OZON, MARKET])
    payload: dict[str, Any] = json.loads(
        next(msg.content for msg in llm.requests[1].messages if msg.role == "tool")
    )
    cards = payload["cards"]
    assert [card["url"] for card in cards] == [MARKET, WB, OZON]
    assert cards[0]["price"] == {"amount": "51000", "currency": "RUB", "kind": "offer"}
    assert cards[0]["reviews"] is None and cards[0]["ratings"] == 94
    assert cards[1]["reviews"] == 85 and cards[1]["reviews_source"] == "page"
    assert cards[2]["price"]["kind"] == "search_result"
    assert cards[2]["reviews"] == 170 and cards[2]["reviews_source"] == "search_result"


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
