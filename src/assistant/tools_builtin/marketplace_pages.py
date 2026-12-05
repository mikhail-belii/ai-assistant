from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal
from html.parser import HTMLParser
from typing import Final, Literal
from urllib.parse import parse_qs, urljoin, urlsplit, urlunsplit

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

type MarketName = Literal["wildberries", "ozon", "yandex_market"]
type JsonObject = dict[str, JsonValue]


@dataclass(frozen=True)
class Marketplace:
    title: str
    domain: str
    path: re.Pattern[str]
    search_path: str


MARKETPLACES: Final[dict[MarketName, Marketplace]] = {
    "wildberries": Marketplace(
        "Wildberries",
        "wildberries.ru",
        re.compile(r"/catalog/(\d{1,20})/detail\.aspx"),
        "/catalog/",
    ),
    "ozon": Marketplace(
        "Ozon", "ozon.ru", re.compile(r"/product/(?:[\w.-]+-)?(\d{1,20})/?"), "/product/"
    ),
    "yandex_market": Marketplace(
        "Яндекс Маркет",
        "market.yandex.ru",
        re.compile(r"/(?:product--[\w.-]+/|card/[\w.-]+/|product/(?:[\w.-]+/)?)(\d{1,20})/?"),
        "",
    ),
}

_JSON = TypeAdapter(JsonValue)
_SPACES = re.compile(r"[ \u00a0\u202f\u2009]")
_AMOUNT = r"[0-9][0-9 \u00a0\u202f\u2009]{0,15}(?:[.,][0-9]{1,2})?"
_INDEX_PRICE = re.compile(
    rf"\b(?:купить\s+за\s+|цена\s*[:—-]?\s*)({_AMOUNT})\s*(?:₽|руб\b)", re.IGNORECASE
)
_SHOP_TITLE_SUFFIX = re.compile(r"\s+(?:[—–-]\s+)?купить\b", re.IGNORECASE)
_REVIEWS = re.compile(
    r"(?<![\d.,])(\d[\d \u00a0\u202f\u2009]{0,12})\s+отзыв(?:ов|а)?\b", re.IGNORECASE
)
_UNAVAILABLE = {"outofstock", "soldout", "discontinued"}


@dataclass(frozen=True)
class ProductLink:
    market: MarketName
    product_id: str
    sku: str | None
    url: str

    @property
    def key(self) -> tuple[MarketName, str, str | None]:
        return self.market, self.product_id, self.sku


def product_link(market: MarketName, url: str) -> ProductLink | None:
    site = MARKETPLACES[market]
    try:
        parts = urlsplit(url)
        if (
            parts.scheme not in {"https", "http"}
            or parts.netloc.lower() not in {site.domain, f"www.{site.domain}"}
            or len(url) > 1500
        ):
            return None
        match = site.path.fullmatch(parts.path)
        if match is None:
            return None
        sku = None
        if market == "yandex_market":
            values = parse_qs(parts.query, max_num_fields=50).get("sku", [])
            if len(values) == 1 and re.fullmatch(r"[0-9]{1,20}", values[0]):
                sku = values[0]
        clean_url = urlunsplit(
            ("https", parts.netloc.lower(), parts.path, f"sku={sku}" if sku else "", "")
        )
        return ProductLink(market, match[1], sku, clean_url)
    except ValueError:
        return None


class ProductPrice(BaseModel):
    amount: Decimal
    currency: str
    kind: Literal["offer", "from", "search_result"]


@dataclass(frozen=True)
class ProductDetails:
    name: str
    price: ProductPrice | None
    reviews: int | None
    ratings: int | None
    available: bool | None = None


class _ProductMarkup(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.products: list[JsonObject] = []
        self._json: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "script" and (values.get("type") or "").lower() == "application/ld+json":
            self._json = []
        if tag == "meta":
            key = values.get("property")
            value = values.get("content")
            if key and value:
                self.meta.setdefault(key, value)

    def handle_data(self, data: str) -> None:
        if self._json is not None:
            self._json.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._json is not None:
            try:
                self.products.extend(_products(_JSON.validate_json("".join(self._json))))
            except ValidationError:
                pass
            finally:
                self._json = None


def _types(node: JsonObject) -> set[str]:
    value = node.get("@type")
    values = value if isinstance(value, list) else [value]
    return {item.rsplit("/", 1)[-1] for item in values if isinstance(item, str)}


def _products(value: JsonValue, depth: int = 0) -> Iterator[JsonObject]:
    if depth >= 8:
        return
    if isinstance(value, list):
        for item in value:
            yield from _products(item, depth + 1)
    if isinstance(value, dict):
        if "Product" in _types(value):
            yield value
        for key in ("@graph", "mainEntity"):
            yield from _products(value.get(key), depth + 1)


def _price(
    value: JsonValue, currency: JsonValue, kind: Literal["offer", "from", "search_result"]
) -> ProductPrice | None:
    if not isinstance(value, (str, int, float)) or not isinstance(currency, str):
        return None
    compact = _SPACES.sub("", str(value).strip()).replace(",", ".")
    currency = currency.strip().upper()
    if not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,2})?", compact):
        return None
    if not re.fullmatch(r"[A-Z]{3}", currency):
        return None
    amount = Decimal(compact)
    if amount <= 0:
        return None
    return ProductPrice(amount=amount, currency="RUB" if currency == "RUR" else currency, kind=kind)


def _count(value: JsonValue) -> int | None:
    if isinstance(value, (str, int)):
        text = _SPACES.sub("", str(value).strip())
        if re.fullmatch(r"[0-9]{1,10}", text):
            return int(text)
    return None


def _refers_to(link: ProductLink, url: str) -> bool:
    candidate = product_link(link.market, urljoin(link.url, url))
    return (
        candidate is not None
        and candidate.product_id == link.product_id
        and (candidate.sku is None or candidate.sku == link.sku)
    )


def _product_details(product: JsonObject, link: ProductLink) -> ProductDetails:
    raw_offers = product.get("offers")
    nodes = raw_offers if isinstance(raw_offers, list) else [raw_offers]
    prices: list[ProductPrice] = []
    stock: list[bool | None] = []
    for offer in nodes:
        if not isinstance(offer, dict):
            continue
        url = offer.get("url")
        if isinstance(url, str) and not _refers_to(link, url):
            continue
        availability = offer.get("availability")
        available: bool | None = None
        if isinstance(availability, str):
            status = availability.rsplit("/", 1)[-1].casefold()
            if status in _UNAVAILABLE:
                stock.append(False)
                continue
            if status in {"instock", "limitedavailability", "onlineonly"}:
                available = True
        stock.append(available)
        currency = offer.get("priceCurrency")
        if "AggregateOffer" in _types(offer):
            price = _price(offer.get("lowPrice"), currency, "from")
        else:
            price = _price(offer.get("price"), currency, "offer")
        if price is not None:
            prices.append(price)
    price = (
        min(prices, key=lambda item: item.amount)
        if prices and len({item.currency for item in prices}) == 1
        else None
    )
    rating = product.get("aggregateRating")
    name = product.get("name")
    return ProductDetails(
        name if isinstance(name, str) else "",
        price,
        _count(rating.get("reviewCount")) if isinstance(rating, dict) else None,
        _count(rating.get("ratingCount")) if isinstance(rating, dict) else None,
        True
        if True in stock
        else False
        if stock and all(item is False for item in stock)
        else None,
    )


def read_product(html: str, link: ProductLink) -> ProductDetails | None:
    parser = _ProductMarkup()
    parser.feed(html)
    parser.close()
    selected: list[JsonObject] = []
    unidentified: list[JsonObject] = []
    for product in parser.products:
        url = product.get("url") or product.get("@id")
        if isinstance(url, str) and url:
            if _refers_to(link, url):
                selected.append(product)
        else:
            unidentified.append(product)
    if len(selected) == 1:
        return _product_details(selected[0], link)
    if not selected and len(unidentified) == len(parser.products) == 1:
        return _product_details(unidentified[0], link)
    if parser.products or parser.meta.get("og:type") != "product":
        return None
    meta = parser.meta
    return ProductDetails(
        meta.get("og:title", ""),
        _price(meta.get("product:price:amount"), meta.get("product:price:currency"), "offer"),
        None,
        None,
    )


def indexed_product(title: str, snippet: str) -> ProductDetails:
    text = f"{title}\n{snippet}"
    prices = {
        price.amount: price
        for value in _INDEX_PRICE.findall(text)
        if (price := _price(value, "RUB", "search_result")) is not None
    }
    reviews = {_count(value) for value in _REVIEWS.findall(text)}
    return ProductDetails(
        _SHOP_TITLE_SUFFIX.split(title, maxsplit=1)[0] or title,
        next(iter(prices.values())) if len(prices) == 1 else None,
        next(iter(reviews)) if len(reviews) == 1 else None,
        None,
    )
