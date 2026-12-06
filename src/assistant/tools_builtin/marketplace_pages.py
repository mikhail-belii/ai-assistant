from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from decimal import Decimal
from html.parser import HTMLParser
from typing import Final, Literal
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit, urlunsplit

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from assistant.tools_builtin.marketplace_evidence import (
    Badge,
    ProductEvidenceMarkup,
    SellerRating,
    seller_rating,
)
from assistant.tools_builtin.web_pages import PageContent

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
MARKETPLACE_ID = re.compile(r"[0-9]{2,20}")
_CHALLENGE_PROMPT = re.compile(
    r"(?:"
    r"вы робот|вы не робот|проверка браузера|проверка на робота|"
    r"(?:подтвердите|проверьте),? что вы (?:не робот|человек)|"
    r"пожалуйста,? пройдите проверку|are you a robot|robot check|"
    r"verify (?:that )?you are (?:a )?human|(?:checking|check) your browser"
    r")",
    re.IGNORECASE,
)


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


def article_url(market: MarketName, article: str) -> str:
    if MARKETPLACE_ID.fullmatch(article):
        if market == "wildberries":
            return f"https://www.wildberries.ru/catalog/{article}/detail.aspx"
        if market == "ozon":
            return f"https://www.ozon.ru/product/{article}/"
    return store_search_url(market, article)


def store_search_url(market: MarketName, terms: str) -> str:
    query = urlencode({"search" if market == "wildberries" else "text": terms})
    search_pages = {
        "wildberries": "https://www.wildberries.ru/catalog/0/search.aspx",
        "ozon": "https://www.ozon.ru/search/",
        "yandex_market": "https://market.yandex.ru/search",
    }
    return f"{search_pages[market]}?{query}"


def is_store_search_url(market: MarketName, url: str) -> bool:
    try:
        params = parse_qs(urlsplit(url).query, max_num_fields=1)
    except ValueError:
        return False
    terms = params.get("search" if market == "wildberries" else "text", [])
    return len(terms) == 1 and store_search_url(market, terms[0]) == url


def is_store_challenge(html: str) -> bool:
    page = PageContent()
    try:
        page.feed(html[:32_768])
        page.close()
    except ValueError:
        return False
    return any(
        _CHALLENGE_PROMPT.fullmatch(line.strip(" .!?…:")) for line in (page.title, *page.blocks[:2])
    )


def article_matches(link: ProductLink, article: str) -> bool:
    return article in (link.product_id, link.sku)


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
    sku: str | None = None
    seller: str | None = None
    seller_rating: SellerRating | None = None
    seller_scope: bool = True
    badge: Badge | None = None
    review_texts: tuple[str, ...] = ()
    reviews_url: str | None = None
    gtin: str | None = None
    brand: str | None = None
    mpn: str | None = None
    price_region: str | None = None
    conditional_price: bool = False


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
    candidate = _relative_product_link(link.market, link.url, url)
    return (
        candidate is not None
        and candidate.product_id == link.product_id
        and (candidate.sku is None or candidate.sku == link.sku)
    )


def _identifier(value: JsonValue) -> str | None:
    if isinstance(value, dict):
        value = value.get("name")
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        value = str(value).strip()
        if 0 < len(value) <= 100:
            return value
    return None


def _gtin(product: JsonObject) -> str | None:
    found: set[str] = set()
    for key in ("gtin", "gtin8", "gtin12", "gtin13", "gtin14"):
        value = _identifier(product.get(key))
        if value is None or not re.fullmatch(r"(?:[0-9]{8}|[0-9]{12,14})", value):
            continue
        digits = value.zfill(14)
        checksum = sum(int(digit) * (3 if i % 2 == 0 else 1) for i, digit in enumerate(digits))
        if int(digits) and checksum % 10 == 0:
            found.add(digits)
    return next(iter(found)) if len(found) == 1 else None


def _price_terms(offer: JsonObject | None) -> tuple[str | None, bool]:
    if offer is None:
        return None, False
    region = _identifier(offer.get("eligibleRegion"))
    specification = offer.get("priceSpecification")
    specs = specification if isinstance(specification, list) else [specification]
    conditions = {
        "acceptedPaymentMethod",
        "eligibleCustomerType",
        "eligibleQuantity",
        "validForMemberTier",
    }
    restricted = not region and bool(offer.get("eligibleRegion"))
    return region, restricted or any(
        node.get(key) is not None
        for node in (offer, *specs)
        if isinstance(node, dict)
        for key in conditions
    )


def _product_details(product: JsonObject, link: ProductLink) -> ProductDetails:
    raw_offers = product.get("offers")
    nodes = raw_offers if isinstance(raw_offers, list) else [raw_offers]
    prices: list[tuple[ProductPrice, JsonObject]] = []
    eligible: list[JsonObject] = []
    stock: list[bool | None] = []
    for offer in nodes:
        if not isinstance(offer, dict):
            continue
        url = offer.get("url")
        if isinstance(url, str) and not _refers_to(link, url):
            continue
        eligible.append(offer)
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
            prices.append((price, offer))
    price = None
    chosen = eligible[0] if len(eligible) == 1 else None
    if prices and len({item.currency for item, _ in prices}) == 1:
        price, chosen = min(prices, key=lambda item: item[0].amount)
    price_region, conditional_price = _price_terms(chosen)
    if chosen is not None and "AggregateOffer" in _types(chosen):
        chosen = None
    seller = chosen.get("seller") if chosen is not None else None
    seller_name = seller.get("name") if isinstance(seller, dict) else seller
    seller_aggregate = seller.get("aggregateRating") if isinstance(seller, dict) else None
    seller_score = None
    if isinstance(seller_aggregate, dict):
        seller_score = seller_rating(
            seller_aggregate.get("ratingValue"),
            seller_aggregate.get("bestRating") or 5,
            _count(seller_aggregate.get("ratingCount")),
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
        sku=str(sku)
        if isinstance((sku := product.get("sku")), (str, int)) and not isinstance(sku, bool)
        else None,
        seller=seller_name if isinstance(seller_name, str) else None,
        seller_rating=seller_score,
        seller_scope=not eligible or (len(eligible) == 1 and chosen is not None),
        review_texts=_review_texts(product.get("review")),
        gtin=_gtin(product),
        brand=_identifier(product.get("brand")),
        mpn=_identifier(product.get("mpn")),
        price_region=price_region,
        conditional_price=conditional_price,
    )


def _review_texts(value: JsonValue) -> tuple[str, ...]:
    nodes = value if isinstance(value, list) else [value]
    return tuple(
        text[:1000]
        for node in nodes[:12]
        if isinstance(node, dict)
        and "Review" in _types(node)
        and isinstance((text := node.get("reviewBody")), str)
    )


def read_product(html: str, link: ProductLink) -> ProductDetails | None:
    parser = _ProductMarkup()
    parser.feed(html)
    parser.close()
    selected: list[JsonObject] = []
    unidentified: list[JsonObject] = []
    for product in parser.products:
        url = product.get("url") or product.get("@id")
        sku_matches = link.sku is not None and _identifier(product.get("sku")) == link.sku
        if isinstance(url, str) and url:
            target = _relative_product_link(link.market, link.url, url)
            if (
                target is not None
                and target.product_id == link.product_id
                and (target.sku == link.sku or (target.sku is None and sku_matches))
            ):
                selected.append(product)
        elif link.sku is None or sku_matches:
            unidentified.append(product)
    if len(selected) == 1 or (not selected and len(unidentified) == len(parser.products) == 1):
        details = _product_details((selected or unidentified)[0], link)
    elif not parser.products and link.sku is None and parser.meta.get("og:type") == "product":
        meta = parser.meta
        if meta.get("og:url") and not _refers_to(link, meta["og:url"]):
            return None
        details = ProductDetails(
            meta.get("og:title", ""),
            _price(meta.get("product:price:amount"), meta.get("product:price:currency"), "offer"),
            None,
            None,
        )
    else:
        return None
    evidence = _evidence(html)
    badge = (
        "Оригинал"
        if "Оригинал" in evidence.badges
        else "Бренд проверен"
        if link.market == "ozon" and "Бренд проверен" in evidence.badges
        else None
    )
    return replace(
        details,
        badge=badge,
        seller_rating=details.seller_rating
        or (evidence.seller_score if details.seller_scope else None),
        review_texts=details.review_texts + tuple(evidence.reviews),
        reviews_url=next(
            (url for href in evidence.links if (url := reviews_url(link, href)) is not None),
            None,
        ),
    )


def reviews_url(link: ProductLink, url: str) -> str | None:
    try:
        parts = urlsplit(urljoin(link.url, url))
        path, _, suffix = parts.path.rstrip("/").rpartition("/")
        if parts.scheme != "https" or suffix not in {"reviews", "feedbacks"}:
            return None
        card_path = path
        if link.market == "wildberries" and re.fullmatch(r"/catalog/[0-9]+", path):
            card_path += "/detail.aspx"
        candidate = product_link(link.market, urlunsplit(parts._replace(path=card_path)))
        if candidate is None or candidate.key != link.key:
            return None
        clean = urlsplit(candidate.url)
        return urlunsplit(clean._replace(path=parts.path))
    except ValueError:
        return None


def review_page(link: ProductLink, html: str) -> tuple[str, ...]:
    parser = _ProductMarkup()
    parser.feed(html)
    parser.close()
    evidence = _evidence(html)
    texts = tuple(
        text
        for product in parser.products
        if isinstance((url := product.get("url") or product.get("@id")), str)
        and _refers_to(link, url)
        for text in _review_texts(product.get("review"))
    )
    return texts + tuple(evidence.reviews)


def product_links(market: MarketName, url: str, html: str) -> list[ProductLink]:
    return [
        link
        for href in _evidence(html).links
        if (link := _relative_product_link(market, url, href)) is not None
    ]


def _relative_product_link(market: MarketName, base: str, href: str) -> ProductLink | None:
    try:
        return product_link(market, urljoin(base, href))
    except ValueError:
        return None


def _evidence(html: str) -> ProductEvidenceMarkup:
    parser = ProductEvidenceMarkup()
    try:
        parser.feed(html)
        parser.close()
    except ValueError:
        return ProductEvidenceMarkup()
    return parser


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
