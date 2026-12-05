from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from html.parser import HTMLParser
from typing import Final, Literal

from pydantic import BaseModel

type Badge = Literal["Оригинал", "Бренд проверен"]

_BADGE_LABELS: Final[dict[str, Badge]] = {
    "оригинал": "Оригинал",
    "оригинальный товар": "Оригинал",
    "бренд проверен": "Бренд проверен",
}
_BADGE_MARKERS = {
    "productbadges",
    "productbadge",
    "pdpbadges",
    "webproductbadges",
    "weboriginalbadge",
    "webbrandedbadge",
    "productpageoriginal",
    "originalbadge",
    "originalitybadge",
}
_SELLER_MARKERS = {
    "seller",
    "sellerinfo",
    "sellerrating",
    "webcurrentseller",
    "websellerinfo",
    "sellerblock",
    "sellersummary",
    "productpageseller",
    "shoprating",
}
_SELLER_RATING_MARKERS = {"sellerrating", "shoprating", "productpagesellerrating"}
_REVIEW_MARKERS = {
    "reviewbody",
    "reviewtext",
    "reviewcontent",
    "productreviewtext",
    "feedbacktext",
    "commenttext",
    "reviewcomment",
}
_EXCLUDED = re.compile(r"recommend|related|similar|description|richcontent|questions")
_VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
_RATING_VALUE = r"[0-9]{1,2}(?:[.,][0-9]{1,3})?"
_SELLER_SCORE = re.compile(
    rf"\b(?:рейтинг|оценка)\s+(?:продавца|магазина)\s*[:—-]?\s*"
    rf"({_RATING_VALUE})(?:\s*(?:из|/)\s*({_RATING_VALUE}))?",
    re.IGNORECASE,
)
_SELLER_VALUE = re.compile(rf"({_RATING_VALUE})(?:\s*(?:из|/)\s*({_RATING_VALUE}))?", re.IGNORECASE)
_COMPLAINT = re.compile(
    r"\b(?:не\s+(?:похоже\s+на\s+)?(?:оригинал\w*|подлинн\w*)|"
    r"(?:пришла?|пришло|прислали|получил[аи]?|оказал[аось]*|явная)\s+(?:подделк\w*|реплик\w*)|"
    r"подделк\w*|реплика)\b",
    re.IGNORECASE,
)
_HEDGE = re.compile(
    r"\b(?:похож\w*|сомнева\w*|не\s+(?:знаю|уверен\w*|смог\w*\s+проверить))\b",
    re.IGNORECASE,
)
_POSITIVE = re.compile(r"\b(?:оригинал|оригинальн(?:ый|ая|ое)|подлинный)\b", re.IGNORECASE)
_NEGATED_COMPLAINT = re.compile(
    r"\b(?:не\s+(?:подделк\w*|реплик\w*)|в\s+отличие\s+от\s+поддел\w*|"
    r"боял\w*[,\s]+что\s+(?:это\s+)?подделк\w*|"
    r"не\s+вижу\s+признаков\s+поддел\w*)\b",
    re.IGNORECASE,
)


class SellerRating(BaseModel):
    value: Decimal
    scale: Decimal
    ratings: int | None = None


class AuthenticityReviews(BaseModel):
    inspected: int
    complaints: int
    positive_mentions: int
    url: str


def seller_rating(
    value: object, scale: object = 5, count: int | None = None
) -> SellerRating | None:
    if not isinstance(value, (str, int, float)) or not isinstance(scale, (str, int, float)):
        return None
    score = str(value).strip().replace(",", ".")
    maximum = str(scale).strip().replace(",", ".")
    if not re.fullmatch(_RATING_VALUE, score) or not re.fullmatch(_RATING_VALUE, maximum):
        return None
    rating, out_of = Decimal(score), Decimal(maximum)
    if not 0 < rating <= out_of:
        return None
    return SellerRating(value=rating, scale=out_of, ratings=count)


def review_signals(texts: tuple[str, ...], url: str) -> AuthenticityReviews | None:
    sample = list(dict.fromkeys(" ".join(text.split())[:1000] for text in texts if text.strip()))[
        :12
    ]
    if not sample:
        return None
    complaints = positive = 0
    for text in sample:
        if _COMPLAINT.search(_NEGATED_COMPLAINT.sub("", text)):
            complaints += 1
        elif _POSITIVE.search(text) and not _HEDGE.search(text):
            positive += 1
    return AuthenticityReviews(
        inspected=len(sample), complaints=complaints, positive_mentions=positive, url=url
    )


@dataclass
class _Element:
    tag: str
    excluded: bool
    capture: Literal["badge", "seller", "seller_score", "review"] | None = None
    parts: list[str] = field(default_factory=list[str])


class ProductEvidenceMarkup(HTMLParser):
    """Read labelled UI elements. Free-form titles and descriptions never provide a badge."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.badges: set[Badge] = set()
        self.seller_scores: list[SellerRating] = []
        self.reviews: list[str] = []
        self.links: list[str] = []
        self._elements: list[_Element] = []

    def _value(self, capture: str, text: str) -> None:
        value = " ".join(text.split())
        if capture == "badge" and value.casefold() in _BADGE_LABELS:
            self.badges.add(_BADGE_LABELS[value.casefold()])
        elif capture in {"seller", "seller_score"}:
            match = _SELLER_SCORE.search(value)
            if match is None and capture == "seller_score":
                match = _SELLER_VALUE.fullmatch(value)
            if match is not None and (rating := seller_rating(match[1], match[2] or 5)):
                self.seller_scores.append(rating)
        elif capture == "review" and value and len(self.reviews) < 12:
            self.reviews.append(value[:1000])

    @property
    def seller_score(self) -> SellerRating | None:
        values = {(score.value, score.scale) for score in self.seller_scores}
        return self.seller_scores[0] if len(values) == 1 else None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if len(self._elements) >= 160:
            raise ValueError("Разметка карточки слишком глубоко вложена")
        values = dict(attrs)
        key_names = (
            "class",
            "data-widget",
            "data-auto",
            "data-testid",
            "data-baobab-name",
            "itemprop",
        )
        markers = {
            re.sub(r"[^a-z0-9]", "", item.casefold())
            for key in key_names
            for item in (values.get(key) or "").split()
        }
        excluded = (
            bool(self._elements and self._elements[-1].excluded)
            or any(_EXCLUDED.search(marker) for marker in markers)
            or "hidden" in values
            or values.get("aria-hidden") == "true"
            or tag in {"script", "style", "template", "noscript"}
        )
        element = _Element(tag, excluded)
        if not excluded:
            if markers & _REVIEW_MARKERS:
                element.capture = "review"
            elif not any(ancestor.capture == "review" for ancestor in self._elements):
                if markers & _BADGE_MARKERS:
                    element.capture = "badge"
                elif markers & _SELLER_RATING_MARKERS:
                    element.capture = "seller_score"
                elif markers & _SELLER_MARKERS:
                    element.capture = "seller"
            if element.capture:
                for key in ("aria-label", "title", "alt"):
                    if value := values.get(key):
                        self._value(element.capture, value[:1000])
            if tag == "a" and (href := values.get("href")) and len(self.links) < 300:
                self.links.append(href)
        if tag not in _VOID:
            self._elements.append(element)

    def handle_data(self, data: str) -> None:
        if self._elements and self._elements[-1].excluded:
            return
        for element in self._elements:
            if element.capture and len(element.parts) < 20:
                element.parts.append(data[:1000])

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self._elements) - 1, -1, -1):
            if self._elements[index].tag == tag:
                for element in self._elements[index:]:
                    if element.capture:
                        self._value(element.capture, " ".join(element.parts))
                del self._elements[index:]
                return
