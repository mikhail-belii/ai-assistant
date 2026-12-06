from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser

import httpx
from pydantic import BaseModel, Field

from assistant.tools_builtin.web_safety import DEFAULT_WEB_SAFETY, HIDDEN_SOURCE, WebSafetyPolicy

MAX_BYTES = 1_000_000
MAX_REDIRECTS = 4
USER_AGENT = "AssistantWebResearch/1.0"
_REDIRECTS = {301, 302, 303, 307, 308}
_CHALLENGE_REDIRECT_PATHS = {"/captcha", "/showcaptcha"}
_BLOCKS = {"h1", "h2", "h3", "p", "li", "tr", "blockquote", "br"}
_HIDDEN = {"script", "style", "nav", "footer", "aside", "noscript", "template", "svg", "form"}
_WORD = re.compile(r"[^\W\d_]{3,}|\d{2,}")


class WebPage(BaseModel):
    requested_url: str
    url: str | None = None
    title: str | None = None
    published_at: str | None = None
    passages: list[str] = Field(default_factory=list)
    filtered: bool = False
    error: str | None = None


class PageContent(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._hidden: list[str] = []
        self._in_title = False
        self._title: list[str] = []
        self._current: list[str] = []
        self.blocks: list[str] = []
        self.table_samples: list[str] = []
        self._table_start: int | None = None
        self._header = False
        self.published_at: str | None = None

    @property
    def title(self) -> str:
        return " ".join("".join(self._title).split())[:220]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _HIDDEN or tag == "head":
            self._flush()
            self._hidden.append(tag)
        if tag == "title":
            self._in_title = True
        if tag == "meta" and self.published_at is None:
            values = dict(attrs)
            key = values.get("property") or values.get("name") or values.get("itemprop")
            if key in {"article:published_time", "datePublished", "citation_publication_date"}:
                date = (values.get("content") or "").strip()
                if date:
                    self.published_at = date[:80]
        if tag in _BLOCKS:
            self._flush()
        if not self._hidden:
            if tag == "table":
                self._table_start = None
            elif tag == "tr":
                if self._table_start is None:
                    self._table_start = len(self.blocks)
                    self._header = False
            elif tag in {"th", "td"}:
                if tag == "th" and self._table_start == len(self.blocks):
                    self._header = True
                self._current.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _BLOCKS:
            self._flush()
        if tag == "table" and not self._hidden and self._table_start is not None:
            rows = self.blocks[self._table_start : self._table_start + 4]
            sample = "\n".join(rows)
            if self._header and len(rows) >= 2 and len(sample) <= 320:
                self.table_samples.append(sample)
            self._table_start = None
        if tag == "title":
            self._in_title = False
        if self._hidden and self._hidden[-1] == tag:
            self._hidden.pop()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title.append(data)
        elif not self._hidden:
            self._current.append(data)

    def close(self) -> None:
        super().close()
        self._flush()

    def _flush(self) -> None:
        block = " ".join("".join(self._current).split())
        self._current.clear()
        if block:
            self.blocks.append(block)


class PageError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: str | None = None,
        challenge_required: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.challenge_required = challenge_required


@dataclass(frozen=True)
class WebDocument:
    url: str
    text: str
    media_type: str


def _is_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


async def _public_addresses(url: httpx.URL) -> list[str]:
    if (
        url.scheme not in {"http", "https"}
        or not url.host
        or url.userinfo
        or url.port not in {None, 443 if url.scheme == "https" else 80}
    ):
        raise PageError("Допустим только публичный HTTP(S)-адрес без учётных данных")
    try:
        host = url.raw_host.decode("ascii")
        addresses = await asyncio.get_running_loop().getaddrinfo(
            host,
            url.port or (443 if url.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
        public = list(
            dict.fromkeys(
                str(record[4][0]) for record in addresses if _is_public_address(str(record[4][0]))
            )
        )
    except (OSError, ValueError) as exc:
        raise PageError("Не удалось определить публичный адрес источника") from exc
    if not public:
        raise PageError("Локальные и служебные адреса недоступны")
    return sorted(public, key=lambda address: ":" in address)


async def _fetch(
    client: httpx.AsyncClient,
    url: httpx.URL,
) -> tuple[bytes, str, str] | httpx.URL:
    addresses = await _public_addresses(url)
    # Dial a vetted IP, and use the original hostname for TLS verification and HTTP routing.
    hostname = url.raw_host.decode("ascii")
    for address in addresses:
        try:
            async with client.stream(
                "GET",
                url.copy_with(host=address),
                headers={"Host": url.netloc.decode("ascii")},
                extensions={"sni_hostname": hostname},
            ) as response:
                status = response.status_code
                challenge = response.headers.get("cf-mitigated") == "challenge"
                if challenge:
                    raise PageError(
                        "Источник требует проверки в браузере",
                        status_code=status,
                        retry_after=response.headers.get("retry-after"),
                        challenge_required=True,
                    )
                location = response.headers.get("location")
                if status in _REDIRECTS and location:
                    target = url.join(location)
                    if (
                        target.host.removeprefix("www.") == url.host.removeprefix("www.")
                        and target.path.rstrip("/") in _CHALLENGE_REDIRECT_PATHS
                    ):
                        raise PageError(
                            "Источник требует проверки в браузере",
                            status_code=status,
                            challenge_required=True,
                        )
                    return target
                if status != 200:
                    raise PageError(
                        f"Источник вернул HTTP {status}",
                        status_code=status,
                        retry_after=response.headers.get("retry-after") if status == 429 else None,
                    )
                media_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
                if media_type not in {"text/html", "application/xhtml+xml", "text/plain"}:
                    raise PageError("Доступны только страницы HTML и обычный текст")
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise PageError("Источник вернул неподдерживаемое кодирование содержимого")
                body = bytearray()
                async for chunk in response.aiter_bytes(16_384):
                    body.extend(chunk)
                    if len(body) >= MAX_BYTES:
                        break
                return bytes(body[:MAX_BYTES]), media_type, response.encoding or "utf-8"
        except httpx.ConnectError:
            continue
    raise PageError("Не удалось подключиться к источнику с проверкой сертификата")


def search_terms(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold()))


def _passages(blocks: list[str], query: str) -> list[str]:
    words = search_terms(query)
    chunks: list[str] = []
    for block in blocks:
        while len(block) > 650:
            end = block.rfind(" ", 400, 651)
            if end == -1:
                end = 650
            chunks.append(block[:end])
            block = block[end:].lstrip()
        if len(block) >= 35 or (len(block) >= 8 and words & search_terms(block)):
            chunks.append(block)
    chunks = list(dict.fromkeys(chunks))
    ranked = sorted(chunks, key=lambda text: (-len(words & search_terms(text)), len(text) < 35))
    return ranked[:4]


async def fetch_document(
    url: str,
    safety: WebSafetyPolicy,
    *,
    accepts: Callable[[str], bool] | None = None,
) -> WebDocument:
    current = httpx.URL(url).copy_with(fragment=None)
    async with (
        asyncio.timeout(15),
        httpx.AsyncClient(
            trust_env=False,
            follow_redirects=False,
            timeout=5,
            limits=httpx.Limits(max_keepalive_connections=0),
            headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
        ) as client,
    ):
        for _ in range(MAX_REDIRECTS + 1):
            address = str(current)
            if not safety.permits_url(address) or (accepts is not None and not accepts(address)):
                raise PageError(HIDDEN_SOURCE)
            result = await _fetch(client, current)
            if isinstance(result, httpx.URL):
                current = result
                continue
            data, media_type, encoding = result
            return WebDocument(address, data.decode(encoding, errors="replace"), media_type)
    raise PageError("Слишком много перенаправлений")


async def read_page(url: str, query: str, safety: WebSafetyPolicy = DEFAULT_WEB_SAFETY) -> WebPage:
    if not safety.permits_url(url):
        return WebPage(requested_url="", error=HIDDEN_SOURCE, filtered=True)
    page = WebPage(requested_url=url)
    try:
        document = await fetch_document(url, safety)
        page.url = document.url
        if document.media_type == "text/plain":
            blocks = [" ".join(line.split()) for line in document.text.splitlines()]
        else:
            parser = PageContent()
            parser.feed(document.text)
            parser.close()
            page.title = safety.clean_text(parser.title) or None
            page.published_at = safety.clean_text(parser.published_at or "") or None
            if parser.title and page.title is None:
                return WebPage(requested_url="", error=HIDDEN_SOURCE, filtered=True)
            # Keep short numeric rows attached to their headings through passage ranking.
            terms = search_terms(query)
            blocks = [
                f"{page.title or ''}\n{sample}".strip()
                for sample in parser.table_samples
                if terms & search_terms(sample)
            ] + parser.blocks
        clean_blocks = [safety.clean_text(block) for block in blocks]
        page.filtered = clean_blocks != blocks
        page.passages = _passages([block for block in clean_blocks if block], query)
        if not page.passages:
            if page.filtered:
                return WebPage(requested_url="", error=HIDDEN_SOURCE, filtered=True)
            page.error = "Не удалось извлечь читаемый текст"
    except PageError as exc:
        page.error = str(exc)
        page.filtered = str(exc) == HIDDEN_SOURCE
    except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, UnicodeError, LookupError, ValueError):
        page.error = "Не удалось прочитать источник"
    return page
