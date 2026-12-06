from __future__ import annotations

from collections.abc import Sequence

from pydantic import ValidationError

from assistant.core.contracts import Message
from assistant.tools_builtin.marketplace import (
    MarketplaceResults,
    MarketplaceSearchTool,
    OpenInStoreLink,
)
from assistant.tools_builtin.marketplace_pages import (
    MARKETPLACES,
    MarketName,
    is_store_search_url,
    product_link,
)


def marketplace_links(messages: Sequence[Message]) -> list[OpenInStoreLink]:
    pending: set[str] = set()
    links: dict[MarketName, OpenInStoreLink] = {}
    for message in messages:
        if message.role == "assistant":
            pending = {
                call.id for call in message.tool_calls if call.name == MarketplaceSearchTool.name
            }
        elif message.role == "tool" and message.tool_call_id in pending:
            pending.remove(message.tool_call_id)
            try:
                result = MarketplaceResults.model_validate_json(message.content)
            except ValidationError:
                continue
            for market, site in MARKETPLACES.items():
                if site.title in result.marketplaces:
                    links.pop(market, None)
            for link in result.open_in_store:
                product = product_link(link.market, link.url)
                if (product is not None and product.url == link.url) or is_store_search_url(
                    link.market, link.url
                ):
                    links[link.market] = link
    return list(links.values())


def marketplace_link_label(link: OpenInStoreLink) -> str:
    return f"Открыть в магазине · {MARKETPLACES[link.market].title}"
