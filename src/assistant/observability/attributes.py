"""Единый маппинг GenAI / OpenInference / внутренних атрибутов."""

from __future__ import annotations

from urllib.parse import urlparse

from opentelemetry.util.types import AttributeValue

from assistant.core.contracts import Usage

_KNOWN_PROVIDERS = (
    "deepseek",
    "openai",
    "yandex",
    "vllm",
    "lmstudio",
    "groq",
    "anthropic",
)

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def provider_from_base_url(base_url: str) -> str:
    """Грубое определение провайдера по host; без сетевых запросов."""
    host = (urlparse(base_url).hostname or "").lower()
    if host in _LOCAL_HOSTS:
        return "local"
    for name in _KNOWN_PROVIDERS:
        if name in host:
            return name
    return host or "unknown"


def llm_span_attributes(
    *,
    model: str,
    provider: str,
    purpose: str = "agent",
    model_profile: str | None = None,
    base_url: str | None = None,
) -> dict[str, AttributeValue]:
    attrs: dict[str, AttributeValue] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.system": "openai_compatible",
        "gen_ai.request.model": model,
        "llm.model_name": model,
        "llm.provider": provider,
        "assistant.call_purpose": purpose,
    }
    if model_profile:
        attrs["assistant.model.profile"] = model_profile
    if base_url:
        attrs["assistant.base_url"] = base_url
    return attrs


def usage_attributes(usage: Usage) -> dict[str, AttributeValue]:
    """Токены запроса в форматах GenAI и OpenInference одновременно."""
    return {
        "gen_ai.usage.input_tokens": usage.input_tokens,
        "gen_ai.usage.output_tokens": usage.output_tokens,
        "llm.token_count.prompt": usage.input_tokens,
        "llm.token_count.completion": usage.output_tokens,
        "llm.token_count.total": usage.total_tokens,
        "llm.token_count.prompt_details.cache_read": usage.cached_tokens,
        "llm.cost.usd": usage.cost_usd,
    }


def embedding_span_attributes(
    *, model: str, provider: str, purpose: str
) -> dict[str, AttributeValue]:
    return {
        "gen_ai.operation.name": "embeddings",
        "gen_ai.system": "openai_compatible",
        "gen_ai.request.model": model,
        "llm.model_name": model,
        "llm.provider": provider,
        "assistant.call_purpose": "embedding",
        "assistant.embedding.purpose": purpose,
    }
