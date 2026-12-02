from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol

from assistant.core.context import ContextLimits
from assistant.core.contracts import GenerationSettings, LLMClient
from assistant.core.gateway import GatewayPolicy, GatewayPolicyError
from assistant.core.llm import OpenAICompatibleClient
from assistant.core.models.profiles import ModelProfile, ProfileInfo, ProfileSource, mask_key
from assistant.core.models.stores import SqliteProfileStore
from assistant.core.models.validation import ValidationReport, check_profile

DEFAULT_SETTING = "default_model"

ClientFactory = Callable[[ModelProfile, str | None], LLMClient]


class ModelRegistryError(ValueError):
    pass


class UnknownModelError(ModelRegistryError, LookupError):
    pass


@dataclass(frozen=True)
class LimitOverrides:
    compact_after_tokens: int | None = None
    max_tokens: int | None = None
    keep_recent_steps: int = 2


@dataclass(frozen=True)
class ResolvedModel:
    name: str
    client: LLMClient
    settings: GenerationSettings
    limits: ContextLimits
    # Добавлено с дефолтом: адрес нужен только для атрибутов наблюдаемости.
    base_url: str = ""


class ModelResolver(Protocol):
    def resolve(self, name: str | None = None) -> ResolvedModel: ...


def openai_client_factory(timeout_s: float = 120.0, max_retries: int = 2) -> ClientFactory:
    def create(profile: ModelProfile, api_key: str | None) -> LLMClient:
        return OpenAICompatibleClient(
            base_url=profile.base_url,
            api_key=api_key or "not-needed",
            timeout_s=timeout_s,
            max_retries=max_retries,
        )

    return create


@dataclass(frozen=True)
class _Entry:
    profile: ModelProfile
    source: ProfileSource
    api_key: str | None


class ModelRegistry:
    def __init__(
        self,
        file_profiles: Iterable[ModelProfile] = (),
        file_default: str | None = None,
        store: SqliteProfileStore | None = None,
        client_factory: ClientFactory | None = None,
        environ: Mapping[str, str] | None = None,
        limit_overrides: LimitOverrides | None = None,
        file_keys: Mapping[str, str] | None = None,
        gateway: GatewayPolicy | None = None,
        base_url: str | None = None,
    ) -> None:
        self._file_profiles = {p.name: p for p in file_profiles}
        self._file_keys = dict(file_keys or {})
        self._file_default = file_default
        self._store = store
        self._client_factory = client_factory or openai_client_factory()
        self._environ = environ if environ is not None else os.environ
        self._overrides = limit_overrides or LimitOverrides()
        self._gateway = gateway
        gateway_url = gateway.base_url if gateway is not None else ""
        self._base_url = (base_url if base_url is not None else gateway_url).strip().rstrip("/")
        self._runtime_default: str | None = None
        self._clients: dict[str, tuple[ModelProfile, str | None, LLMClient]] = {}

    @property
    def can_add(self) -> bool:
        return self._store is not None

    @property
    def can_store_keys(self) -> bool:
        return self._store is not None and self._store.can_store_keys

    @property
    def gateway(self) -> GatewayPolicy | None:
        """Политика шлюза, которой должны соответствовать профили."""
        return self._gateway

    def names(self) -> list[str]:
        return list(self._entries())

    @property
    def default_name(self) -> str | None:
        entries = self._entries()
        candidates = [
            self._runtime_default,
            self._store.get_setting(DEFAULT_SETTING) if self._store else None,
            self._file_default,
        ]
        for name in candidates:
            if name and name in entries:
                return name
        return next(iter(entries), None)

    def profiles(self) -> list[ProfileInfo]:
        default = self.default_name
        infos: list[ProfileInfo] = []
        for entry in self._entries().values():
            infos.append(
                ProfileInfo(
                    profile=entry.profile,
                    source=entry.source,
                    has_key=bool(entry.api_key),
                    masked_key=mask_key(entry.api_key) if entry.api_key else None,
                    is_default=entry.profile.name == default,
                )
            )
        return infos

    def resolve(self, name: str | None = None) -> ResolvedModel:
        entries = self._entries()
        target = name or self.default_name
        if target is None:
            raise UnknownModelError(
                "Не настроено ни одной модели: добавьте профиль в models.toml или командой "
                "/add_provider"
            )
        entry = entries.get(target)
        if entry is None:
            available = ", ".join(entries) or "нет"
            raise UnknownModelError(f"Модель '{target}' не найдена. Доступные: {available}")
        self._check_gateway(entry.profile)

        cached = self._clients.get(target)
        if cached is not None and cached[0] == entry.profile and cached[1] == entry.api_key:
            client = cached[2]
        else:
            client = self._client_factory(entry.profile, entry.api_key)
            self._clients[target] = (entry.profile, entry.api_key, client)

        profile = entry.profile
        return ResolvedModel(
            name=profile.name,
            client=client,
            settings=GenerationSettings(
                model=profile.model,
                temperature=profile.temperature,
                max_output_tokens=profile.max_output_tokens,
            ),
            limits=profile.context_limits(
                compact_after_tokens=self._overrides.compact_after_tokens,
                max_tokens=self._overrides.max_tokens,
                keep_recent_steps=self._overrides.keep_recent_steps,
            ),
            base_url=profile.base_url,
        )

    async def check(self, profile: ModelProfile, api_key: str | None) -> ValidationReport:
        effective = self._with_gateway_url(profile)
        self._check_gateway(effective)
        return await check_profile(self._client_factory(effective, api_key), effective)

    async def add(
        self, profile: ModelProfile, api_key: str | None, validate: bool = True
    ) -> ValidationReport:
        store = self._require_store()
        if profile.name in self._file_profiles:
            raise ModelRegistryError(
                f"Имя '{profile.name}' занято профилем из models.toml, выберите другое"
            )
        effective = self._with_gateway_url(profile)
        self._check_gateway(effective)
        if api_key and not store.can_store_keys:
            raise ModelRegistryError(
                "Чтобы сохранять ключи, задайте ASSISTANT_SECRET_KEY в .env "
                '(сгенерировать: uv run python -c "from assistant.core.models import '
                'generate_secret_key; print(generate_secret_key())")'
            )
        report = (
            await self.check(effective, api_key)
            if validate
            else ValidationReport(ok=True, message="Проверка пропущена")
        )
        if report.ok:
            # Сохраняем профиль без адреса: при смене ASSISTANT_GATEWAY_BASE_URL
            # он продолжит указывать на актуальный шлюз.
            store.save(profile, api_key)
            self._clients.pop(profile.name, None)
        return report

    def remove(self, name: str) -> None:
        if name in self._file_profiles:
            raise ModelRegistryError(
                f"Профиль '{name}' описан в models.toml, удалить его можно только там"
            )
        store = self._require_store()
        if not store.delete(name):
            raise UnknownModelError(f"Профиль '{name}' не найден")
        self._clients.pop(name, None)
        if store.get_setting(DEFAULT_SETTING) == name:
            store.set_setting(DEFAULT_SETTING, None)
        if self._runtime_default == name:
            self._runtime_default = None

    def set_default(self, name: str) -> None:
        if name not in self._entries():
            raise UnknownModelError(f"Модель '{name}' не найдена")
        if self._store is not None:
            self._store.set_setting(DEFAULT_SETTING, name)
        else:
            self._runtime_default = name

    def _entries(self) -> dict[str, _Entry]:
        entries: dict[str, _Entry] = {}
        for profile in self._file_profiles.values():
            key = self._file_keys.get(profile.name)
            if key is None and profile.api_key_env:
                key = self._environ.get(profile.api_key_env)
            entries[profile.name] = _Entry(
                profile=self._with_gateway_url(profile), source="file", api_key=key
            )
        if self._store is not None:
            for stored in self._store.list():
                if stored.profile.name not in entries:
                    key = stored.api_key
                    if key is None and stored.profile.api_key_env:
                        key = self._environ.get(stored.profile.api_key_env)
                    entries[stored.profile.name] = _Entry(
                        profile=self._with_gateway_url(stored.profile),
                        source="user",
                        api_key=key,
                    )
        return entries

    def _with_gateway_url(self, profile: ModelProfile) -> ModelProfile:
        """Подставляет единый адрес шлюза, если профиль его не задаёт."""
        if profile.base_url or not self._base_url:
            return profile
        return profile.model_copy(update={"base_url": self._base_url})

    def _require_store(self) -> SqliteProfileStore:
        if self._store is None:
            raise ModelRegistryError("Хранилище пользовательских профилей не подключено")
        return self._store

    def _check_gateway(self, profile: ModelProfile) -> None:
        if self._gateway is None:
            return
        try:
            self._gateway.check(profile.base_url, kind=f"Профиль '{profile.name}'")
        except GatewayPolicyError as e:
            raise ModelRegistryError(str(e)) from e
