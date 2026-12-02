import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from assistant.core.agent import Agent
from assistant.core.contracts import (
    GenerationSettings,
    LLMClient,
    LLMResponse,
    Message,
    RunFailed,
    RunFinished,
    RunStarted,
    Task,
    ToolSpec,
)
from assistant.core.gateway import GatewayPolicy
from assistant.core.models import (
    LimitOverrides,
    MissingSecretKeyError,
    ModelProfile,
    ModelRegistry,
    ModelRegistryError,
    ProfileConfigError,
    SecretBox,
    SecretKeyError,
    SqliteProfileStore,
    UnknownModelError,
    check_profile,
    generate_secret_key,
    load_models_file,
    mask_key,
)
from assistant.testing import FakeLLMClient, call, reply_text, reply_tool_calls


def profile(name: str, model: str = "m", window: int = 16384, **extra: object) -> ModelProfile:
    return ModelProfile.model_validate(
        {
            "name": name,
            "base_url": "http://localhost:1/v1",
            "model": model,
            "context_window": window,
            **extra,
        }
    )


class PingingLLM:
    def __init__(self, answer: LLMResponse | Exception | None = None, delay_s: float = 0) -> None:
        self.answer = answer or reply_tool_calls(call("ping", text="ok"))
        self.delay_s = delay_s
        self.requests = 0

    async def complete(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], settings: GenerationSettings
    ) -> LLMResponse:
        self.requests += 1
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class Factory:
    def __init__(self, client: LLMClient | None = None) -> None:
        self.client = client or PingingLLM()
        self.created: list[tuple[str, str | None]] = []

    def __call__(self, p: ModelProfile, api_key: str | None) -> LLMClient:
        self.created.append((p.name, api_key))
        return self.client


@pytest.fixture
def secrets() -> SecretBox:
    return SecretBox(generate_secret_key())


@pytest.fixture
def store(tmp_path: Path, secrets: SecretBox) -> SqliteProfileStore:
    return SqliteProfileStore(tmp_path / "models.db", secrets)


def test_profile_validation() -> None:
    with pytest.raises(ValidationError):
        profile("Bad Name")
    with pytest.raises(ValidationError):
        ModelProfile(name="ok", base_url="ftp://x", model="m")
    assert profile("ok").base_url == "http://localhost:1/v1"


def test_limits_are_derived_from_window() -> None:
    limits = profile("p", window=16384, max_output_tokens=4096).context_limits()

    assert limits.compact_after_tokens == 8192
    assert limits.max_tokens == 16384 - 4096 - 512


def test_limit_overrides_win() -> None:
    limits = profile("p").context_limits(compact_after_tokens=1000, max_tokens=2000)

    assert (limits.compact_after_tokens, limits.max_tokens) == (1000, 2000)


def test_mask_key() -> None:
    assert mask_key("sk-1234567890abcd") == "sk-…abcd"
    assert mask_key("short") == "*****"


def test_secret_box_roundtrip_and_wrong_key(secrets: SecretBox) -> None:
    token = secrets.encrypt("sk-secret")

    assert secrets.decrypt(token) == "sk-secret"
    with pytest.raises(SecretKeyError):
        SecretBox(generate_secret_key()).decrypt(token)
    with pytest.raises(SecretKeyError):
        SecretBox("не-ключ")


def test_models_file(tmp_path: Path) -> None:
    file = tmp_path / "models.toml"
    file.write_text(
        'default = "b"\n[models.a]\nbase_url = "http://a/v1"\nmodel = "ma"\n'
        '[models.b]\nbase_url = "http://b/v1"\nmodel = "mb"\napi_key_env = "B_KEY"\n',
        encoding="utf-8",
    )

    loaded = load_models_file(file)

    assert [p.name for p in loaded.profiles] == ["a", "b"]
    assert loaded.default == "b"
    assert loaded.profiles[1].api_key_env == "B_KEY"


@pytest.mark.parametrize(
    ("content", "fragment"),
    [
        ("[models.a\n", "синтаксиса"),
        ('[models.a]\nbase_url = "ftp://x"\nmodel = "x"\n', "профиль 'a'"),
    ],
)
def test_models_file_errors(tmp_path: Path, content: str, fragment: str) -> None:
    file = tmp_path / "models.toml"
    file.write_text(content, encoding="utf-8")

    with pytest.raises(ProfileConfigError, match=fragment):
        load_models_file(file)


def test_store_encrypts_keys(tmp_path: Path, store: SqliteProfileStore) -> None:
    store.save(profile("cloud"), "sk-very-secret-key")

    assert store.get("cloud") is not None
    assert store.list()[0].api_key == "sk-very-secret-key"
    assert b"sk-very-secret-key" not in (tmp_path / "models.db").read_bytes()


def test_store_without_master_key(tmp_path: Path, secrets: SecretBox) -> None:
    plain = SqliteProfileStore(tmp_path / "plain.db", None)
    plain.save(profile("local"), None)
    with pytest.raises(MissingSecretKeyError):
        plain.save(profile("cloud"), "sk-x")

    SqliteProfileStore(tmp_path / "enc.db", secrets).save(profile("cloud"), "sk-x")
    with pytest.raises(MissingSecretKeyError):
        SqliteProfileStore(tmp_path / "enc.db", None).list()


def test_registry_merges_sources_and_picks_default(store: SqliteProfileStore) -> None:
    store.save(profile("user-model"), "sk-user-123456")
    registry = ModelRegistry(
        [profile("file-model", api_key_env="FILE_KEY")],
        file_default="file-model",
        store=store,
        client_factory=Factory(),
        environ={"FILE_KEY": "sk-file-123456"},
    )

    infos = {i.profile.name: i for i in registry.profiles()}

    assert infos["file-model"].source == "file"
    assert infos["file-model"].masked_key == "sk-…3456"
    assert infos["user-model"].source == "user"
    assert infos["file-model"].is_default
    assert registry.default_name == "file-model"


def test_resolve_uses_profile_and_caches_client(store: SqliteProfileStore) -> None:
    factory = Factory()
    registry = ModelRegistry(
        [profile("a", model="model-a", window=32000, max_output_tokens=2000)],
        store=store,
        client_factory=factory,
        environ={},
    )

    first = registry.resolve("a")
    second = registry.resolve()

    assert first.settings.model == "model-a"
    assert first.settings.max_output_tokens == 2000
    assert first.limits.compact_after_tokens == 16000
    assert first.client is second.client
    assert len(factory.created) == 1


def test_resolve_unknown_lists_available(store: SqliteProfileStore) -> None:
    registry = ModelRegistry([profile("a")], store=store, client_factory=Factory(), environ={})

    with pytest.raises(UnknownModelError, match="Доступные: a"):
        registry.resolve("b")


def test_limit_overrides_are_applied(store: SqliteProfileStore) -> None:
    registry = ModelRegistry(
        [profile("a")],
        store=store,
        client_factory=Factory(),
        environ={},
        limit_overrides=LimitOverrides(compact_after_tokens=500),
    )

    assert registry.resolve("a").limits.compact_after_tokens == 500


async def test_add_validates_and_saves(store: SqliteProfileStore) -> None:
    registry = ModelRegistry(store=store, client_factory=Factory(), environ={})

    report = await registry.add(profile("new"), "sk-new-key-0000")

    assert report.ok
    assert registry.names() == ["new"]
    assert registry.profiles()[0].masked_key == "sk-…0000"


async def test_add_rejects_model_without_tool_calling(store: SqliteProfileStore) -> None:
    registry = ModelRegistry(
        store=store, client_factory=Factory(PingingLLM(reply_text("я не умею"))), environ={}
    )

    report = await registry.add(profile("dumb"), None)

    assert not report.ok
    assert "tool calling" in report.message
    assert registry.names() == []


async def test_add_rejects_name_of_file_profile(store: SqliteProfileStore) -> None:
    registry = ModelRegistry([profile("a")], store=store, client_factory=Factory(), environ={})

    with pytest.raises(ModelRegistryError, match=r"models\.toml"):
        await registry.add(profile("a"), None)


async def test_add_key_requires_master_key(tmp_path: Path) -> None:
    registry = ModelRegistry(
        store=SqliteProfileStore(tmp_path / "m.db", None), client_factory=Factory(), environ={}
    )

    with pytest.raises(ModelRegistryError, match="ASSISTANT_SECRET_KEY"):
        await registry.add(profile("cloud"), "sk-x")


async def test_remove_and_default_persistence(tmp_path: Path, secrets: SecretBox) -> None:
    path = tmp_path / "m.db"
    registry = ModelRegistry(
        [profile("file")],
        store=SqliteProfileStore(path, secrets),
        client_factory=Factory(),
        environ={},
    )
    await registry.add(profile("mine"), None)
    registry.set_default("mine")

    reopened = ModelRegistry(
        [profile("file")],
        store=SqliteProfileStore(path, secrets),
        client_factory=Factory(),
        environ={},
    )
    assert reopened.default_name == "mine"

    with pytest.raises(ModelRegistryError):
        reopened.remove("file")
    reopened.remove("mine")
    assert reopened.default_name == "file"


async def test_check_profile_reports() -> None:
    p = profile("p")

    assert (await check_profile(PingingLLM(), p)).ok
    failing = await check_profile(PingingLLM(RuntimeError("401 Unauthorized")), p)
    assert not failing.ok
    assert "401" in failing.message
    slow = await check_profile(PingingLLM(delay_s=5), p, timeout_s=0.05)
    assert not slow.ok
    assert "не ответила" in slow.message


async def test_task_model_selects_client(store: SqliteProfileStore) -> None:
    clients = {
        "fast": FakeLLMClient([reply_text("от fast")]),
        "smart": FakeLLMClient([reply_text("от smart")]),
    }

    def factory(p: ModelProfile, api_key: str | None) -> LLMClient:
        return clients[p.name]

    registry = ModelRegistry(
        [profile("fast"), profile("smart", model="big")],
        file_default="fast",
        store=store,
        client_factory=factory,
        environ={},
    )
    agent = Agent(models=registry)

    default_run = await agent.run_to_end(Task(text="x"))
    chosen = [e async for e in agent.run(Task(text="y", model="smart"))]

    assert isinstance(default_run, RunFinished)
    assert default_run.answer == "от fast"
    started = chosen[0]
    assert isinstance(started, RunStarted)
    assert started.model == "smart"
    finished = chosen[-1]
    assert isinstance(finished, RunFinished)
    assert finished.answer == "от smart"
    assert clients["smart"].requests[0].settings.model == "big"


async def test_unknown_task_model_fails_cleanly(store: SqliteProfileStore) -> None:
    registry = ModelRegistry([profile("a")], store=store, client_factory=Factory(), environ={})

    result = await Agent(models=registry).run_to_end(Task(text="x", model="nope"))

    assert isinstance(result, RunFailed)
    assert "nope" in result.error
    assert "Доступные: a" in result.error


def test_agent_requires_model_source() -> None:
    with pytest.raises(ValueError, match="реестр моделей"):
        Agent()


def test_gateway_rejects_direct_profile_on_resolve(store: SqliteProfileStore) -> None:
    registry = ModelRegistry(
        [profile("direct", base_url="https://api.deepseek.com")],
        store=store,
        client_factory=Factory(),
        environ={},
        gateway=GatewayPolicy("http://localhost:4000/v1"),
    )

    with pytest.raises(ModelRegistryError, match="шлюз"):
        registry.resolve("direct")


async def test_gateway_rejects_direct_profile_on_add(store: SqliteProfileStore) -> None:
    registry = ModelRegistry(
        store=store,
        client_factory=Factory(),
        environ={},
        gateway=GatewayPolicy("http://localhost:4000/v1"),
    )

    with pytest.raises(ModelRegistryError, match="шлюз"):
        await registry.add(profile("direct", base_url="https://api.deepseek.com"), None)


async def test_gateway_allows_gateway_profile(store: SqliteProfileStore) -> None:
    registry = ModelRegistry(
        store=store,
        client_factory=Factory(),
        environ={},
        gateway=GatewayPolicy("http://localhost:4000/v1"),
    )

    report = await registry.add(profile("alias", base_url="http://localhost:4000/v1"), None)

    assert report.ok
    assert registry.names() == ["alias"]


def test_profile_without_base_url_uses_gateway_env(store: SqliteProfileStore) -> None:
    seen: list[str] = []

    def factory(candidate: ModelProfile, api_key: str | None) -> LLMClient:
        seen.append(candidate.base_url)
        return PingingLLM()

    registry = ModelRegistry(
        [profile("alias", base_url="")],
        store=store,
        client_factory=factory,
        environ={},
        gateway=GatewayPolicy("http://localhost:4000/v1"),
        base_url="http://localhost:4000/v1",
    )

    resolved = registry.resolve("alias")

    assert resolved.base_url == "http://localhost:4000/v1"
    assert seen == ["http://localhost:4000/v1"]
    assert registry.profiles()[0].profile.base_url == "http://localhost:4000/v1"


async def test_stored_profile_without_base_url_keeps_following_gateway(
    store: SqliteProfileStore,
) -> None:
    registry = ModelRegistry(
        store=store,
        client_factory=Factory(),
        environ={},
        gateway=GatewayPolicy("http://localhost:4000/v1"),
        base_url="http://localhost:4000/v1",
    )

    await registry.add(profile("alias", base_url=""), None, validate=False)

    stored = store.get("alias")
    assert stored is not None
    assert stored.profile.base_url == ""
    assert registry.resolve("alias").base_url == "http://localhost:4000/v1"
