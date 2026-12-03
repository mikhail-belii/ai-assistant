import pytest

from assistant.core.gateway import GatewayPolicy, GatewayPolicyError, gateway_root


def test_gateway_root_strips_v1_and_trailing_slash() -> None:
    assert gateway_root("http://localhost:4000/v1/") == "http://localhost:4000"
    assert gateway_root("http://localhost:4000") == "http://localhost:4000"


def test_policy_allows_only_gateway() -> None:
    policy = GatewayPolicy("http://localhost:4000/v1")

    policy.check("http://localhost:4000", kind="тест")
    policy.check("http://localhost:4000/v1", kind="тест")

    with pytest.raises(GatewayPolicyError, match="напрямую"):
        policy.check("https://api.deepseek.com", kind="тест")
