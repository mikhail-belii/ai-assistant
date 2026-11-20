from assistant.core.contracts import RiskLevel, Task
from assistant.harness import Policy, PolicySet


def test_risk_levels_are_ordered() -> None:
    assert RiskLevel.DANGEROUS.at_least(RiskLevel.WRITE)
    assert RiskLevel.WRITE.at_least(RiskLevel.WRITE)
    assert not RiskLevel.SAFE.at_least(RiskLevel.WRITE)


def test_default_policy_asks_only_for_dangerous() -> None:
    policy = Policy()

    assert not policy.needs_approval(RiskLevel.SAFE)
    assert not policy.needs_approval(RiskLevel.WRITE)
    assert policy.needs_approval(RiskLevel.DANGEROUS)


def test_policy_without_threshold_never_asks() -> None:
    assert not Policy(approval_required_from=None).needs_approval(RiskLevel.DANGEROUS)


def test_allow_and_deny_lists() -> None:
    policy = Policy(
        allowed_tools=frozenset({"read_file", "echo"}), denied_tools=frozenset({"echo"})
    )

    assert policy.is_tool_permitted("read_file")
    assert not policy.is_tool_permitted("echo")
    assert not policy.is_tool_permitted("run_command")


def test_policy_set_picks_by_task_source() -> None:
    strict = Policy(approval_required_from=RiskLevel.WRITE)
    policies = PolicySet(autonomous=strict)

    assert policies.for_task(Task(text="x", source="autonomous")) is strict
    assert policies.for_task(Task(text="x")) is policies.owner
