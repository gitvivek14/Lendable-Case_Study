from __future__ import annotations

from portfolio_agent.policy import POLICY, get_policy


def test_versioned_semantic_policy_is_typed_and_stable() -> None:
    assert POLICY is get_policy()
    assert POLICY.version == "portfolio-metrics/1.0.0"
    assert POLICY.par_thresholds["PAR0+"].operator == ">"
    assert POLICY.par_thresholds["PAR30+"].days_late == 30
    assert POLICY.par_thresholds["PAR60+"].days_late == 60
    assert POLICY.row_limit == 500


def test_policy_prompt_contains_driver_and_provenance_contracts() -> None:
    contract = POLICY.prompt_contract()
    assert "segment risky exposure divided by total portfolio exposure" in contract
    assert "Contributions for every complete dimension must reconcile" in contract
    assert "not proof of how days_late was produced" in contract
    assert POLICY.version in contract
