"""Pre-flight GPU budget authorization and cost-per-1k-steps calculator."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BudgetPolicy:
    authorized: bool
    hourly_rate_usd: float
    max_cost_usd: float
    max_minutes: float


def estimate_trial_cost(hourly_rate_usd: float, duration_minutes: float) -> float:
    return (hourly_rate_usd / 60.0) * duration_minutes


def cost_per_1k_steps(hourly_rate_usd: float, step_time_ms: float) -> float:
    step_time_s = step_time_ms / 1000.0
    return (hourly_rate_usd / 3600.0) * step_time_s * 1000.0


def authorize_trial(policy: BudgetPolicy, expected_minutes: float) -> tuple[bool, str]:
    if not policy.authorized:
        return False, "BLOCKED (Rule 6): GPU trial not authorized."
    if expected_minutes > policy.max_minutes:
        return False, f"BLOCKED: expected {expected_minutes:.1f}m > cap {policy.max_minutes:.1f}m."
    est_cost = estimate_trial_cost(policy.hourly_rate_usd, expected_minutes)
    if est_cost > policy.max_cost_usd:
        return False, f"BLOCKED: est cost ${est_cost:.2f} > cap ${policy.max_cost_usd:.2f}."
    return True, f"APPROVED: est cost ${est_cost:.2f} within cap ${policy.max_cost_usd:.2f}."


if __name__ == "__main__":
    pol = BudgetPolicy(authorized=True, hourly_rate_usd=1.20, max_cost_usd=1.00, max_minutes=30.0)
    ok, msg = authorize_trial(pol, expected_minutes=15.0)
    print(msg, "| $/1k steps @ 100ms:", round(cost_per_1k_steps(pol.hourly_rate_usd, 100.0), 4))
    assert ok
