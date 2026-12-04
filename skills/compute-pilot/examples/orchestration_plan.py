"""Illustrative ComputePilot V2 orchestration state machine enforcing the 8 Master Rules."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TrialBudget:
    authorized: bool
    max_gpu_minutes: float
    max_cost_usd: float


@dataclass
class PilotState:
    hardware_probed: bool = False
    project_inspected: bool = False
    protocol_locked: bool = False
    budget: TrialBudget | None = None
    baseline_ms: float | None = None
    aa_noise_pct: float | None = None
    gates_passed: dict[str, bool] = field(default_factory=dict)
    receipt_id: str | None = None


def can_run_gpu_trial(state: PilotState) -> tuple[bool, str]:
    if not state.hardware_probed:
        return False, "Rule 1 violation: run detect_environment first."
    if not state.project_inspected:
        return False, "Rule 2 violation: run inspect_project read-only first."
    if not state.protocol_locked:
        return False, "Rule 3 violation: lock scientific protocol before trials."
    if state.budget is None or not state.budget.authorized:
        return False, "Rule 6 violation: GPU authorization and budget required."
    return True, "Authorized to execute GPU benchmark."


def evaluate_claim(state: PilotState, candidate_ms: float) -> str:
    if state.baseline_ms is None or state.aa_noise_pct is None:
        return "REJECTED (Rule 5): missing baseline or A/A noise check."
    for gate in ("G0", "G1", "G2", "G3", "G4"):
        if not state.gates_passed.get(gate, False):
            return f"FALLBACK (Rule 7): gate {gate} failed."
    speedup_pct = ((state.baseline_ms - candidate_ms) / state.baseline_ms) * 100.0
    if speedup_pct <= state.aa_noise_pct:
        return f"INCONCLUSIVE (Rule 5): gain {speedup_pct:.2f}% <= noise floor {state.aa_noise_pct:.2f}%."
    if not state.receipt_id:
        return "PENDING (Rule 8): emit immutable receipt via compare_and_report."
    return f"ACCEPTED: {speedup_pct:.2f}% speedup verified (receipt={state.receipt_id})."


if __name__ == "__main__":
    s = PilotState(
        hardware_probed=True,
        project_inspected=True,
        protocol_locked=True,
        budget=TrialBudget(authorized=True, max_gpu_minutes=15.0, max_cost_usd=2.0),
        baseline_ms=120.0,
        aa_noise_pct=1.5,
        gates_passed={g: True for g in ("G0", "G1", "G2", "G3", "G4")},
        receipt_id="rcpt-demo-001",
    )
    ok, msg = can_run_gpu_trial(s)
    assert ok, msg
    print(evaluate_claim(s, candidate_ms=88.0))
