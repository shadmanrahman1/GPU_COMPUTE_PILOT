"""Opt-in Modal cloud GPU adapter with strict dry-run, spend-authorization, and budget guards."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

MODAL_HOURLY_RATES_USD: dict[str, float] = {
    "T4": 0.59,
    "L4": 0.80,
    "A10G": 1.10,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
}


class CloudSpendNotAuthorizedError(PermissionError):
    """Raised when remote Modal execution is attempted without explicit spend authorization."""


class BudgetExceededError(ValueError):
    """Raised when estimated duration or cost exceeds configured hard caps."""


def estimate_cost_usd(gpu_type: str, duration_sec: float) -> float:
    """Estimate Modal per-second GPU cost in USD for `gpu_type` over `duration_sec`."""
    key = gpu_type.strip().upper()
    if key not in MODAL_HOURLY_RATES_USD:
        raise ValueError(
            f"Unknown Modal GPU type {gpu_type!r}. Supported: {sorted(MODAL_HOURLY_RATES_USD)}"
        )
    if duration_sec < 0:
        raise ValueError("duration_sec must be non-negative.")
    hourly = MODAL_HOURLY_RATES_USD[key]
    return round((hourly / 3600.0) * float(duration_sec), 6)


@dataclass
class ModalRunnerConfig:
    gpu_type: str = "T4"
    timeout_sec: float = 300.0
    max_cost_usd: float = 1.0
    dry_run: bool = True
    authorize_cloud_spend: bool = False
    app_name: str = "computepilot-v2-worker"


def _effective_timeout_sec(config: ModalRunnerConfig, plan_dict: dict[str, Any]) -> float:
    budget = plan_dict.get("budget") or {}
    plan_max_dur = float(budget.get("max_duration_sec", config.timeout_sec))
    if not math.isfinite(config.timeout_sec) or config.timeout_sec <= 0:
        raise BudgetExceededError("Configured Modal timeout_sec must be finite and > 0.")
    if not math.isfinite(plan_max_dur) or plan_max_dur <= 0:
        raise BudgetExceededError("Plan budget max_duration_sec must be finite and > 0.")
    return min(float(config.timeout_sec), plan_max_dur)


def render_modal_stub(config: ModalRunnerConfig, plan_dict: dict[str, Any]) -> str:
    """Render an opt-in Modal Python runner template respecting plan max_duration_sec cap."""
    eff_timeout = _effective_timeout_sec(config, plan_dict)
    est_cost = estimate_cost_usd(config.gpu_type, eff_timeout)
    plan_id = plan_dict.get("plan_id", "plan-modal")
    return f'''"""Generated opt-in Modal runner template for plan {plan_id!r}."""
import modal

app = modal.App({config.app_name!r})
image = modal.Image.debian_slim().pip_install("torch", "numpy", "pydantic", "jsonschema")

@app.function(gpu={config.gpu_type!r}, timeout={max(1, int(eff_timeout))}, image=image)
def run_plan_remote(plan: dict) -> dict:
    # Estimated worst-case spend at timeout ({eff_timeout:.1f}s): ${est_cost:.4f} USD
    import torch
    if plan.get("gpu_authorized") is not True:
        raise PermissionError("Refusing remote GPU execution: gpu_authorized must be True.")
    return {{
        "plan_id": plan.get("plan_id"),
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }}
'''


class ModalAdapter:
    """Guarded Modal execution adapter (dry_run=True and authorize_cloud_spend=False by default)."""

    def __init__(self, config: ModalRunnerConfig | None = None) -> None:
        self.config = config or ModalRunnerConfig()

    def check_budget_and_auth(
        self,
        plan_dict: dict[str, Any],
        *,
        dry_run: bool | None = None,
        authorize_cloud_spend: bool | None = None,
    ) -> dict[str, Any]:
        eff_dry_run = self.config.dry_run if dry_run is None else bool(dry_run)
        eff_auth = (
            self.config.authorize_cloud_spend
            if authorize_cloud_spend is None
            else bool(authorize_cloud_spend)
        )

        budget = plan_dict.get("budget") or {}
        plan_max_cost = float(budget.get("max_cost_usd", self.config.max_cost_usd))

        eff_timeout = _effective_timeout_sec(self.config, plan_dict)
        est_max_cost = estimate_cost_usd(self.config.gpu_type, eff_timeout)

        if not math.isfinite(plan_max_cost) or plan_max_cost < 0 or not math.isfinite(self.config.max_cost_usd):
            raise BudgetExceededError("Budget cost cap must be finite and >= 0.")
        if est_max_cost > min(self.config.max_cost_usd, plan_max_cost):
            raise BudgetExceededError(
                f"Worst-case estimated cost ${est_max_cost:.4f} exceeds cap "
                f"${min(self.config.max_cost_usd, plan_max_cost):.4f}."
            )

        if not eff_dry_run:
            if not eff_auth:
                raise CloudSpendNotAuthorizedError(
                    "Refusing remote Modal execution: authorize_cloud_spend=True is required."
                )
            if plan_dict.get("gpu_authorized") is not True:
                raise CloudSpendNotAuthorizedError(
                    "Refusing remote Modal execution: plan gpu_authorized=True is required."
                )

        return {
            "gpu_type": self.config.gpu_type,
            "timeout_sec": eff_timeout,
            "estimated_max_cost_usd": est_max_cost,
            "budget_cap_usd": min(self.config.max_cost_usd, plan_max_cost),
            "dry_run": eff_dry_run,
            "authorize_cloud_spend": eff_auth,
        }

    def submit(
        self,
        plan_dict: dict[str, Any],
        *,
        dry_run: bool | None = None,
        authorize_cloud_spend: bool | None = None,
    ) -> dict[str, Any]:
        """Validate authorization and budget; in dry_run mode returns template & cost estimate only."""
        guard = self.check_budget_and_auth(
            plan_dict,
            dry_run=dry_run,
            authorize_cloud_spend=authorize_cloud_spend,
        )
        stub = render_modal_stub(self.config, plan_dict)

        if guard["dry_run"]:
            return {
                "executed": False,
                "mode": "dry_run",
                **guard,
                "modal_template": stub,
            }

        raise CloudSpendNotAuthorizedError(
            "Live remote Modal dispatch is disabled in offline/CI worker builds; use generated template with explicit CLI invocation."
        )
