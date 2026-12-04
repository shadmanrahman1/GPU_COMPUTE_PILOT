---
name: cloud-cost-optimization
description: Enforce Master Rule 6 GPU authorization and budget caps, select cost-optimal GPU SKUs, calculate cost-per-1k-steps, and protect preemptible/spot runs with checkpoint hygiene.
---

# Cloud Cost Optimization

Enforces **Master Rule 6**: verify authorization, spend cap, and wall-clock limits before launching any GPU trial, and optimize `$/solution` rather than raw FLOPS alone.

## When to Load

- Before running any cloud or paid GPU benchmark/training job (`plan_benchmark`).
- When selecting between GPU SKUs (e.g., T4 vs L4 vs A10G vs A100 vs H100) or spot/preemptible instances.

## Concrete Checklist

1. **Pre-Flight Authorization (Rule 6 Hard Gate)**:
   - Confirm explicit user/policy authorization for GPU usage.
   - Set hard `max_cost_usd`, `max_gpu_minutes`, and idle-timeout kill switches in `plan_benchmark`.
2. **Optimize Cost per Unit Work (`$/1k steps` or `$/epoch`)**:
   - Compute `(hourly_rate_usd / 3600) * step_time_s * 1000`.
   - Prefer higher throughput-per-dollar SKUs (e.g., L4/A10G over V100/A100 when memory fits and scaling is linear).
3. **Avoid Multi-GPU Waste**: Do not scale from 1 GPU to 4/8 GPUs unless single-GPU is already profiled (`gpu-profiling`) and scaling efficiency >= 80%.
4. **Spot / Preemptible Protection**: Require periodic checkpointing + atomic checkpoint writes + resume verification before running on preemptible nodes.
5. **Tear Down Idle Resources**: Ensure `manage_run` terminates failed, hung, or completed temporary instances immediately.

## MCP Tool Mapping

- `plan_benchmark`: Enforce budget cap, timeout, and SKU selection before execution.
- `manage_run`: Monitor spend/time limits and abort runaway or stalled trials.
- `compare_and_report`: Report both wall-clock speedup and `$/1k steps` delta in the receipt.

## Failure & Fallback Rules

- **Missing authorization or budget cap**: Hard stop before `run_benchmark` (Rule 6).
- **Projected trial cost exceeds cap**: Shrink benchmark step count (while keeping warmup + A/A minimum) or downgrade SKU after re-checking `hardware-detection`.
- **Multi-GPU communication overhead lowers perf/$**: Fall back to 1 GPU with optimal batch/AMP/compile.

## References & Examples

- `references/budget-and-authorization.md`
- `references/cost-per-step-model.md`
- `examples/cost_budget_guard.py`
