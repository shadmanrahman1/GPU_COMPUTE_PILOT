# Budget & Authorization Pre-Flight (Master Rule 6)

1. **Mandatory Fields Before `run_benchmark`**:
   - `authorized_by`: explicit user/policy approval
   - `max_cost_usd`: hard ceiling for the entire benchmark/tuning sweep
   - `max_wall_minutes`: hard per-trial and cumulative timeout
   - `gpu_sku` and `hourly_rate_usd`
2. **Zero-Spend Dry Run First**:
   - Validate syntax, shapes, DataLoader wiring, and `G0` locally/on CPU or minimal 2-step smoke check before booking expensive multi-GPU clusters.
3. **Runaway Prevention**:
   - Set watchdog timeout = `2.5x` expected trial duration; kill via `manage_run` if exceeded.
