# ComputePilot V2 — 8-Step Benchmark Protocol

Every ComputePilot V2 speedup claim must follow this 8-step empirical protocol enforced by `pilot-benchmark`, `pilot-runner`, and `pilot-validation`. Unmeasured guesses, unseeded comparisons, or single-run timings are rejected.

---

## Overview of the 8 Steps

1. **Freeze** (`detect_environment` + `inspect_project` + `plan_benchmark`)
2. **Baseline A** (`role = "baseline"`)
3. **A/A Noise Floor** (`role = "aa_noise"`)
4. **Candidate B & Interleaved `A -> B -> A -> B` Execution** (`role = "candidate"`)
5. **Thermal & Clock Drift Invalidation** (`invalid_thermal_drift`)
6. **Correctness & Scientific Validation** (`G0–G4` via `validate_candidate`)
7. **End-to-End Comparison & Separated `torch.compile` Time** (`G5`)
8. **Immutable Evidence & ROI Evaluation** (`compare_and_report` -> `evidence.schema.json`)

---

## Step-by-Step Specification

### Step 1: Freeze & Pre-Flight Authorization
- Probe hardware and execution environment (`detect_environment`): GPU device name, SM compute capability, VRAM, driver/CUDA/PyTorch versions, and environment profile (`local`, `wsl`, `colab`, `kaggle`, `modal`).
- Inspect project read-only (`inspect_project`) and freeze:
  - `source_commit` (git commit SHA; `policies/research-strict.toml` sets `require_clean_git_tree = true`).
  - `environment_fingerprint` (driver, CUDA, PyTorch, OS).
  - `workload` contract (`seed`, `batch_size`, `warmup_steps`, `steps`, `preserve_training_protocol`, `protected_paths`).
- Verify policy authorization (`gpu_authorized = true`, default-deny is `false`) and budget caps (`max_duration_sec`, `max_cost_usd`).

### Step 2: Baseline A
- Execute the unmodified baseline configuration (e.g., `eager_fp32`) using the frozen workload spec.
- Run at least `warmup_steps` (recommended >= 5 steady steps) before recording timed steps (`steps`, recommended >= 20 steps or enough iterations so total measured time avoids timer jitter).
- Use explicit CUDA synchronization (`torch.cuda.synchronize()`) around timed boundaries on GPU runs.
- Record `step_latency_median_ms`, `step_latency_p95_ms`, `samples_per_sec`, `wall_clock_sec`, `compile_time_sec`, `peak_vram_allocated_mb`, `peak_vram_reserved_mb`, and `gpu_telemetry`.

### Step 3: A/A Noise Floor Measurement
- Re-run the exact same baseline configuration (`aa_noise_repeats`: default `2` in `policies/default.toml`, `3` in `policies/research-strict.toml`) with zero code or hyperparameter changes.
- Compute:
  - Pairwise median drift:
    $$\text{aa\_noise\_pct} = \frac{|\text{median}(A_2) - \text{median}(A_1)|}{\text{median}(A_1)} \times 100$$
  - Coefficient of variation across A/A repeats: `aa_noise_cv_pct` (%).
  - Minimum Detectable Effect (MDE):
    $$\text{MDE} = \max\big(\text{min\_speedup\_pct},\; k \times \text{aa\_noise\_pct}\big)$$
    where policy defaults use `min_speedup_pct = 5.0%`, `k = 2.0`, `max_aa_noise_cv_pct = 5.0%` (`default.toml`), or `min_speedup_pct = 8.0%`, `k = 3.0`, `max_aa_noise_cv_pct = 3.0%` (`research-strict.toml`).
- If `aa_noise_cv_pct` exceeds `max_aa_noise_cv_pct`, the environment is too noisy to substantiate small speedups.

### Step 4: Candidate B & Interleaved `A -> B -> A -> B` Schedule
- When `interleaved = true` (required by `default.toml` and `research-strict.toml`), execute baseline and candidate trials in alternating order:
  $$A_1 \rightarrow B_1 \rightarrow A_2 \rightarrow B_2 \; (\rightarrow A_3 \rightarrow B_3 \dots)$$
- Interleaving cancels monotonic thermal warming, host background drift, and shared cloud throttling across A and B.
- Report aggregated median and p95 step latencies across interleaved windows rather than cherry-picking the fastest single trial.

### Step 5: Thermal & Clock Drift Invalidation (`invalid_thermal_drift`)
- Capture NVML `gpu_telemetry` for every GPU run (`schemas/benchmark.schema.json`):
  - `utilization_pct`
  - `temperature_c`
  - `power_w`
  - `clock_sm_mhz_start`
  - `clock_sm_mhz_end`
- Compute SM clock drop:
  $$\text{clock\_drop\_pct} = \frac{\text{clock\_sm\_mhz\_start} - \text{clock\_sm\_mhz\_end}}{\text{clock\_sm\_mhz\_start}} \times 100$$
- Under `invalidate_on_thermal_drift = true`:
  - Trigger invalidation if `clock_drop_pct > max_sm_clock_drop_pct` (`10.0%` in `default.toml`, `5.0%` in `research-strict.toml`) OR `temperature_c > max_temperature_c` (`85.0°C` in `default.toml`, `82.0°C` in `research-strict.toml`).
  - Set run `status = "invalid_thermal_drift"` and exclude the run from speedup claims (`measured_speedup = null`).

### Step 6: Correctness & Scientific Validation (`G0–G4`)
- Run `validate_candidate` before accepting any benchmark speedup (`require_quality_gates = true`).
- If any gate G0–G4 fails, trigger immediate fallback/revert via `manage_run` (Master Rule 7). See `docs/numerical-safety.md`.

### Step 7: End-to-End Comparison & Separated `torch.compile` Compile-Time
- Separate **one-time compilation / graph-capture overhead** (`compile_time_sec`) from **steady-state step time** (`step_latency_median_ms`):
  - Steady-state speedup:
    $$S_{\text{steady}} = \frac{T_{\text{step, baseline}}}{T_{\text{step, candidate}}}$$
  - End-to-end wall-clock comparison over $N$ training steps:
    $$T_{\text{total, candidate}}(N) = \text{compile\_time\_sec} + N \cdot T_{\text{step, candidate}}$$
  - Break-even step count to amortize `torch.compile` overhead:
    $$N_{\text{break-even}} = \frac{\text{compile\_time\_sec}}{T_{\text{step, baseline}} - T_{\text{step, candidate}}}$$
- Confirm G5: `speedup_pct` exceeds both `min_speedup_pct` and `k * aa_noise_pct`, and `compile_time_sec` amortizes well within `planned_training_hours`.

### Step 8: Immutable Evidence & ROI Formula
- Seal the comparison into an immutable `evidence.schema.json` record with a deterministic `content_sha256` digest and persist it to the SQLite+FTS5 store (`pilot-knowledge`).
- Compute full-scale training **ROI** using `budget.planned_training_hours` and actual/projected hourly compute cost $C_{\text{hr}}$:
  - **Projected Training Hours Saved:**
    $$\Delta H_{\text{saved}} = H_{\text{planned}} \cdot \left(1 - \frac{1}{S_{\text{steady}}}\right) - \frac{T_{\text{compile}}}{3600}$$
  - **Gross Dollar Savings ($):**
    $$\text{Savings}_{\$} = \Delta H_{\text{saved}} \cdot C_{\text{hr}}$$
  - **Net Optimization ROI:**
    $$\text{ROI} = \frac{\text{Savings}_{\$} - \text{Cost}_{\text{benchmark}}}{\text{Cost}_{\text{benchmark}}}$$
  where $\text{Cost}_{\text{benchmark}}$ is the actual GPU/wall-clock cost spent benchmarking and validating the candidate (bounded by `budget.max_cost_usd`). On free local/Colab/Kaggle targets ($C_{\text{hr}} = 0$), ROI is reported in **wall-clock hours saved** ($\Delta H_{\text{saved}}$ vs benchmark wall-clock time).
