---
name: benchmark-evidence
description: Enforce Master Rules 5 and 8 by running controlled baseline and A/A noise-floor checks, separating warmup from steady state, validating statistical significance, and emitting an immutable measurement receipt.
---

# Benchmark Evidence & Receipts

Enforces **Master Rule 5** (measured baseline + A/A noise check) and **Master Rule 8** (immutable measurement receipt).

## When to Load

- Planning any performance comparison (`plan_benchmark`).
- Evaluating candidate speedups or writing final benchmark conclusions (`compare_and_report`).

## Concrete Checklist

1. **Lock Experimental Protocol (Rule 3)**: Record exact git commit/dirty state, hardware fingerprint, software versions, batch size, sequence/volume shape, and seed before running.
2. **Separate Warmup from Measured Window**: Discard initial compilation, allocator warmup, and cuDNN benchmark steps; log warmup duration separately.
3. **Run Baseline & A/A Repeatability Check (Rule 5)**:
   - Run Baseline Run A1 and identical Baseline Run A2 (same config, separate trial).
   - Compute A/A relative difference (`|median(A2) - median(A1)| / median(A1)`) and IQR/CV noise floor.
   - Do not claim any speedup smaller than `max(2%, 2 * aa_noise_floor)`.
4. **Verify Environmental Stability**: Check GPU clock/thermal throttling and host load; discard runs hit by external contention.
5. **Emit Immutable Measurement Receipt (Rule 8)**: Call `compare_and_report` to generate a SHA-256 hashed receipt containing baseline, A/A variance, candidate timings, G0-G4 statuses, and verdict.

## MCP Tool Mapping

- `plan_benchmark`: Define baseline, A/A check, warmup/active steps, and protocol lock hash.
- `run_benchmark`: Execute isolated A1, A2, and candidate trials.
- `validate_candidate`: Supply G0-G4 statuses to pair with timing data.
- `compare_and_report`: Compute statistics and write the immutable receipt.

## Failure & Fallback Rules

- **A/A noise floor > 5%**: Do not trust candidate deltas yet; investigate thermal throttling, shared host contention, background jobs, or insufficient warmup (`gpu-profiling`).
- **Candidate gain <= noise floor**: Report verdict as `INCONCLUSIVE / NO SIGNIFICANT GAIN` and retain baseline unless memory/cost improved cleanly.
- **Missing receipt**: Task cannot be marked complete until `compare_and_report` emits the receipt.

## References & Examples

- `references/aa-noise-and-statistics.md`
- `references/measurement-receipts.md`
- `examples/aa_noise_receipt.py`
