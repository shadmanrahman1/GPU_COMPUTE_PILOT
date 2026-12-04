//! Side-by-side baseline vs. candidate run comparison and speedup statistics.

use pilot_core::{BenchmarkMetrics, PolicyConfig, RunComparison, RunStatus};

/// Computes throughput gain percentage: `((cand - base) / base) * 100.0`.
pub fn throughput_gain_pct(
    baseline: &BenchmarkMetrics,
    candidate: &BenchmarkMetrics,
) -> Option<f64> {
    if baseline.samples_per_sec > 0.0 && candidate.samples_per_sec > 0.0 {
        Some(
            ((candidate.samples_per_sec - baseline.samples_per_sec) / baseline.samples_per_sec)
                * 100.0,
        )
    } else {
        None
    }
}

/// Computes compile overhead in seconds (candidate compile time minus baseline compile time, floored at 0).
pub fn compile_overhead_sec(baseline: &BenchmarkMetrics, candidate: &BenchmarkMetrics) -> f64 {
    (candidate.compile_time_sec - baseline.compile_time_sec).max(0.0)
}

/// Compares a candidate benchmark run against a baseline run without fabricating missing fields.
///
/// - Speedup ratio: `baseline.step_latency_median_ms / candidate.step_latency_median_ms`
/// - Latency delta %: `((candidate - baseline) / baseline) * 100.0` (negative is faster)
/// - Throughput speedup & gain %
/// - VRAM delta MB: `candidate - baseline` when both are measured, else `None`
/// - Compile overhead sec recorded in notes
/// - `exceeds_noise_floor`: true only when both runs completed cleanly, speedup > 1.0,
///   and speedup % strictly exceeds the measured `aa_noise_cv_pct`
pub fn compare_runs(
    baseline: &BenchmarkMetrics,
    candidate: &BenchmarkMetrics,
    aa_noise_cv_pct: Option<f64>,
) -> RunComparison {
    let mut notes = Vec::new();
    let runs_valid =
        baseline.status == RunStatus::Completed && candidate.status == RunStatus::Completed;

    let speedup_latency_median = if runs_valid
        && baseline.step_latency_median_ms > 0.0
        && candidate.step_latency_median_ms > 0.0
    {
        Some(baseline.step_latency_median_ms / candidate.step_latency_median_ms)
    } else {
        None
    };

    let latency_delta_pct = if runs_valid && baseline.step_latency_median_ms > 0.0 {
        Some(
            ((candidate.step_latency_median_ms - baseline.step_latency_median_ms)
                / baseline.step_latency_median_ms)
                * 100.0,
        )
    } else {
        None
    };

    let speedup_throughput =
        if runs_valid && baseline.samples_per_sec > 0.0 && candidate.samples_per_sec > 0.0 {
            Some(candidate.samples_per_sec / baseline.samples_per_sec)
        } else {
            None
        };

    if runs_valid && let Some(tp_gain) = throughput_gain_pct(baseline, candidate) {
        notes.push(format!("throughput_gain_pct: {tp_gain:.2}%"));
    }

    let vram_delta_mb = match (
        baseline.peak_vram_allocated_mb,
        candidate.peak_vram_allocated_mb,
    ) {
        (Some(b), Some(c)) => Some(c - b),
        _ => None,
    };

    let compile_overhead = compile_overhead_sec(baseline, candidate);
    notes.push(format!(
        "compile_overhead_sec: {compile_overhead:.3}s (baseline={:.3}s, candidate={:.3}s)",
        baseline.compile_time_sec, candidate.compile_time_sec
    ));

    let effective_cv = aa_noise_cv_pct
        .or(candidate.aa_noise_cv_pct)
        .or(baseline.aa_noise_cv_pct);

    let runs_valid =
        baseline.status == RunStatus::Completed && candidate.status == RunStatus::Completed;

    if baseline.status == RunStatus::InvalidThermalDrift
        || candidate.status == RunStatus::InvalidThermalDrift
    {
        notes.push("thermal_drift: one or more runs marked invalid_thermal_drift".to_string());
    } else if !runs_valid {
        notes.push(format!(
            "run_status_incomplete: baseline={:?}, candidate={:?}",
            baseline.status, candidate.status
        ));
    }

    let exceeds_noise_floor = match (runs_valid, speedup_latency_median, effective_cv) {
        (true, Some(ratio), Some(cv_pct)) => {
            let gain_pct = (ratio - 1.0) * 100.0;
            gain_pct > 0.0 && gain_pct > cv_pct
        }
        (true, Some(_), None) => {
            notes.push(
                "aa_noise_cv_pct unavailable; cannot confirm speedup exceeds noise floor"
                    .to_string(),
            );
            false
        }
        _ => false,
    };

    RunComparison {
        baseline_run_id: baseline.run_id.clone(),
        candidate_run_id: candidate.run_id.clone(),
        baseline_technique: baseline.technique.clone(),
        candidate_technique: candidate.technique.clone(),
        speedup_throughput,
        speedup_latency_median,
        latency_delta_pct,
        vram_delta_mb,
        aa_noise_cv_pct: effective_cv,
        exceeds_noise_floor,
        notes,
    }
}

/// Policy-aware variant checking `speedup_pct > aa_noise_cv_pct + policy.min_speedup_over_noise_pct`.
pub fn compare_runs_with_policy(
    baseline: &BenchmarkMetrics,
    candidate: &BenchmarkMetrics,
    aa_noise_cv_pct: Option<f64>,
    policy: &PolicyConfig,
) -> RunComparison {
    let mut cmp = compare_runs(baseline, candidate, aa_noise_cv_pct);
    if cmp.exceeds_noise_floor
        && let (Some(ratio), Some(cv)) = (cmp.speedup_latency_median, cmp.aa_noise_cv_pct)
    {
        let gain_pct = (ratio - 1.0) * 100.0;
        let required = cv + policy.min_speedup_over_noise_pct;
        if gain_pct <= required {
            cmp.exceeds_noise_floor = false;
            cmp.notes.push(format!(
                "speedup {gain_pct:.2}% does not exceed noise+margin threshold ({required:.2}%)"
            ));
        }
    }
    cmp
}
