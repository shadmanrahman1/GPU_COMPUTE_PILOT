//! Markdown and JSON benchmark report rendering without fabricating missing telemetry.

use pilot_core::{
    BenchmarkMetrics, EnvironmentSnapshot, GpuTelemetry, PolicyEngine, RunComparison,
    ValidationReport,
};
use serde::Serialize;

/// Serializable combined benchmark report envelope.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BenchmarkReportPayload<'a> {
    pub baseline: &'a BenchmarkMetrics,
    pub candidate: &'a BenchmarkMetrics,
    pub comparison: &'a RunComparison,
    pub validation: Option<&'a ValidationReport>,
    pub environment: Option<&'a EnvironmentSnapshot>,
}

/// Renders a Markdown report summarizing baseline, candidate, comparison, validation, and environment.
///
/// Any unavailable telemetry (`None`) is rendered explicitly as `N/A` and never fabricated.
pub fn render_markdown_report(
    baseline: &BenchmarkMetrics,
    candidate: &BenchmarkMetrics,
    comparison: &RunComparison,
    validation: Option<&ValidationReport>,
    env: Option<&EnvironmentSnapshot>,
) -> String {
    let mut out = String::new();
    out.push_str("# ComputePilot Benchmark Report\n\n");

    out.push_str("## Environment\n");
    if let Some(e) = env {
        out.push_str(&format!("- **Environment**: `{}`\n", e.environment));
        out.push_str(&format!(
            "- **Architecture**: `{}` ({})\n",
            e.hardware_profile.architecture,
            e.hardware_profile.gpu_model.as_deref().unwrap_or("N/A")
        ));
        out.push_str(&format!(
            "- **OS / Arch**: {} ({})\n",
            e.system.os_name, e.system.arch
        ));
        out.push_str(&format!("- **CPU**: {}\n", e.system.cpu_brand));
        out.push_str(&format!(
            "- **Python / PyTorch / CUDA**: {} / {} / {}\n",
            opt_str(e.system.python_version.as_deref()),
            opt_str(e.system.pytorch_version.as_deref()),
            opt_str(e.system.cuda_version.as_deref())
        ));
        out.push_str(&format!(
            "- **Fingerprint**: `{}`\n\n",
            e.environment_fingerprint
        ));
    } else {
        out.push_str("- Environment snapshot: N/A\n\n");
    }

    out.push_str("## Run Comparison\n\n");
    out.push_str("| Metric | Baseline | Candidate | Delta / Ratio |\n");
    out.push_str("| --- | --- | --- | --- |\n");
    out.push_str(&format!(
        "| Technique | `{}` | `{}` | - |\n",
        baseline.technique, candidate.technique
    ));
    out.push_str(&format!(
        "| Status | `{:?}` | `{:?}` | - |\n",
        baseline.status, candidate.status
    ));
    out.push_str(&format!(
        "| Median Step Latency (ms) | {:.3} | {:.3} | {} ({}) |\n",
        baseline.step_latency_median_ms,
        candidate.step_latency_median_ms,
        opt_f64_suffix(comparison.speedup_latency_median, "x", 3),
        opt_signed_pct(comparison.latency_delta_pct)
    ));
    out.push_str(&format!(
        "| P95 Step Latency (ms) | {:.3} | {:.3} | - |\n",
        baseline.step_latency_p95_ms, candidate.step_latency_p95_ms
    ));
    let tp_gain = comparison.speedup_throughput.map(|r| (r - 1.0) * 100.0);
    out.push_str(&format!(
        "| Throughput (samples/s) | {:.2} | {:.2} | {} ({}) |\n",
        baseline.samples_per_sec,
        candidate.samples_per_sec,
        opt_f64_suffix(comparison.speedup_throughput, "x", 3),
        opt_signed_pct(tp_gain)
    ));
    out.push_str(&format!(
        "| Compile Overhead (s) | {:.3} | {:.3} | {:.3}s |\n",
        baseline.compile_time_sec,
        candidate.compile_time_sec,
        (candidate.compile_time_sec - baseline.compile_time_sec).max(0.0)
    ));
    out.push_str(&format!(
        "| Peak VRAM Allocated (MB) | {} | {} | {} |\n",
        opt_f64_suffix(baseline.peak_vram_allocated_mb, " MB", 2),
        opt_f64_suffix(candidate.peak_vram_allocated_mb, " MB", 2),
        opt_f64_suffix(comparison.vram_delta_mb, " MB", 2)
    ));
    out.push_str(&format!(
        "| Peak VRAM Reserved (MB) | {} | {} | - |\n",
        opt_f64_suffix(baseline.peak_vram_reserved_mb, " MB", 2),
        opt_f64_suffix(candidate.peak_vram_reserved_mb, " MB", 2)
    ));
    out.push_str(&format!(
        "| A/A Noise CV (%) | {} | {} | Exceeds noise floor: **{}** |\n\n",
        opt_f64_suffix(comparison.aa_noise_cv_pct, "%", 3),
        opt_f64_suffix(candidate.aa_noise_cv_pct, "%", 3),
        comparison.exceeds_noise_floor
    ));

    out.push_str("## GPU Telemetry\n\n");
    out.push_str("| Metric | Baseline | Candidate |\n");
    out.push_str("| --- | --- | --- |\n");
    append_telemetry_rows(&mut out, &baseline.gpu_telemetry, &candidate.gpu_telemetry);
    out.push('\n');

    out.push_str("## Validation (G0..G5)\n\n");
    if let Some(val) = validation {
        out.push_str(&format!(
            "- **Overall Verdict**: `{:?}`\n",
            val.overall_status
        ));
        out.push_str(&format!(
            "- **Measured Speedup**: {}\n\n",
            opt_f64_suffix(val.measured_speedup, "x", 3)
        ));
        out.push_str("| Gate | Status | Message |\n");
        out.push_str("| --- | --- | --- |\n");
        for g in &val.gates {
            out.push_str(&format!(
                "| {} | `{:?}` | {} |\n",
                g.gate,
                g.status,
                PolicyEngine::redact_secrets(&g.message)
            ));
        }
        out.push('\n');
    } else {
        out.push_str("- Validation: N/A\n\n");
    }

    if !comparison.notes.is_empty() {
        out.push_str("## Notes\n");
        for note in &comparison.notes {
            out.push_str(&format!("- {}\n", PolicyEngine::redact_secrets(note)));
        }
    }

    out
}

/// Serializes the combined benchmark report to pretty JSON, preserving `null` for missing telemetry.
pub fn render_json_report(
    baseline: &BenchmarkMetrics,
    candidate: &BenchmarkMetrics,
    comparison: &RunComparison,
    validation: Option<&ValidationReport>,
    env: Option<&EnvironmentSnapshot>,
) -> Result<String, serde_json::Error> {
    let payload = BenchmarkReportPayload {
        baseline,
        candidate,
        comparison,
        validation,
        environment: env,
    };
    serde_json::to_string_pretty(&payload)
}

fn append_telemetry_rows(out: &mut String, b: &GpuTelemetry, c: &GpuTelemetry) {
    out.push_str(&format!(
        "| Utilization (%) | {} | {} |\n",
        opt_f64_suffix(b.utilization_pct, "%", 1),
        opt_f64_suffix(c.utilization_pct, "%", 1)
    ));
    out.push_str(&format!(
        "| Temperature (C) | {} | {} |\n",
        opt_f64_suffix(b.temperature_c, " C", 1),
        opt_f64_suffix(c.temperature_c, " C", 1)
    ));
    out.push_str(&format!(
        "| Power (W) | {} | {} |\n",
        opt_f64_suffix(b.power_w, " W", 1),
        opt_f64_suffix(c.power_w, " W", 1)
    ));
    out.push_str(&format!(
        "| SM Clock Start (MHz) | {} | {} |\n",
        opt_f64_suffix(b.clock_sm_mhz_start, " MHz", 0),
        opt_f64_suffix(c.clock_sm_mhz_start, " MHz", 0)
    ));
    out.push_str(&format!(
        "| SM Clock End (MHz) | {} | {} |\n",
        opt_f64_suffix(b.clock_sm_mhz_end, " MHz", 0),
        opt_f64_suffix(c.clock_sm_mhz_end, " MHz", 0)
    ));
}

fn opt_str(v: Option<&str>) -> &str {
    v.unwrap_or("N/A")
}

fn opt_f64_suffix(v: Option<f64>, suffix: &str, precision: usize) -> String {
    match v {
        Some(val) if val.is_finite() => format!("{val:.precision$}{suffix}"),
        _ => "N/A".to_string(),
    }
}

fn opt_signed_pct(v: Option<f64>) -> String {
    match v {
        Some(val) if val.is_finite() => format!("{val:+.2}%"),
        _ => "N/A".to_string(),
    }
}
