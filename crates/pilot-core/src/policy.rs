//! Policy enforcement, path protection, ROI modeling, and secret redaction.

use crate::config::PolicyConfig;
use crate::types::{BenchmarkPlan, EnvironmentKind, RoiEstimate};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Outcome of a policy authorization or path writability check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PolicyDecision {
    /// True if the requested action is authorized.
    pub allowed: bool,
    /// Human-readable reasons explaining denial or authorization.
    pub reasons: Vec<String>,
}

impl PolicyDecision {
    /// Creates an allowed decision.
    pub fn allow(reason: impl Into<String>) -> Self {
        Self {
            allowed: true,
            reasons: vec![reason.into()],
        }
    }

    /// Creates a denied decision.
    pub fn deny(reasons: Vec<String>) -> Self {
        Self {
            allowed: false,
            reasons,
        }
    }

    /// Returns true if allowed.
    pub fn is_allowed(&self) -> bool {
        self.allowed
    }
}

/// Stateless policy enforcement engine for ComputePilot V2.
#[derive(Debug, Default, Clone, Copy)]
pub struct PolicyEngine;

impl PolicyEngine {
    /// Strictly checks whether GPU execution is authorized for `plan` under `policy`.
    ///
    /// Denies GPU execution unless:
    /// - `plan.gpu_authorized == true`
    /// - `policy` is not CPU-only (`allow_gpu_execution == true`, `force_device != "cpu"`, `name != "cpu-only"`)
    /// - `plan.budget.max_duration_sec` is finite and `> 0.0` (and within policy cap)
    /// - `plan.budget.max_cost_usd` is finite and `>= 0.0` (and within policy cap)
    /// - remote execution (e.g. `Modal`) is permitted if targeted
    pub fn check_gpu_authorization(plan: &BenchmarkPlan, policy: &PolicyConfig) -> PolicyDecision {
        let mut denials = Vec::new();

        if policy.name.eq_ignore_ascii_case("cpu-only")
            || !policy.allow_gpu_execution
            || policy.force_device.eq_ignore_ascii_case("cpu")
        {
            denials.push(format!(
                "Policy '{}' forbids GPU execution (cpu-only mode enforced)",
                policy.name
            ));
        }

        if !plan.gpu_authorized {
            denials.push(
                "Plan `gpu_authorized` is false (default-deny GPU execution policy)".to_string(),
            );
        }

        if !plan.budget.max_duration_sec.is_finite() || plan.budget.max_duration_sec <= 0.0 {
            denials.push("Budget `max_duration_sec` must be finite and > 0".to_string());
        } else if plan.budget.max_duration_sec > policy.max_duration_sec {
            denials.push(format!(
                "Plan duration cap ({:.1}s) exceeds policy limit ({:.1}s)",
                plan.budget.max_duration_sec, policy.max_duration_sec
            ));
        }

        if !plan.budget.max_cost_usd.is_finite() || plan.budget.max_cost_usd < 0.0 {
            denials.push("Budget `max_cost_usd` must be finite and >= 0".to_string());
        } else if plan.budget.max_cost_usd > policy.max_cost_usd {
            denials.push(format!(
                "Plan cost cap (${:.2}) exceeds policy limit (${:.2})",
                plan.budget.max_cost_usd, policy.max_cost_usd
            ));
        }

        if plan.environment == EnvironmentKind::Modal && !policy.allow_remote_execution {
            denials.push(
                "Remote GPU execution (modal) is disabled by policy (`allow_remote_execution = false`)"
                    .to_string(),
            );
        }

        if denials.is_empty() {
            PolicyDecision::allow(format!(
                "GPU execution authorized for plan '{}' within budget ({:.0}s, ${:.2})",
                plan.plan_id, plan.budget.max_duration_sec, plan.budget.max_cost_usd
            ))
        } else {
            PolicyDecision::deny(denials)
        }
    }

    /// Checks whether `path` is writable under `policy` read-only protection rules.
    ///
    /// Resolves symlinks and `..` traversal via the nearest existing ancestor and
    /// always denies writes targeting `Track_A` or configured `protected_paths`.
    pub fn check_path_writable(path: &Path, policy: &PolicyConfig) -> PolicyDecision {
        let raw_norm = normalize_path(&lexical_clean(path));
        let resolved_norm = normalize_path(&resolve_path_with_ancestor(path, 0));
        let candidates = if raw_norm == resolved_norm {
            vec![resolved_norm]
        } else {
            vec![raw_norm, resolved_norm]
        };
        let mut denials = Vec::new();

        // Hard safety guard: never allow mutations under Track_A.
        if candidates.iter().any(|cand| {
            cand.split('/')
                .any(|seg| seg.eq_ignore_ascii_case("track_a"))
                || cand.contains("/mnt/f/skill_work/code/track_a")
        }) {
            denials.push(format!(
                "Path '{}' falls under hard-protected Track_A directory",
                path.display()
            ));
        }

        if policy.enforce_protected_paths {
            for pattern in &policy.protected_paths {
                let norm_pat = pattern.replace('\\', "/").to_ascii_lowercase();
                if candidates
                    .iter()
                    .any(|cand| path_matches_glob(cand, &norm_pat))
                {
                    denials.push(format!(
                        "Path '{}' matches protected pattern '{}'",
                        path.display(),
                        pattern
                    ));
                }
            }
        }

        if denials.is_empty() {
            PolicyDecision::allow(format!("Path '{}' is writable", path.display()))
        } else {
            PolicyDecision::deny(denials)
        }
    }

    /// Evaluates whether running a benchmark trial has positive return on investment.
    pub fn calculate_roi(
        planned_training_hours: f64,
        trial_budget_hours: f64,
        expected_throughput_gain_pct: f64,
    ) -> RoiEstimate {
        let planned = planned_training_hours.max(0.0);
        let trial = trial_budget_hours.max(0.0);
        let multiplier = 1.0 + (expected_throughput_gain_pct / 100.0);

        let optimized_training_hours = if planned <= 0.0 {
            0.0
        } else if multiplier <= 0.0 {
            planned
        } else {
            planned / multiplier
        };

        let gross_hours_saved = planned - optimized_training_hours;
        let net_hours_saved = gross_hours_saved - trial;

        let break_even_speedup_pct = if trial <= 0.0 {
            0.0
        } else if planned <= trial {
            // Even infinite speedup cannot save more hours than planned_training_hours.
            1_000_000.0
        } else {
            (trial / (planned - trial)) * 100.0
        };

        let worthwhile = net_hours_saved > 0.0 && expected_throughput_gain_pct > 0.0;
        let rationale = if planned <= trial {
            format!(
                "Trial budget ({trial:.2}h) equals or exceeds planned training ({planned:.2}h); benchmarking is not cost-effective."
            )
        } else if worthwhile {
            format!(
                "Expected {expected_throughput_gain_pct:.1}% speedup saves {gross_hours_saved:.2}h gross ({net_hours_saved:.2}h net after {trial:.2}h trial; break-even is {break_even_speedup_pct:.1}%)."
            )
        } else {
            format!(
                "Expected {expected_throughput_gain_pct:.1}% speedup does not exceed break-even threshold ({break_even_speedup_pct:.1}%) for {planned:.2}h training and {trial:.2}h trial."
            )
        };

        RoiEstimate {
            planned_training_hours: planned,
            trial_budget_hours: trial,
            expected_throughput_gain_pct,
            optimized_training_hours,
            gross_hours_saved,
            net_hours_saved,
            break_even_speedup_pct,
            worthwhile,
            rationale,
        }
    }

    /// Strips API keys, tokens (`sk-...`, `hf_...`, `ghp_...`, `MODAL_TOKEN`, `AWS_SECRET`, Bearer tokens)
    /// and credential assignments from `text`.
    pub fn redact_secrets(text: &str) -> String {
        redact_with_replacement(text, "[REDACTED]")
    }

    /// Redacts secrets using the configured replacement string when redaction is enabled.
    pub fn redact_secrets_with_policy(text: &str, policy: &PolicyConfig) -> String {
        if !policy.redact_secrets_in_logs && !policy.redact_secrets_in_evidence {
            return text.to_string();
        }
        redact_with_replacement(text, &policy.redaction_replacement)
    }
}

fn redact_with_replacement(text: &str, replacement: &str) -> String {
    // Pass 1: redact key=value / key: value assignments for sensitive env/header names.
    let mut pass1 = redact_key_value_assignments(text, replacement);

    // Pass 2: redact Bearer tokens (case-insensitive).
    pass1 = redact_bearer_tokens(&pass1, replacement);

    // Pass 3: redact well-known token prefixes.
    let prefixes = [
        ("sk-ant-", 10usize),
        ("sk-", 10usize),
        ("hf_", 10usize),
        ("ghp_", 12usize),
        ("github_pat_", 12usize),
        ("AKIA", 12usize),
        ("ak-", 10usize),
    ];
    for (prefix, min_suffix_len) in prefixes {
        pass1 = redact_prefixed_tokens(&pass1, prefix, min_suffix_len, replacement);
    }

    pass1
}

fn redact_key_value_assignments(text: &str, replacement: &str) -> String {
    let sensitive_keys = [
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "MODAL_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET",
        "AWS_SESSION_TOKEN",
        "HF_TOKEN",
        "HUGGINGFACE_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GITHUB_TOKEN",
        "AUTH_HEADER",
        "API_KEY",
        "API-KEY",
        "SECRET_KEY",
        "PASSWORD",
        "PASSWD",
        "SECRET",
        "TOKEN",
    ];

    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let lower = text.to_ascii_lowercase();
    let mut i = 0;

    while i < bytes.len() {
        let mut matched_end: Option<usize> = None;

        // Only start matching key at a word/identifier boundary.
        let at_boundary = i == 0 || !is_ident_char(bytes[i - 1]);
        if at_boundary {
            for key in sensitive_keys {
                let key_lower = key.to_ascii_lowercase();
                if lower[i..].starts_with(&key_lower) {
                    let after_key = i + key_lower.len();
                    // Ensure key ends at delimiter / whitespace, not middle of a word
                    let mut j = after_key;
                    while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                        j += 1;
                    }
                    if j < bytes.len() && (bytes[j] == b'=' || bytes[j] == b':') {
                        j += 1;
                        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                            j += 1;
                        }
                        if j < bytes.len() {
                            let val_end = if bytes[j] == b'"' || bytes[j] == b'\'' {
                                let quote = bytes[j];
                                let mut k = j + 1;
                                while k < bytes.len() && bytes[k] != quote && bytes[k] != b'\n' {
                                    k += 1;
                                }
                                if k < bytes.len() && bytes[k] == quote {
                                    k + 1
                                } else {
                                    k
                                }
                            } else {
                                let mut k = j;
                                while k < bytes.len()
                                    && !bytes[k].is_ascii_whitespace()
                                    && bytes[k] != b','
                                    && bytes[k] != b';'
                                {
                                    k += 1;
                                }
                                k
                            };

                            if val_end > j {
                                out.push_str(&text[i..j]);
                                out.push_str(replacement);
                                matched_end = Some(val_end);
                                break;
                            }
                        }
                    }
                }
            }
        }

        if let Some(end) = matched_end {
            i = end;
        } else {
            let ch = text[i..].chars().next().expect("valid utf-8 boundary");
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    out
}

fn redact_bearer_tokens(text: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let lower = text.to_ascii_lowercase();
    let mut i = 0;

    while i < bytes.len() {
        let at_boundary = i == 0 || !is_ident_char(bytes[i - 1]);
        if at_boundary && lower[i..].starts_with("bearer ") {
            let mut j = i + "bearer ".len();
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                j += 1;
            }
            let mut k = j;
            while k < bytes.len() && is_token_char(bytes[k]) {
                k += 1;
            }
            if k > j {
                out.push_str(&text[i..j]);
                out.push_str(replacement);
                i = k;
                continue;
            }
        }
        let ch = text[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn redact_prefixed_tokens(
    text: &str,
    prefix: &str,
    min_suffix_len: usize,
    replacement: &str,
) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let at_boundary = i == 0 || !is_ident_char(bytes[i - 1]);
        if at_boundary && text[i..].starts_with(prefix) {
            let start_suffix = i + prefix.len();
            let mut k = start_suffix;
            while k < bytes.len() && is_token_char(bytes[k]) {
                k += 1;
            }
            if k - start_suffix >= min_suffix_len {
                out.push_str(replacement);
                i = k;
                continue;
            }
        }
        let ch = text[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/' | b'+' | b'=')
}

fn lexical_clean(path: &Path) -> std::path::PathBuf {
    use std::path::Component;
    let mut out = std::path::PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !path.is_absolute() {
                    out.push(Component::ParentDir);
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        std::path::PathBuf::from(".")
    } else {
        out
    }
}

fn resolve_path_with_ancestor(path: &Path, depth: u8) -> std::path::PathBuf {
    use std::path::Component;

    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };

    if depth >= 16 {
        return lexical_clean(&abs);
    }

    let mut cur = std::path::PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::Prefix(prefix) => cur.push(prefix.as_os_str()),
            Component::RootDir => cur.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                // Canonicalize existing prefix (or resolve symlink) BEFORE collapsing `..`
                // so a symlink pointing into a protected directory cannot be escaped via `link/..`.
                if cur.exists() {
                    if let Ok(canon) = std::fs::canonicalize(&cur) {
                        cur = canon;
                    }
                } else if cur
                    .symlink_metadata()
                    .is_ok_and(|m| m.file_type().is_symlink())
                    && let Ok(target) = std::fs::read_link(&cur)
                {
                    let joined = if target.is_absolute() {
                        target
                    } else if let Some(parent) = cur.parent() {
                        parent.join(target)
                    } else {
                        target
                    };
                    cur = resolve_path_with_ancestor(&joined, depth + 1);
                }

                if matches!(cur.components().next_back(), Some(Component::Normal(_))) {
                    cur.pop();
                } else if !abs.is_absolute() {
                    cur.push(Component::ParentDir);
                }
            }
            Component::Normal(seg) => {
                cur.push(seg);
                if let Ok(meta) = std::fs::symlink_metadata(&cur)
                    && meta.file_type().is_symlink()
                {
                    if let Ok(canon) = std::fs::canonicalize(&cur) {
                        cur = canon;
                    } else if let Ok(target) = std::fs::read_link(&cur) {
                        let joined = if target.is_absolute() {
                            target
                        } else if let Some(parent) = cur.parent() {
                            parent.join(target)
                        } else {
                            target
                        };
                        cur = resolve_path_with_ancestor(&joined, depth + 1);
                    }
                }
            }
        }
    }

    if cur.exists()
        && let Ok(canon) = std::fs::canonicalize(&cur)
    {
        return canon;
    }
    if cur
        .symlink_metadata()
        .is_ok_and(|m| m.file_type().is_symlink())
        && let Ok(target) = std::fs::read_link(&cur)
    {
        let joined = if target.is_absolute() {
            target
        } else if let Some(parent) = cur.parent() {
            parent.join(target)
        } else {
            target
        };
        return resolve_path_with_ancestor(&joined, depth + 1);
    }

    if cur.as_os_str().is_empty() {
        std::path::PathBuf::from(".")
    } else {
        cur
    }
}

fn normalize_path(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_ascii_lowercase()
}

fn path_matches_glob(norm_path: &str, pattern: &str) -> bool {
    // Check extension glob like `*.pt` against filename or full path.
    if let Some(ext_pat) = pattern.strip_prefix('*')
        && !ext_pat.contains('/')
        && !ext_pat.contains('*')
    {
        return norm_path.ends_with(ext_pat);
    }

    // Check directory glob like `eval/**` both at root and nested inside a repo path (`/repo/eval/foo.py`).
    if let Some(dir_prefix) = pattern.strip_suffix("/**") {
        let needle = format!("/{dir_prefix}/");
        return norm_path == dir_prefix
            || norm_path.starts_with(&format!("{dir_prefix}/"))
            || norm_path.contains(&needle)
            || norm_path.ends_with(&format!("/{dir_prefix}"));
    }

    // General wildcard matching against full path and relative suffixes.
    if glob_match(pattern, norm_path) {
        return true;
    }
    let parts: Vec<&str> = norm_path.split('/').collect();
    for idx in 1..parts.len() {
        let suffix = parts[idx..].join("/");
        if glob_match(pattern, &suffix) {
            return true;
        }
    }
    false
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let mut dp = vec![vec![false; t.len() + 1]; p.len() + 1];
    dp[0][0] = true;

    for i in 1..=p.len() {
        if p[i - 1] == '*' {
            dp[i][0] = dp[i - 1][0];
        }
    }

    for i in 1..=p.len() {
        for j in 1..=t.len() {
            if p[i - 1] == '*' {
                dp[i][j] = dp[i - 1][j] || dp[i][j - 1];
            } else if p[i - 1] == '?' || p[i - 1] == t[j - 1] {
                dp[i][j] = dp[i - 1][j - 1];
            }
        }
    }

    dp[p.len()][t.len()]
}
