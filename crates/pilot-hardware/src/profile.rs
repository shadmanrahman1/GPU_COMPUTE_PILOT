//! Hardware profile resolution for NVIDIA GPUs and CPU fallback.

use pilot_core::{
    GpuInfo, HardwareCapabilities, HardwareProfile, default_hardware_profiles, derive_capabilities,
    load_hardware_profiles,
};
use std::path::Path;

/// Infers GPU architecture family (`"turing"`, `"ampere"`, `"ada"`, `"hopper"`, `"cpu"`, or `"unknown"`)
/// from compute capability (preferred) or GPU device name.
pub fn infer_architecture(gpu_name: &str, compute_cap: Option<&str>) -> String {
    if let Some(cc) = compute_cap
        && let Some((major, minor)) = parse_cc(cc)
    {
        return match (major, minor) {
            (0, 0) => "cpu".to_string(),
            (7, 5) => "turing".to_string(),
            (8, 0..=7) => "ampere".to_string(),
            (8, 9) => "ada".to_string(),
            (9, _) => "hopper".to_string(),
            (m, _) if m >= 10 => "blackwell".to_string(),
            _ => "unknown".to_string(),
        };
    }

    let upper = gpu_name.trim().to_ascii_uppercase();
    if upper.is_empty() || upper == "CPU" || upper.contains("CPU FALLBACK") {
        return "cpu".to_string();
    }
    if upper.contains("H100") || upper.contains("H200") || upper.contains("HOPPER") {
        return "hopper".to_string();
    }
    if upper.contains("L40")
        || upper == "L4"
        || upper.contains(" L4")
        || upper.contains("RTX 40")
        || upper.contains("ADA")
    {
        return "ada".to_string();
    }
    if upper.contains("A100")
        || upper.contains("A40")
        || upper.contains("A10")
        || upper.contains("RTX 30")
        || upper.contains("AMPERE")
    {
        return "ampere".to_string();
    }
    if upper.contains("T4")
        || upper.contains("RTX 20")
        || upper.contains("QUADRO RTX")
        || upper.contains("TURING")
    {
        return "turing".to_string();
    }

    "unknown".to_string()
}

/// Resolves a target GPU name/architecture and/or runtime [`GpuInfo`] to a [`HardwareProfile`].
///
/// Loads `profiles/hardware/*.toml` from `profiles_dir` (or `<profiles_dir>/hardware`) if present,
/// falling back to built-in defaults. Runtime-detected compute capability and VRAM ALWAYS take
/// precedence over static profile defaults.
pub fn resolve_hardware_profile(
    target: Option<&str>,
    detected_gpu: Option<&GpuInfo>,
    profiles_dir: Option<&Path>,
) -> HardwareProfile {
    let hw_dir = profiles_dir.map(|p| {
        let nested = p.join("hardware");
        if nested.is_dir() {
            nested
        } else {
            p.to_path_buf()
        }
    });

    let profiles =
        load_hardware_profiles(hw_dir.as_deref()).unwrap_or_else(|_| default_hardware_profiles());

    let runtime_cc = detected_gpu.and_then(|g| g.compute_capability.as_deref());
    let query = target
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| detected_gpu.map(|g| g.name.as_str()));

    let inferred_arch = match query {
        Some(q) => {
            let direct = normalize_arch_alias(q);
            if let Some(arch) = direct {
                arch.to_string()
            } else {
                infer_architecture(q, runtime_cc)
            }
        }
        None => "cpu".to_string(),
    };

    let mut resolved = find_matching_profile(&profiles, query, &inferred_arch)
        .cloned()
        .unwrap_or_else(|| {
            if inferred_arch == "cpu" {
                HardwareProfile::default()
            } else {
                build_generic_gpu_profile(&inferred_arch, query)
            }
        });

    if let Some(q) = query
        && !q.eq_ignore_ascii_case(&resolved.architecture)
        && !q.eq_ignore_ascii_case("cpu")
    {
        resolved.gpu_model = Some(q.to_string());
    }

    // Runtime-detected telemetry overrides static profile assumptions.
    if let Some(gpu) = detected_gpu {
        resolved.gpu_model = Some(gpu.name.clone());
        if let Some(vram) = gpu.total_vram_mb {
            resolved.vram_mb = Some(vram);
        }
        if let Some(cc) = &gpu.compute_capability {
            resolved.compute_capability = Some(cc.clone());
            apply_compute_capability_overrides(&mut resolved, cc);
        }
    } else if resolved.compute_capability.is_none() {
        resolved.compute_capability = Some(resolved.min_compute_capability.clone());
    }

    resolved.capabilities = derive_capabilities(&resolved);
    resolved
}

fn find_matching_profile<'a>(
    profiles: &'a [HardwareProfile],
    query: Option<&str>,
    inferred_arch: &str,
) -> Option<&'a HardwareProfile> {
    if let Some(q) = query {
        let q_lower = q.trim().to_ascii_lowercase();
        // Exact architecture match
        if let Some(p) = profiles
            .iter()
            .find(|p| p.architecture.eq_ignore_ascii_case(&q_lower))
        {
            return Some(p);
        }
        // Match typical GPU model substring
        if let Some(p) = profiles.iter().find(|p| {
            p.typical_gpus.iter().any(|model| {
                let m_lower = model.to_ascii_lowercase();
                m_lower == q_lower || q_lower.contains(&m_lower) || m_lower.contains(&q_lower)
            })
        }) {
            return Some(p);
        }
    }

    profiles
        .iter()
        .find(|p| p.architecture.eq_ignore_ascii_case(inferred_arch))
}

fn normalize_arch_alias(s: &str) -> Option<&'static str> {
    match s.trim().to_ascii_lowercase().as_str() {
        "turing" | "sm75" | "sm_75" => Some("turing"),
        "ampere" | "sm80" | "sm_80" | "sm86" | "sm_86" => Some("ampere"),
        "ada" | "ada_lovelace" | "sm89" | "sm_89" => Some("ada"),
        "hopper" | "sm90" | "sm_90" => Some("hopper"),
        "cpu" => Some("cpu"),
        _ => None,
    }
}

fn apply_compute_capability_overrides(profile: &mut HardwareProfile, cc: &str) {
    let Some((major, minor)) = parse_cc(cc) else {
        return;
    };
    if major == 0 && minor == 0 {
        profile.supported_precisions = vec!["fp32".to_string()];
        profile.flash_attention_2 = false;
        return;
    }

    let mut precisions = vec!["fp32".to_string(), "fp16".to_string()];
    if major >= 8 {
        precisions.push("bf16".to_string());
        precisions.push("tf32".to_string());
        profile.flash_attention_2 = true;
    } else {
        profile.flash_attention_2 = false;
    }
    profile.supported_precisions = precisions;
    profile.capabilities = derive_capabilities(profile);
}

fn build_generic_gpu_profile(arch: &str, query: Option<&str>) -> HardwareProfile {
    let mut profile = HardwareProfile {
        architecture: arch.to_string(),
        display_name: format!("NVIDIA {} (Runtime Probed)", arch),
        gpu_model: query.map(str::to_string),
        compute_capability: None,
        vram_mb: None,
        min_compute_capability: "7.0".to_string(),
        max_compute_capability: "9.0".to_string(),
        typical_gpus: Vec::new(),
        supported_precisions: vec!["fp32".to_string(), "fp16".to_string()],
        flash_attention_2: false,
        torch_compile: true,
        thermal_throttle_warning_c: 83,
        runtime_evidence_overrides: true,
        notes: "Synthesized hardware profile from runtime probe.".to_string(),
        capabilities: HardwareCapabilities::default(),
    };
    profile.capabilities = derive_capabilities(&profile);
    profile
}

fn parse_cc(cc: &str) -> Option<(u32, u32)> {
    let mut parts = cc.trim().split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    Some((major, minor))
}
