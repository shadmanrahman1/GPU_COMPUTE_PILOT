//! Host CPU, memory, disk, WSL, NVIDIA GPU (NVML + nvidia-smi fallback),
//! and software stack detection.

use crate::profile::{infer_architecture, resolve_hardware_profile};
use chrono::Utc;
use nvml_wrapper::Nvml;
use nvml_wrapper::enum_wrappers::device::{Clock, TemperatureSensor};
use pilot_core::{
    EnvironmentKind, EnvironmentProfile, EnvironmentSnapshot, GpuInfo, SystemInfo,
    default_environment_profiles, load_environment_profiles,
};
use sha2::{Digest, Sha256};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;
use sysinfo::{Disks, System};
use tracing::{debug, warn};

/// Probes the local host OS, CPU, RAM, disk, WSL status, NVIDIA GPUs (NVML then `nvidia-smi`),
/// optional Python/CUDA/PyTorch runtime versions, and resolves hardware/environment profiles.
///
/// Never fails on missing GPUs or missing telemetry: unavailable fields remain `None`,
/// and CPU-only hosts return `gpus: vec![]`.
pub fn detect_environment(profiles_dir: Option<&Path>) -> EnvironmentSnapshot {
    let mut notes = Vec::new();
    let is_wsl = detect_wsl();
    let env_kind = detect_environment_kind(is_wsl);

    let system_info = probe_system_info(is_wsl, &mut notes);
    let gpus = probe_gpus(&mut notes);

    let primary_gpu = gpus.first();
    let hardware_profile = resolve_hardware_profile(None, primary_gpu, profiles_dir);

    let env_dir = profiles_dir.map(|p| {
        let nested = p.join("environments");
        if nested.is_dir() {
            nested
        } else {
            p.to_path_buf()
        }
    });
    let env_profiles = load_environment_profiles(env_dir.as_deref())
        .unwrap_or_else(|_| default_environment_profiles());
    let environment_profile: Option<EnvironmentProfile> =
        env_profiles.into_iter().find(|p| p.environment == env_kind);

    let environment_fingerprint = compute_environment_fingerprint(&system_info, &gpus);
    let detected_at = Utc::now().to_rfc3339();

    EnvironmentSnapshot {
        environment: env_kind,
        system: system_info,
        gpus,
        hardware_profile,
        environment_profile,
        environment_fingerprint,
        detected_at,
        notes,
    }
}

/// Computes a deterministic SHA-256 fingerprint from OS, CPU, GPU models/compute caps,
/// NVIDIA driver, and Python/CUDA/PyTorch versions. Volatile telemetry is excluded.
pub fn compute_environment_fingerprint(system: &SystemInfo, gpus: &[GpuInfo]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"computepilot-env-v2|");
    hasher.update(system.os_name.as_bytes());
    hasher.update(b"|");
    hasher.update(system.arch.as_bytes());
    hasher.update(b"|");
    hasher.update(
        system
            .kernel_version
            .as_deref()
            .unwrap_or("none")
            .as_bytes(),
    );
    hasher.update(b"|");
    hasher.update(system.cpu_brand.as_bytes());
    hasher.update(b"|");
    hasher.update(system.cuda_version.as_deref().unwrap_or("none").as_bytes());
    hasher.update(b"|");
    hasher.update(
        system
            .pytorch_version
            .as_deref()
            .unwrap_or("none")
            .as_bytes(),
    );
    hasher.update(b"|");

    if gpus.is_empty() {
        hasher.update(b"gpu:none");
    } else {
        for gpu in gpus {
            hasher.update(b"gpu:");
            hasher.update(gpu.name.as_bytes());
            hasher.update(b":");
            hasher.update(
                gpu.compute_capability
                    .as_deref()
                    .unwrap_or("unknown")
                    .as_bytes(),
            );
            hasher.update(b":");
            hasher.update(gpu.driver_version.as_deref().unwrap_or("none").as_bytes());
            hasher.update(b";");
        }
    }

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Parses CSV lines returned by:
/// `nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.sm,driver_version,compute_cap --format=csv,noheader,nounits`
///
/// Missing/`[N/A]`/`[Not Supported]` fields are strictly mapped to `None` (never fabricated).
pub fn parse_nvidia_smi_csv(output: &str) -> Vec<GpuInfo> {
    let mut gpus = Vec::new();
    for (idx, raw_line) in output.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.is_empty() || cols[0].is_empty() {
            continue;
        }
        let name = cols[0].to_string();
        let total_vram_mb = cols.get(1).and_then(|s| parse_opt_u64(s));
        let free_vram_mb = cols.get(2).and_then(|s| parse_opt_u64(s));
        let utilization_pct = cols.get(3).and_then(|s| parse_opt_f64(s));
        let temperature_c = cols.get(4).and_then(|s| parse_opt_f64(s));
        let power_w = cols.get(5).and_then(|s| parse_opt_f64(s));
        let clock_sm_mhz = cols.get(6).and_then(|s| parse_opt_f64(s));
        let driver_version = cols.get(7).and_then(|s| parse_opt_str(s));
        let compute_capability = cols.get(8).and_then(|s| parse_opt_str(s));
        let (compute_major, compute_minor) = parse_cc_parts(compute_capability.as_deref());
        let architecture = infer_architecture(&name, compute_capability.as_deref());

        gpus.push(GpuInfo {
            index: idx as u32,
            name,
            uuid: None,
            compute_capability,
            compute_major,
            compute_minor,
            architecture,
            total_vram_mb,
            free_vram_mb,
            utilization_pct,
            temperature_c,
            power_w,
            clock_sm_mhz,
            driver_version,
        });
    }
    gpus
}

fn probe_system_info(is_wsl: bool, notes: &mut Vec<String>) -> SystemInfo {
    let (cpu_brand, logical_cores, total_ram_mb, available_ram_mb) = match System::new_all() {
        Ok(sys) => {
            let brand = sys
                .cpus()
                .first()
                .map(|c| c.brand().trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "Unknown CPU".to_string());
            let logical = sys.cpus().len().max(1);
            let total_mb = sys.total_memory() / (1024 * 1024);
            let avail_mb = sys.available_memory() / (1024 * 1024);
            (brand, logical, total_mb, avail_mb)
        }
        Err(err) => {
            notes.push(format!("sysinfo System::new_all() failed: {err}"));
            ("Unknown CPU".to_string(), 1, 0, 0)
        }
    };

    let os_name = System::name().unwrap_or_else(|_| std::env::consts::OS.to_string());
    let os_version = System::os_version().ok();
    let kernel_version = System::kernel_version().ok();
    let arch = System::cpu_arch();
    let hostname = System::host_name().ok();
    let physical_cores = System::physical_core_count().ok();

    let disk_free_mb = probe_disk_free_mb();
    let (python_version, cuda_version, pytorch_version) = probe_python_runtime();

    SystemInfo {
        os_name,
        os_version,
        kernel_version,
        arch,
        hostname,
        cpu_brand,
        logical_cores,
        physical_cores,
        total_ram_mb,
        available_ram_mb,
        disk_free_mb,
        is_wsl,
        python_version,
        cuda_version,
        pytorch_version,
    }
}

fn probe_disk_free_mb() -> Option<u64> {
    let disks = Disks::new_with_refreshed_list().ok()?;
    let cwd = env::current_dir().ok();

    // Prefer the disk with the longest matching mount point for cwd, or `/` fallback.
    let mut best_match: Option<(usize, u64)> = None;
    for disk in disks.iter() {
        let mount = disk.mount_point();
        let avail_mb = disk.available_space() / (1024 * 1024);
        if let Some(ref dir) = cwd
            && dir.starts_with(mount)
        {
            let depth = mount.as_os_str().len();
            if best_match.is_none_or(|(best_depth, _)| depth > best_depth) {
                best_match = Some((depth, avail_mb));
            }
        }
    }

    best_match.map(|(_, mb)| mb).or_else(|| {
        disks
            .iter()
            .find(|d| d.mount_point() == Path::new("/"))
            .or_else(|| disks.first())
            .map(|d| d.available_space() / (1024 * 1024))
    })
}

fn probe_gpus(notes: &mut Vec<String>) -> Vec<GpuInfo> {
    match probe_gpus_nvml() {
        Ok(gpus) if !gpus.is_empty() => return gpus,
        Ok(_) => {
            debug!("NVML initialized but reported 0 devices; checking nvidia-smi fallback");
        }
        Err(err) => {
            debug!("NVML initialization failed ({err}); falling back to nvidia-smi");
            notes.push(format!(
                "NVML unavailable ({err}); tried nvidia-smi fallback"
            ));
        }
    }

    match probe_gpus_nvidia_smi() {
        Ok(gpus) if !gpus.is_empty() => gpus,
        Ok(_) => {
            notes.push("No NVIDIA GPUs detected; operating in CPU-only mode".to_string());
            Vec::new()
        }
        Err(err) => {
            debug!("nvidia-smi fallback unavailable: {err}");
            notes.push(
                "No NVIDIA GPU detected (NVML and nvidia-smi unavailable); CPU-only mode"
                    .to_string(),
            );
            Vec::new()
        }
    }
}

fn probe_gpus_nvml() -> Result<Vec<GpuInfo>, String> {
    let nvml = Nvml::init().map_err(|e| e.to_string())?;
    let count = nvml.device_count().map_err(|e| e.to_string())?;
    let driver_version = nvml.sys_driver_version().ok();

    let mut gpus = Vec::with_capacity(count as usize);
    for idx in 0..count {
        let device = match nvml.device_by_index(idx) {
            Ok(d) => d,
            Err(err) => {
                warn!("Failed to open NVML device {idx}: {err}");
                continue;
            }
        };

        let name = device
            .name()
            .unwrap_or_else(|_| format!("NVIDIA GPU {idx}"));
        let uuid = device.uuid().ok();
        let cc = device.cuda_compute_capability().ok();
        let (compute_capability, compute_major, compute_minor) = match cc {
            Some(c) if c.major >= 0 && c.minor >= 0 => {
                let maj = c.major as u32;
                let min = c.minor as u32;
                (Some(format!("{maj}.{min}")), Some(maj), Some(min))
            }
            _ => (None, None, None),
        };
        let architecture = infer_architecture(&name, compute_capability.as_deref());

        let mem = device.memory_info().ok();
        let total_vram_mb = mem.as_ref().map(|m| m.total / (1024 * 1024));
        let free_vram_mb = mem.as_ref().map(|m| m.free / (1024 * 1024));

        let utilization_pct = device.utilization_rates().ok().map(|u| f64::from(u.gpu));
        let temperature_c = device
            .temperature(TemperatureSensor::Gpu)
            .ok()
            .map(f64::from);
        let power_w = device.power_usage().ok().map(|mw| f64::from(mw) / 1000.0);
        let clock_sm_mhz = device.clock_info(Clock::SM).ok().map(f64::from);

        gpus.push(GpuInfo {
            index: idx,
            name,
            uuid,
            compute_capability,
            compute_major,
            compute_minor,
            architecture,
            total_vram_mb,
            free_vram_mb,
            utilization_pct,
            temperature_c,
            power_w,
            clock_sm_mhz,
            driver_version: driver_version.clone(),
        });
    }

    Ok(gpus)
}

fn probe_gpus_nvidia_smi() -> Result<Vec<GpuInfo>, String> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.sm,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| e.to_string())?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "nvidia-smi exited with {}: {}",
            output.status,
            stderr.trim()
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    Ok(parse_nvidia_smi_csv(&stdout))
}

fn probe_python_runtime() -> (Option<String>, Option<String>, Option<String>) {
    let py_ver = Command::new("python3")
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            let text = String::from_utf8_lossy(&o.stdout);
            let combined = if text.trim().is_empty() {
                String::from_utf8_lossy(&o.stderr).into_owned()
            } else {
                text.into_owned()
            };
            combined.trim().strip_prefix("Python ").map(str::to_string)
        });

    if py_ver.is_none() || env::var_os("COMPUTEPILOT_SKIP_TORCH_PROBE").is_some() {
        return (py_ver, None, None);
    }

    let torch_probe = Command::new("python3")
        .args([
            "-c",
            "import torch; print(torch.__version__, torch.version.cuda or '')",
        ])
        .output()
        .ok()
        .filter(|o| o.status.success());

    if let Some(out) = torch_probe {
        let text = String::from_utf8_lossy(&out.stdout);
        let parts: Vec<&str> = text.split_whitespace().collect();
        let pytorch = parts.first().map(|s| (*s).to_string());
        let cuda = parts
            .get(1)
            .map(|s| (*s).to_string())
            .filter(|s| !s.is_empty());
        return (py_ver, cuda, pytorch);
    }

    (py_ver, None, None)
}

fn detect_wsl() -> bool {
    if env::var_os("WSL_DISTRO_NAME").is_some() || env::var_os("WSL_INTEROP").is_some() {
        return true;
    }
    if let Ok(proc_version) = fs::read_to_string("/proc/version") {
        let lower = proc_version.to_ascii_lowercase();
        return lower.contains("microsoft") || lower.contains("wsl");
    }
    false
}

fn detect_environment_kind(is_wsl: bool) -> EnvironmentKind {
    if env::var_os("COLAB_RELEASE_TAG").is_some() || env::var_os("COLAB_GPU").is_some() {
        return EnvironmentKind::Colab;
    }
    if env::var_os("KAGGLE_KERNEL_RUN_TYPE").is_some() {
        return EnvironmentKind::Kaggle;
    }
    if env::var_os("MODAL_ENVIRONMENT").is_some() || env::var_os("MODAL_TASK_ID").is_some() {
        return EnvironmentKind::Modal;
    }
    if is_wsl {
        return EnvironmentKind::Wsl;
    }
    EnvironmentKind::Local
}

fn parse_opt_str(s: &str) -> Option<String> {
    let trimmed = s.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("n/a")
        || trimmed.eq_ignore_ascii_case("[n/a]")
        || trimmed.eq_ignore_ascii_case("[not supported]")
    {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn parse_opt_u64(s: &str) -> Option<u64> {
    parse_opt_str(s).and_then(|v| v.parse::<f64>().ok().map(|f| f.max(0.0).round() as u64))
}

fn parse_opt_f64(s: &str) -> Option<f64> {
    parse_opt_str(s).and_then(|v| v.parse::<f64>().ok().filter(|f| f.is_finite()))
}

fn parse_cc_parts(cc: Option<&str>) -> (Option<u32>, Option<u32>) {
    let Some(cc) = cc else {
        return (None, None);
    };
    let mut parts = cc.trim().split('.');
    let major = parts.next().and_then(|p| p.parse::<u32>().ok());
    let minor = parts.next().and_then(|p| p.parse::<u32>().ok());
    (major, minor)
}
