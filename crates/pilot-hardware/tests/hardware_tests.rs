use pilot_core::GpuInfo;
use pilot_hardware::{
    compute_environment_fingerprint, detect_environment, infer_architecture, parse_nvidia_smi_csv,
    resolve_hardware_profile,
};
use std::path::{Path, PathBuf};

fn profiles_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("profiles")
}

#[test]
fn detect_environment_runs_safely_and_is_deterministic() {
    let dir = profiles_dir();
    let snap = detect_environment(Some(&dir));
    assert!(!snap.system.os_name.is_empty());
    assert!(snap.system.logical_cores >= 1);
    assert!(snap.system.total_ram_mb > 0);
    assert_eq!(snap.environment_fingerprint.len(), 64);

    let fp1 = compute_environment_fingerprint(&snap.system, &snap.gpus);
    let fp2 = compute_environment_fingerprint(&snap.system, &snap.gpus);
    assert_eq!(fp1, fp2);
}

#[test]
fn parse_nvidia_smi_csv_handles_values_and_na_without_fabricating() {
    let csv = "NVIDIA L4, 23034, 22500, 12, 45, 31.4, 2100, 550.54.15, 8.9\n\
               Tesla T4, 15360, [N/A], [Not Supported], 52, N/A, 1590, 535.104.05, 7.5\n";
    let gpus = parse_nvidia_smi_csv(csv);
    assert_eq!(gpus.len(), 2);

    assert_eq!(gpus[0].name, "NVIDIA L4");
    assert_eq!(gpus[0].architecture, "ada");
    assert_eq!(gpus[0].compute_capability.as_deref(), Some("8.9"));
    assert_eq!(gpus[0].total_vram_mb, Some(23034));
    assert_eq!(gpus[0].power_w, Some(31.4));

    assert_eq!(gpus[1].name, "Tesla T4");
    assert_eq!(gpus[1].architecture, "turing");
    assert_eq!(gpus[1].free_vram_mb, None);
    assert_eq!(gpus[1].utilization_pct, None);
    assert_eq!(gpus[1].power_w, None);
}

#[test]
fn resolve_hardware_profile_prioritizes_runtime_telemetry() {
    let dir = profiles_dir();

    let l4 = resolve_hardware_profile(Some("L4"), None, Some(&dir));
    assert_eq!(l4.architecture, "ada");
    assert!(l4.capabilities.bf16);
    assert!(l4.capabilities.flash_attention_2);

    let t4 = resolve_hardware_profile(Some("T4"), None, Some(&dir));
    assert_eq!(t4.architecture, "turing");
    assert!(!t4.capabilities.bf16);
    assert!(!t4.capabilities.flash_attention_2);

    let rtx3050 = resolve_hardware_profile(Some("RTX 3050"), None, Some(&dir));
    assert_eq!(rtx3050.architecture, "ampere");

    let cpu = resolve_hardware_profile(Some("CPU"), None, Some(&dir));
    assert_eq!(cpu.architecture, "cpu");
    assert!(!cpu.capabilities.fp16);

    // Runtime-detected CC & VRAM override static defaults
    let detected = GpuInfo {
        index: 0,
        name: "Custom Turing GPU".to_string(),
        compute_capability: Some("7.5".to_string()),
        compute_major: Some(7),
        compute_minor: Some(5),
        architecture: infer_architecture("Custom Turing GPU", Some("7.5")),
        total_vram_mb: Some(15109),
        ..Default::default()
    };
    let resolved = resolve_hardware_profile(Some("ampere"), Some(&detected), Some(&dir));
    assert_eq!(resolved.vram_mb, Some(15109));
    assert_eq!(resolved.compute_capability.as_deref(), Some("7.5"));
    assert!(!resolved.capabilities.bf16);
    assert!(!resolved.capabilities.flash_attention_2);
}
