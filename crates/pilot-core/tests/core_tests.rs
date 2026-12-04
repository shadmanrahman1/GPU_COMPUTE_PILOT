use pilot_core::{
    BenchmarkPlan, BudgetSpec, EnvironmentKind, OptimizationTier, PolicyEngine, WorkloadRef,
    inspect_project, inspect_python_source, load_environment_profiles, load_hardware_profiles,
    load_plan, load_policy, load_workload, recommend_optimizations, save_plan,
};
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::tempdir;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn sample_plan(gpu_authorized: bool) -> BenchmarkPlan {
    BenchmarkPlan {
        plan_id: "plan-001".to_string(),
        workload: WorkloadRef::Id("monai_unet_3d".to_string()),
        target_gpu: "L4".to_string(),
        environment: EnvironmentKind::Local,
        baseline_technique: "eager_fp32".to_string(),
        candidate_techniques: vec!["amp_bf16".to_string(), "torch_compile".to_string()],
        aa_noise_repeats: 2,
        interleaved: true,
        gpu_authorized,
        budget: BudgetSpec {
            max_duration_sec: 600.0,
            max_cost_usd: 1.5,
            planned_training_hours: 20.0,
            expected_speedup_pct: 25.0,
        },
        created_at: "2026-12-04T00:00:00Z".to_string(),
    }
}

#[test]
fn loads_workspace_policies_and_profiles() {
    let root = repo_root();

    let default_pol = load_policy(Some(&root.join("policies/default.toml"))).unwrap();
    assert!(!default_pol.authorize_gpu);
    assert!(default_pol.allow_gpu_execution);
    assert_eq!(default_pol.max_temp_c, 85.0);
    assert_eq!(default_pol.max_clock_drop_pct, 10.0);
    assert!(!default_pol.protected_paths.is_empty());

    let cpu_pol = load_policy(Some(&root.join("policies/cpu-only.toml"))).unwrap();
    assert!(!cpu_pol.allow_gpu_execution);
    assert_eq!(cpu_pol.force_device, "cpu");

    let strict_pol = load_policy(Some(&root.join("policies/research-strict.toml"))).unwrap();
    assert!(strict_pol.require_clean_git_tree);
    assert_eq!(strict_pol.max_temp_c, 82.0);

    let hw_profiles = load_hardware_profiles(Some(&root.join("profiles/hardware"))).unwrap();
    assert!(hw_profiles.iter().any(|p| p.architecture == "ada"));
    assert!(hw_profiles.iter().any(|p| p.architecture == "turing"));
    assert!(hw_profiles.iter().any(|p| p.architecture == "ampere"));
    assert!(hw_profiles.iter().any(|p| p.architecture == "hopper"));
    assert!(hw_profiles.iter().any(|p| p.architecture == "cpu"));

    let env_profiles =
        load_environment_profiles(Some(&root.join("profiles/environments"))).unwrap();
    assert_eq!(env_profiles.len(), 5);
    assert!(
        env_profiles
            .iter()
            .any(|p| p.environment == EnvironmentKind::Wsl)
    );
    assert!(
        env_profiles
            .iter()
            .any(|p| p.environment == EnvironmentKind::Modal)
    );
}

#[test]
fn plan_and_workload_round_trip() {
    let dir = tempdir().unwrap();
    let plan_path = dir.path().join("plan.json");
    let plan = sample_plan(false);
    save_plan(&plan, &plan_path).unwrap();
    let loaded = load_plan(&plan_path).unwrap();
    assert_eq!(plan, loaded);

    let wl_path = dir.path().join("workload.json");
    fs::write(
        &wl_path,
        r#"{
            "id": "vanilla_ddpm_cifar",
            "name": "Vanilla DDPM",
            "kind": "vanilla_ddpm",
            "entry_module": "examples.vanilla_ddpm.train",
            "batch_size": 32,
            "steps": 50,
            "warmup_steps": 10,
            "seed": 42,
            "preserve_training_protocol": true,
            "protected_paths": ["eval/**"],
            "scientific_tolerances": { "max_loss_drift_pct": 1.0 }
        }"#,
    )
    .unwrap();
    let wl = load_workload(&wl_path).unwrap();
    assert_eq!(wl.id, "vanilla_ddpm_cifar");
    assert_eq!(wl.steps, 50);
}

#[test]
fn policy_gpu_authorization_and_path_guards() {
    let root = repo_root();
    let default_pol = load_policy(Some(&root.join("policies/default.toml"))).unwrap();
    let cpu_pol = load_policy(Some(&root.join("policies/cpu-only.toml"))).unwrap();

    // Default-deny when plan.gpu_authorized == false
    let denied = PolicyEngine::check_gpu_authorization(&sample_plan(false), &default_pol);
    assert!(!denied.is_allowed());

    // Allowed when plan.gpu_authorized == true and finite budget within caps
    let allowed = PolicyEngine::check_gpu_authorization(&sample_plan(true), &default_pol);
    assert!(allowed.is_allowed(), "reasons: {:?}", allowed.reasons);

    // Denied under cpu-only policy even when plan.gpu_authorized == true
    let cpu_denied = PolicyEngine::check_gpu_authorization(&sample_plan(true), &cpu_pol);
    assert!(!cpu_denied.is_allowed());

    // Denied when budget duration <= 0 or cost < 0
    let mut bad_budget = sample_plan(true);
    bad_budget.budget.max_duration_sec = 0.0;
    assert!(!PolicyEngine::check_gpu_authorization(&bad_budget, &default_pol).is_allowed());

    // Denied for remote Modal when allow_remote_execution == false
    let mut modal_plan = sample_plan(true);
    modal_plan.environment = EnvironmentKind::Modal;
    assert!(!PolicyEngine::check_gpu_authorization(&modal_plan, &default_pol).is_allowed());

    // Path protection
    assert!(
        !PolicyEngine::check_path_writable(
            Path::new("/mnt/f/Skill_WORK/CODE/Track_A/train.py"),
            &default_pol
        )
        .is_allowed()
    );
    assert!(
        !PolicyEngine::check_path_writable(Path::new("eval/dice.py"), &default_pol).is_allowed()
    );
    assert!(
        !PolicyEngine::check_path_writable(Path::new("checkpoints/best.safetensors"), &default_pol)
            .is_allowed()
    );
    assert!(
        PolicyEngine::check_path_writable(Path::new("src/train_opt.py"), &default_pol).is_allowed()
    );

    // Symlink + `..` traversal into a protected directory must be denied (resolve prefix symlinks before `..`)
    #[cfg(unix)]
    {
        let sym_dir = tempdir().unwrap();
        let protected_sub = sym_dir.path().join("eval").join("nested");
        fs::create_dir_all(&protected_sub).unwrap();
        let link_path = sym_dir.path().join("escape_link");
        std::os::unix::fs::symlink(&protected_sub, &link_path).unwrap();
        let traversal_target = link_path.join("..").join("secret_eval.py");
        assert!(
            !PolicyEngine::check_path_writable(&traversal_target, &default_pol).is_allowed(),
            "symlink + `..` traversal into protected `eval` directory must be denied"
        );
    }
}

#[test]
fn policy_roi_and_secret_redaction() {
    let roi = PolicyEngine::calculate_roi(20.0, 1.0, 25.0);
    assert!((roi.optimized_training_hours - 16.0).abs() < 1e-6);
    assert!((roi.gross_hours_saved - 4.0).abs() < 1e-6);
    assert!((roi.net_hours_saved - 3.0).abs() < 1e-6);
    assert!(roi.worthwhile);

    let low_roi = PolicyEngine::calculate_roi(10.0, 2.0, 5.0);
    assert!(!low_roi.worthwhile);

    let text = "Authorization: Bearer abcdef1234567890xyz sk-1234567890abcdefghij hf_abcdefghij1234567890 ghp_abcdefghijklmnopqrstuvwxyz0123456789 MODAL_TOKEN=tok_secret_value AWS_SECRET=aws_super_secret";
    let redacted = PolicyEngine::redact_secrets(text);
    assert!(!redacted.contains("abcdef1234567890xyz"));
    assert!(!redacted.contains("sk-1234567890abcdefghij"));
    assert!(!redacted.contains("hf_abcdefghij1234567890"));
    assert!(!redacted.contains("ghp_abcdefghijklmnopqrstuvwxyz0123456789"));
    assert!(!redacted.contains("tok_secret_value"));
    assert!(!redacted.contains("aws_super_secret"));
    assert!(redacted.contains("[REDACTED]"));
}

#[test]
fn ast_inspector_detects_bottlenecks_and_skips_bad_files() {
    let dir = tempdir().unwrap();
    let train_py = dir.path().join("train.py");
    fs::write(
        &train_py,
        r#"
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import nibabel as nib
from monai.networks.nets import UNet

# RESECT frozen registration pipeline
vol = nib.load("case01.nii.gz")
model = UNet(spatial_dims=3, in_channels=1, out_channels=2, channels=(16, 32), strides=(2,))
conv = nn.Conv2d(3, 16, 3)
loader = DataLoader(dataset, batch_size=4)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

for batch in loader:
    x = batch.to("cuda")
    out = model(x)
    loss = out.mean()
    loss.backward()
    optimizer.step()
    val = loss.item()
    torch.cuda.synchronize()
"#,
    )
    .unwrap();

    // Also create AGENTS.md, an unparseable .py file, a non-UTF8 .py file, and a .venv file
    fs::write(
        dir.path().join("AGENTS.md"),
        "Do not touch RESECT registration.",
    )
    .unwrap();
    fs::write(dir.path().join("broken.py"), "def broken(:\n    pass\n").unwrap();
    fs::write(dir.path().join("binary.py"), [0xff, 0xfe, 0x00, 0x01]).unwrap();
    fs::create_dir_all(dir.path().join(".venv")).unwrap();
    fs::write(dir.path().join(".venv/ignored.py"), "DataLoader(ds)\n").unwrap();

    let report = inspect_project(dir.path());
    assert_eq!(report.files_scanned, 3);
    assert_eq!(report.files_parsed, 1);
    assert_eq!(report.files_skipped, 2);
    assert!(report.preserve_protocol_recommended);
    assert!(report.detected_frameworks.contains(&"pytorch".to_string()));
    assert!(report.detected_frameworks.contains(&"nibabel".to_string()));
    assert!(report.detected_frameworks.contains(&"monai".to_string()));

    let ids: Vec<&str> = report.findings.iter().map(|f| f.id.as_str()).collect();
    for expected in [
        "dataloader_num_workers",
        "dataloader_pin_memory",
        "dataloader_persistent_workers",
        "blocking_host_to_device_transfer",
        "sync_trap_in_loop",
        "adamw_not_fused",
        "missing_amp",
        "missing_tf32",
        "missing_torch_compile",
        "channels_last_opportunity",
        "medical_imaging_io_bottleneck",
    ] {
        assert!(
            ids.contains(&expected),
            "missing finding {expected} in {ids:?}"
        );
    }

    // Well-optimized snippet should avoid DataLoader/sync/AMP/TF32/compile findings
    let clean = inspect_python_source(
        r#"
import torch
from torch.utils.data import DataLoader

torch.set_float32_matmul_precision("high")
loader = DataLoader(ds, batch_size=8, num_workers=4, pin_memory=True, persistent_workers=True)
model = torch.compile(model)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
for batch in loader:
    x = batch.to("cuda", non_blocking=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x).mean()
    loss.backward()
    optimizer.step()
"#,
        "clean.py",
    );
    assert!(
        clean.findings.is_empty(),
        "unexpected findings: {:?}",
        clean.findings
    );
}

#[test]
fn recommender_respects_hardware_capabilities_and_never_fabricates_speedups() {
    let root = repo_root();
    let profiles = load_hardware_profiles(Some(&root.join("profiles/hardware"))).unwrap();
    let turing = profiles
        .iter()
        .find(|p| p.architecture == "turing")
        .unwrap();
    let ada = profiles.iter().find(|p| p.architecture == "ada").unwrap();
    let cpu = profiles.iter().find(|p| p.architecture == "cpu").unwrap();

    let turing_rep = recommend_optimizations(turing, None, Some("vanilla_ddpm"), true);
    assert!(
        turing_rep
            .recommendations
            .iter()
            .all(|r| r.measured_speedup.is_none())
    );
    assert!(
        turing_rep
            .excluded
            .iter()
            .any(|e| e.technique == "bf16_tensor_core"
                && e.reason.contains("No native BF16 acceleration"))
    );
    assert!(
        turing_rep
            .excluded
            .iter()
            .any(|e| e.technique == "flash_attention_2")
    );
    assert!(
        turing_rep
            .recommendations
            .iter()
            .any(|r| r.technique == "amp_fp16" && r.requires_validation)
    );

    let ada_rep = recommend_optimizations(ada, None, Some("conditional_ddpm"), true);
    assert!(
        ada_rep
            .recommendations
            .iter()
            .all(|r| r.measured_speedup.is_none())
    );
    assert!(
        ada_rep
            .recommendations
            .iter()
            .any(|r| r.technique == "amp_bf16")
    );
    assert!(
        ada_rep
            .recommendations
            .iter()
            .any(|r| r.technique == "flash_attention_2")
    );
    assert!(
        ada_rep
            .recommendations
            .iter()
            .any(|r| r.technique == "torch_compile" && r.requires_validation)
    );

    let cpu_rep = recommend_optimizations(cpu, None, None, false);
    assert!(
        cpu_rep
            .recommendations
            .iter()
            .all(|r| r.measured_speedup.is_none())
    );
    assert!(
        cpu_rep
            .recommendations
            .iter()
            .all(|r| r.tier == OptimizationTier::Tier1Execution || r.technique == "torch_compile")
    );
}

#[test]
fn check_path_writable_canonicalizes_symlinks_and_blocks_save_plan() {
    use pilot_core::{PolicyConfig, save_plan_with_policy};

    let dir = tempdir().unwrap();
    let policy = PolicyConfig::default();

    // .. traversal into protected Track_A or eval/** must be rejected
    let traversal_eval = dir
        .path()
        .join("ok")
        .join("..")
        .join("eval")
        .join("metrics.py");
    assert!(!PolicyEngine::check_path_writable(&traversal_eval, &policy).is_allowed());

    let traversal_track_a = dir
        .path()
        .join("foo")
        .join("..")
        .join("Track_A")
        .join("train.py");
    assert!(!PolicyEngine::check_path_writable(&traversal_track_a, &policy).is_allowed());

    // Symlink pointing to a protected directory must be rejected even for a non-existent child file
    #[cfg(unix)]
    {
        let real_eval = dir.path().join("eval");
        fs::create_dir_all(&real_eval).unwrap();
        let link_path = dir.path().join("innocent_alias");
        std::os::unix::fs::symlink(&real_eval, &link_path).unwrap();
        let target_via_link = link_path.join("new_eval_file.py");
        assert!(!PolicyEngine::check_path_writable(&target_via_link, &policy).is_allowed());
    }

    // save_plan and save_plan_with_policy block protected paths
    let plan = sample_plan(false);
    let blocked_plan_path = dir.path().join("policies").join("evil_plan.json");
    assert!(save_plan(&plan, &blocked_plan_path).is_err());
    assert!(save_plan_with_policy(&plan, &blocked_plan_path, &policy).is_err());
}
