//! Hardware-aware optimization recommendation engine.
//!
//! Strictly filters Tier 1/2/3 optimization candidates against verified hardware
//! capabilities and protocol preservation constraints.
//! Never fabricates empirical speedups: `measured_speedup` is ALWAYS `None`.

use crate::types::{
    ExcludedTechnique, HardwareProfile, InspectionReport, OptimizationTier, Recommendation,
    RecommendationReport, RiskLevel,
};
use std::collections::BTreeSet;

/// Generates hardware-aware optimization recommendations prior to benchmarking.
///
/// Enforces:
/// - `bf16_tensor_core` excluded when `!hardware.capabilities.bf16` (e.g., Turing/T4, CPU)
/// - `tf32` excluded when `!hardware.capabilities.tf32` (e.g., Turing/T4, CPU)
/// - `flash_attention_2` excluded when `!hardware.capabilities.flash_attention_2` (SM < 8.0 or CPU)
/// - `amp_fp16` / `torch_compile` / `fused_adamw` marked `requires_validation: true`
/// - `measured_speedup` is ALWAYS `None`
pub fn recommend_optimizations(
    hardware: &HardwareProfile,
    inspection: Option<&InspectionReport>,
    workload_kind: Option<&str>,
    preserve_protocol: bool,
) -> RecommendationReport {
    let effective_preserve =
        preserve_protocol || inspection.is_some_and(|rep| rep.preserve_protocol_recommended);

    let gaps: BTreeSet<&str> = inspection
        .map(|rep| rep.optimization_gaps.iter().map(String::as_str).collect())
        .unwrap_or_default();

    let is_cpu = hardware.architecture.eq_ignore_ascii_case("cpu");
    let cc = parse_compute_capability(
        hardware
            .compute_capability
            .as_deref()
            .unwrap_or(&hardware.min_compute_capability),
    );
    let is_hopper_or_newer = cc.is_some_and(|(maj, _)| maj >= 9);
    let is_low_vram = hardware.vram_mb.is_some_and(|mb| mb <= 8192);
    let is_diffusion = workload_kind.is_some_and(|k| {
        k.to_ascii_lowercase().contains("ddpm") || k.to_ascii_lowercase().contains("diffusion")
    }) || inspection.is_some_and(|i| {
        i.detected_workloads
            .iter()
            .any(|w| w.contains("diffusion") || w.contains("ddpm"))
    });
    let is_segmentation = workload_kind.is_some_and(|k| {
        k.to_ascii_lowercase().contains("unet") || k.to_ascii_lowercase().contains("seg")
    }) || inspection.is_some_and(|i| {
        i.detected_workloads
            .iter()
            .any(|w| w.contains("segmentation") || w.contains("unet"))
    });

    let mut recommendations = Vec::new();
    let mut excluded = Vec::new();
    let mut notes = Vec::new();

    if effective_preserve {
        notes.push(
            "Protocol preservation is active: optimizer math, loss definitions, LR schedules, and dataset splits must remain unchanged."
                .to_string(),
        );
    }

    // --- Tier 1: Execution & Data Pipeline (protocol-preserving, low risk) ---
    if gaps.contains("dataloader_num_workers")
        || gaps.contains("dataloader_pin_memory")
        || gaps.contains("dataloader_persistent_workers")
        || inspection.is_none()
    {
        recommendations.push(Recommendation {
            technique: "dataloader_tuning".to_string(),
            title: "DataLoader parallel workers, pinned memory, and persistent workers".to_string(),
            tier: OptimizationTier::Tier1Execution,
            risk: RiskLevel::Low,
            rationale: if gaps.contains("dataloader_num_workers") {
                "Static inspection detected DataLoader missing num_workers > 0 / pin_memory / persistent_workers."
                    .to_string()
            } else {
                "Eliminates host input starvation before tuning GPU compute kernels.".to_string()
            },
            requires_validation: false,
            preserves_protocol: true,
            expected_impact: "Reduces host-side data starvation and worker respawn overhead".to_string(),
            measured_speedup: None,
        });
    }

    if gaps.contains("blocking_host_to_device_transfer") || !is_cpu {
        recommendations.push(Recommendation {
            technique: "non_blocking_h2d".to_string(),
            title: "Asynchronous host-to-device transfers (`non_blocking=True`)".to_string(),
            tier: OptimizationTier::Tier1Execution,
            risk: RiskLevel::Low,
            rationale:
                "Overlaps PCIe batch transfers with GPU compute when paired with pinned memory."
                    .to_string(),
            requires_validation: false,
            preserves_protocol: true,
            expected_impact: "Reduces transfer stall latency per step".to_string(),
            measured_speedup: None,
        });
    }

    if gaps.contains("sync_trap_in_loop") {
        recommendations.push(Recommendation {
            technique: "defer_loop_synchronization".to_string(),
            title: "Remove per-step `.item()`/`.cpu()`/`synchronize()` traps in loops".to_string(),
            tier: OptimizationTier::Tier1Execution,
            risk: RiskLevel::Low,
            rationale: "Static AST inspection found synchronous CPU-GPU barriers inside a loop."
                .to_string(),
            requires_validation: false,
            preserves_protocol: true,
            expected_impact: "Eliminates pipeline stalls between consecutive GPU kernels"
                .to_string(),
            measured_speedup: None,
        });
    }

    if gaps.contains("medical_imaging_io_bottleneck") || is_segmentation {
        recommendations.push(Recommendation {
            technique: "medical_imaging_io_cache".to_string(),
            title: "Pre-decoded tensor / MONAI CacheDataset pipeline".to_string(),
            tier: OptimizationTier::Tier1Execution,
            risk: RiskLevel::Low,
            rationale: "Volumetric NIfTI/medical imaging I/O benefits from deterministic caching without altering transforms or splits."
                .to_string(),
            requires_validation: true,
            preserves_protocol: true,
            expected_impact: "Removes repeated CPU NIfTI decompression overhead across epochs".to_string(),
            measured_speedup: None,
        });
    }

    if (gaps.contains("channels_last_opportunity") || is_segmentation || is_diffusion) && !is_cpu {
        recommendations.push(Recommendation {
            technique: "channels_last".to_string(),
            title: "Channels-last (NHWC) memory format for convolutional models".to_string(),
            tier: OptimizationTier::Tier1Execution,
            risk: RiskLevel::Low,
            rationale: "Improves Tensor Core memory coalescing for Conv2d/UNet architectures."
                .to_string(),
            requires_validation: true,
            preserves_protocol: true,
            expected_impact: "Higher convolution bandwidth and Tensor Core utilization".to_string(),
            measured_speedup: None,
        });
    }

    // --- Tier 2: GPU Compute, Precision & Compiler ---
    if hardware.capabilities.bf16 {
        recommendations.push(Recommendation {
            technique: "amp_bf16".to_string(),
            title: "BF16 Automatic Mixed Precision (`torch.amp.autocast(dtype=torch.bfloat16)`)"
                .to_string(),
            tier: OptimizationTier::Tier2GpuCompute,
            risk: RiskLevel::Numerical,
            rationale: format!(
                "Architecture '{}' supports native BF16 Tensor Cores without GradScaler underflow tuning.",
                hardware.architecture
            ),
            requires_validation: true,
            preserves_protocol: true,
            expected_impact: "Substantial matmul/conv speedup and lower activation memory footprint"
                .to_string(),
            measured_speedup: None,
        });
    } else {
        excluded.push(ExcludedTechnique {
            technique: "bf16_tensor_core".to_string(),
            reason: format!(
                "No native BF16 acceleration on '{}' (requires Ampere SM >= 8.0)",
                hardware.architecture
            ),
            tier: OptimizationTier::Tier2GpuCompute,
        });
    }

    if hardware.capabilities.fp16 {
        recommendations.push(Recommendation {
            technique: "amp_fp16".to_string(),
            title: "FP16 Automatic Mixed Precision (`autocast(float16)` + `GradScaler`)".to_string(),
            tier: OptimizationTier::Tier2GpuCompute,
            risk: RiskLevel::Numerical,
            rationale: format!(
                "Architecture '{}' supports FP16 Tensor Cores; requires GradScaler and G0..G4 parity validation.",
                hardware.architecture
            ),
            requires_validation: true,
            preserves_protocol: true,
            expected_impact: "Accelerates Tensor Core ops and reduces activation VRAM".to_string(),
            measured_speedup: None,
        });
    } else {
        excluded.push(ExcludedTechnique {
            technique: "amp_fp16".to_string(),
            reason: format!(
                "Hardware '{}' lacks CUDA FP16 Tensor Core acceleration",
                hardware.architecture
            ),
            tier: OptimizationTier::Tier2GpuCompute,
        });
    }

    if hardware.capabilities.tf32 {
        recommendations.push(Recommendation {
            technique: "tf32".to_string(),
            title: "TF32 Tensor Core matmul precision (`set_float32_matmul_precision('high')`)"
                .to_string(),
            tier: OptimizationTier::Tier2GpuCompute,
            risk: RiskLevel::Numerical,
            rationale: format!(
                "Architecture '{}' supports native TF32 Tensor Cores for FP32 matrix multiplications.",
                hardware.architecture
            ),
            requires_validation: true,
            preserves_protocol: true,
            expected_impact: "Faster FP32 matmuls/convs with minor mantissa truncation".to_string(),
            measured_speedup: None,
        });
    } else {
        excluded.push(ExcludedTechnique {
            technique: "tf32".to_string(),
            reason: format!(
                "No native TF32 acceleration on '{}' (requires Ampere SM >= 8.0)",
                hardware.architecture
            ),
            tier: OptimizationTier::Tier2GpuCompute,
        });
    }

    if !is_cpu {
        recommendations.push(Recommendation {
            technique: "fused_adamw".to_string(),
            title: "Fused CUDA AdamW (`torch.optim.AdamW(..., fused=True)`)".to_string(),
            tier: OptimizationTier::Tier2GpuCompute,
            risk: RiskLevel::Numerical,
            rationale:
                "Combines multi-tensor parameter update kernels to reduce launch overhead on CUDA."
                    .to_string(),
            requires_validation: true,
            preserves_protocol: true,
            expected_impact: "Reduces optimizer step kernel launch overhead".to_string(),
            measured_speedup: None,
        });
    } else {
        excluded.push(ExcludedTechnique {
            technique: "fused_adamw".to_string(),
            reason: "Fused CUDA AdamW requires a CUDA GPU".to_string(),
            tier: OptimizationTier::Tier2GpuCompute,
        });
    }

    if hardware.capabilities.torch_compile {
        recommendations.push(Recommendation {
            technique: "torch_compile".to_string(),
            title: "PyTorch Inductor graph compilation (`torch.compile`)".to_string(),
            tier: OptimizationTier::Tier2GpuCompute,
            risk: RiskLevel::Numerical,
            rationale: "Fuses elementwise and reduction ops into optimized Triton/Inductor kernels; warmup/compile time must be amortized."
                .to_string(),
            requires_validation: true,
            preserves_protocol: true,
            expected_impact: "Improves steady-state step throughput after initial compilation warmup"
                .to_string(),
            measured_speedup: None,
        });
    } else {
        excluded.push(ExcludedTechnique {
            technique: "torch_compile".to_string(),
            reason: "torch.compile is disabled on this hardware profile".to_string(),
            tier: OptimizationTier::Tier2GpuCompute,
        });
    }

    if hardware.capabilities.flash_attention_2 {
        if is_diffusion || workload_kind.is_none() {
            recommendations.push(Recommendation {
                technique: "flash_attention_2".to_string(),
                title: "FlashAttention-2 / Memory-Efficient SDPA".to_string(),
                tier: OptimizationTier::Tier2GpuCompute,
                risk: RiskLevel::Numerical,
                rationale: "Hardware compute capability >= 8.0 supports FlashAttention-2 fused attention kernels."
                    .to_string(),
                requires_validation: true,
                preserves_protocol: true,
                expected_impact: "Faster attention blocks and O(N) attention memory scaling"
                    .to_string(),
                measured_speedup: None,
            });
        }
    } else {
        excluded.push(ExcludedTechnique {
            technique: "flash_attention_2".to_string(),
            reason: if is_cpu {
                "FlashAttention-2 requires CUDA compute capability >= 8.0 (unavailable on CPU)"
                    .to_string()
            } else {
                format!(
                    "FlashAttention-2 requires compute capability >= 8.0 (excluded on '{}')",
                    hardware.architecture
                )
            },
            tier: OptimizationTier::Tier2GpuCompute,
        });
    }

    // --- Tier 3: Experimental / Memory-Tradeoff / Protocol-Guarded ---
    if !is_cpu && is_low_vram {
        recommendations.push(Recommendation {
            technique: "activation_checkpointing".to_string(),
            title: "Selective activation checkpointing for VRAM headroom".to_string(),
            tier: OptimizationTier::Tier3Experimental,
            risk: RiskLevel::Experimental,
            rationale:
                "Detected <= 8 GiB VRAM; recomputation prevents OOM on deeper UNet/DDPM batches."
                    .to_string(),
            requires_validation: true,
            preserves_protocol: true,
            expected_impact: "Lowers peak VRAM at a slight compute recomputation cost".to_string(),
            measured_speedup: None,
        });
    }

    if !is_cpu && is_hopper_or_newer {
        recommendations.push(Recommendation {
            technique: "fp8_transformer_engine".to_string(),
            title: "FP8 Transformer Engine mixed precision".to_string(),
            tier: OptimizationTier::Tier3Experimental,
            risk: RiskLevel::Experimental,
            rationale: "Hopper SM 9.0 provides native FP8 Tensor Core instructions.".to_string(),
            requires_validation: true,
            preserves_protocol: true,
            expected_impact: "Higher Tensor Core throughput on transformer linear layers"
                .to_string(),
            measured_speedup: None,
        });
    } else {
        excluded.push(ExcludedTechnique {
            technique: "fp8_transformer_engine".to_string(),
            reason: format!(
                "FP8 Transformer Engine requires Hopper (SM >= 9.0), unavailable on '{}'",
                hardware.architecture
            ),
            tier: OptimizationTier::Tier3Experimental,
        });
    }

    if effective_preserve {
        excluded.push(ExcludedTechnique {
            technique: "batch_size_and_lr_rescaling".to_string(),
            reason: "Excluded to preserve training protocol (alters optimization trajectory)"
                .to_string(),
            tier: OptimizationTier::Tier3Experimental,
        });
        excluded.push(ExcludedTechnique {
            technique: "optimizer_or_loss_substitution".to_string(),
            reason: "Excluded to preserve training protocol (alters scientific objective)"
                .to_string(),
            tier: OptimizationTier::Tier3Experimental,
        });
    }

    RecommendationReport {
        hardware_architecture: hardware.architecture.clone(),
        gpu_model: hardware.gpu_model.clone(),
        workload_kind: workload_kind.map(str::to_string),
        preserve_protocol: effective_preserve,
        recommendations,
        excluded,
        notes,
    }
}

fn parse_compute_capability(cc: &str) -> Option<(u32, u32)> {
    let mut parts = cc.trim().split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    Some((major, minor))
}
