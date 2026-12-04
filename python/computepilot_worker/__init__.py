"""ComputePilot V2 Python execution, profiling, benchmarking, and validation worker."""

from computepilot_worker.benchmark import (
    detect_thermal_drift,
    run_aa_noise_control,
    run_benchmark,
    run_interleaved_ab,
)
from computepilot_worker.harness import (
    WorkloadHarness,
    ZeroTouchCommandHarness,
    load_harness,
)
from computepilot_worker.profiler import profile_workload
from computepilot_worker.protocol import process_request, redact_obj, redact_secrets
from computepilot_worker.torch_adapter import (
    AdapterContext,
    configure_adapter,
    get_dataloader_kwargs,
)
from computepilot_worker.validation import (
    compute_assd,
    compute_dsc,
    compute_hd95,
    compute_nsd,
    evaluate_segmentation_metrics,
    run_validation,
)

__all__ = [
    "AdapterContext",
    "WorkloadHarness",
    "ZeroTouchCommandHarness",
    "compute_assd",
    "compute_dsc",
    "compute_hd95",
    "compute_nsd",
    "configure_adapter",
    "detect_thermal_drift",
    "evaluate_segmentation_metrics",
    "get_dataloader_kwargs",
    "load_harness",
    "process_request",
    "profile_workload",
    "redact_obj",
    "redact_secrets",
    "run_aa_noise_control",
    "run_benchmark",
    "run_interleaved_ab",
    "run_validation",
]
