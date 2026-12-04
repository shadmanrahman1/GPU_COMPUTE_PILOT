"""CLI entrypoint for `python -m computepilot_worker`."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from computepilot_worker.protocol import (
    GpuNotAuthorizedError,
    dispatch_action,
    handle_probe,
    redact_secrets,
    safe_json_dumps,
    serve_stdin,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="computepilot_worker",
        description="ComputePilot V2 PyTorch execution, profiling, benchmark, and validation worker.",
    )
    parser.add_argument(
        "--stdin-json",
        action="store_true",
        help="Read single JSON or JSONL request(s) from stdin and write JSON response(s) to stdout.",
    )

    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("probe", help="Inspect Python, PyTorch, CPU, and CUDA capabilities.")

    prof_p = subparsers.add_parser("profile", help="Profile a WorkloadHarness with torch.profiler.")
    prof_p.add_argument("--workload", required=True, help="Path to workload .py or module spec.")
    prof_p.add_argument("--technique", default="baseline")
    prof_p.add_argument("--device", default="auto")
    prof_p.add_argument("--gpu-authorized", action="store_true", help="Explicitly authorize CUDA execution.")
    prof_p.add_argument("--max-duration-sec", type=float, default=None, help="Hard duration budget in seconds.")
    prof_p.add_argument("--max-cost-usd", type=float, default=None, help="Hard cost budget in USD.")
    prof_p.add_argument("--batch-size", type=int, default=None)
    prof_p.add_argument("--warmup-steps", type=int, default=1)
    prof_p.add_argument("--profile-steps", type=int, default=3)
    prof_p.add_argument("--seed", type=int, default=42)

    bench_p = subparsers.add_parser("benchmark", help="Benchmark a WorkloadHarness.")
    bench_p.add_argument("--workload", required=True, help="Path to workload .py or module spec.")
    bench_p.add_argument("--technique", default="baseline")
    bench_p.add_argument("--plan-id", default="plan-local")
    bench_p.add_argument("--run-id", default=None)
    bench_p.add_argument("--role", default="baseline")
    bench_p.add_argument("--device", default="auto")
    bench_p.add_argument("--gpu-authorized", action="store_true", help="Explicitly authorize CUDA execution.")
    bench_p.add_argument("--max-duration-sec", type=float, default=None, help="Hard duration budget in seconds.")
    bench_p.add_argument("--max-cost-usd", type=float, default=None, help="Hard cost budget in USD.")
    bench_p.add_argument("--batch-size", type=int, default=None)
    bench_p.add_argument("--warmup-steps", type=int, default=2)
    bench_p.add_argument("--steps", type=int, default=8)
    bench_p.add_argument("--seed", type=int, default=42)
    bench_p.add_argument("--include-profiler", action="store_true")

    val_p = subparsers.add_parser("validate", help="Run G0-G4 validation comparing candidate vs baseline.")
    val_p.add_argument("--workload", required=True, help="Path to workload .py or module spec.")
    val_p.add_argument("--candidate", required=True, help="Candidate technique name.")
    val_p.add_argument("--baseline", default="baseline", help="Baseline technique name.")
    val_p.add_argument("--run-id", default="run-candidate")
    val_p.add_argument("--baseline-run-id", default="run-baseline")
    val_p.add_argument("--device", default="auto")
    val_p.add_argument("--gpu-authorized", action="store_true", help="Explicitly authorize CUDA execution.")
    val_p.add_argument("--max-duration-sec", type=float, default=None, help="Hard duration budget in seconds.")
    val_p.add_argument("--max-cost-usd", type=float, default=None, help="Hard cost budget in USD.")
    val_p.add_argument("--batch-size", type=int, default=None)
    val_p.add_argument("--seed", type=int, default=42)
    val_p.add_argument("--g3-steps", type=int, default=5)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.stdin_json or (args.command is None and not sys.stdin.isatty()):
        return serve_stdin()

    if args.command == "probe":
        print(safe_json_dumps(handle_probe(), indent=2))
        return 0

    try:
        if args.command == "profile":
            out = dispatch_action(
                "profile",
                {
                    "workload": args.workload,
                    "technique": args.technique,
                    "device": args.device,
                    "gpu_authorized": args.gpu_authorized,
                    "max_duration_sec": args.max_duration_sec,
                    "max_cost_usd": args.max_cost_usd,
                    "batch_size": args.batch_size,
                    "warmup_steps": args.warmup_steps,
                    "profile_steps": args.profile_steps,
                    "seed": args.seed,
                },
            )
            print(safe_json_dumps(out, indent=2))
            return 0

        if args.command == "benchmark":
            out = dispatch_action(
                "benchmark",
                {
                    "mode": "single",
                    "workload": args.workload,
                    "technique": args.technique,
                    "plan_id": args.plan_id,
                    "run_id": args.run_id,
                    "role": args.role,
                    "device": args.device,
                    "gpu_authorized": args.gpu_authorized,
                    "max_duration_sec": args.max_duration_sec,
                    "max_cost_usd": args.max_cost_usd,
                    "batch_size": args.batch_size,
                    "warmup_steps": args.warmup_steps,
                    "steps": args.steps,
                    "seed": args.seed,
                    "include_profiler": args.include_profiler,
                },
            )
            print(safe_json_dumps(out, indent=2))
            return 0 if out["status"] == "completed" else 1

        if args.command == "validate":
            out = dispatch_action(
                "validate",
                {
                    "workload": args.workload,
                    "candidate_technique": args.candidate,
                    "baseline_technique": args.baseline,
                    "run_id": args.run_id,
                    "baseline_run_id": args.baseline_run_id,
                    "device": args.device,
                    "gpu_authorized": args.gpu_authorized,
                    "max_duration_sec": args.max_duration_sec,
                    "max_cost_usd": args.max_cost_usd,
                    "batch_size": args.batch_size,
                    "seed": args.seed,
                    "g3_steps": args.g3_steps,
                },
            )
            print(safe_json_dumps(out, indent=2))
            return 0 if out["overall_status"] in ("accepted", "provisional_candidate") else 1
    except GpuNotAuthorizedError as exc:
        print(safe_json_dumps({"error": {"code": "GPU_NOT_AUTHORIZED", "message": redact_secrets(str(exc))}}), file=sys.stderr)
        return 1
    except Exception as exc:
        print(safe_json_dumps({"error": {"code": "EXECUTION_ERROR", "message": redact_secrets(str(exc))}}), file=sys.stderr)
        return 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
