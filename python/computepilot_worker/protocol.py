"""Structured JSON/JSONL stdin/stdout request/response protocol, auth/budget guards, and secret redaction."""

from __future__ import annotations

import contextlib
import json
import math
import os
import platform
import signal
import sys
import threading
import time
from typing import Any, Iterator, Literal, Mapping, TextIO

import torch
from pydantic import BaseModel, Field

from computepilot_worker.benchmark import (
    run_aa_noise_control,
    run_benchmark,
    run_interleaved_ab,
)
from computepilot_worker.harness import redact_text
from computepilot_worker.profiler import profile_workload
from computepilot_worker.torch_adapter import SUPPORTED_TECHNIQUES
from computepilot_worker.validation import run_validation


class GpuNotAuthorizedError(PermissionError):
    """Raised when CUDA execution is requested without explicit authorization and budget."""


class ErrorDetail(BaseModel):
    code: str
    message: str


class RequestEnvelope(BaseModel):
    request_id: str = Field(..., min_length=1)
    action: Literal["probe", "profile", "benchmark", "validate"]
    payload: dict[str, Any] = Field(default_factory=dict)


class ResponseEnvelope(BaseModel):
    request_id: str
    ok: bool
    result: dict[str, Any] | None = None
    error: ErrorDetail | None = None


def redact_secrets(text: str, replacement: str = "[REDACTED]") -> str:
    """Redact secret tokens, API keys, and passwords from a string."""
    return redact_text(text, replacement=replacement)


def redact_obj(obj: Any, replacement: str = "[REDACTED]") -> Any:
    """Recursively redact secrets in nested dicts, lists, and strings."""
    if isinstance(obj, str):
        return redact_secrets(obj, replacement=replacement)
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key_lower = str(k).lower()
            if any(
                s in key_lower
                for s in (
                    "api_key",
                    "apikey",
                    "secret",
                    "password",
                    "passwd",
                    "auth_token",
                    "access_token",
                    "modal_token",
                    "credential",
                )
            ) and isinstance(v, str) and v:
                out[redact_secrets(str(k), replacement=replacement)] = replacement
            else:
                out[redact_secrets(str(k), replacement=replacement)] = redact_obj(v, replacement=replacement)
        return out
    if isinstance(obj, list):
        return [redact_obj(item, replacement=replacement) for item in obj]
    if isinstance(obj, tuple):
        return [redact_obj(item, replacement=replacement) for item in obj]
    return obj


def sanitize_nonfinite(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None so JSON serialization never emits invalid tokens."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_nonfinite(v) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_nonfinite(v) for v in obj]
    return obj


def safe_json_dumps(obj: Any, **kwargs: Any) -> str:
    """Serialize redacted, finite JSON strictly rejecting NaN/Infinity."""
    cleaned = sanitize_nonfinite(redact_obj(obj))
    return json.dumps(cleaned, allow_nan=False, **kwargs)


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _assert_all_finite(obj: Any, path: str = "request") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float value is not allowed at {path}.")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, path=f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_all_finite(item, path=f"{path}[{idx}]")


def resolve_device_and_budget(payload: Mapping[str, Any]) -> tuple[str, float | None]:
    """Enforce default-deny GPU authorization and validate positive max_duration_sec and max_cost_usd budgets."""
    raw_device = str(payload.get("device", "auto")).strip()
    dev_lower = raw_device.lower()
    plan_obj = payload.get("plan") if isinstance(payload.get("plan"), dict) else {}

    if "gpu_authorized" in payload:
        gpu_authorized = payload["gpu_authorized"] is True
    else:
        gpu_authorized = plan_obj.get("gpu_authorized", False) is True

    raw_dur = payload.get("max_duration_sec")
    if raw_dur is None and isinstance(plan_obj.get("budget"), dict):
        raw_dur = plan_obj["budget"].get("max_duration_sec")

    max_duration_sec: float | None = None
    if raw_dur is not None:
        if isinstance(raw_dur, bool):
            raise ValueError("max_duration_sec must be a finite number > 0.")
        max_duration_sec = float(raw_dur)
        if not math.isfinite(max_duration_sec) or max_duration_sec <= 0:
            raise ValueError("max_duration_sec must be finite and > 0.")

    raw_cost = payload.get("max_cost_usd")
    if raw_cost is None and isinstance(plan_obj.get("budget"), dict):
        raw_cost = plan_obj["budget"].get("max_cost_usd")

    max_cost_usd: float | None = None
    if raw_cost is not None:
        if isinstance(raw_cost, bool):
            raise ValueError("max_cost_usd must be a finite number >= 0.0.")
        max_cost_usd = float(raw_cost)
        if not math.isfinite(max_cost_usd) or max_cost_usd < 0.0:
            raise ValueError("max_cost_usd must be finite and >= 0.0.")

    if gpu_authorized and max_cost_usd is None:
        raise GpuNotAuthorizedError(
            "GPU execution refused (GPU_NOT_AUTHORIZED): requires finite max_cost_usd >= 0.0 when gpu_authorized=True."
        )

    if dev_lower == "cuda" or dev_lower.startswith("cuda:"):
        if not gpu_authorized or max_duration_sec is None or max_duration_sec <= 0:
            raise GpuNotAuthorizedError(
                "CUDA execution refused (GPU_NOT_AUTHORIZED): requires gpu_authorized=True, max_duration_sec > 0, and max_cost_usd >= 0."
            )
        return raw_device, max_duration_sec

    if dev_lower == "auto":
        if not gpu_authorized:
            return "cpu", max_duration_sec
        if torch.cuda.is_available():
            if max_duration_sec is None or max_duration_sec <= 0:
                raise GpuNotAuthorizedError(
                    "CUDA execution via device='auto' refused (GPU_NOT_AUTHORIZED): requires max_duration_sec > 0 and max_cost_usd >= 0."
                )
            return "cuda", max_duration_sec
        return "cpu", max_duration_sec

    if dev_lower == "cpu":
        return "cpu", max_duration_sec

    raise ValueError(f"Unsupported device {raw_device!r}; expected 'cpu', 'cuda', or 'auto'.")


@contextlib.contextmanager
def budget_timeout_context(max_duration_sec: float | None) -> Iterator[float | None]:
    """Enforce hard wall-clock budget via SIGALRM (main thread) and monotonic deadline."""
    if max_duration_sec is None:
        yield None
        return

    deadline = time.monotonic() + max_duration_sec
    use_alarm = (
        threading.current_thread() is threading.main_thread()
        and hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
    )
    if not use_alarm:
        yield deadline
        return

    prev_handler = signal.getsignal(signal.SIGALRM)

    def _on_alarm(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"Worker execution exceeded max_duration_sec={max_duration_sec}s budget.")

    signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, max_duration_sec)
    try:
        yield deadline
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)


def handle_probe(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return local Python/PyTorch/CPU/GPU capability probe."""
    _ = payload
    cuda_avail = torch.cuda.is_available()
    dev_count = torch.cuda.device_count() if cuda_avail else 0
    dev_name = torch.cuda.get_device_name(0) if (cuda_avail and dev_count > 0) else None
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "cuda_device_count": dev_count,
        "cuda_device_name": dev_name,
        "cpu_count": os.cpu_count() or 1,
        "supported_techniques": list(SUPPORTED_TECHNIQUES),
    }


def dispatch_action(action: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a validated worker action with GPU authorization and budget enforcement."""
    if action == "probe":
        return handle_probe(payload)

    if action not in ("profile", "benchmark", "validate"):
        raise ValueError(f"Unsupported action: {action!r}")

    eff_device, max_duration_sec = resolve_device_and_budget(payload)

    with budget_timeout_context(max_duration_sec) as deadline:
        if action == "profile":
            return profile_workload(
                workload=payload["workload"],
                technique=payload.get("technique", "baseline"),
                device=eff_device,
                batch_size=payload.get("batch_size"),
                warmup_steps=int(payload.get("warmup_steps", 1)),
                profile_steps=int(payload.get("profile_steps", 3)),
                seed=int(payload.get("seed", 42)),
                top_k=int(payload.get("top_k", 12)),
                deadline=deadline,
            )

        if action == "benchmark":
            mode = payload.get("mode", "single")
            if mode == "aa_noise":
                return run_aa_noise_control(
                    workload=payload["workload"],
                    technique=payload.get("technique", "baseline"),
                    plan_id=payload.get("plan_id", "plan-local"),
                    repeats=int(payload.get("repeats", 2)),
                    device=eff_device,
                    batch_size=payload.get("batch_size"),
                    warmup_steps=int(payload.get("warmup_steps", 2)),
                    steps=int(payload.get("steps", 8)),
                    seed=int(payload.get("seed", 42)),
                    deadline=deadline,
                )
            if mode == "interleaved_ab":
                return run_interleaved_ab(
                    workload=payload["workload"],
                    baseline_technique=payload.get("baseline_technique", "baseline"),
                    candidate_technique=payload.get("candidate_technique", "channels_last"),
                    plan_id=payload.get("plan_id", "plan-local"),
                    rounds=int(payload.get("rounds", 2)),
                    device=eff_device,
                    batch_size=payload.get("batch_size"),
                    warmup_steps=int(payload.get("warmup_steps", 2)),
                    steps=int(payload.get("steps", 8)),
                    seed=int(payload.get("seed", 42)),
                    deadline=deadline,
                )
            return run_benchmark(
                workload=payload["workload"],
                technique=payload.get("technique", "baseline"),
                plan_id=payload.get("plan_id", "plan-local"),
                run_id=payload.get("run_id"),
                role=payload.get("role", "baseline"),
                device=eff_device,
                batch_size=payload.get("batch_size"),
                warmup_steps=int(payload.get("warmup_steps", 2)),
                steps=int(payload.get("steps", 8)),
                seed=int(payload.get("seed", 42)),
                include_profiler=bool(payload.get("include_profiler", False)),
                aa_noise_cv_pct=payload.get("aa_noise_cv_pct"),
                deadline=deadline,
            )

        if action == "validate":
            return run_validation(
                workload=payload["workload"],
                candidate_technique=payload["candidate_technique"],
                baseline_technique=payload.get("baseline_technique", "baseline"),
                run_id=payload.get("run_id", "run-candidate"),
                baseline_run_id=payload.get("baseline_run_id", "run-baseline"),
                device=eff_device,
                batch_size=payload.get("batch_size"),
                seed=int(payload.get("seed", 42)),
                g3_steps=int(payload.get("g3_steps", 5)),
                tolerances=payload.get("tolerances"),
                benchmark_ab=payload.get("benchmark_ab"),
                aa_noise=payload.get("aa_noise"),
                min_speedup_pct=float(payload.get("min_speedup_pct", 5.0)),
                max_aa_noise_cv_pct=float(payload.get("max_aa_noise_cv_pct", 5.0)),
                deadline=deadline,
            )

    raise ValueError(f"Unsupported action: {action!r}")


def process_request(raw_request: str | dict[str, Any]) -> dict[str, Any]:
    """Process one JSON request string or dict and return a redacted, finite ResponseEnvelope dict."""
    req_id = "unknown"
    try:
        parsed_obj = (
            json.loads(raw_request, parse_constant=_reject_nonfinite_constant)
            if isinstance(raw_request, str)
            else raw_request
        )
        _assert_all_finite(parsed_obj)
        if isinstance(parsed_obj, dict) and "request_id" in parsed_obj:
            req_id = redact_secrets(str(parsed_obj["request_id"]))
        req = RequestEnvelope.model_validate(parsed_obj)
        req_id = redact_secrets(req.request_id)
        result = dispatch_action(req.action, req.payload)
        clean_result = sanitize_nonfinite(redact_obj(result))
        resp = ResponseEnvelope(
            request_id=req_id,
            ok=True,
            result=clean_result,
            error=None,
        )
        return sanitize_nonfinite(redact_obj(resp.model_dump()))
    except KeyError as exc:
        resp = ResponseEnvelope(
            request_id=redact_secrets(req_id),
            ok=False,
            result=None,
            error=ErrorDetail(
                code="MISSING_FIELD",
                message=redact_secrets(f"Missing required payload field: {exc}"),
            ),
        )
        return sanitize_nonfinite(redact_obj(resp.model_dump()))
    except GpuNotAuthorizedError as exc:
        resp = ResponseEnvelope(
            request_id=redact_secrets(req_id),
            ok=False,
            result=None,
            error=ErrorDetail(
                code="GPU_NOT_AUTHORIZED",
                message=redact_secrets(str(exc)),
            ),
        )
        return sanitize_nonfinite(redact_obj(resp.model_dump()))
    except PermissionError as exc:
        resp = ResponseEnvelope(
            request_id=redact_secrets(req_id),
            ok=False,
            result=None,
            error=ErrorDetail(
                code="PERMISSION_DENIED",
                message=redact_secrets(str(exc)),
            ),
        )
        return sanitize_nonfinite(redact_obj(resp.model_dump()))
    except TimeoutError as exc:
        resp = ResponseEnvelope(
            request_id=redact_secrets(req_id),
            ok=False,
            result=None,
            error=ErrorDetail(
                code="TIMEOUT",
                message=redact_secrets(str(exc)),
            ),
        )
        return sanitize_nonfinite(redact_obj(resp.model_dump()))
    except Exception as exc:
        code = "INVALID_REQUEST" if isinstance(exc, (ValueError, json.JSONDecodeError)) else "EXECUTION_ERROR"
        resp = ResponseEnvelope(
            request_id=redact_secrets(req_id),
            ok=False,
            result=None,
            error=ErrorDetail(
                code=code,
                message=redact_secrets(str(exc)),
            ),
        )
        return sanitize_nonfinite(redact_obj(resp.model_dump()))


def serve_stdin(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    """Read single JSON or JSONL requests from stdin and emit redacted finite JSON responses to stdout."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    raw = in_stream.read()
    stripped = raw.strip()
    if not stripped:
        err = process_request("{}")
        out_stream.write(safe_json_dumps(err) + "\n")
        out_stream.flush()
        return 1

    # Try parsing as a single JSON object first (handles pretty-printed multi-line JSON)
    try:
        single = json.loads(stripped, parse_constant=_reject_nonfinite_constant)
        if isinstance(single, dict):
            resp = process_request(single)
            out_stream.write(safe_json_dumps(resp) + "\n")
            out_stream.flush()
            return 0 if resp["ok"] else 1
    except ValueError as exc:
        if not isinstance(exc, json.JSONDecodeError):
            resp = process_request(stripped)
            out_stream.write(safe_json_dumps(resp) + "\n")
            out_stream.flush()
            return 1

    # Fallback: treat as JSONL (one JSON request per non-empty line)
    any_failed = False
    for line in stripped.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        resp = process_request(line_s)
        if not resp["ok"]:
            any_failed = True
        out_stream.write(safe_json_dumps(resp) + "\n")
    out_stream.flush()
    return 1 if any_failed else 0
