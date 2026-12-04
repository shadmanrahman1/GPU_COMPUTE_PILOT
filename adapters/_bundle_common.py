"""Shared export-bundle generator, path/secret guards, and canonical SHA-256 evidence verifier."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import jsonschema

_SENSITIVE_KEY_RE = re.compile(
    r"(api[_-]?key|secret|token|password|passwd|credential|auth[_-]?header|modal_token|aws_secret)",
    re.IGNORECASE,
)

_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"""(?i)(api[_-]?key|modal_token(?:_id|_secret)?|aws_secret(?:_access_key)?|aws_access_key_id|aws_session_token|[a-z0-9_]*(?:secret|token|password|passwd|auth[_-]?header))\s*[:=]\s*["']?[A-Za-z0-9._/+=-]{6,}["']?"""
    ),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"ak-[A-Za-z0-9_-]{12,}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9._-]{12,}"),
)

_PROTECTED_DIR_SEGMENTS: tuple[str, ...] = (
    "track_a",
    "eval",
    "datasets",
    "data",
    "checkpoints",
    "policies",
    "schemas",
)
_PROTECTED_EXTENSIONS: tuple[str, ...] = (".pt", ".pth", ".safetensors")

CANONICAL_EVIDENCE_FIELDS: tuple[str, ...] = (
    "baseline_run_id",
    "candidate_run_id",
    "environment_fingerprint",
    "evidence_id",
    "gpu_architecture",
    "gpu_model",
    "precision",
    "quality_gate",
    "source_commit",
    "speedup",
    "technique",
    "workload",
)


def _default_evidence_schema_path() -> Path:
    return Path(__file__).resolve().parents[1] / "schemas" / "evidence.schema.json"


def _resolve_symlink_step(cur: Path, depth: int) -> Path:
    if cur.is_symlink():
        try:
            return cur.resolve(strict=True)
        except OSError:
            try:
                target = Path(os.readlink(cur))
            except OSError:
                return cur
            joined = target if target.is_absolute() else (cur.parent / target)
            return _resolve_with_nearest_ancestor(joined, depth + 1)
    if cur.exists():
        try:
            return cur.resolve()
        except OSError:
            return cur
    return cur


def _resolve_with_nearest_ancestor(path: Path, depth: int = 0) -> Path:
    abs_path = path if path.is_absolute() else (Path.cwd() / path)
    if depth >= 16:
        return Path(os.path.normpath(str(abs_path)))

    parts = abs_path.parts
    if abs_path.anchor:
        cur = Path(abs_path.anchor)
        rest = parts[1:]
    else:
        cur = Path(".")
        rest = parts

    for part in rest:
        if part in ("", "."):
            continue
        if part == "..":
            # Resolve prefix symlinks BEFORE collapsing `..` so `link/..` cannot escape a protected target.
            cur = _resolve_symlink_step(cur, depth)
            if cur.parent != cur:
                cur = cur.parent
            continue
        cur = cur / part
        if cur.is_symlink():
            cur = _resolve_symlink_step(cur, depth)

    return _resolve_symlink_step(cur, depth)


def _matches_protected_path(path: Path) -> bool:
    norm = path.as_posix().replace("\\", "/").lower()
    if "/mnt/f/skill_work/code/track_a" in norm:
        return True
    parts = [p.lower() for p in path.parts]
    if any(seg in parts for seg in _PROTECTED_DIR_SEGMENTS):
        return True
    if any(norm.endswith(ext) for ext in _PROTECTED_EXTENSIONS):
        return True
    return False


def assert_path_writable(path: str | Path) -> Path:
    """Reject writes targeting Track_A or protected directories/extensions (with symlink/traversal resolution)."""
    raw = Path(path)
    resolved = _resolve_with_nearest_ancestor(raw)
    if _matches_protected_path(raw) or _matches_protected_path(resolved):
        raise PermissionError(
            f"Refusing to write to protected path: {path!s} (resolved: {resolved!s})"
        )
    return resolved


def _format_canonical_float(val: float) -> str:
    if not math.isfinite(val):
        raise ValueError("Non-finite float is not allowed in canonical JSON payload.")
    if val == 0.0:
        return "0"
    mantissa, exp_str = f"{val:.15e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exp_str)}"


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON deterministically with sorted keys and fixed-decimal float normalization."""
    def _encode(v: Any) -> str:
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            return _format_canonical_float(v)
        if isinstance(v, str):
            return json.dumps(v, ensure_ascii=False, allow_nan=False)
        if isinstance(v, (list, tuple)):
            return "[" + ",".join(_encode(item) for item in v) + "]"
        if isinstance(v, dict):
            items = sorted(v.items(), key=lambda kv: str(kv[0]))
            return (
                "{"
                + ",".join(
                    f"{json.dumps(str(k), ensure_ascii=False, allow_nan=False)}:{_encode(val)}"
                    for k, val in items
                )
                + "}"
            )
        raise TypeError(f"Unsupported type in canonical JSON: {type(v)!r}")

    return _encode(value).encode("utf-8")


def compute_evidence_sha256(record: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest matching Rust `pilot_knowledge::compute_evidence_sha256`."""
    payload = {k: record.get(k) for k in CANONICAL_EVIDENCE_FIELDS}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _redact_secrets_recursive(obj: Any) -> Any:
    if isinstance(obj, str):
        out = obj
        for pat in _SECRET_VALUE_PATTERNS:
            out = pat.sub("[REDACTED]", out)
        return out
    if isinstance(obj, dict):
        cleaned: dict[Any, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            clean_key = _redact_secrets_recursive(key_str) if isinstance(k, str) else k
            if _SENSITIVE_KEY_RE.search(key_str) and v and v != "[REDACTED]":
                cleaned[clean_key] = "[REDACTED]"
            else:
                cleaned[clean_key] = _redact_secrets_recursive(v)
        return cleaned
    if isinstance(obj, list):
        return [_redact_secrets_recursive(item) for item in obj]
    if isinstance(obj, tuple):
        return [_redact_secrets_recursive(item) for item in obj]
    return obj


def sign_evidence_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return a secret-redacted copy of `record` with deterministic `content_sha256` populated."""
    try:
        from computepilot_worker.protocol import redact_obj
        cleaned = redact_obj(record)
    except Exception:
        cleaned = record
    signed = dict(_redact_secrets_recursive(cleaned))
    signed["content_sha256"] = compute_evidence_sha256(signed)
    return signed


def _assert_no_secrets(obj: Any, path: str = "plan") -> None:
    if isinstance(obj, str):
        for pat in _SECRET_VALUE_PATTERNS:
            if pat.search(obj):
                raise ValueError(f"Refusing to embed potential secret value at {path}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            if _SENSITIVE_KEY_RE.search(key_str) and v and v != "[REDACTED]":
                raise ValueError(f"Refusing to embed potential secret at {path}.{k}")
            for pat in _SECRET_VALUE_PATTERNS:
                if pat.search(key_str):
                    raise ValueError(f"Refusing to embed potential secret key at {path}.{k}")
            _assert_no_secrets(v, path=f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_secrets(item, path=f"{path}[{idx}]")


def _build_runner_script(platform_name: str) -> str:
    return f'''"""Self-contained ComputePilot V2 benchmark & signed-evidence runner for {platform_name}."""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import math
import platform
import re
import signal
import threading
import time
import uuid
from pathlib import Path

CANONICAL_EVIDENCE_FIELDS = (
    "baseline_run_id",
    "candidate_run_id",
    "environment_fingerprint",
    "evidence_id",
    "gpu_architecture",
    "gpu_model",
    "precision",
    "quality_gate",
    "source_commit",
    "speedup",
    "technique",
    "workload",
)


_SENSITIVE_KEY_RE = re.compile(
    r"(api[_-]?key|secret|token|password|passwd|credential|auth[_-]?header|modal_token|aws_secret)",
    re.IGNORECASE,
)

_SECRET_VALUE_PATTERNS = (
    re.compile(
        r"""(?i)(api[_-]?key|modal_token(?:_id|_secret)?|aws_secret(?:_access_key)?|aws_access_key_id|aws_session_token|[a-z0-9_]*(?:secret|token|password|passwd|auth[_-]?header))\\s*[:=]\\s*["']?[A-Za-z0-9._/+=-]{{6,}}["']?"""
    ),
    re.compile(r"sk-[A-Za-z0-9_-]{{16,}}"),
    re.compile(r"sk-ant-[A-Za-z0-9_-]{{16,}}"),
    re.compile(r"ghp_[A-Za-z0-9]{{20,}}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{{20,}}"),
    re.compile(r"hf_[A-Za-z0-9]{{16,}}"),
    re.compile(r"AKIA[0-9A-Z]{{16}}"),
    re.compile(r"ak-[A-Za-z0-9_-]{{12,}}"),
    re.compile(r"(?i)Bearer\\s+[A-Za-z0-9._-]{{12,}}"),
)


def _redact_obj(obj):
    if isinstance(obj, str):
        out = obj
        for pat in _SECRET_VALUE_PATTERNS:
            out = pat.sub("[REDACTED]", out)
        return out
    if isinstance(obj, dict):
        cleaned = {{}}
        for k, v in obj.items():
            key_str = str(k)
            clean_key = _redact_obj(key_str) if isinstance(k, str) else k
            if _SENSITIVE_KEY_RE.search(key_str) and v and v != "[REDACTED]":
                cleaned[clean_key] = "[REDACTED]"
            else:
                cleaned[clean_key] = _redact_obj(v)
        return cleaned
    if isinstance(obj, list):
        return [_redact_obj(item) for item in obj]
    if isinstance(obj, tuple):
        return [_redact_obj(item) for item in obj]
    return obj


def _format_canonical_float(val: float) -> str:
    if not math.isfinite(val):
        raise ValueError("Non-finite float is not allowed in canonical JSON payload.")
    if val == 0.0:
        return "0"
    mantissa, exp_str = f"{{val:.15e}}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{{mantissa}}e{{int(exp_str)}}"


def canonical_json_bytes(value) -> bytes:
    def _encode(v) -> str:
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            return _format_canonical_float(v)
        if isinstance(v, str):
            return json.dumps(v, ensure_ascii=False, allow_nan=False)
        if isinstance(v, (list, tuple)):
            return "[" + ",".join(_encode(item) for item in v) + "]"
        if isinstance(v, dict):
            items = sorted(v.items(), key=lambda kv: str(kv[0]))
            return (
                "{{"
                + ",".join(
                    f"{{json.dumps(str(k), ensure_ascii=False, allow_nan=False)}}:{{_encode(val)}}"
                    for k, val in items
                )
                + "}}"
            )
        raise TypeError(f"Unsupported type in canonical JSON: {{type(v)!r}}")

    return _encode(value).encode("utf-8")


def compute_evidence_sha256(record: dict) -> str:
    payload = {{k: record.get(k) for k in CANONICAL_EVIDENCE_FIELDS}}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def compute_environment_fingerprint(torch_mod) -> str:
    meta = {{
        "platform": {platform_name.lower()!r},
        "python": platform.python_version(),
        "torch": torch_mod.__version__,
        "cuda": getattr(torch_mod.version, "cuda", None),
    }}
    canonical = json.dumps(meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@contextlib.contextmanager
def _budget_timer(max_duration_sec: float):
    deadline = time.monotonic() + max_duration_sec
    use_alarm = (
        threading.current_thread() is threading.main_thread()
        and hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
    )
    if not use_alarm:
        yield deadline
        return
    prev = signal.getsignal(signal.SIGALRM)

    def _on_alarm(_signum, _frame):
        raise TimeoutError(f"Bundle runner exceeded max_duration_sec={{max_duration_sec}}s")

    signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, max_duration_sec)
    try:
        yield deadline
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev)


def main() -> None:
    import torch

    plan_path = Path(__file__).resolve().parent / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    target_gpu = str(plan.get("target_gpu", "cpu")).strip().lower()
    gpu_authorized = plan.get("gpu_authorized") is True
    budget = plan.get("budget") or {{}}
    max_duration_sec = float(budget.get("max_duration_sec", 0.0))
    if not math.isfinite(max_duration_sec) or max_duration_sec <= 0:
        raise ValueError(f"Invalid plan budget max_duration_sec: {{max_duration_sec!r}}")

    raw_cost = budget.get("max_cost_usd")
    if raw_cost is not None:
        if isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float)):
            raise ValueError(f"Invalid plan budget max_cost_usd: {{raw_cost!r}}")
        max_cost_usd = float(raw_cost)
        if not math.isfinite(max_cost_usd) or max_cost_usd < 0.0:
            raise ValueError(f"Invalid plan budget max_cost_usd: {{raw_cost!r}}")
    elif gpu_authorized:
        raise PermissionError(
            "Refusing CUDA execution: plan budget max_cost_usd is required when gpu_authorized is True."
        )

    if target_gpu not in ("cpu", "auto") and not gpu_authorized:
        raise PermissionError(
            f"Refusing CUDA execution for target_gpu={{target_gpu!r}}: plan gpu_authorized is False."
        )

    cuda_ok = gpu_authorized and target_gpu != "cpu" and torch.cuda.is_available()
    device = "cuda" if cuda_ok else "cpu"
    gpu_model = torch.cuda.get_device_name(0) if cuda_ok else (platform.processor() or "cpu")
    gpu_arch = "turing" if ("T4" in gpu_model) else ("ada" if "L4" in gpu_model else ("cuda" if cuda_ok else "cpu"))

    wl = plan["workload"]
    wl_id = wl["id"] if isinstance(wl, dict) else str(wl)
    candidate_tech = plan["candidate_techniques"][0]
    uid = uuid.uuid4().hex[:8]
    tolerances = None
    if isinstance(wl, dict) and isinstance(wl.get("scientific_tolerances"), dict):
        tolerances = {{str(k): float(v) for k, v in wl["scientific_tolerances"].items() if v is not None}}

    with _budget_timer(max_duration_sec) as deadline:
        try:
            from computepilot_worker.benchmark import run_aa_noise_control, run_interleaved_ab
            from computepilot_worker.validation import run_validation

            entry = wl["entry_module"] if isinstance(wl, dict) else str(wl)
            aa = run_aa_noise_control(
                entry,
                technique=plan["baseline_technique"],
                plan_id=plan["plan_id"],
                repeats=max(2, int(plan.get("aa_noise_repeats", 2))),
                device=device,
                deadline=deadline,
            )
            ab = run_interleaved_ab(
                entry,
                baseline_technique=plan["baseline_technique"],
                candidate_technique=candidate_tech,
                plan_id=plan["plan_id"],
                rounds=2 if plan.get("interleaved", True) else 1,
                device=device,
                deadline=deadline,
            )
            base_run_id = ab["baseline_runs"][0]["run_id"]
            cand_run_id = ab["candidate_runs"][0]["run_id"]
            val = run_validation(
                entry,
                candidate_technique=candidate_tech,
                baseline_technique=plan["baseline_technique"],
                run_id=cand_run_id,
                baseline_run_id=base_run_id,
                device=device,
                tolerances=tolerances,
                benchmark_ab=ab,
                aa_noise=aa,
                deadline=deadline,
            )
            speedup = val["measured_speedup"]
            quality_gate = {{"overall_status": val["overall_status"], "gates": val["gates"]}}
            if val["overall_status"] == "accepted":
                status = "validated"
            elif val["overall_status"] == "provisional_candidate":
                status = "provisional"
            else:
                status = "failed"
        except ImportError:
            t0 = time.perf_counter()
            x = torch.randn(4, 16, 32, 32, device=device)
            _ = torch.nn.Conv2d(16, 16, 3, padding=1).to(device)(x)
            if cuda_ok:
                torch.cuda.synchronize()
            _ = time.perf_counter() - t0
            speedup = None
            base_run_id = f"{{plan['plan_id']}}-base-{{uid}}"
            cand_run_id = f"{{plan['plan_id']}}-cand-{{uid}}"
            quality_gate = {{"overall_status": "provisional_candidate", "note": "smoke_fallback"}}
            status = "provisional"

    record = {{
        "evidence_id": f"ev-{{plan['plan_id']}}-{{candidate_tech}}-{{uid}}",
        "workload": wl_id,
        "gpu_architecture": gpu_arch,
        "gpu_model": gpu_model,
        "precision": "fp16" if "fp16" in candidate_tech else ("bf16" if "bf16" in candidate_tech else "fp32"),
        "technique": candidate_tech,
        "status": status,
        "baseline_run_id": base_run_id,
        "candidate_run_id": cand_run_id,
        "source_commit": "{platform_name.lower()}-export",
        "environment_fingerprint": compute_environment_fingerprint(torch),
        "speedup": speedup,
        "quality_gate": quality_gate,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z"),
    }}
    record = _redact_obj(record)
    record["content_sha256"] = compute_evidence_sha256(record)
    out_path = Path(__file__).resolve().parent / "evidence.json"
    out_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\\n", encoding="utf-8")
    print(f"Wrote signed evidence receipt to {{out_path}} (sha256={{record['content_sha256']}})")


if __name__ == "__main__":
    main()
'''


def _build_notebook(
    plan_dict: dict[str, Any],
    platform_name: str,
    setup_cmd: str,
    accelerator_note: str,
) -> dict[str, Any]:
    plan_id = plan_dict.get("plan_id", "unknown")
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                f"# ComputePilot V2 — {platform_name} Benchmark Runner\n",
                f"Plan ID: `{plan_id}`\n\n",
                f"Target Accelerator Note: {accelerator_note}\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Check GPU & install dependencies if needed\n",
                "!nvidia-smi || true\n",
                f"{setup_cmd}\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Execute benchmark plan and generate SHA-256 signed evidence.json\n",
                "!python run_benchmark.py\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Inspect generated evidence receipt before downloading\n",
                "import json\n",
                "print(json.dumps(json.loads(open('evidence.json').read()), indent=2))\n",
            ],
        },
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
            "computepilot": {
                "platform": platform_name.lower(),
                "plan_id": plan_id,
            },
        },
        "cells": cells,
    }


def export_platform_bundle(
    plan_dict: dict[str, Any],
    output_dir: str | Path,
    *,
    platform_name: str,
    notebook_filename: str,
    setup_cmd: str,
    accelerator_note: str,
) -> dict[str, Path]:
    """Generate plan.json, run_benchmark.py, and an nbformat-4 .ipynb inside output_dir."""
    _assert_no_secrets(plan_dict)
    assert_path_writable(output_dir)

    out = Path(output_dir)
    plan_path = out / "plan.json"
    script_path = out / "run_benchmark.py"
    nb_path = out / notebook_filename
    for p in (plan_path, script_path, nb_path):
        assert_path_writable(p)

    out.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan_dict, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    script_path.write_text(_build_runner_script(platform_name), encoding="utf-8")
    nb_obj = _build_notebook(plan_dict, platform_name, setup_cmd, accelerator_note)
    nb_path.write_text(json.dumps(nb_obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return {
        "bundle_dir": out,
        "plan_path": plan_path,
        "script_path": script_path,
        "notebook_path": nb_path,
    }


def verify_and_load_evidence(
    evidence_path: str | Path,
    schema_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify canonical SHA-256 signature, string fingerprint, and JSON schema of evidence.json."""
    ev_path = Path(evidence_path)
    if not ev_path.exists():
        raise FileNotFoundError(f"Evidence file not found: {ev_path}")

    record = json.loads(ev_path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError("Evidence JSON root must be an object.")

    _assert_no_secrets(record, path="evidence")

    fp = record.get("environment_fingerprint")
    if not isinstance(fp, str) or not fp.strip():
        raise ValueError("Evidence environment_fingerprint must be a non-empty hex SHA-256 string.")

    expected_sha = compute_evidence_sha256(record)
    actual_sha = str(record.get("content_sha256", "")).lower()
    if actual_sha != expected_sha.lower():
        raise ValueError(
            f"Evidence SHA-256 verification failed: expected {expected_sha}, got {actual_sha}."
        )

    s_path = Path(schema_path) if schema_path is not None else _default_evidence_schema_path()
    schema = json.loads(s_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=record, schema=schema)
    return record
