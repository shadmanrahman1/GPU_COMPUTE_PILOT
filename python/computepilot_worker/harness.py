"""Workload harnesses (Level 1 zero-touch command wrapper and Level 2 PyTorch ABC)."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer

DEFAULT_ALLOWED_EXECUTABLES: tuple[str, ...] = (
    "python",
    "python3",
    ".venv/bin/python",
    ".venv/bin/python3",
    sys.executable,
)

DEFAULT_ALLOWED_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "PYTHONPATH",
    "HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
)

_SHELL_INJECTION_RE = re.compile(r"[;&|`$><\n\r]")
_SENSITIVE_ENV_KEY_RE = re.compile(
    r"(api[_-]?key|secret|token|password|passwd|credential|auth[_-]?header)",
    re.IGNORECASE,
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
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


def _default_project_root() -> Path:
    env_root = os.environ.get("COMPUTEPILOT_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


def _is_protected_path(path: Path) -> bool:
    norm = path.as_posix().replace("\\", "/").lower()
    if "/mnt/f/skill_work/code/track_a" in norm:
        return True
    parts = [p.lower() for p in path.parts]
    for seg in _PROTECTED_DIR_SEGMENTS:
        if seg in parts:
            return True
    if any(norm.endswith(ext) for ext in _PROTECTED_EXTENSIONS):
        return True
    return False


def redact_text(text: str, replacement: str = "[REDACTED]") -> str:
    """Redact sensitive tokens and key-value secrets from text output."""
    if not text:
        return text
    out = text
    for pat in _SECRET_PATTERNS:
        out = pat.sub(replacement, out)
    return out


class ZeroTouchCommandHarness:
    """Level 1 harness wrapping an arbitrary training command with allowlist, env scrub, & timeout guards."""

    def __init__(
        self,
        allowed_executables: Sequence[str] | None = None,
        timeout_sec: float = 300.0,
        cwd: str | Path | None = None,
        *,
        allow_inline_code: bool = False,
        allowed_root: str | Path | None = None,
    ) -> None:
        base_allowed = list(allowed_executables or DEFAULT_ALLOWED_EXECUTABLES)
        self.allowed_executables: set[str] = set(base_allowed)
        self.allowed_basenames: set[str] = {Path(p).name for p in base_allowed}
        self.timeout_sec = float(timeout_sec)
        self.cwd = str(cwd) if cwd is not None else None
        self.allow_inline_code = bool(allow_inline_code)
        self.allowed_root = Path(allowed_root).resolve() if allowed_root is not None else _default_project_root()

    def _resolve_executable(self, exe: str) -> str:
        exe_name = Path(exe).name
        if exe not in self.allowed_executables and exe_name not in self.allowed_basenames:
            raise PermissionError(
                f"Executable {exe!r} is not in allowed_executables: {sorted(self.allowed_executables)}"
            )

        if "/" in exe or "\\" in exe or os.path.isabs(exe):
            cand = Path(exe)
            if not cand.is_absolute():
                base = Path(self.cwd) if self.cwd is not None else self.allowed_root
                cand = base / cand
            resolved = str(cand.resolve())
        else:
            found = shutil.which(exe)
            if not found:
                raise PermissionError(f"Executable {exe!r} could not be resolved on PATH.")
            resolved = str(Path(found).resolve())

        if not (os.path.isfile(resolved) and os.access(resolved, os.X_OK)):
            raise PermissionError(f"Resolved executable {resolved!r} is not an executable file.")
        return resolved

    def _validate_command(self, command: str | Sequence[str]) -> list[str]:
        if isinstance(command, str):
            if _SHELL_INJECTION_RE.search(command):
                raise ValueError("Rejected command containing disallowed shell metacharacters.")
            argv = shlex.split(command)
        else:
            argv = [str(part) for part in command]
            for part in argv:
                if "\x00" in part:
                    raise ValueError("Rejected argument containing NUL byte.")
                if not self.allow_inline_code and _SHELL_INJECTION_RE.search(part):
                    raise ValueError(f"Rejected argument containing disallowed shell metacharacters: {part!r}")
            if argv and _SHELL_INJECTION_RE.search(argv[0]):
                raise ValueError(f"Rejected executable containing shell metacharacters: {argv[0]!r}")

        if not argv:
            raise ValueError("Command must not be empty.")

        resolved_exe = self._resolve_executable(argv[0])

        if not self.allow_inline_code:
            expect_mod_name = False
            for part in argv[1:]:
                if expect_mod_name:
                    expect_mod_name = False
                    break
                if part == "--":
                    break
                if part == "-m":
                    expect_mod_name = True
                    continue
                if part == "-" or part in ("-c", "-e", "--eval", "--command"):
                    raise PermissionError(
                        f"Inline interpreter code flag {part!r} is rejected unless explicitly allowlisted."
                    )
                if part.startswith("-") and not part.startswith("--") and ("c" in part[1:] or "e" in part[1:]):
                    raise PermissionError(
                        f"Inline interpreter code flag {part!r} is rejected unless explicitly allowlisted."
                    )
                if not part.startswith("-"):
                    break

        return [resolved_exe, *argv[1:]]

    def _build_scrubbed_env(self, extra_env: Mapping[str, str] | None) -> dict[str, str]:
        scrubbed: dict[str, str] = {}
        for k, v in os.environ.items():
            if k in DEFAULT_ALLOWED_ENV_KEYS:
                scrubbed[k] = v
            elif k.startswith("COMPUTEPILOT_") and not _SENSITIVE_ENV_KEY_RE.search(k):
                scrubbed[k] = v

        if extra_env:
            for k, v in extra_env.items():
                ks = str(k)
                vs = str(v)
                if "\x00" in ks or "\x00" in vs:
                    raise ValueError("Rejected NUL byte in environment variable.")
                scrubbed[ks] = vs
        return scrubbed

    def run(
        self,
        command: str | Sequence[str],
        env: Mapping[str, str] | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Execute an allowlisted command without a shell and return timing + redacted output."""
        argv = self._validate_command(command)
        eff_timeout = float(timeout_sec if timeout_sec is not None else self.timeout_sec)
        if eff_timeout <= 0:
            raise ValueError("timeout_sec must be > 0.")
        run_env = self._build_scrubbed_env(env)

        t0 = time.perf_counter()
        timed_out = False
        try:
            proc = subprocess.run(
                argv,
                cwd=self.cwd,
                env=run_env,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                shell=False,
                check=False,
            )
            exit_code = proc.returncode
            stdout = redact_text(proc.stdout or "")
            stderr = redact_text(proc.stderr or "")
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = -1
            stdout = redact_text((exc.stdout or "") if isinstance(exc.stdout, str) else "")
            stderr = redact_text((exc.stderr or "") if isinstance(exc.stderr, str) else "")
        wall_clock_sec = time.perf_counter() - t0

        return {
            "command": argv,
            "exit_code": exit_code,
            "ok": (exit_code == 0 and not timed_out),
            "timed_out": timed_out,
            "wall_clock_sec": wall_clock_sec,
            "stdout": stdout,
            "stderr": stderr,
        }


class WorkloadHarness(ABC):
    """Level 2 deterministic PyTorch workload harness interface."""

    name: str = "workload"
    kind: str = "custom"
    default_batch_size: int = 4

    def seed_everything(self, seed: int) -> None:
        """Deterministically seed Python, NumPy, PyTorch CPU, and CUDA RNGs."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

    @abstractmethod
    def build_model(self, device: torch.device | str) -> nn.Module:
        """Construct and place the model on `device`."""

    def build_optimizer(
        self,
        model: nn.Module,
        technique_cfg: dict[str, Any] | None = None,
    ) -> Optimizer:
        """Build the optimizer, delegating fused AdamW handling when configured."""
        from computepilot_worker.torch_adapter import build_optimizer_with_adapter

        lr = float((technique_cfg or {}).get("lr", 1e-3))
        return build_optimizer_with_adapter(model, technique_cfg=technique_cfg, lr=lr)

    @abstractmethod
    def get_fixed_batch(
        self,
        batch_size: int,
        seed: int,
        device: torch.device | str,
    ) -> Any:
        """Generate a deterministic fixed input/target batch (including diffusion fixtures if needed)."""

    @abstractmethod
    def train_step(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        batch: Any,
        adapter_ctx: Any = None,
    ) -> dict[str, torch.Tensor]:
        """Run one forward + backward + optimizer step and return {'loss': Tensor, 'output': Tensor}."""

    def evaluate_scientific(
        self,
        model: nn.Module,
        device: torch.device | str,
    ) -> dict[str, Any] | None:
        """Optional domain/scientific validation hook (e.g., DSC/HD95/ASSD/NSD)."""
        return None


def _find_harness_in_module(mod: Any, class_name: str | None = None) -> WorkloadHarness:
    if class_name:
        cls = getattr(mod, class_name)
        if not (inspect.isclass(cls) and issubclass(cls, WorkloadHarness)):
            raise TypeError(f"{class_name} in {mod.__name__} is not a WorkloadHarness subclass.")
        return cls()

    factory = getattr(mod, "get_harness", None)
    if callable(factory):
        inst = factory()
        if isinstance(inst, WorkloadHarness):
            return inst

    explicit_cls = getattr(mod, "HARNESS_CLASS", None)
    if inspect.isclass(explicit_cls) and issubclass(explicit_cls, WorkloadHarness):
        return explicit_cls()

    candidates: list[type[WorkloadHarness]] = []
    for _, obj in inspect.getmembers(mod, inspect.isclass):
        if (
            issubclass(obj, WorkloadHarness)
            and obj is not WorkloadHarness
            and not inspect.isabstract(obj)
            and obj.__module__ == mod.__name__
        ):
            candidates.append(obj)

    if not candidates:
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if (
                issubclass(obj, WorkloadHarness)
                and obj is not WorkloadHarness
                and not inspect.isabstract(obj)
            ):
                candidates.append(obj)

    if not candidates:
        raise ValueError(f"No concrete WorkloadHarness subclass found in {mod.__name__}.")
    return candidates[0]()


def load_harness(
    module_path_or_spec: str | Path,
    allowed_root: str | Path | None = None,
) -> WorkloadHarness:
    """Load a WorkloadHarness from a .py file path or Python module spec inside allowed_root."""
    spec_str = str(module_path_or_spec).strip()
    if not spec_str:
        raise ValueError("Workload spec must not be empty.")
    class_name: str | None = None

    # Split ':ClassName' without breaking Windows-like drive prefixes if any
    if ":" in spec_str:
        left, right = spec_str.rsplit(":", 1)
        if left and right and not right.startswith(("/", "\\")):
            spec_str, class_name = left, right

    eff_root = Path(allowed_root).resolve() if allowed_root is not None else _default_project_root()
    candidate_path = Path(spec_str)
    is_path_like = (
        candidate_path.suffix == ".py"
        or "/" in spec_str
        or "\\" in spec_str
        or candidate_path.exists()
    )

    if is_path_like:
        if _is_protected_path(candidate_path):
            raise PermissionError(f"Refusing to load workload from protected path: {candidate_path}")

        if not candidate_path.is_absolute():
            cwd_cand = Path.cwd() / candidate_path
            root_cand = eff_root / candidate_path
            candidate_path = cwd_cand if cwd_cand.exists() else root_cand

        resolved = candidate_path.resolve()
        if _is_protected_path(resolved):
            raise PermissionError(f"Refusing to load workload from protected path: {resolved}")
        if not resolved.is_relative_to(eff_root):
            raise PermissionError(
                f"Refusing to load workload outside allowed project root ({eff_root}): {resolved}"
            )
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"Workload file not found: {resolved}")

        parent_str = str(resolved.parent)
        if parent_str not in sys.path:
            sys.path.insert(0, parent_str)
        mod_name = f"_computepilot_workload_{abs(hash(str(resolved)))}"
        loader_spec = importlib.util.spec_from_file_location(mod_name, str(resolved))
        if loader_spec is None or loader_spec.loader is None:
            raise ImportError(f"Could not create module spec for {resolved}")
        module = importlib.util.module_from_spec(loader_spec)
        sys.modules[mod_name] = module
        loader_spec.loader.exec_module(module)
        return _find_harness_in_module(module, class_name=class_name)

    if any(seg in spec_str.lower().split(".") for seg in _PROTECTED_DIR_SEGMENTS):
        raise PermissionError(f"Refusing to import workload from protected module path: {spec_str}")

    found_spec = importlib.util.find_spec(spec_str)
    if found_spec is not None and found_spec.origin and found_spec.origin not in ("built-in", "frozen"):
        origin_path = Path(found_spec.origin).resolve()
        if _is_protected_path(origin_path):
            raise PermissionError(f"Refusing to load workload from protected path: {origin_path}")
        if not origin_path.is_relative_to(eff_root):
            raise PermissionError(
                f"Refusing to import workload module outside allowed root ({eff_root}): {origin_path}"
            )

    module = importlib.import_module(spec_str)
    return _find_harness_in_module(module, class_name=class_name)
