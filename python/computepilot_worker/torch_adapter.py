"""Tier 1 & Tier 2 PyTorch optimization adapter preserving model architecture and training math."""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch
import torch.nn as nn
from torch.optim import Optimizer

SUPPORTED_TECHNIQUES: tuple[str, ...] = (
    "baseline",
    "eager_fp32",
    "dataloader_prefetch",
    "amp_fp16",
    "amp_bf16",
    "tf32",
    "channels_last",
    "fused_adamw",
    "torch_compile",
)

TECHNIQUE_ALIASES: dict[str, str] = {
    "tf32_matmul": "tf32",
    "bf16_tensor_core": "amp_bf16",
    "fp16_amp": "amp_fp16",
}


def parse_technique_spec(
    technique: str | list[str] | dict[str, Any] | None,
) -> tuple[str, list[str], dict[str, Any]]:
    """Normalize a technique name, composite spec, or dict into (canonical_name, flags, cfg)."""
    cfg: dict[str, Any] = {}
    if technique is None:
        return "baseline", ["baseline"], cfg
    if isinstance(technique, dict):
        cfg = dict(technique)
        raw = cfg.get("technique") or cfg.get("name") or "baseline"
    elif isinstance(technique, list):
        raw = "+".join(str(x).strip() for x in technique if str(x).strip()) or "baseline"
    else:
        raw = str(technique).strip() or "baseline"

    raw_parts = [p.strip() for p in raw.replace(",", "+").split("+") if p.strip()]
    if not raw_parts or raw_parts == ["eager_fp32"]:
        return raw, ["baseline"], cfg

    parts = [TECHNIQUE_ALIASES.get(p.lower(), p) for p in raw_parts]
    canonical = "+".join(parts)
    return canonical, parts, cfg


def get_dataloader_kwargs(
    technique_cfg: dict[str, Any] | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Return optimized PyTorch DataLoader kwargs when dataloader_prefetch is active."""
    cfg = technique_cfg or {}
    _, flags, inner_cfg = parse_technique_spec(cfg.get("technique", cfg))
    merged = {**inner_cfg, **cfg}
    prefetch_enabled = "dataloader_prefetch" in flags or bool(merged.get("dataloader_prefetch", False))
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"

    if not prefetch_enabled:
        return {
            "pin_memory": False,
            "num_workers": 0,
            "persistent_workers": False,
            "non_blocking": False,
        }

    num_workers = int(merged.get("num_workers", 2))
    kwargs: dict[str, Any] = {
        "pin_memory": bool(merged.get("pin_memory", is_cuda)),
        "num_workers": num_workers,
        "persistent_workers": bool(merged.get("persistent_workers", num_workers > 0)),
        "non_blocking": bool(merged.get("non_blocking", is_cuda)),
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = int(merged.get("prefetch_factor", 2))
    return kwargs


def build_optimizer_with_adapter(
    model: nn.Module,
    technique_cfg: dict[str, Any] | None = None,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
) -> Optimizer:
    """Build AdamW optimizer, using fused=True on CUDA when fused_adamw is enabled."""
    cfg = technique_cfg or {}
    _, flags, inner_cfg = parse_technique_spec(cfg.get("technique", cfg))
    merged = {**inner_cfg, **cfg}
    use_fused = "fused_adamw" in flags or bool(merged.get("fused_adamw", False))
    eff_lr = float(merged.get("lr", lr))
    eff_wd = float(merged.get("weight_decay", weight_decay))

    params = [p for p in model.parameters() if p.requires_grad]
    has_cuda = any(p.is_cuda for p in params)

    if use_fused and has_cuda:
        try:
            return torch.optim.AdamW(params, lr=eff_lr, weight_decay=eff_wd, fused=True)
        except Exception:
            pass

    return torch.optim.AdamW(params, lr=eff_lr, weight_decay=eff_wd)


def _has_4d_params(model: nn.Module) -> bool:
    return any(p.ndim == 4 for p in model.parameters())


@dataclass
class AdapterContext:
    """Runtime execution context encapsulating Tier 1 / Tier 2 PyTorch optimizations."""

    technique: str
    flags: list[str]
    device: torch.device
    cfg: dict[str, Any] = field(default_factory=dict)
    applied_technique: str = "baseline"
    amp_enabled: bool = False
    amp_dtype: torch.dtype | None = None
    scaler: Any = None
    channels_last: bool = False
    non_blocking: bool = False
    tf32_enabled: bool = False
    fused_adamw_requested: bool = False
    fused_adamw_applied: bool = False
    torch_compile_requested: bool = False
    torch_compile_applied: bool = False
    compile_time_sec: float = 0.0
    _compile_measured: bool = False
    _saved_tf32_state: tuple[bool, bool, str] | None = None
    dataloader_kwargs: dict[str, Any] = field(default_factory=dict)
    applied_optimizations: list[str] = field(default_factory=list)
    fallback_notes: list[str] = field(default_factory=list)

    def __enter__(self) -> "AdapterContext":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.restore()

    @contextlib.contextmanager
    def execution_scope(self) -> Iterator["AdapterContext"]:
        """Ensure global PyTorch backend flags (TF32/matmul precision) are restored after a trial."""
        try:
            yield self
        finally:
            self.restore()

    def restore(self) -> None:
        """Restore any global TF32 / float32 matmul precision flags saved before this trial."""
        if self._saved_tf32_state is not None:
            prev_matmul_tf32, prev_cudnn_tf32, prev_precision = self._saved_tf32_state
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            torch.set_float32_matmul_precision(prev_precision)
            self._saved_tf32_state = None

    @contextlib.contextmanager
    def autocast(self) -> Iterator[None]:
        """Enter device-appropriate autocast context if AMP is active."""
        if self.amp_enabled and self.amp_dtype is not None:
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                yield
        else:
            yield

    def prepare_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Move tensor to target device with optional non_blocking and channels_last formatting."""
        out = tensor
        if out.device != self.device:
            out = out.to(self.device, non_blocking=self.non_blocking)
        if self.channels_last and out.ndim == 4 and out.is_floating_point():
            out = out.contiguous(memory_format=torch.channels_last)
        return out

    def prepare_batch(self, batch: Any) -> Any:
        """Recursively prepare tensors inside a dict/tuple/list batch."""
        if isinstance(batch, torch.Tensor):
            return self.prepare_tensor(batch)
        if isinstance(batch, dict):
            return {k: self.prepare_batch(v) for k, v in batch.items()}
        if isinstance(batch, tuple):
            return tuple(self.prepare_batch(v) for v in batch)
        if isinstance(batch, list):
            return [self.prepare_batch(v) for v in batch]
        return batch

    def backward_and_step(self, loss: torch.Tensor, optimizer: Optimizer) -> None:
        """Execute backward pass and optimizer step, using GradScaler when active."""
        optimizer.zero_grad(set_to_none=True)
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            loss.backward()
            optimizer.step()

    def run_step(self, step_fn: Any) -> Any:
        """Execute a step function, separately capturing first-step compile time if compiled."""
        if self.torch_compile_applied and not self._compile_measured:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            out = step_fn()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.compile_time_sec += time.perf_counter() - t0
            self._compile_measured = True
            return out
        return step_fn()

    def metadata(self) -> dict[str, Any]:
        """Return structured metadata describing requested vs applied optimizations."""
        return {
            "technique": self.technique,
            "applied_technique": self.applied_technique,
            "flags": list(self.flags),
            "device": str(self.device),
            "applied_optimizations": list(self.applied_optimizations),
            "fallback_notes": list(self.fallback_notes),
            "amp_enabled": self.amp_enabled,
            "amp_dtype": str(self.amp_dtype) if self.amp_dtype is not None else None,
            "channels_last": self.channels_last,
            "non_blocking": self.non_blocking,
            "tf32_enabled": self.tf32_enabled,
            "fused_adamw_applied": self.fused_adamw_applied,
            "torch_compile_applied": self.torch_compile_applied,
            "compile_time_sec": round(self.compile_time_sec, 6),
            "dataloader_kwargs": dict(self.dataloader_kwargs),
        }


def configure_adapter(
    model: nn.Module,
    technique: str | list[str] | dict[str, Any] | None,
    device: torch.device | str,
) -> tuple[nn.Module, AdapterContext]:
    """Apply Tier 1 & Tier 2 optimizations safely to `model` and return (model, AdapterContext)."""
    dev = torch.device(device)
    canonical, flags, cfg = parse_technique_spec(technique)
    is_cuda = dev.type == "cuda"

    ctx = AdapterContext(
        technique=canonical,
        flags=flags,
        device=dev,
        cfg=cfg,
        dataloader_kwargs=get_dataloader_kwargs({"technique": canonical, **cfg}, device=dev),
    )

    if flags == ["baseline"]:
        base_label = "eager_fp32" if canonical == "eager_fp32" else "baseline"
        ctx.applied_optimizations.append(base_label)
        ctx.applied_technique = base_label
        return model, ctx

    try:
        if "dataloader_prefetch" in flags:
            ctx.non_blocking = bool(ctx.dataloader_kwargs.get("non_blocking", False))
            ctx.applied_optimizations.append("dataloader_prefetch")
            if not is_cuda:
                ctx.fallback_notes.append(
                    "dataloader_prefetch on CPU: pin_memory=False and non_blocking=False."
                )

        if "tf32" in flags:
            if is_cuda:
                ctx._saved_tf32_state = (
                    bool(torch.backends.cuda.matmul.allow_tf32),
                    bool(torch.backends.cudnn.allow_tf32),
                    str(torch.get_float32_matmul_precision()),
                )
                torch.set_float32_matmul_precision("high")
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                ctx.tf32_enabled = True
                ctx.applied_optimizations.append("tf32")
            else:
                ctx.fallback_notes.append("tf32 skipped on CPU (CUDA-only tensor core mode).")

        if "amp_fp16" in flags:
            if is_cuda:
                ctx.amp_enabled = True
                ctx.amp_dtype = torch.float16
                ctx.scaler = torch.amp.GradScaler("cuda")
                ctx.applied_optimizations.append("amp_fp16")
            else:
                ctx.fallback_notes.append(
                    "amp_fp16 unsupported on CPU; falling back to fp32 execution."
                )

        if "amp_bf16" in flags:
            if is_cuda:
                bf16_ok = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
                if bf16_ok:
                    ctx.amp_enabled = True
                    ctx.amp_dtype = torch.bfloat16
                    ctx.applied_optimizations.append("amp_bf16")
                else:
                    ctx.fallback_notes.append(
                        "amp_bf16 unsupported on this CUDA GPU; falling back to fp32."
                    )
            else:
                try:
                    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                        _ = torch.zeros(1)
                    ctx.amp_enabled = True
                    ctx.amp_dtype = torch.bfloat16
                    ctx.applied_optimizations.append("amp_bf16")
                except Exception as exc:
                    ctx.fallback_notes.append(f"amp_bf16 unavailable on CPU ({exc}); using fp32.")

        if "channels_last" in flags:
            if _has_4d_params(model):
                model = model.to(memory_format=torch.channels_last)
                ctx.channels_last = True
                ctx.applied_optimizations.append("channels_last")
            else:
                ctx.channels_last = True
                ctx.applied_optimizations.append("channels_last")
                ctx.fallback_notes.append(
                    "Model has no 4D conv weights; channels_last applied to 4D input tensors only."
                )

        if "fused_adamw" in flags:
            ctx.fused_adamw_requested = True
            if is_cuda:
                ctx.fused_adamw_applied = True
                ctx.applied_optimizations.append("fused_adamw")
            else:
                ctx.fallback_notes.append(
                    "fused_adamw unsupported on CPU; falling back to standard torch.optim.AdamW."
                )

        if "torch_compile" in flags:
            ctx.torch_compile_requested = True
            backend = str(cfg.get("compile_backend", "inductor" if is_cuda else "aot_eager"))
            mode = cfg.get("compile_mode")
            t0 = time.perf_counter()
            try:
                compile_kwargs: dict[str, Any] = {"backend": backend}
                if mode:
                    compile_kwargs["mode"] = str(mode)
                model = torch.compile(model, **compile_kwargs)
                ctx.compile_time_sec += time.perf_counter() - t0
                ctx.torch_compile_applied = True
                ctx.applied_optimizations.append("torch_compile")
            except Exception as exc:
                ctx.fallback_notes.append(
                    f"torch_compile failed ({exc}); falling back to eager execution."
                )

        ctx.applied_technique = "+".join(ctx.applied_optimizations) if ctx.applied_optimizations else "baseline"
    except BaseException:
        ctx.restore()
        raise
    return model, ctx
