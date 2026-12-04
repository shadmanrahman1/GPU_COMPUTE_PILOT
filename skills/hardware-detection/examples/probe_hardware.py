"""Minimal read-only hardware and capability probe compatible with CPU-only or GPU hosts."""

from dataclasses import dataclass, asdict
import json
import os
import shutil


@dataclass
class HardwareSnapshot:
    cpu_count_os: int
    shm_free_mb: float | None
    cuda_available: bool
    gpu_name: str | None
    sm_capability: tuple[int, int] | None
    vram_total_gb: float | None
    supports_bf16_hw: bool
    supports_tf32: bool
    torch_version: str | None


def probe_environment() -> HardwareSnapshot:
    shm_free_mb = None
    if os.path.exists("/dev/shm"):
        usage = shutil.disk_usage("/dev/shm")
        shm_free_mb = round(usage.free / (1024 * 1024), 1)

    try:
        import torch  # type: ignore
    except ImportError:
        return HardwareSnapshot(
            cpu_count_os=os.cpu_count() or 1,
            shm_free_mb=shm_free_mb,
            cuda_available=False,
            gpu_name=None,
            sm_capability=None,
            vram_total_gb=None,
            supports_bf16_hw=False,
            supports_tf32=False,
            torch_version=None,
        )

    cuda_ok = bool(torch.cuda.is_available())
    if not cuda_ok:
        return HardwareSnapshot(
            cpu_count_os=os.cpu_count() or 1,
            shm_free_mb=shm_free_mb,
            cuda_available=False,
            gpu_name=None,
            sm_capability=None,
            vram_total_gb=None,
            supports_bf16_hw=False,
            supports_tf32=False,
            torch_version=torch.__version__,
        )

    props = torch.cuda.get_device_properties(0)
    sm = (props.major, props.minor)
    return HardwareSnapshot(
        cpu_count_os=os.cpu_count() or 1,
        shm_free_mb=shm_free_mb,
        cuda_available=True,
        gpu_name=props.name,
        sm_capability=sm,
        vram_total_gb=round(props.total_memory / (1024**3), 2),
        supports_bf16_hw=props.major >= 8,
        supports_tf32=props.major >= 8,
        torch_version=torch.__version__,
    )


if __name__ == "__main__":
    print(json.dumps(asdict(probe_environment()), indent=2))
