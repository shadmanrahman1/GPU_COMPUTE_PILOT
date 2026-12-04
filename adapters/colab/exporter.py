"""Google Colab T4/L4 export bundle generator and SHA-256 evidence importer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from adapters._bundle_common import (
    compute_evidence_sha256,
    export_platform_bundle,
    sign_evidence_record,
    verify_and_load_evidence,
)


def export_bundle(plan_dict: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    """Export a self-contained Google Colab T4/L4 benchmark notebook bundle."""
    return export_platform_bundle(
        plan_dict,
        output_dir,
        platform_name="Colab",
        notebook_filename="computepilot_colab.ipynb",
        setup_cmd="!pip install -q pydantic jsonschema",
        accelerator_note="Select Runtime -> Change runtime type -> T4 GPU or L4 GPU.",
    )


__all__ = [
    "compute_evidence_sha256",
    "export_bundle",
    "sign_evidence_record",
    "verify_and_load_evidence",
]
