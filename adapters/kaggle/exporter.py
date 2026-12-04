"""Kaggle Notebook T4/P100 export bundle generator and SHA-256 evidence importer."""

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
    """Export a self-contained Kaggle GPU benchmark notebook bundle."""
    return export_platform_bundle(
        plan_dict,
        output_dir,
        platform_name="Kaggle",
        notebook_filename="computepilot_kaggle.ipynb",
        setup_cmd="!pip install -q pydantic jsonschema",
        accelerator_note="Enable Accelerator -> GPU T4 x2 or GPU P100 in Kaggle Notebook settings.",
    )


__all__ = [
    "compute_evidence_sha256",
    "export_bundle",
    "sign_evidence_record",
    "verify_and_load_evidence",
]
