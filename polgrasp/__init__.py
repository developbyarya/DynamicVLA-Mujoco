"""polgrasp: Resumable ACT pilot & main-grid training/evaluation package (Plan B).

All durable logic lives here so Colab notebooks (`notebooks/00_setup.ipynb` ..
`notebooks/04_report.ipynb`) stay thin wrappers and the exact same code runs on
any rented GPU (e.g., Vast.ai) without rewrite.
"""

from __future__ import annotations

__version__ = "0.1.0"

from polgrasp.manifest import (
    ALLOWED_TRANSITIONS,
    MAIN_CONDITIONS,
    VALID_STATUSES,
    Manifest,
    RunEntry,
    create_planb_manifest,
    diff_frozen_configs,
)

__all__ = [
    "__version__",
    "ALLOWED_TRANSITIONS",
    "MAIN_CONDITIONS",
    "VALID_STATUSES",
    "Manifest",
    "RunEntry",
    "create_planb_manifest",
    "diff_frozen_configs",
]
