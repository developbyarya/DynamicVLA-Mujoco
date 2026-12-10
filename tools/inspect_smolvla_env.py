#!/usr/bin/env python3
"""Plan C T1: Inspect installed `lerobot[smolvla]` CLI flags, SmolVLAConfig & SmolVLAPolicy.

Run on the Colab GPU runtime (never assumes flag names from docs). Records:
  - Installed versions (lerobot, transformers, torch, diffusers, etc.)
  - Exact `SmolVLAConfig` fields & defaults (freeze flags, chunk_size, n_action_steps,
    max_state_dim, max_action_dim, empty_cameras, resize_imgs_with_padding, optimizer_lr,
    gradient checkpointing / compile flags)
  - Exact `SmolVLAPolicy.reset()` and `select_action()` method signatures
  - Exact `lerobot-train --help` flags for `--rename_map`, `--policy.path`, `--resume`, `--save_freq`
Writes a complete markdown report to `reports/vla/smolvla_flags.md` (and optional Drive path).
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("reports/vla/smolvla_flags.md"))
    parser.add_argument("--install", action="store_true", help="Install lerobot[smolvla]==0.7.0 first")
    args = parser.parse_args()

    if args.install:
        subprocess.run(
            ["uv", "pip", "install", "--system", "-q", "lerobot[smolvla,dataset]==0.7.0"],
            check=True,
        )

    import lerobot
    import torch
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    cfg_fields = []
    for f in dataclasses.fields(SmolVLAConfig):
        default = f.default if f.default is not dataclasses.MISSING else (
            f.default_factory() if f.default_factory is not dataclasses.MISSING else "<required>"
        )
        cfg_fields.append((f.name, str(f.type), repr(default)))

    help_out = subprocess.run(["lerobot-train", "--help"], capture_output=True, text=True)
    help_lines = (help_out.stdout + "\n" + help_out.stderr).splitlines()
    interesting = [
        ln for ln in help_lines
        if any(tok in ln for tok in ("rename_map", "policy.path", "resume", "save_freq", "empty_cameras", "freeze", "dtype", "chunk_size"))
    ]

    reset_sig = str(inspect.signature(SmolVLAPolicy.reset))
    select_sig = str(inspect.signature(SmolVLAPolicy.select_action))
    policy_src_path = inspect.getfile(SmolVLAPolicy)
    cfg_src_path = inspect.getfile(SmolVLAConfig)

    # Check key fields required by Plan C Rule 1
    field_names = {name for name, _, _ in cfg_fields}
    freeze_fields = sorted(n for n in field_names if "freeze" in n or "train" in n or "vision" in n)
    cam_fields = sorted(n for n in field_names if "cam" in n or "img" in n or "resize" in n)
    dim_fields = sorted(n for n in field_names if "dim" in n or "chunk" in n or "step" in n or "horizon" in n)

    md = [
        "# Plan C T1 — Verified SmolVLA Flags & Installed Policy Inspection",
        "",
        f"- **Python**: `{sys.version.split()[0]}`",
        f"- **PyTorch**: `{torch.__version__}` (CUDA available: `{torch.cuda.is_available()}`)",
        f"- **LeRobot**: `{lerobot.__version__}`",
        f"- **`SmolVLAConfig` file**: `{cfg_src_path}`",
        f"- **`SmolVLAPolicy` file**: `{policy_src_path}`",
        f"- **`SmolVLAPolicy.reset` signature**: `{reset_sig}`",
        f"- **`SmolVLAPolicy.select_action` signature**: `{select_sig}`",
        "",
        "## Key Plan C Field Groups",
        "",
        f"- **Freeze / vision-encoder fields**: `{freeze_fields}`",
        f"- **Camera / image fields**: `{cam_fields}`",
        f"- **Dimension / chunk / step fields**: `{dim_fields}`",
        "",
        "## All `SmolVLAConfig` Fields & Installed Defaults",
        "",
        "| Field | Type | Default |",
        "| --- | --- | --- |",
    ]
    for name, ftype, default in cfg_fields:
        md.append(f"| `{name}` | `{ftype}` | `{default}` |")

    md.extend(
        [
            "",
            "## Relevant `lerobot-train --help` Lines",
            "",
            "```text",
            *interesting[:80],
            "```",
            "",
        ]
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[T1] Wrote {args.out} ({len(cfg_fields)} SmolVLAConfig fields inspected).")
    print(json.dumps({
        "lerobot": lerobot.__version__,
        "freeze_fields": freeze_fields,
        "cam_fields": cam_fields,
        "dim_fields": dim_fields,
        "reset_sig": reset_sig,
        "select_sig": select_sig,
    }, indent=2))


if __name__ == "__main__":
    main()
