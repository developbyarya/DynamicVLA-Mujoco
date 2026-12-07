#!/usr/bin/env python3
"""Training Plan Tahap T0: Inventory dataset & inspeksi kode sumber LeRobot (ACT & Diffusion).

Membaca langsung kelas konfigurasi & kode sumber `lerobot` yang terpasang di remote GPU server
untuk menjawab seluruh item `verify` di Training Plan tanpa menebak, lalu menulis
`reports/train/t0_inventory.md`.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _find_class(candidates: list[tuple[str, str]]) -> tuple[Any | None, str]:
    for mod_name, cls_name in candidates:
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            if hasattr(mod, cls_name):
                return getattr(mod, cls_name), f"{mod_name}.{cls_name}"
        except Exception:
            continue
    return None, "NOT_FOUND"


def _dataclass_defaults(cls: Any) -> dict[str, Any]:
    if cls is None or not dataclasses.is_dataclass(cls):
        return {}
    out: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.default is not dataclasses.MISSING:
            out[f.name] = repr(f.default)
        elif f.default_factory is not dataclasses.MISSING:
            out[f.name] = f"factory({f.default_factory.__name__})"
        else:
            out[f.name] = "<REQUIRED>"
    return out


def _inspect_act_backbone_sharing() -> dict[str, Any]:
    act_cls, path = _find_class(
        [
            ("lerobot.policies.act.modeling_act", "ACT"),
            ("lerobot.policies.act.modeling_act", "ACTPolicy"),
            ("lerobot.common.policies.act.modeling_act", "ACT"),
        ]
    )
    if act_cls is None:
        return {"found": False, "path": path, "shared": "UNKNOWN"}
    try:
        src = inspect.getsource(act_cls)
        # Cek apakah ada ModuleList/ModuleDict per kamera atau satu `self.backbone` dipakai di loop
        has_single_backbone = "self.backbone =" in src or "self.backbone=" in src
        has_loop_over_cams = "for cam" in src or "for img" in src
        has_separate_flag = "separate" in src.lower() and "backbone" in src.lower()
        return {
            "found": True,
            "path": path,
            "has_single_backbone": has_single_backbone,
            "has_loop_over_cams": has_loop_over_cams,
            "has_separate_flag": has_separate_flag,
            "summary": (
                "Backbone tampak SHARED antar kamera (satu `self.backbone` dipanggil dalam loop)"
                if (has_single_backbone and not has_separate_flag)
                else "Periksa manual source modeling_act.py (kemungkinan per-kamera / configurable)"
            ),
        }
    except Exception as exc:
        return {"found": True, "path": path, "error": str(exc)}


def _inspect_dataset(lerobot_dir: Path, splits_file: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"exists": lerobot_dir.exists(), "splits_exists": splits_file.is_file()}
    if splits_file.is_file():
        sp = json.loads(splits_file.read_text(encoding="utf-8"))
        info["split_counts"] = {k: len(v) for k, v in (sp.get("all_seeds") or {}).items()}
    if not lerobot_dir.exists():
        return info

    cls, path = _find_class(
        [
            ("lerobot.datasets", "LeRobotDataset"),
            ("lerobot.datasets.lerobot_dataset", "LeRobotDataset"),
        ]
    )
    if cls is None:
        info["error"] = "LeRobotDataset class not importable"
        return info

    try:
        ds = cls(repo_id="local/polarimetric_grasp", root=lerobot_dir)
        sample = ds[0]
        info["loader_path"] = path
        info["num_episodes"] = int(getattr(ds, "num_episodes", -1))
        info["num_frames"] = int(len(ds))
        info["keys_and_shapes"] = {
            k: list(v.shape) if hasattr(v, "shape") else type(v).__name__
            for k, v in sample.items()
        }
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def run_inventory(
    lerobot_dir: Path = PROJECT_ROOT / "data" / "lerobot_pol",
    splits_file: Path = PROJECT_ROOT / "data" / "labels" / "splits.json",
    report_path: Path = PROJECT_ROOT / "reports" / "train" / "t0_inventory.md",
) -> int:
    act_cfg_cls, act_cfg_path = _find_class(
        [
            ("lerobot.policies.act.configuration_act", "ACTConfig"),
            ("lerobot.common.policies.act.configuration_act", "ACTConfig"),
        ]
    )
    diff_cfg_cls, diff_cfg_path = _find_class(
        [
            ("lerobot.policies.diffusion.configuration_diffusion", "DiffusionConfig"),
            ("lerobot.common.policies.diffusion.configuration_diffusion", "DiffusionConfig"),
        ]
    )

    act_defaults = _dataclass_defaults(act_cfg_cls)
    diff_defaults = _dataclass_defaults(diff_cfg_cls)
    act_sharing = _inspect_act_backbone_sharing()
    ds_info = _inspect_dataset(lerobot_dir, splits_file)

    train_bin = shutil.which("lerobot-train")
    train_help_snippet = ""
    if train_bin:
        res = subprocess.run([train_bin, "--help"], capture_output=True, text=True, timeout=20, check=False)
        help_lines = [
            ln for ln in (res.stdout or res.stderr).splitlines()
            if any(k in ln.lower() for k in ("rename_map", "image_transforms", "empty_cameras", "policy.type", "dataset"))
        ]
        train_help_snippet = "\n".join(help_lines[:30])

    all_ok = (
        act_cfg_cls is not None
        and diff_cfg_cls is not None
        and ds_info.get("exists", False)
        and "error" not in ds_info
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Training Plan T0 — Inventory & Verify-Items",
        "",
        f"Status: **{'LULUS' if all_ok else 'BELUM LENGKAP / TERBLOKIR'}**",
        "",
        "## 1. Dataset (`data/lerobot_pol/`)",
        f"```json\n{json.dumps(ds_info, indent=2)}\n```",
        "",
        f"## 2. ACTConfig (`{act_cfg_path}`)",
        "Kunci verify penting:",
    ]
    for k in (
        "chunk_size",
        "n_action_steps",
        "vision_backbone",
        "pretrained_backbone_weights",
        "optimizer_lr",
        "optimizer_lr_backbone",
        "optimizer_weight_decay",
    ):
        lines.append(f"- `{k}` = `{act_defaults.get(k, 'TIDAK DITEMUKAN')}`")

    lines += [
        "",
        "## 3. ACT Vision Backbone Sharing (`modeling_act.py`)",
        f"```json\n{json.dumps(act_sharing, indent=2)}\n```",
        "",
        f"## 4. DiffusionConfig (`{diff_cfg_path}`)",
    ]
    for k in (
        "horizon",
        "n_obs_steps",
        "n_action_steps",
        "vision_backbone",
        "pretrained_backbone_weights",
        "use_separate_rgb_encoder_per_camera",
        "spatial_softmax_num_keypoints",
        "num_train_timesteps",
        "num_inference_steps",
        "optimizer_lr",
        "optimizer_betas",
        "optimizer_weight_decay",
    ):
        lines.append(f"- `{k}` = `{diff_defaults.get(k, 'TIDAK DITEMUKAN')}`")

    lines += [
        "",
        f"## 5. `lerobot-train` CLI (`{train_bin or 'NOT_FOUND'}`)",
        "```text",
        train_help_snippet or "(lerobot-train tidak ditemukan di PATH)",
        "```",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[t0] Inventory ditulis ke {report_path} (all_ok={all_ok})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(run_inventory())
