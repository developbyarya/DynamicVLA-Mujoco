#!/usr/bin/env python3
"""Launcher Training Plan (Phases 0-3: Oracle S, Pilot, Main Grid 30 runs, & Staged Fine-Tuning).

Menyediakan:
  1. Bookkeeping lengkap per run di `outputs/<policy>/<condition>/seed<k>/`
     (`config.yaml`, `seed.txt`, `splits.json`, `pip_freeze.txt`, `git_commit.txt`).
  2. Option C Zero-Init Polarization Adapter + pemuat bobot non-strict Stage 1 (RGB) -> Stage 2 (RGB-P)
     dengan learning rate diferensial (modul baru = `1e-4`, modul bersama = `0.1x`).
  3. Integrasi `lerobot-train` CLI untuk ACT & Diffusion Policy + opsional upload Google Drive.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_collection.drive_uploader import (
    add_drive_upload_args,
    extract_drive_cli_overrides,
    resolve_drive_upload_config,
    upload_to_drive,
    validate_drive_ready,
)
from train.condition_views import CONDITION_SPECS


def save_run_bookkeeping(
    run_dir: Path,
    *,
    train_cfg: dict[str, Any],
    policy: str,
    condition: str,
    seed: int,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Simpan seluruh artefak bookkeeping wajib agar run dianggap sah."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(train_cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "seed.txt").write_text(f"{int(seed)}\n", encoding="utf-8")

    splits_src = PROJECT_ROOT / str((train_cfg.get("dataset") or {}).get("splits_file", "data/labels/splits.json"))
    if splits_src.is_file():
        shutil.copy2(splits_src, run_dir / "splits.json")

    git_commit = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    (run_dir / "git_commit.txt").write_text(git_commit + "\n", encoding="utf-8")

    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    (run_dir / "pip_freeze.txt").write_text(freeze, encoding="utf-8")

    meta = {
        "policy": policy,
        "condition": condition,
        "seed": int(seed),
        "git_commit": git_commit,
        **(extra_meta or {}),
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


# ------------------- Option C Zero-Init Adapter (Phase 3) ---------------------
def build_zero_init_pol_adapter(in_channels: int = 3, out_dim: int = 512):
    """Bangun encoder polarisasi kecil dengan proyeksi akhir diinisialisasi nol (Option C).

    Pada awal Stage 2, kontribusi cabang polarisasi tepat nol sehingga kebijakan identik
    dengan model RGB Stage 1 sebelum fine-tuning dimulai.
    """
    import torch.nn as nn

    class ZeroInitPolAdapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 128),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
            )
            self.zero_proj = nn.Linear(128, out_dim)
            nn.init.zeros_(self.zero_proj.weight)
            nn.init.zeros_(self.zero_proj.bias)

        def forward(self, pol_img):
            return self.zero_proj(self.encoder(pol_img))

    return ZeroInitPolAdapter()


def load_stage1_weights_nonstrict(
    stage2_model: Any,
    stage1_state_dict: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Muat bobot RGB Stage 1 ke model RGB-P Stage 2 secara non-strict (cocokkan key & shape)."""
    target_sd = stage2_model.state_dict()
    matched: dict[str, Any] = {}
    skipped: list[str] = []
    for k, v in stage1_state_dict.items():
        if k in target_sd and tuple(target_sd[k].shape) == tuple(v.shape):
            matched[k] = v
        else:
            skipped.append(k)
    missing, _unexpected = stage2_model.load_state_dict(matched, strict=False)
    return list(missing), skipped


def make_differential_lr_param_groups(
    model: Any,
    new_param_names: set[str],
    *,
    new_lr: float = 1e-4,
    shared_lr_scale: float = 0.1,
    weight_decay: float = 1e-6,
) -> list[dict[str, Any]]:
    """Pisahkan parameter modul baru (`lr = new_lr`) dan modul bersama (`lr = 0.1 * new_lr`)."""
    new_params, shared_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name in new_param_names or "pol_adapter" in name or "polar_pol" in name:
            new_params.append(param)
        else:
            shared_params.append(param)
    return [
        {"params": new_params, "lr": float(new_lr), "weight_decay": float(weight_decay)},
        {"params": shared_params, "lr": float(new_lr * shared_lr_scale), "weight_decay": float(weight_decay)},
    ]


# ------------------------- lerobot-train Orchestration ------------------------
def build_lerobot_train_cmd(
    train_cfg: dict[str, Any],
    *,
    policy: str,
    condition: str,
    seed: int,
    run_dir: Path,
    steps_override: int | None = None,
) -> list[str]:
    """Susun perintah `lerobot-train` konsisten dari `config/train.yaml` yang terkunci."""
    pol_cfg = (train_cfg.get("policies") or {})[policy]
    ds_cfg = train_cfg.get("dataset") or {}
    steps = int(steps_override if steps_override is not None else pol_cfg["steps"])

    train_bin = shutil.which("lerobot-train") or "lerobot-train"
    cmd = [
        train_bin,
        f"--policy.type={pol_cfg['policy_type']}",
        f"--dataset.repo_id=local/polarimetric_grasp",
        f"--dataset.root={PROJECT_ROOT / ds_cfg.get('lerobot_dir', 'data/lerobot_pol')}",
        f"--output_dir={run_dir}",
        f"--seed={int(seed)}",
        f"--batch_size={int(pol_cfg['batch_size'])}",
        f"--steps={steps}",
        f"--policy.vision_backbone={pol_cfg.get('vision_backbone', 'resnet18')}",
    ]

    if policy == "act":
        cmd.extend(
            [
                f"--policy.chunk_size={int(pol_cfg['chunk_size'])}",
                f"--policy.n_action_steps={int(pol_cfg['n_action_steps'])}",
            ]
        )
        if pol_cfg.get("pretrained_backbone_weights"):
            cmd.append(f"--policy.pretrained_backbone_weights={pol_cfg['pretrained_backbone_weights']}")
    elif policy == "diffusion":
        cmd.extend(
            [
                f"--policy.horizon={int(pol_cfg['horizon'])}",
                f"--policy.n_obs_steps={int(pol_cfg['n_obs_steps'])}",
                f"--policy.n_action_steps={int(pol_cfg['n_action_steps'])}",
                f"--policy.use_separate_rgb_encoder_per_camera={str(bool(pol_cfg.get('use_separate_rgb_encoder_per_camera', True))).lower()}",
                f"--policy.spatial_softmax_num_keypoints={int(pol_cfg.get('spatial_softmax_num_keypoints', 32))}",
                f"--policy.num_train_timesteps={int(pol_cfg.get('num_train_timesteps', 100))}",
                f"--policy.num_inference_steps={int(pol_cfg.get('num_inference_steps', 10))}",
            ]
        )
    return cmd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Launcher pelatihan ACT & Diffusion Policy (Phases 0-3).")
    ap.add_argument("--train-config", type=Path, default=PROJECT_ROOT / "config" / "train.yaml")
    ap.add_argument("--policy", choices=["act", "diffusion"], required=True)
    ap.add_argument("--condition", choices=list(CONDITION_SPECS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="Override langkah pelatihan (mis. sanity check T10)")
    ap.add_argument("--dry-run", action="store_true", help="Cetak perintah & simpan bookkeeping tanpa mengeksekusi")
    add_drive_upload_args(ap)
    args = ap.parse_args(argv)

    train_cfg = yaml.safe_load(args.train_config.read_text(encoding="utf-8")) or {}
    drive_cfg = resolve_drive_upload_config(cli_overrides=extract_drive_cli_overrides(args))
    if drive_cfg.enabled:
        validate_drive_ready(drive_cfg)

    out_root = PROJECT_ROOT / str(train_cfg.get("output_root", "outputs"))
    run_dir = out_root / args.policy / args.condition / f"seed{args.seed}"
    save_run_bookkeeping(run_dir, train_cfg=train_cfg, policy=args.policy, condition=args.condition, seed=args.seed)

    cmd = build_lerobot_train_cmd(
        train_cfg,
        policy=args.policy,
        condition=args.condition,
        seed=args.seed,
        run_dir=run_dir,
        steps_override=args.steps,
    )
    print(f"[train] Command: {' '.join(cmd)}")
    if args.dry_run:
        return 0

    if shutil.which("lerobot-train") is None:
        raise RuntimeError("`lerobot-train` tidak ditemukan di PATH. Jalankan di environment remote GPU.")

    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        return proc.returncode

    if drive_cfg.enabled:
        upload_to_drive(run_dir, drive_cfg, subdir=f"outputs/{args.policy}/{args.condition}/seed{args.seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
