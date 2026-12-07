#!/usr/bin/env python3
"""Tahap T10: Sanity check pelatihan ACT kecil pada kondisi RGB-D (C2) dan RGB-P (C3).

Tujuan sesuai rencana:
  "Latih ACT kecil pada kondisi RGB-D dan RGB-P (satu seed pelatihan, beberapa ribu langkah)
   hanya untuk memastikan loader dan kanal bekerja, bukan untuk klaim hasil."

Menjamin:
  - Memakai split latih berbasis pose seed dari `data/labels/splits.json` (tanpa kebocoran).
  - Memakai `ConditionDatasetView` (C2 RGB-D vs C3 RGB-P) sehingga `depth_clean` & `object_pose`
    tidak pernah masuk ke kebijakan.
  - Melatih `lerobot.policies.act.modeling_act.ACTPolicy` pada GPU CUDA, mengukur langkah/detik,
    peak VRAM, kurva loss, menyimpan checkpoint, dan memverifikasi reload + 1 inferensi.
  - Menulis laporan `reports/t10_sanity_training.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.condition_views import CONDITION_SPECS, ConditionDatasetView, load_episode_metadata


def _load_train_episode_ids(labels_file: Path, splits_file: Path) -> set[int]:
    splits = json.loads(splits_file.read_text(encoding="utf-8"))
    train_seeds = set(int(s) for s in splits["all_seeds"]["train"])
    ep_meta = load_episode_metadata(labels_file)
    return {ep_id for ep_id, rec in ep_meta.items() if int(rec["seed"]) in train_seeds}


def _build_act_policy_for_condition(
    condition: str,
    sample: dict[str, Any],
    dataset_stats: dict[str, dict[str, Any]],
    *,
    chunk_size: int = 40,
    n_action_steps: int = 20,
    lr: float = 1e-4,
    lr_backbone: float = 1e-5,
) -> tuple[Any, Any]:
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    spec = CONDITION_SPECS[condition]
    input_features: dict[str, PolicyFeature] = {}
    for sk in spec["state_keys"]:
        shp = tuple(int(v) for v in sample[sk].shape)
        input_features[sk] = PolicyFeature(type=FeatureType.STATE, shape=shp)
    for ik in spec["image_keys"]:
        shp = tuple(int(v) for v in sample[ik].shape)
        input_features[ik] = PolicyFeature(type=FeatureType.VISUAL, shape=shp)

    act_shp = tuple(int(v) for v in sample["action"].shape)
    # Jika action berasal dari delta_timestamps (chunk_size, 8), shape fitur per langkah adalah (8,)
    act_dim_shape = (act_shp[-1],)
    output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=act_dim_shape)}

    cfg = ACTConfig(
        input_features=input_features,
        output_features=output_features,
        chunk_size=int(chunk_size),
        n_action_steps=int(n_action_steps),
        vision_backbone="resnet18",
        pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1",
        optimizer_lr=float(lr),
        optimizer_lr_backbone=float(lr_backbone),
    )

    # Filter stats hanya untuk kunci yang dipakai kondisi ini
    filtered_stats = {k: v for k, v in dataset_stats.items() if k in input_features or k in output_features}
    try:
        policy = ACTPolicy(cfg, dataset_stats=filtered_stats)
    except TypeError:
        policy = ACTPolicy(cfg)
    return policy, cfg


def run_sanity_condition(
    *,
    condition: str,
    lerobot_dir: Path,
    labels_file: Path,
    splits_file: Path,
    out_dir: Path,
    steps: int = 1000,
    batch_size: int = 16,
    chunk_size: int = 40,
    n_action_steps: int = 20,
    seed: int = 0,
    num_workers: int = 4,
) -> dict[str, Any]:
    from lerobot.datasets import LeRobotDataset

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.cuda.reset_peak_memory_stats()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Bangun delta_timestamps untuk action chunk ACT (fps=20 -> dt=0.05s)
    meta_info = json.loads((lerobot_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = float(meta_info.get("fps", 20.0))
    delta_ts = {"action": [i / fps for i in range(int(chunk_size))]}

    train_eps = sorted(_load_train_episode_ids(labels_file, splits_file))
    base_ds = LeRobotDataset(
        repo_id="local/polarimetric_grasp",
        root=lerobot_dir,
        episodes=train_eps,
        delta_timestamps=delta_ts,
    )
    ep_meta = load_episode_metadata(labels_file)
    view = ConditionDatasetView(base_ds, condition, episode_metadata=ep_meta)
    sample0 = view[0]

    stats = getattr(base_ds.meta, "stats", {}) or {}
    policy, act_cfg = _build_act_policy_for_condition(
        condition,
        sample0,
        stats,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
    )
    policy.to(device)
    policy.train()

    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4, weight_decay=1e-4)
    # Gunakan spawn context seperti lerobot-train agar decoder torchcodec/FFmpeg aman dari fork
    loader_kwargs: dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": True,
        "num_workers": int(num_workers),
        "pin_memory": torch.cuda.is_available(),
        "drop_last": True,
    }
    if int(num_workers) > 0:
        loader_kwargs["multiprocessing_context"] = "spawn"
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(view, **loader_kwargs)

    losses: list[float] = []
    t0 = time.perf_counter()
    step = 0
    data_iter = iter(loader)

    while step < int(steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        # Pindahkan tensor yang dipakai kebijakan ke GPU
        dev_batch: dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                dev_batch[k] = v.to(device, non_blocking=True)
        # Pastikan action_is_pad ada bila diperlukan ACTPolicy
        if "action_is_pad" not in dev_batch:
            b_sz, c_len = dev_batch["action"].shape[:2]
            dev_batch["action_is_pad"] = torch.zeros((b_sz, c_len), dtype=torch.bool, device=device)

        optimizer.zero_grad(set_to_none=True)
        loss_out = policy.forward(dev_batch)
        loss = loss_out[0] if isinstance(loss_out, tuple) else loss_out
        if not torch.isfinite(loss):
            raise RuntimeError(f"[{condition}] Non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        optimizer.step()

        lval = float(loss.detach().cpu().item())
        losses.append(lval)
        step += 1
        if step == 1 or step % 200 == 0 or step == int(steps):
            elapsed = time.perf_counter() - t0
            print(
                f"[t10][{condition}] step {step:4d}/{steps} | loss={lval:.5f} | "
                f"avg_last50={float(np.mean(losses[-50:])):.5f} | {step / max(elapsed, 1e-6):.1f} steps/s"
            )

    elapsed = time.perf_counter() - t0
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
    )

    # Simpan checkpoint & uji reload + 1 inferensi select_action
    ckpt_dir = out_dir / condition
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(ckpt_dir)

    from lerobot.policies.act.modeling_act import ACTPolicy

    reloaded = ACTPolicy.from_pretrained(ckpt_dir).to(device)
    reloaded.eval()
    reloaded.reset()
    inf_batch = {}
    for k in list(CONDITION_SPECS[condition]["state_keys"]) + list(CONDITION_SPECS[condition]["image_keys"]):
        t = sample0[k]
        if not isinstance(t, torch.Tensor):
            t = torch.as_tensor(t)
        inf_batch[k] = t.unsqueeze(0).to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        pred_act = reloaded.select_action(inf_batch)
    assert pred_act.shape == (1, 8) and torch.isfinite(pred_act).all(), f"Bad pred_act: {pred_act.shape}"

    init_loss = float(np.mean(losses[:20]))
    final_loss = float(np.mean(losses[-50:]))
    return {
        "condition": condition,
        "train_episodes": len(train_eps),
        "train_frames": len(view),
        "input_keys": list(act_cfg.input_features.keys()),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "chunk_size": int(chunk_size),
        "init_loss_avg20": init_loss,
        "final_loss_avg50": final_loss,
        "loss_dropped": bool(final_loss < init_loss),
        "steps_per_sec": float(steps / max(elapsed, 1e-6)),
        "elapsed_seconds": float(elapsed),
        "peak_vram_gb": peak_vram_gb,
        "checkpoint_reload_ok": True,
        "pred_action_shape": list(pred_act.shape),
        "checkpoint_dir": str(ckpt_dir),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tahap T10: Sanity check pelatihan ACT pada C2 (RGB-D) dan C3 (RGB-P).")
    ap.add_argument("--lerobot-dir", type=Path, default=PROJECT_ROOT / "data" / "lerobot_pol")
    ap.add_argument("--labels-file", type=Path, default=PROJECT_ROOT / "data" / "labels" / "episodes.jsonl")
    ap.add_argument("--splits-file", type=Path, default=PROJECT_ROOT / "data" / "labels" / "splits.json")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "sanity_t10" / "act")
    ap.add_argument("--conditions", nargs="+", default=["C2", "C3"])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--chunk-size", type=int, default=40)
    ap.add_argument("--n-action-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "t10_sanity_training.md")
    args = ap.parse_args(argv)

    results = []
    for cond in args.conditions:
        print(f"\n=== T10 ACT Sanity Check: Condition {cond} ({args.steps} steps, bs={args.batch_size}) ===")
        res = run_sanity_condition(
            condition=cond,
            lerobot_dir=args.lerobot_dir,
            labels_file=args.labels_file,
            splits_file=args.splits_file,
            out_dir=args.out_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            n_action_steps=args.n_action_steps,
            seed=args.seed,
        )
        results.append(res)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Sanity Check Pelatihan ACT (Tahap T10)",
        "",
        "Catatan: Tahap ini hanya memastikan dataloader, pemilihan kanal kondisi (C2 RGB-D & C3 RGB-P), "
        "anti-kebocoran, pelatihan CUDA, dan reload checkpoint berjalan tanpa galat — **bukan** klaim hasil eksperimen.",
        "",
        "| Kondisi | Jumlah Kunci Input | Train Eps / Frames | Steps | Batch | Loss Awal (avg20) | Loss Akhir (avg50) | Speed (steps/s) | Peak VRAM (GB) | Reload & Infer |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(
            f"| `{r['condition']}` | {len(r['input_keys'])} | {r['train_episodes']} / {r['train_frames']} | "
            f"{r['steps']} | {r['batch_size']} | `{r['init_loss_avg20']:.4f}` | `{r['final_loss_avg50']:.4f}` | "
            f"`{r['steps_per_sec']:.1f}` | `{r['peak_vram_gb']:.2f}` | {'**OK**' if r['checkpoint_reload_ok'] else 'FAIL'} |"
        )
    lines += ["", "## Detail JSON", f"```json\n{json.dumps(results, indent=2)}\n```"]
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[t10] Laporan ditulis ke {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
