# Plan B T5 — Frozen Training Config & Main Grid Manifest

- **Status**: **FROZEN**
- **Date**: 2026-12-09
- **Dataset**: Canonical 5/5 `prod_v2` (`600` episodes, `54,000` frames @ `20 fps`, `train=160 / val=20 / test=20` pose seeds, LeRobot checksum `af3719594f6a98ae`)
- **Fixed Evaluation Poses**: `drive:mujoco_pol/planb/eval_poses.json` (`50` feasible 5/5 poses/mesh × `2` meshes × `3` materials = **`300` rollouts/run**, `median_expert_steps=90`, timeout `135` steps)

## 1. Frozen ACT Hyperparameters (`config/train.yaml`)

Applied identically to every condition (`C1..C5`) and every seed (`0, 1, 2`) — zero per-condition tuning:

| Parameter | Frozen Value | Evidence from Pilot (`01_pilot`) |
| --- | --- | --- |
| `policy_type` | `act` | Plan B scope |
| `chunk_size` | **`100`** | Beat `30/30` on both Oracle `S` (`70.0%` vs `65.0%`) and `C1` (`40.0%` vs `31.7%`) |
| `n_action_steps` | **`100`** | Matches 90-step median episode at 20 fps |
| `steps` | **`30,000`** | `C1 100/100` peaked at `30k` (`40.0%`) and declined at `40k` (`35.0%`) & `50k` (`33.3%`) |
| `batch_size` | **`32`** | Largest power-of-2 fitting heaviest `C4` on L4 23 GB (`12.04 GB` peak VRAM) |
| `mixed_precision` | **`bf16`** | Native hardware `bf16` on L4 & A100 |
| `image_size` | **`240 × 320`** | Full recorded resolution across all conditions |
| `save_freq` | **`2,500`** | ~11–28 min/ckpt on L4; prunes to keep last 2 + final |
| `vision_backbone` | `resnet18` (`IMAGENET1K_V1`) | LeRobot 0.7.0 ACT default (shared backbone across cameras) |
| `optimizer_lr` / `optimizer_lr_backbone` | `1.0e-5` / `1.0e-5` | LeRobot 0.7.0 ACT default (`scheduler: None`) |
| Color jitter / channel mixing on `polar_pol` & `*_depth` | **Disabled (hard guard)** | Enforced by `polgrasp.data.assert_safe_augmentations` |

## 2. Seed-Major Main Grid (`drive:mujoco_pol/planb/manifest.json`)

15 main runs + 1 gate run (`act_S_s0`), ordered seed-by-seed (`Seed 0`: `act_C1_s0`..`act_C5_s0`, `Seed 1`: `act_C1_s1`..`act_C5_s1`, `Seed 2`: `act_C1_s2`..`act_C5_s2`).

- **Note on `act_C1_s0`**: Reuses the exact `030000` checkpoint from `act_C1_s0_pilot100` (verified identical seed `0`, `480` train eps, `chunk=100/100`, `bs=32`, `bf16`, `lr=1e-5`, `scheduler: None`) and runs full **300 test rollouts** on `eval_poses.json` (never touched in pilot).
- **Note on `C5` test-time evaluation**: `polgrasp/eval.py` supplies each `C5` evaluation rollout with a pre-rendered `polar_pol` image from a **different pose seed** (`donor_idx != pose_idx`), matching Plan B `C5` training semantics (zero target-pose polarization signal).
- **Parallelism**: Max **2 Colab GPU instances** per user directive; GPU model per run is recorded in `manifest.json` and flagged in reports if mixed (e.g. L4 + A100) while `batch_size=32` and `steps=30,000` remain strictly frozen.
