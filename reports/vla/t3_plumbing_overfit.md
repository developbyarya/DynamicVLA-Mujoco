# Plan C — T3 Report: Plumbing (Stage 0) & 5-Episode Overfit Test (Stage 1)

- **Date:** 2026-12-11
- **Worker:** `vast-4090` (`NVIDIA GeForce RTX 4090`, `49,140 MiB`, Driver `580.126.09`)
- **Commit:** `b09f909` (+ zero-shot 6-D → 8-D padding in `polgrasp/vla_eval.py`)
- **Overall Gate Call:** **GO (PASS)** — Stage 0 plumbing verified end-to-end; Stage 1 overfit achieved **`5/5 (100.0%)`** at `1,000` steps (gate threshold: `≥ 60%`).

## 1. Stage 0 — Zero-Shot Plumbing (`lerobot/smolvla_base`)

| Metric | Value |
| --- | --- |
| Recorded-batch forward pass | **PASS** (base checkpoint outputs 6-D SO-100 action; zero-padded to 8-D for Panda zero-shot rollout) |
| Closed-loop rollouts (`PolSimEnv`, `V1`) | `30` rollouts (`5` val poses × `2` meshes × `3` materials) |
| Zero-shot success | **`0 / 30` (`0.0%`)** (expected for base model pretrained on other robots) |
| Rollout wall-clock speed | **`10.41 s/rollout`** (`19.0 ms/step` policy inference, Hardware NVIDIA EGL) |

## 2. Stage 1 — 5-Episode Overfit Test (`V1` RGB, Frozen Vision Encoder)

- **Selected training episodes:** `[0, 3, 6, 300, 306]` (`3 × 2-bottle3` + `2 × 38-glass5`, all from `train` split).
- **Training recipe:** `lerobot/smolvla_base`, `batch_size=32`, `dtype=bfloat16`, `steps=1,500`, `save_freq=500`, `freeze_vision_encoder=true`, `train_expert_only=true` (`100M` learnable / `450M` total params).
- **Measured RTX 4090 speed & VRAM:**
  - Total train time (`1,500` steps + 3 checkpoint saves): **`667.5 s` (`11.1 min`)** → **`2.25 steps/s`** (steady-state `2.37 steps/s`).
  - Peak PyTorch VRAM: **`9.78 GB`** (`12.9 GB` total GPU memory in `nvidia-smi`) — confirms `bs=32, bf16` also fits 24 GB GPUs.
  - Final logged loss (`step 1400`): **`0.018`**.

### Closed-Loop Memorized-Pose Replay & Per-Group Action Error

| Step | Memorized Success | `arm_l1` (rad) | `gripper_l1` | `arm_mse` | `gripper_mse` |
| --- | --- | --- | --- | --- | --- |
| `500` | `3 / 5` (`60.0%`) | `0.03397` | `0.05949` | `0.003379` | `0.007761` |
| **`1000`** | **`5 / 5` (`100.0%`)** | `0.01985` | `0.03597` | `0.001329` | `0.002552` |
| `1500` | `4 / 5` (`80.0%`) | `0.01784` | `0.03307` | `0.001090` | `0.001769` |

Per-episode breakdown at `step 1000` (`5/5 = 100%`):
- `ep 0` (`2-bottle3`, `matte`, seed `1000`): **SUCCESS**, `max_lift = 16.38 cm`
- `ep 3` (`2-bottle3`, `matte`, seed `1001`): **SUCCESS**, `max_lift = 18.08 cm`
- `ep 6` (`2-bottle3`, `matte`, seed `1002`): **SUCCESS**, `max_lift = 17.16 cm`
- `ep 300` (`38-glass5`, `matte`, seed `11000`): **SUCCESS**, `max_lift = 13.34 cm`
- `ep 306` (`38-glass5`, `matte`, seed `11002`): **SUCCESS**, `max_lift = 16.48 cm`

*(Note: At step `1500`, offline L1 error was slightly lower than step `1000`, yet closed-loop success dipped to `4/5` due to a lift slip on `ep 300` at `11.55 cm` — directly reinforcing Plan C's rule to select checkpoints by closed-loop validation success, not offline loss alone.)*

## 3. T4 Rollout Loop Verification & Measured RTX 4090 Time Projections

- All 15 Stage 1 rollouts were executed via `polgrasp.vla_eval.run_single_vla_rollout` with the checkpoint's saved `policy_preprocessor.json` and `policy_postprocessor.json`, confirming **T4** custom rollout loop fidelity (`100%` memorized reproduction).
- **Updated RTX 4090 Wall-Clock Estimates (Measured):**
  - `10,000` steps (`bs=32, bf16`): **~`1.20 hours`**
  - `20,000` steps (`bs=32, bf16`): **~`2.40 hours`**
  - `60` validation rollouts (`1` checkpoint): **~`10.4 minutes`**
  - `300` held-out test rollouts (`1` full run): **~`52 minutes`**
- **Overfit checkpoints:** Not uploaded to Google Drive (Vast traffic policy).

## 4. Deviations Recorded

1. `lerobot/smolvla_base` zero-shot outputs 6-D actions (SO-100 pretrained shape); `polgrasp/vla_eval.py` zero-pads actions `< 8` dims to 8-D strictly for zero-shot plumbing. Fine-tuned checkpoints output native 8-D Panda actions.
2. Vast.ai RTX 4090 instance has `49,140 MiB` VRAM; batch size remains frozen at `32` (`bf16`) for 24 GB parity (`9.78 GB` peak PyTorch VRAM measured).
