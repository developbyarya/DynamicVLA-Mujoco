# Plan D — T0 Inventory: Trained Runs, Checkpoints, and Analysis Scope

- **Date:** 2026-12-15
- **Dataset:** `prod_v2` (`600` episodes, `54,000` frames @ `20 fps`, `train=160 / val=20 / test=20` pose seeds, `dataset_sha256 = 9fc388424238c5a731d4195ff2a0ff33b683fe43df01fac91963b2aead1dddc5`).
- **Evaluation Pose Set:** `drive:mujoco_pol/planb/eval_poses.json` (`50` feasible poses/mesh × `2` meshes × `3` materials = `300` rollouts; `median_expert_steps = 90`, `max_steps = 135`).
- **Plan D Evaluation Worker:** `colab-l4` (`NVIDIA L4`, `23,034 MiB`, `bf16`, Hardware NVIDIA EGL, `2.73 units/hr`, current balance **`363.87` units**, `0.00/hr` idle). All Plan D comparisons will be evaluated on this single GPU & dtype (`NVIDIA L4`, `bf16`).

---

## 1. Inventory of All 16 Completed Policy Runs

| Run ID | Policy | Cond | Seed | Encoder | Train GPU | Dtype | `n_action_steps` | Orig Success (`300` ro) | Measured `s/ro` | Existing Result File (Local) | Checkpoint Location (Google Drive) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `act_C1_s0` | ACT | `C1` | 0 | ResNet18 | L4 | `bf16` | `100` | `29.0%` | `8.53` (L4) | `reports/planb/results_s0/act_C1_s0.jsonl` | `drive:mujoco_pol/planb/outputs/act/C1/seed0/checkpoints/030000/` |
| `act_C2_s0` | ACT | `C2` | 0 | ResNet18 | L4 | `bf16` | `100` | `33.0%` | `8.88` (L4) | `reports/planb/results_s0/act_C2_s0.jsonl` | `drive:mujoco_pol/planb/outputs/act/C2/seed0/checkpoints/030000/` |
| `act_C3_s0` | ACT | `C3` | 0 | ResNet18 | T4* | `fp32`* | `100` | `32.7%` | `19.10` (T4) | `reports/planb/results_s0/act_C3_s0.jsonl` | `drive:mujoco_pol/planb/outputs/act/C3/seed0/checkpoints/030000/` |
| `act_C4_s0` | ACT | `C4` | 0 | ResNet18 | L4 | `bf16` | `100` | `40.0%` | `16.83` (L4) | `reports/planb/results_s0/act_C4_s0.jsonl` | `drive:mujoco_pol/planb/outputs/act/C4/seed0/checkpoints/030000/` |
| `act_C5_s0` | ACT | `C5` | 0 | ResNet18 | L4 | `bf16` | `100` | `32.7%` | `17.39` (L4) | `reports/planb/results_s0/act_C5_s0.jsonl` | `drive:mujoco_pol/planb/outputs/act/C5/seed0/checkpoints/030000/` |
| `act_C1_s1` | ACT | `C1` | 1 | ResNet18 | L4 | `bf16` | `100` | `30.7%` | `8.69` (L4) | `reports/planb/results_s1/act_C1_s1.jsonl` | `drive:mujoco_pol/planb/outputs/act/C1/seed1/checkpoints/030000/` |
| `act_C2_s1` | ACT | `C2` | 1 | ResNet18 | L4 | `bf16` | `100` | `30.0%` | `9.16` (L4) | `reports/planb/results_s1/act_C2_s1.jsonl` | `drive:mujoco_pol/planb/outputs/act/C2/seed1/checkpoints/030000/` |
| `act_C3_s1` | ACT | `C3` | 1 | ResNet18 | L4 | `bf16` | `100` | `31.0%` | `17.71` (L4) | `reports/planb/results_s1/act_C3_s1.jsonl` | `drive:mujoco_pol/planb/outputs/act/C3/seed1/checkpoints/030000/` |
| `act_C4_s1` | ACT | `C4` | 1 | ResNet18 | L4 | `bf16` | `100` | `29.7%` | `17.72` (L4) | `reports/planb/results_s1/act_C4_s1.jsonl` | `drive:mujoco_pol/planb/outputs/act/C4/seed1/checkpoints/030000/` |
| `act_C5_s1` | ACT | `C5` | 1 | ResNet18 | L4 | `bf16` | `100` | `24.3%` | `17.79` (L4) | `reports/planb/results_s1/act_C5_s1.jsonl` | `drive:mujoco_pol/planb/outputs/act/C5/seed1/checkpoints/030000/` |
| `smolvla_V1_s0` | SmolVLA | `V1` | 0 | Frozen | 4090 | `bf16` | `50` | `26.0%` | `9.98` (4090) | `reports/vla/results_s0/smolvla_V1_s0.jsonl` | `drive:mujoco_pol/planc/checkpoints/smolvla_V1_s0_pretrained.tar.zst` |
| `smolvla_V3a_s0` | SmolVLA | `V3a` | 0 | Frozen | 4090 | `bf16` | `50` | `22.3%` | `15.08` (4090) | `reports/vla/results_s0/smolvla_V3a_s0.jsonl` | `drive:mujoco_pol/planc/checkpoints/smolvla_V3a_s0_pretrained.tar.zst` |
| `smolvla_V3b_s0` | SmolVLA | `V3b` | 0 | Frozen | 4090 | `bf16` | `50` | `23.7%` | `16.57` (4090) | `reports/vla/results_s0/smolvla_V3b_s0.jsonl` | `drive:mujoco_pol/planc/checkpoints/smolvla_V3b_s0_pretrained.tar.zst` |
| `smolvla_V5_s0` | SmolVLA | `V5` | 0 | Frozen | 4090 | `bf16` | `50` | `20.7%` | `10.43` (4090) | `reports/vla/results_s0/smolvla_V5_s0.jsonl` | `drive:mujoco_pol/planc/checkpoints/smolvla_V5_s0_pretrained.tar.zst` |
| `smolvla_V1_trainable_s0` | SmolVLA | `V1` | 0 | Trainable | L4 | `bf16` (`bs=8`) | `50` | `8.0%` | `11.19` (L4) | `reports/vla/results_t8a/smolvla_V1_trainable_s0.jsonl` | `drive:mujoco_pol/planc_t8a/checkpoints/smolvla_V1_trainable_s0_pretrained.tar.zst` |
| `smolvla_V3a_trainable_s0` | SmolVLA | `V3a` | 0 | Trainable | L4 | `bf16` (`bs=8`) | `50` | `2.3%` | `21.23` (L4) | `reports/vla/results_t8a/smolvla_V3a_trainable_s0.jsonl` | `drive:mujoco_pol/planc_t8a/checkpoints/smolvla_V3a_trainable_s0_pretrained.tar.zst` |

*\*Note: `act_C3_s0` was trained on Colab T4 (`fp32`); all other 9 ACT runs trained on L4 (`bf16`). All Plan D evaluations will be executed uniformly on `colab-l4` (`bf16`), and the M1 `I0` Gate will verify reproduction of original success within the `I0` noise floor before any intervention claims.*

**Checkpoint verification status:** All 16 checkpoint paths were verified on Google Drive at the end of Plan B (`s0`, `s1`) and Plan C (`T6`, `T8a`), and will be re-verified programmatically on Drive mount at T2 start (stopping immediately if any checkpoint is missing).

---

## 2. Method-to-Run Assignment Matrix

| Method | ACT Runs Included | SmolVLA Runs Included | Notes |
| --- | --- | --- | --- |
| **M1 Offline** (`I0..I6` + context) | `C1..C5` (`s0`), `C3..C5` (`s1`) | `V1, V3a, V3b, V5` (`s0` frozen) | Cheap forward passes; `C1, C2, V1` serve as RGB/RGB-D controls |
| **M1 Closed-Loop `I1` (P, `300` ro)** | `C3_s0, C4_s0, C3_s1, C4_s1` | `V3a_s0, V3b_s0` | **Primary Holm-corrected tests (P)** on `glass` & `metal` |
| **M1 Closed-Loop `I1` (ctrl, `150` ro)** | `C5_s0, C5_s1` | `V5_s0` | Shuffled-P controls |
| **M1 Closed-Loop `I2, I3, I4, I5` (`150` ro)** | `C3_s0, C4_s0` (`I2..I5`) | `V3a_s0` (`I2..I5`), `V3b_s0` (`I2..I4`) | `I5` (DoLP-only / AoLP-only) applies to raw-channel `C3, C4, V3a` |
| **M1 Closed-Loop Context Ablations (`150` ro)** | `C3_s0` (`wrist, global, polar_rgb`), `C4_s0` (`+depth`) | `V3a_s0` (`wrist, global`) | Shows polarization importance relative to other streams |
| **M2 Physics-Stratified** | **All 10 ACT runs** (`C1..C5`, `s0+s1`) | **All 6 SmolVLA runs** (4 frozen + 2 trainable) | 0 policy rollouts; joins 300 single-frame physics covariates with 4,800 existing rollouts |
| **M5 Linear Probes** | `C1_s0, C3_s0, C4_s0, C5_s0` + ImageNet ResNet18 | `V1_s0, V3a_s0, V3b_s0, V5_s0, V1_tr, V3a_tr` + `smolvla_base` | Frozen features on train/val/test pose splits + shuffled-label baseline |
| **M4 Occlusion Saliency** | `C1_s0, C3_s0, C4_s0, C5_s0` | `V1_s0, V3a_s0, V3b_s0` | `240` frames × `N=100` masks (or reduced `N` for SmolVLA after timing probe) + deletion & weight-shuffle sanity checks |
| **M3 Dose-Response (T7 — gated)** | `C3_s0, C4_s0, C5_s0` (pol noise); `C2_s0, C4_s0` (depth) | `V3a_s0` (pol noise) | Only executed after explicit user approval at T7 STOP |

*Exclusion rationale for `smolvla_{V1,V3a}_trainable_s0` in M1/M4/M3:* Their baseline closed-loop success is near floor (`8.0%` and `2.3%`, `7/300` on `V3a_trainable`), making closed-loop intervention deltas uninformative; they are included in **M2** and **M5** to diagnose whether VLM unfreezing degraded visual representations.

---

## 3. Simulator Capability Checks for M2 & M3

- **`pol_proxy.py` (`dofp_sensor`):** Exposes `gain=2000.0`, `read_sd=3.0`, `loss=0.4`. Noise multiplier `m ∈ [0, 1, 2, 4, 8]` maps cleanly to `m=0` (use `dolp_clean, aolp_clean`) and `m>0` (`read_sd_eff = m * 3.0`, `gain_eff = 2000.0 / m^2` so Poisson shot-noise std scales by `m`) without modifying `pol_proxy.py`.
- **`depth_corruption.py` (`DepthCorruptionConfig`):** Does not expose a single scalar `severity` flag, but exposes per-material dropout probabilities (`glass_type1_bg_replace_prob`, `glass_type2_invalid_zero_prob`, `metal_specular_dropout_prob`, `matte_extra_dropout_prob`, `edge_dropout_prob`). M3(b) can instantiate a fresh `DepthCorruptionConfig` per severity level `s ∈ [0.0, 0.25, 0.50, 0.75, 1.0]` in `polgrasp/analysis/` without modifying `depth_corruption.py`.
