# Update 1 — T-P2: Dual-Worker Parity (`colab-l4` vs `vast-4090`)

- **Date:** 2026-12-11
- **Status:** **PASS**

## 1. Environment & Package Parity

| Component | `colab-l4` (`planb_s1c`) | `vast-4090` (`175.155.64.146:19524`) | Match |
| --- | --- | --- | --- |
| Git Commit | `b09f909` | `b09f909` | **EXACT** |
| Python | `3.12.x` | `3.12.3` | **MATCH** |
| LeRobot | `0.7.0` | `0.7.0` | **EXACT** |
| MuJoCo | `4.1.0` | `4.1.0` | **EXACT** |
| MuJoCo Renderer | Hardware NVIDIA EGL (`MUJOCO_GL=egl`) | Hardware NVIDIA EGL (`MUJOCO_GL=egl`) | **EXACT** |
| `dataset_sha256` | `9fc388424238c5a731d4195ff2a0ff33b683fe43df01fac91963b2aead1dddc5` | `9fc388424238c5a731d4195ff2a0ff33b683fe43df01fac91963b2aead1dddc5` | **EXACT** |

## 2. Central Storage & Single-Coordinator Rules

- **Central storage:** Google Drive (`drive:mujoco_pol/`) + local coordinator repo `/home/developbyarya/Projects/mujoco/reports/`.
- **Single writer:** Only the local coordinator updates `manifest.json`. Workers write only to their own run directories and `heartbeat.json`.
- **Same-GPU per seed:**
  - ACT Seed 1 (`act_C1_s1`..`act_C5_s1`) runs 100% on `colab-l4`.
  - Plan C SmolVLA (`T3`, `T4/T5` Pilot, `T6` Seed 0 `V1/V3a/V3b/V5`) runs 100% on `vast-4090`.
- **Frozen hyperparameters:** Batch size (`32`), dtype (`bfloat16`), steps, and camera mapping (`wrist_rgb->camera1`, `polar_*->camera2`, `global_rgb->camera3`) are identical across conditions and workers.

## 3. Notes / Deviations

- The provisioned Vast.ai RTX 4090 has `49,140 MiB` (~48 GB) VRAM rather than standard 24 GB. To preserve comparability with 24 GB GPUs (L4 / standard 4090), SmolVLA batch size remains capped at `32` (`bf16`), matching Plan C's 24 GB L4/3090 baseline.
- `torch` wheel on Vast (`2.15.0+cu132`) matches Driver `580.126.09` (CUDA 13); both workers use `bfloat16` training and identical `lerobot==0.7.0` / `mujoco==4.1.0` versions.
