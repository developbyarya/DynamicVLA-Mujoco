# Plan B T2 (`00_setup`) & T3 (Smoke Tests) Report

- **Status**: **T2 PASSED**, **T3 PASSED (`all_passed: true`)**
- **Date**: 2026-12-08
- **Colab Session**: `planb_setup` (allocated via `colab` CLI, cleanly terminated after verification; `Active assignments: 0`, balance: `586.18` compute units)
- **Pinned artifacts saved**:
  - `reports/planb/cli_flags.md`
  - `reports/planb/requirements.lock`
  - `reports/planb/t3_smoke_tests.md`

## 1. T2 Verify-Items Resolved on Real Colab GPU Runtime

| Verify-Item | Measured Result on Colab | Decision / Action Taken |
| --- | --- | --- |
| **GPU & Driver** | `Tesla T4` (`15,360 MiB`), Driver **`580.82.07`** (CUDA 13.0) | Driver ≥ `580.65`: preinstalled **`torch 2.14.1+cu130`** works natively (no `cu126` downgrade needed). Note: L4 returned temporary HTTP 503 during T2 provisioning; T4 allocated in 52s. |
| **Python Version** | **`3.13.16`** (Ubuntu 24.04 / glibc 2.39) | Meets `>= 3.12`. `uv pip install --system mujoco trimesh pyyaml scipy matplotlib lerobot[dataset,training]` succeeded cleanly in ~10s. |
| **`MUJOCO_GL=egl`** | Default Colab only exposed Mesa software EGL (`15–20 FPS`, `44.5s` / 20 steps). Registering `/usr/lib64-nvidia/libEGL_nvidia.so.0` into `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` boosted rendering to **`191.0 FPS`** (**~9× faster rollout: `4.95s` / 20 steps = `0.248 s/step`**). | Automated `ensure_nvidia_egl_icd()` added to `polgrasp/env_record.py` so every future Colab session gets hardware NVIDIA EGL automatically. |
| **`lerobot-train` CLI Flags** | Installed `lerobot` uses **`--env_eval_freq=0`** and **`--trackio.enable=false`** (old `--eval_freq` & `--wandb.enable` rejected with exit code 2). Also `--output_dir` must not pre-exist on fresh runs. | Updated `polgrasp/train.py` and `polgrasp/pilot.py` to use exact verified flags, store `train.log` / `run_config.json` in sibling `*_meta` dir, and auto-cap `--num_workers` to `min(4, cpu_count)`. Full flag dump in `reports/planb/cli_flags.md`. |
| **ACT Vision Backbone** | Read `modeling_act.py`: **`shares_single_vision_backbone_across_cameras: True`** (`resnet18`, `ResNet18_Weights.IMAGENET1K_V1`, default `chunk_size=100`, `n_action_steps=100`, `lr=1e-5`, `lr_backbone=1e-5`, `weight_decay=1e-4`). | Recorded; applies equally to all image conditions C1..C5. |
| **Resume State Restoration (Rule 3)** | Read `lerobot_train.py`: on `--resume=true`, calls `resume_before_prepare` (step + RNG + sample-exact dataloader offset) and `resume_after_prepare(cfg, accelerator, policy, optimizer, lr_scheduler, ema)`. Verified live (`step 1 -> step 2`, log: `Resuming data order at epoch 0, sample 2`). | **PASS** — safe to resume interrupted runs across Colab disconnects. |
| **Oracle `S` Schema** | `ACTConfig.validate_features()` requires at least one image OR `observation.environment_state`. | Updated `polgrasp/data.py` and `polgrasp/eval.py` so Oracle `S` supplies 7-D `object_pose` via `observation.environment_state` alongside 8-D `observation.state` (zero images). |

## 2. T3 Smoke Tests Results (Real 600-Episode Dataset, 480 Train Eps / 43,200 Frames)

| Check | Status | Elapsed (incl. spawn & checkpoint) |
| --- | --- | --- |
| `S` (Oracle: `state [8]` + `environment_state [7]`, 0 images) | **PASS (`rc=0`)** | `75.96 s` |
| `C1` (3 RGB streams, `51.6M` params) | **PASS (`rc=0`)** | `93.51 s` |
| `C2` (3 RGB + 3 Depth streams) | **PASS (`rc=0`)** | `107.44 s` |
| `C3` (3 RGB + `polar_pol`) | **PASS (`rc=0`)** | `93.55 s` |
| `C4` (3 RGB + 3 Depth + `polar_pol`) | **PASS (`rc=0`)** | `80.08 s` |
| `C5` (3 RGB + pose-seed-shuffled `polar_pol`) | **PASS (`rc=0`)** | `77.42 s` |
| **Checkpoint Save + Resume** (`C1` `000001 -> 000002`, `--resume=true`) | **PASS (`rc=0`)** | Sample-exact resume confirmed |
| **Closed-Loop Rollout** (`PolSimEnv`, `2-bottle3`, `glass`, `C4`, 20 steps) | **PASS (`ok=true`)** | **`4.952 s`** (`0.2476 s/step`) |

## 3. Deviations & Operational Notes

- **Accelerator used for T2/T3**: Requested L4 returned temporary HTTP 503; ran T2/T3 on **Tesla T4** (`1.32 units/hr`), which is explicitly allowed by Plan B for `00_setup` and smoke tests.
- **Drive access from `colab` CLI**: `colab drivemount` is interactive (TTY-only), so CLI-driven sessions use the user's private-`client_id` `rclone.conf` for direct non-interactive Drive sync (`drive:mujoco_pol/prod` and `drive:mujoco_pol/planb`).
- **Colab CLI websocket timeout**: Long silent subprocesses can trigger `colab exec`'s iopub silence timeout; all `polgrasp` training/sync commands should stream output (`flush=True`) or run detached with periodic status polling.
- **Next step**: **T4 (`01_pilot`)** — Speed/VRAM measurement, Oracle Gate (`act_S_s0` >= 80% on val split), ACT setting choice (`C1`/`C2` on val split), Perception Gate, `pilot/report.md`, then **STOP for user approval**.
