# Plan C T2 — Dataset Readiness Check (`prod_v2`)

- **Status**: **PASSED** (code & unit tests verified; live SmolVLA `max_state_dim` / `max_action_dim` confirmation recorded in T1 `reports/vla/smolvla_flags.md`)
- **Date**: 2026-12-10
- **Source Dataset (never modified in place)**: `drive:mujoco_pol/prod_v2/lerobot_pol` (`12.384 GiB`, `600` episodes, `54,000` frames @ `20 fps`)

## 1. Dataset Readiness Table

| Item | What SmolVLA Needs | Verified on `prod_v2` |
| --- | --- | --- |
| **Camera keys** | Three image keys mapped to `camera1`, `camera2`, `camera3` | Fixed mapping via `--rename_map` (`polgrasp/vla_data.py:build_vla_rename_map`): `wrist_rgb -> camera1`, polar slot (`polar_rgb` for `V1`, `polar_pol` for `V3a`/`V5`, `polar_pol_hsv` for `V3b`) `-> camera2`, `global_rgb -> camera3` |
| **Image size** | Policy resizes internally; sizes must match train & rollout | Recorded **`240 × 320`** (`[3, 240, 320]`) across all 3 cameras; identical `240 × 320` used in `PolSimEnv` rollout (`polgrasp/vla_eval.py`) |
| **State** | Proprioceptive state vector, padded to model max | `observation.state`: **8-D `float32`** = 7 Franka Panda joint angles + 1 gripper position (`observation.ee_pose` dropped; zero `object_pose` leakage). Below SmolVLA `max_state_dim` (confirm exact value in T1) |
| **Action** | Continuous action chunk, padded to model max | `action`: **8-D `float32`** = absolute 7 joint position targets + 1 gripper target. Below SmolVLA `max_action_dim` (confirm exact value in T1) |
| **Language** | Fixed task string per episode, identical at rollout | `tasks.parquet` holds one fixed string: **`"pick up the object"`** — reused identically across `V1`, `V3a`, `V3b`, `V5` and at rollout (`VLA_INSTRUCTION_DEFAULT`) |
| **Normalization** | Mean & std statistics from training split only | Recomputed strictly over `train` split episodes (`480` eps) per derived condition view in `polgrasp/vla_data.py:_compute_train_only_stats` |
| **Splits** | Train / val / test disjoint by pose seed | Reused `prod_v2/labels/splits.json`: `train=160` pose seeds (`480` eps), `val=20` (`60` eps), `test=20` (`60` eps) + fixed `eval_poses.json` (`100` held-out poses = `300` rollouts) |
| **Episode count** | LeRobot suggests >= 50 episodes (warns 25 was poor) | Training split = **`480` episodes** (`240` per mesh: `2-bottle3`, `38-glass5`; `160` per material: `matte`, `metal`, `glass`) — well above 50-episode floor |
| **Video encoding** | Frames decoded from video without corrupting polarization | `libx264`, `yuv444p`, `crf=6`, `g=2` — passed round-trip polarization compression test (`reports/compression_test.md`); same encoding used for derived `V3b` `polar_pol_hsv` videos |
| **State leakage** | No privileged object pose or `depth_clean` | Verified `forbidden_keys = []`; `observation.ee_pose` explicitly dropped in derived views; zero `object_pose` in state |

## 2. Condition Views Implemented (`polgrasp/vla_data.py`)

| Condition | `camera1` (wrist) | `camera2` (polar slot) | `camera3` (global) | Augmentation Guard |
| --- | --- | --- | --- | --- |
| **`V1`** | `wrist_rgb` | `polar_rgb` | `global_rgb` | `assert_safe_vla_augmentations` (color/hue/channel jitter disabled) |
| **`V3a`** | `wrist_rgb` | `polar_pol` (`[DoLP, 0.5·sin2θ+0.5, 0.5·cos2θ+0.5]`) | `global_rgb` | Same |
| **`V3b`** | `wrist_rgb` | `polar_pol_hsv` (`HSV→RGB`: `H=2θ, S=DoLP, V=lum(polar_rgb)`) | `global_rgb` | Same; identical `encode_pol_hsv_rgb` used in train & rollout |
| **`V5`** | `wrist_rgb` | `polar_pol` from a **different pose seed** (`donor_seed != sample_seed`) | `global_rgb` | Same; donor pose swap enforced at both train & eval time |
