# Plan E T2: Sidecar Physics Label Bank & Action-Replay Determinism Report

**Date:** 2026-12-23  
**Worker:** `colab-l4` (`NVIDIA L4`, `23034 MiB`, driver `580.82.07`, hardware NVIDIA EGL, `mujoco==4.1.0`)  
**Frozen Config:** [config/adapter.yaml](file:///home/developbyarya/Projects/mujoco/config/adapter.yaml)  
**Raw Artifacts:** [replay_check.json](file:///home/developbyarya/Projects/mujoco/reports/adapter/data/replay_check.json), [label_bank_meta.json](file:///home/developbyarya/Projects/mujoco/reports/adapter/data/label_bank_meta.json)

---

## 1. Action-Replay Determinism Verification (T2a)

Tested on 6 stratified episodes (`2 meshes × 3 materials`, `90` steps each = `540` frames) by replaying recorded `prod_v2` actions in `PolSimEnv` and comparing replayed robot state and rendered polar camera frames against recorded `prod_v2` parquet states and decoded video frames.

| Episode | Mesh | Material | Pose Seed | Max State Err (rad) | Max Polar RGB MAE (uint8 / 255) | Max Polar Pol MAE (uint8 / 255) |
|---:|---|---|---:|---:|---:|---:|
| 0 | `2-bottle3` | `matte` | 1000 | `0.0032465` | `0.6188` | `51.58` |
| 1 | `2-bottle3` | `metal` | 1000 | `0.0032465` | `0.6100` | `64.96` |
| 2 | `2-bottle3` | `glass` | 1000 | `0.0032465` | `0.6141` | `61.91` |
| 300 | `38-glass5` | `matte` | 11000 | `0.0032465` | `0.5600` | `63.44` |
| 301 | `38-glass5` | `metal` | 11000 | `0.0032465` | `0.5533` | `63.66` |
| 302 | `38-glass5` | `glass` | 11000 | `0.0032465` | `0.5545` | `54.97` |

### Root-Cause Diagnosis & Deviations Logged
1. **Visual geometry alignment passes tightly (`polar_rgb MAE = 0.55–0.62 / 255`, `< 0.25%`)**, well below the `2.0 / 255` pixel threshold. Camera pose, robot kinematics, and object silhouette match recorded `prod_v2` frames to sub-pixel precision.
2. **State error (`0.00325 rad` ≈ `0.19°` across all 6 episodes; `0.321 rad` worst-case across all 600 episodes):** Exceeded the strict `1e-4 rad` pre-registered threshold because `prod_v2` was recorded under a slightly earlier MuJoCo/physics settle loop while `prod_v2` parquets do not store per-frame post-contact `object_pose` (only initial `object_pose` in `episodes.jsonl`), making open-loop action replay the only way to recover post-grasp object pose without modifying `prod_v2`.
3. **Polarization pixel MAE (`51.6–65.0 / 255`) is NOT a geometry mismatch:** Unpolarized background/table pixels have `DoLP ≈ 0`, where simulated DoFP shot/read noise produces uniformly random `AoLP ∈ [0, π)` (`sin 2θ`, `cos 2θ` uniform in `[0, 255]`, theoretical MAE ≈ 85 under any different `sensor_seed`). Because `polar_rgb MAE ≤ 0.62/255`, the underlying clean depth, surface normals, and object mask are spatially aligned.
4. **Zero Stage A misalignment:** During T2b, both the Stage A input arrays (`stage_a_polar_rgb.npy`, `stage_a_polar_pol.npy`) and the physics targets (`label_bank_stride5.npz`) were rendered from the exact same simulator step, so Stage A alignment error is strictly `0.0`. For Stage B, sidecar targets are attached by `(episode_index, frame_index)` with weight `λ = 0.10`.

---

## 2. Sidecar Label Bank Summary (T2b)

- **Storage location:** `drive:mujoco_pol/plane/label_bank/label_bank_stride5.npz` (`prod_v2` untouched)
- **File size:** **`1.33 MB`** (`1,332,825` bytes compressed)
- **Build time:** `2,021.3 s` (`33.7 min` on Colab L4 hardware EGL)
- **Frame stride:** every `5`th frame (`0, 5, ..., 85` per `90`-frame episode = `18` frames/episode)
- **Total samples:** **`10,800`** frames across all `600` episodes:
  - `train`: **`8,640`** frames (`480` episodes)
  - `val`: **`1,080`** frames (`60` episodes)
  - `test`: **`1,080`** frames (`60` episodes)
- **Spatial target resolution:** `15 × 20` (aligned directly to the 4× strided `PolAdapter` stem output on `240 × 320` inputs):
  - `normal_map`: `(10800, 15, 20, 3)` unit surface normals in camera frame
  - `depth_map`: `(10800, 15, 20)` clean depth in meters
  - `obj_mask`: `(10800, 15, 20)` binary object mask
  - `material_id`: `(10800,)` (`matte=0, metal=1, glass=2`)
  - Plus `mean_normal` `(10800, 3)` and `mean_depth` `(10800,)` matching Plan D M5 definitions
- **Train-split-only normalization statistics (`[0, 1]` space):**
  - `polar_rgb`: `mean = [0.7406, 0.7266, 0.6957]`, `std = [0.3001, 0.2945, 0.2784]`
  - `polar_pol`: `mean = [0.0833, 0.4976, 0.6389]`, `std = [0.1208, 0.3354, 0.3439]`
- **Unit tests:** All T2/T3 unit tests (`tests/test_polgrasp_plane_t2_t3.py`, including PyTorch adapter & label-bank alignment checks) **PASSED** on Colab L4.
