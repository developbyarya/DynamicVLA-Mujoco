# Plan B T1 — Dataset Archive & Condition Views Verification

- **Status**: **PASSED**
- **Date**: 2026-12-08
- **Hugging Face Dataset**: `https://huggingface.co/datasets/developbyarya/polarimetric-grasp-mujoco` (private, tag `v3.0`, license `cc-by-nc-sa-4.0`)
- **Single Drive Archive**: `drive:mujoco_pol/prod/polarimetric_grasp_dataset.tar` (`12.487 GB` / `13,408,266,240 bytes`, uncompressed `.tar` for fast Colab extraction)
- **Fixed Evaluation Poses**: `drive:mujoco_pol/planb/eval_poses.json` and `drive:mujoco_pol/prod/labels/eval_poses.json` (`2.6 MB`, 50 feasible 5/5 poses/mesh × 2 meshes = 100 poses → **300 rollouts/run**, `median_expert_steps = 90`)
- **Reduced TransCG Mesh Assets**: `drive:mujoco_pol/prod/assets_transcg_mini/` (`1.8 MB`, auto-copied into `/content/DynamicVLA-Mujoco/assets/transcg_mini/` by the shared Colab Setup Cell)

## 1. LeRobotDataset Reload & Inventory Verification

Verified on the 600-episode production dataset (`LeRobotDataset("local/polarimetric_grasp", root="data/lerobot_pol")`):

- **Episodes**: `600` (`54,000` frames @ `20 fps`)
- **Anti-leakage verified**: Zero `depth_clean`, zero `observation.object_pose`, generic task string `"pick up the object"`.
- **Pose-seed splits (`data/labels/splits.json`)** — zero pose-seed overlap across splits:
  - `train`: **160 pose seeds** (`80` `2-bottle3`, `80` `38-glass5`) → **480 episodes**
  - `val`: **20 pose seeds** (`10` `2-bottle3`, `10` `38-glass5`) → **60 episodes**
  - `test`: **20 pose seeds** (`10` `2-bottle3`, `10` `38-glass5`) → **60 episodes**

| Feature Key | Shape / Type |
| --- | --- |
| `observation.state` | `[8]` (`float32`, 7 joints + gripper) |
| `observation.ee_pose` | `[7]` (`float32`, excluded by `polgrasp/data.py` views) |
| `action` | `[8]` (`float32`, absolute 7 joints + gripper) |
| `observation.images.wrist_rgb` | `[3, 240, 320]` (`h264 yuv444p crf=6`) |
| `observation.images.wrist_depth` | `[3, 240, 320]` (`[depth, valid, depth]`) |
| `observation.images.polar_rgb` | `[3, 240, 320]` |
| `observation.images.polar_pol` | `[3, 240, 320]` (`[DoLP, 0.5*sin(2*AoLP)+0.5, 0.5*cos(2*AoLP)+0.5]`) |
| `observation.images.polar_depth` | `[3, 240, 320]` |
| `observation.images.global_rgb` | `[3, 240, 320]` |
| `observation.images.global_depth` | `[3, 240, 320]` |

## 2. Condition Views & Anti-Leakage Verification (`S`, `C1`..`C5`)

Verified both in unit tests (`tests/test_polgrasp_planb.py`: **11 / 11 PASSED**) and live on the 600-episode production dataset (`train/condition_views.py`):

- `S` (Oracle): `observation.state [8]` + `observation.object_pose [7]`, zero image keys.
- `C1` (RGB): 3 RGB keys (`wrist_rgb`, `polar_rgb`, `global_rgb`).
- `C2` (RGB-D): 3 RGB + 3 corrupted depth keys (`*_depth`).
- `C3` (RGB-P): 3 RGB + `polar_pol`.
- `C4` (RGB-D-P): 3 RGB + 3 depth + `polar_pol`.
- `C5` (RGB + shuffled P): `polar_pol` pulled deterministically from a **different pose seed** (`donor_seed != sample_seed`); verified live `C5 != C3` with **L1 diff = `0.2606`**.
- **Rule 5 guard**: `assert_safe_augmentations` rejects any color jitter / channel mixing on `polar_pol`, `wrist_depth`, `polar_depth`, or `global_depth`.

## 3. Fixed Held-Out Evaluation Poses (`eval_poses.json`)

Generated via `train/eval_policy.py --generate-eval-poses --poses-per-mesh 50`:

- `2-bottle3`: **50 / 50** accepted (`seeds 90000..90053`, 92.6% 5/5 physics verification acceptance)
- `38-glass5`: **50 / 50** accepted (`seeds 100000..100049`, 100.0% 5/5 physics verification acceptance)
- `median_expert_steps`: `90` (evaluation timeout = `1.5 × 90 = 135 steps` = `6.75 s`)
- All `mesh_dir` entries normalized to relative paths (`assets/transcg_mini/<mesh>`) for Colab/server portability.

## 4. Deviations & Next Step

- **Note on archive contents**: `polarimetric_grasp_dataset.tar` (packed via `05_upload_hf.ipynb`) contains `lerobot_pol/` and `labels/{episodes.jsonl, splits.json}`. Because `eval_poses.json` was generated right afterward, it is stored separately at `drive:mujoco_pol/planb/eval_poses.json` and `drive:mujoco_pol/prod/labels/eval_poses.json`; `03_eval.ipynb` automatically loads `DRIVE_ROOT / "eval_poses.json"`.
- **Vast.ai GPU server**: All production outputs (`lerobot_pol`, 600 `pol_sidecar` `.npz`, `labels`, `eval_poses.json`, `reports`, `assets_transcg_mini`, and `polarimetric_grasp_dataset.tar`) are safely backed up on Google Drive (and LeRobot dataset on Hugging Face). The rented Vast.ai GPU can now be stopped if running Plan B exclusively on Colab.
- **Next step (T2 `00_setup` & T3 Smoke Tests)**: Open `notebooks/00_setup.ipynb` on a Colab GPU runtime (L4 or A100) and run all cells to record `env/<date>.json`, `env/requirements.lock`, `env/cli_flags.md`, and T3 smoke tests.
