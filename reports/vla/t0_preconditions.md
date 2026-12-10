# Plan C T0 — Preconditions Verification

- **Status**: **PASSED**
- **Date**: 2026-12-10
- **Reference Plans**: Plan A (Training Plan), Plan B (ACT Pilot & Main Grid on Colab)

## Preconditions Checklist

| Precondition | Status | Verified Evidence |
| --- | --- | --- |
| Plan B dataset checks passed | **PASS** | Canonical 5/5 `prod_v2` (`600` episodes, `54,000` frames @ `20 fps`, LeRobot checksum `af3719594f6a98ae`, `600/600` lossless `.npz` sidecars checksum `ec73c0b928534bd4`, zero `depth_clean` or `object_pose` in LeRobot dataset) |
| ACT Oracle Gate (`S`) & Perception Gate (`C1`, `C2`) passed | **PASS** | Canonical Oracle `S`: **`70.0%`** (`42/60` val, user-approved borderline GO after `+55 pp` canonicalization fix); `C1` RGB: **`40.0%`** (`24/60` val); `C2` RGB-D: **`40.0%`** (`24/60` val) |
| Fixed evaluation poses exist & disjoint from train/val | **PASS** | `drive:mujoco_pol/planb/eval_poses.json` (`50` feasible 5/5 poses/mesh × `2` meshes × `3` materials = **`300` rollouts/run**, seeds `90000..90053` & `100000..100049`, `median_expert_steps=90`, timeout `135` steps) |
| Pose-seed split file exists & zero overlap | **PASS** | `drive:mujoco_pol/prod_v2/labels/splits.json`: `train=160` (`480` eps), `val=20` (`60` eps), `test=20` (`60` eps), verified 0 overlap |
| Plan B ACT Seed 0 reference benchmarks | **IN PROGRESS (`4/5` done)** | `C1=29.0%` (`87/300`), `C2=33.0%` (`99/300`), `C3=32.7%` (`98/300`), `C4=40.0%` (`120/300`), `C5` finishing on L4 |

## Next Step
- **T1 (`tools/inspect_smolvla_env.py`)**: Install `lerobot[smolvla]==0.7.0` on Colab GPU, inspect `SmolVLAConfig`, `SmolVLAPolicy`, and `lerobot-train --help`, and record exact verified flags in `reports/vla/smolvla_flags.md`.
