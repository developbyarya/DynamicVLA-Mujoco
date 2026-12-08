# Plan B T4 — Pilot Report (`01_pilot`) — STOP GATE: **NO-GO (Oracle Gate S)**

- **Date**: 2026-12-08
- **Decision**: **STOP / NO-GO at Pilot Step 2 (Oracle Gate `S`)** — did **not** proceed to `C1`/`C2` sweep or `02_train` (per Plan B Rule 7, saving ~100–200 Colab compute units).
- **Hardware Measured**: **NVIDIA L4 (23,034 MiB VRAM)**, 12 vCPUs, Driver `580.82.07`, `torch 2.14.1+cu130`, `lerobot 0.7.0`, Hardware NVIDIA EGL **`277.95 FPS`**, measured Colab L4 burn rate **`2.73 units/hr`** (higher than the plan's 1.7–1.9 estimate).

---

## 1. Pilot Step 1 — Measured Speed, VRAM, Checkpoint Size & Rollout Cost (NVIDIA L4)

| Benchmark | Precision | Batch | Steady Speed | Peak VRAM | Ckpt Size |
| --- | --- | --- | --- | --- | --- |
| `S` (Oracle, 0 images) | FP32 / `bf16` | `16` / `32` | **19.0 / 17.2 steps/s** | `1.08 / 1.15 GB` | `459.6 MB` |
| `C2` (6 image streams) | FP32 | `16` | **3.25 steps/s** | `5.77 GB` | `590.5 MB` |
| `C2` (6 image streams) | FP32 / `bf16` | `32` | **1.60 / ~1.70 steps/s** | `10.58 / 10.51 GB` | `590.5 MB` |
| `C4` (7 streams, heaviest) | FP32 / `bf16` | `32` | **1.35 / ~1.45 steps/s** | `12.55 / 12.04 GB` | `590.5 MB` |
| **Rollout `PolSimEnv` `C4` (90 steps)** | Hardware EGL | — | **`14.36 s` / rollout** (`0.160 s/step`) | — | — |
| **Rollout `PolSimEnv` `S` (state-only)** | — | — | **`0.65 s` / rollout** | — | — |

### Projected 15-Run Main Grid Compute Budget on L4 (at measured `2.73 units/hr`)

| Schedule (`bs=16`, ~3.25 steps/s avg on C2; or `bs=32` `bf16` ~1.7 steps/s) | Hours / Run | 15 Runs Hours | L4 Units (`2.73/hr`) | Recommended `save_freq` (~20 min loss) |
| --- | --- | --- | --- | --- |
| `50k` steps (`bs=16`) | ~4.3 h | ~64 h | **~175 units** | `4000` steps |
| `100k` steps (`bs=16`) | ~8.5 h | ~128 h | **~349 units** | `4000` steps |
| Eval (15 × 300 rollouts, avg ~10 s/rollout) | ~0.83 h | ~12.5 h | **~34 units** (L4) / **~16.5 units** (T4 @ `1.32/hr`) | — |

---

## 2. Pilot Step 2 — Oracle Gate (`act_S_s0`, Validation Split Only — 60 Rollouts)

All evaluations used **validation poses only** (`val_poses.json`: 10 pose seeds × 2 meshes × 3 materials = 60 rollouts; test poses were never touched) with LeRobot 0.7.0 `make_pre_post_processors` (verified normalizer + unnormalizer).

| Run ID | `chunk_size` / `n_action_steps` | Steps (`bs=32`, `bf16`) | Final `l1_loss` | Train Time | Val Success (60 rollouts) | `2-bottle3` (10 val) | `38-glass5` (10 val) | Gate (≥ 80%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `act_S_s0_chunk40` | `40 / 20` | `20k` (14.8 ep) | `0.115` | `0.35 h` | **15.0%** (`9/60`) | `2/10` (`7 slip, 1 miss`) | `1/10` (`7 miss, 2 slip`) | **NO-GO** |
| `act_S_s0_chunk100` | `100 / 100` | `30k` (22.2 ep) | `~0.105` | — | **15.0%** (`9/60`) | — | — | **NO-GO** |
| `act_S_s0_chunk100` | `100 / 100` | `40k` (29.6 ep) | `0.101` | `0.67 h` | **15.0%** (`9/60`) | `2/10` (`7 slip, 1 miss`) | `1/10` (`7 slip, 1 timeout, 1 miss`) | **NO-GO** |

---

## 3. Root-Cause Diagnosis (Verified Quantitatively)

1. **Ruled out environment / replay / normalization / split bugs**:
   - Replaying recorded ground-truth actions from `data/lerobot_pol` (`episode 0`) in `PolSimEnv` achieved **`lifted = 0.1504 m`** with max state mismatch `0.0032 rad` (**100% exact match**).
   - Static vs live `object_pose` during rollout gave identical **15% (`3/20`)** on **both** validation and training poses (`TRAIN 10x2: 3/20 = 15%`), ruling out overfitting or eval observation mismatch.
2. **Primary Root Cause — Extreme Unconstrained Grasp Multimodality in `expert.py` Demonstrations**:
   Inspecting all 200 unique seeds in `data/labels/episodes.jsonl` revealed that `expert.py` samples random antipodal surface points and 16 roll angles per seed and accepts any 5/5-verified grasp without a canonical grasp-frame preference:
   - **`2-bottle3` (100 seeds)**:
     - Relative grasp XY offset std: **`(9.15 cm, 8.48 cm)`**
     - Relative grasp Z range: **`[-1.3 cm, +21.7 cm]`** (`std = 4.00 cm`)
     - Gripper world yaw: **`[-178.2°, +177.9°]`**, **`std = 101.2°`** (matches `Uniform(-180°, 180°)` theoretical `std = 103.9°`!)
     - Approach tilt `R[2,2]`: **`[-1.00, -0.51]`** (`0°` to `60°`)
   - **`38-glass5` (100 seeds)**:
     - Relative grasp Z range: **`[+0.7 cm, +14.0 cm]`** (`std = 4.53 cm`)
     - Gripper world yaw: **`[-175.5°, +178.9°]`**, **`std = 105.4°`** (uniform random across 360°!)
     - Approach tilt `R[2,2]`: **`[-1.00, -0.68]`**
   - Because `P(grasp | object_pose)` is nearly **uniform over 360° gripper yaw and 14–22 cm height**, ACT's CVAE L1 objective evaluated at prior mean `z = 0` regresses to an averaged/in-between trajectory (`l1_loss` hits an irreducible Bayes floor `~0.10`, gripper opens/closes inconsistently with `0.05–0.12 rad` joint error and `0.62 rad` max wrist error → `slip` on **7/10** poses for both meshes).
3. **Secondary Factor for Oracle `S` specifically**:
   - `2-bottle3` (`obj_z ∈ [0.000, 0.035]`) and `38-glass5` (`obj_z ∈ [0.000, 0.031]`) have overlapping `object_pose` ranges and no mesh-ID feature in `S` (though even for a single mesh, the 105° uniform yaw multimodality already prevents unimodal L1 ACT from exceeding ~15–20%).

---

## 4. Proposed Options for User Decision (Changes Require User Approval)

Because fixing the demonstration distribution is a change to the **data plan** (Plan B Rule 7), execution is **PAUSED** here pending your choice:

- **Option A (Recommended — Cleanest fix for ACT & Diffusion)**: Make `expert.py` select a **canonical, deterministic grasp family** (e.g., consistent top-down / fixed-hemisphere approach toward robot base + narrow grasp height near object CoM + consistent gripper yaw aligned with robot-to-object axis, still enforcing strict 5/5 perturbed physics verification), re-record a quick **60-ep pilot** (~45 min) to verify **Oracle `S` ≥ 80%** before re-recording production.
- **Option B (Test Diffusion Policy on existing 600-ep dataset without re-recording)**: Diffusion Policy natively models **multimodal action distributions** (`P(grasp | pose)` over 360° yaw & varied heights) whereas L1 ACT averages modes. We can test **State-only Oracle `S` with Diffusion Policy** on the existing 600-episode dataset (~30 min on L4) right now to see if Diffusion clears the ≥ 80% Oracle Gate without re-recording any data!
- **Option C (Diagnose further on existing data)**: Add a 1-hot mesh ID to Oracle `S` and train on `2-bottle3` alone with `lr=1e-4` / `kl_weight=1` / `100k` steps to measure the ceiling of unimodal ACT on the current multimodal demos.

---

## 5. Follow-up Verification Results — Option B (Diffusion) & Option A (Canonical 5/5 Expert + ACT)

Following user approval, both **Option B** (Diffusion Policy on the existing 600-ep multimodal dataset) and **Option A** (canonical 5/5 grasp selection in `expert.py` commit `c4b2380`, validated on 200 canonical 5/5 seeds = 160 train / 20 val / 20 test) were executed on Colab **NVIDIA L4** (`planb_pilot`).

### 5.1 Canonical Expert Unimodality Drop (`expert.py` `canonical_grasp=True`, strict 5/5 physics preserved)

| Mesh | Acceptance (5/5) | Old Jaw Yaw Std | New Canonical Jaw Angle Std (from `+Y`) | New Approach `R[2,2]` Mean |
| --- | --- | --- | --- | --- |
| `2-bottle3` | `100 / 110` (90.9%) | `101.2°` (uniform 360°) | **`38.2°`** (all lying poses, yaw follows bottle axis) | **`-0.983`** (top-down) |
| `38-glass5` | `100 / 100` (100.0%) | `105.4°` (uniform 360°) | **`22.7°`** | **`-0.968`** (top-down) |

### 5.2 Side-by-Side Oracle Gate `S` Showdown (60 Validation Rollouts — Test Poses Never Touched)

| Experiment | Dataset | Policy & Schedule | Final Loss | Val Success (60 rollouts) | `2-bottle3` (10 val) | `38-glass5` (10 val) | Gate (≥ 80% proposed) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (Original) | Existing 600-ep (multimodal) | ACT (`chunk100/100`, 40k, `bs=32`) | `l1=0.101` | **15.0%** (`9/60`) | `2/10` | `1/10` | **NO-GO** |
| **Option B** | Existing 600-ep (multimodal) | Diffusion (`h=64, DDIM=10`, 6k → **12k**, `bs=64`) | `0.002` | **10.0% → 46.7%** (`28/60`) | `4/10` | `5/10` | **NO-GO** (at 12k; 3× ACT) |
| **Option A** | **Canonical 5/5** (200 seeds, 9-D `S`) | ACT (`chunk100/100`, 12.5k / **25k** / **50k**, `bs=32`) | `l1=0.081 → 0.068` | **45.0% → 70.0% → 70.0%** (`42/60`) | **`7/10`** (`7/10` lying) | **`7/10`** (`5/6` upright + `2/4` lying) | **BORDERLINE (`70.0%`, +55 pp!)** |

- **Live `--resume=true` verified**: Resuming `act_S_s0_canon` from `025000 -> 050000` restored exact dataloader epoch/sample (`Resuming data order at epoch 55, sample 8000`) and continuous loss (`0.148 -> 0.148`, zero jump).
- **Borderline diagnosis (`70%` vs proposed `80%`)**:
  - Canonicalizing `expert.py` gave a **+55 percentage-point jump** for ACT (`15% -> 70%`, achieving **`7/10` on both meshes**, and **`5/6` = 83.3% on upright `38-glass5`** with the 6th lifting `9.3 cm`, just `0.7 cm` below `10 cm`).
  - The remaining 3/10 errors are concentrated on lying poses (3/10 lying `2-bottle3`, 2/4 lying `38-glass5`) where 80 training poses/mesh span 360° lying orientation + 20×20 cm workspace.
  - Under Plan B's rule (*"The thresholds below are proposals; the agent reports the numbers and the user decides when a gate is borderline"*), execution pauses here for your call:
    1. **Proceed with Option A full recording (`prod_v2`, 600 canonical episodes on Colab L4, ~5–6 h / ~15 units)** — either accepting `70%` borderline Oracle `S` as GO, OR optionally also testing **Diffusion Policy on the canonical dataset** (20 min) / increasing canonical `prod_v2` to `150` seeds/mesh (~8 h) to push Oracle `S` > 85%.
    2. **Pause & stop `planb_pilot` VM** (currently active at `2.73 units/hr`, balance: `575.29` compute units).

---

## 6. Deviations & Operational Findings Recorded

- **Colab L4 actual unit rate**: Measured **`2.73 units/hr`** (vs `1.7–1.9` estimated in Plan B doc).
- **Colab CLI idle reaper**: Detached `nohup` jobs leave the Jupyter kernel `IDLE` and get pruned after ~25–30 min; running training inside `colab exec --timeout ...` with live output streaming keeps the kernel `BUSY` and completed 40k steps cleanly in 41 min.
- **LeRobot 0.7.0 pre/postprocessors**: `ACTPolicy.select_action()` requires `make_pre_post_processors(...)` for input normalization and action unnormalization (fixed in `polgrasp/eval.py`, commit `a8f735d`).
- **Active Colab VM**: `planb_pilot` (L4) is kept alive per your request (`"don't stop the VM after this... report dulu"`). Tell me whether to run **Option B** right now on this live L4, switch to **Option A**, or **stop `planb_pilot`** to preserve compute units.
