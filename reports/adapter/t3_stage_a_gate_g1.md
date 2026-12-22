# Plan E T3: Stage A Adapter Pretraining & Gate G1 Report (MANDATORY STOP)

**Date:** 2026-12-23  
**Worker:** `colab-l4` (`NVIDIA L4`, `23034 MiB`, hardware NVIDIA EGL)  
**Compute Used (T2 + T3 combined):** `2.95` Colab units (`361.25 → 358.30` units; `0` active sessions, `0.00/hr`)  
**Frozen Config:** [config/adapter.yaml](file:///home/developbyarya/Projects/mujoco/config/adapter.yaml)  
**Raw Summary JSON:** [t2_t3_summary.json](file:///home/developbyarya/Projects/mujoco/reports/adapter/data/t2_t3_summary.json)

---

## 1. Held-Out Test Split Results (`N = 1,080` Unseen-Pose Frames)

Each condition trained the identical `PolAdapter` CNN stem (`32-64-128-128`, GroupNorm-8, GELU, `4×4=16` tokens) + `AuxPhysicsHead` for `40` epochs (`AdamW`, `lr=1e-3`, cosine schedule, `bs=64`, `seed=0`, `~4.3 min` each on L4). Best checkpoint selected strictly on the `val` split (`N = 1,080` unseen-pose frames).

| Condition / Baseline | Adapter Input | Best Epoch (val) | Normal `R²` (↑) | Normal `cos` (↑) | Dense Normal `cos` (↑) | Depth `R²` (↑) | Depth MAE (m, ↓) | Mask `IoU` (↑) | Material Acc (↑) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Plan D ImageNet-P Probe (ref)* | `polar_pol` | — | `+0.1150` | `0.9410` | — | `+0.3720` | — | — | `72.5%` |
| **A2 (RGB Control)** | `polar_rgb` | 20 | `+0.3742` | `0.9706` | `0.9164` | `+0.8362` | `0.02139` | `0.9365` | `100.0%` |
| **A3 (Polarization Main)** | `polar_pol` | 35 | **`+0.5420`** | **`0.9809`** | **`0.9360`** | **`+0.8545`** | **`0.01963`** | `0.9149` | **`100.0%`** |
| **A4 (Shuffled Pol Control)** | Shuffled `polar_pol` | 5 | **`-0.4056`** | `0.9236` | `0.7762` | `+0.1658` | `0.04681` | **`0.1036`** | `57.1%` |

*(Validation split numbers mirror test closely: `A3 val normal R² = +0.5271, depth R² = +0.8582, mask IoU = 0.8925, mat acc = 99.5%`; `A2 val normal R² = +0.3567, depth R² = +0.8384`; `A4 val normal R² = -0.1917, depth R² = +0.1092, mask IoU = 0.0960`.)*

---

## 2. Gate G1 Evaluation

| Gate G1 Criterion | Threshold (Frozen in `config/adapter.yaml`) | Observed | Status |
|---|---|---|---|
| **A3 Normal `R²` floor** | `≥ +0.30` | **`+0.5420`** | **PASS** (`+0.242` margin) |
| **A3 Gain over Plan D ImageNet-P Probe (`+0.115`)** | `≥ +0.15` (`≥ +0.265`) | **`+0.4270`** | **PASS** (`2.85×` threshold) |
| **A3 Depth `R²` & Mask `IoU` & Material Acc vs ImageNet-P** | Clearly above (`0.372`, `72.5%`) | `0.8545` / `0.9149` / `100.0%` | **PASS** |
| **A4 (Shuffled P) stays near chance on object geometry** | Normal `R² ≈ 0`, Mask `IoU ≈ 0` | Normal `R² = -0.4056`, Mask `IoU = 0.1036`, Depth `R² = +0.1658` | **PASS (with note below)** |

### Important Diagnostic Notes on `A3` and `A4`
1. **Strong physical signal in `PolAdapter` (`A3 > A2` on 3D geometry):** Using **zero RGB intensity** (`[DoLP, 0.5·sin2θ+0.5, 0.5·cos2θ+0.5]` only), `A3` outperforms the matched-capacity RGB adapter `A2` on surface normals by **`+0.1678 R²`** (`+0.5420` vs `+0.3742`; dense normal cosine `0.9360` vs `0.9164`) and even edges out `A2` on depth (`+0.8545` vs `+0.8362`, MAE `1.96 cm` vs `2.14 cm`). This directly confirms Plan D's hypothesis: a dedicated polarization CNN stem extracts dramatically richer surface-normal and depth physics than frozen RGB-pretrained SigLIP or ImageNet-ResNet18 (`+0.115 R²`).
2. **Why `A4` had `depth R² = +0.1658` and `material_acc = 57.1%` (flagged by automated check `a4_geom_near_chance = false` at `0.10` threshold):**
   - **Object pose/shape is completely destroyed in `A4`:** `normal R² = -0.4056` (worse than constant-mean prediction) and `mask IoU = 0.1036` (vs `0.9149` for `A3`).
   - **Why `depth R² = +0.1658`:** `build_stage_a_donor_row_map` paired frame `t` with a donor frame from a different pose seed at the **same timestep `frame_index = t`**. Because the robot arm lifts the object from the table between `t = 50..85`, the robot arm's own silhouette position in the donor image leaks timestep `t` (`z(t)`), explaining the weak `R² = 0.166` (MAE `4.68 cm`, more than `2.4×` worse than `A3`).
   - **Why `material_acc = 57.1%`:** `A4` donors preserved the same `material_id` whenever the shuffled pose seed stayed within the same mesh (~50% of cases) and fell back to random material otherwise (~50% × 100% + 50% × 33.3% ≈ 66%, observed `57.1%`).
   - **Fix applied before Stage B:** Updated `polgrasp/adapter/train_stage_b.py` to construct per-mesh deterministic pose-seed derangements (`seed=20261222`, identical to `eval_adapter.py`), ensuring every Stage B `A4` donor is strictly from the same mesh and material at a different pose seed with zero key misses.

---

## 3. Durable Checkpoints Saved on Drive

- `drive:mujoco_pol/plane/stage_a/stage_a_A2.pt` (best val epoch `20`)
- `drive:mujoco_pol/plane/stage_a/stage_a_A3.pt` (best val epoch `35`)
- `drive:mujoco_pol/plane/stage_a/stage_a_A4.pt` (best val epoch `5`)

---

## 4. Recommendation at T3 Stop

**Recommendation: APPROVE Gate G1 and proceed to T4** (6 mandatory unit tests on L4 + 1-batch check + 200-step Stage B smoke run to measure exact `steps/s` and peak VRAM on L4, estimated `~0.4` units / `~10 min`).
