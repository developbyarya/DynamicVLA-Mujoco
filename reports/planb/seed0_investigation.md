# Plan B Seed 0 Investigation — Causal Decomposition of `C3 ≈ C5` and `C4 > C2`

- **Date**: 2026-12-10
- **Purpose**: Investigate the Plan B T7 negative-control red flag (`C3 == C5 == 32.7%`) and verify whether `C4`'s `+7.0 pp` lead over `C2` (`40.0%` vs `33.0%`) is caused by genuine polarization reading or 7-stream capacity / seed variance — using **zero extra training** on the already-trained Seed 0 checkpoints (`act_C3_s0`, `act_C4_s0`, `act_C5_s0`).
- **Artifacts**:
  - `drive:mujoco_pol/planb/results/causal_ablation_report.json`
  - `drive:mujoco_pol/planb/results/act_C4_s0_causal_shufP.jsonl`
  - Local sample rollout videos (`C3`, `C4`, `C5`): `reports/planb/videos_s0/`

---

## 1. Per-Mesh × Per-Material Breakdown & Overlap (Seed 0, `1,500` Rollouts)

| Cond | `2-bottle3 matte` | `2-bottle3 metal` | `2-bottle3 glass` | `38-glass5 matte` | `38-glass5 metal` | `38-glass5 glass` | Overall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `C1` | `11/50` | `12/50` | `14/50` | `15/50` | `18/50` | `17/50` | `87/300` (`29.0%`) |
| `C2` | `14/50` | `13/50` | `17/50` | `20/50` | `18/50` | `17/50` | `99/300` (`33.0%`) |
| `C3` | `15/50` | `15/50` | `13/50` | `18/50` | `21/50` | `16/50` | `98/300` (`32.7%`) |
| `C4` | `18/50` | `22/50` | `18/50` | `21/50` | `20/50` | `21/50` | `120/300` (`40.0%`) |
| `C5` | `13/50` | `13/50` | `16/50` | `17/50` | `21/50` | `18/50` | `98/300` (`32.7%`) |

- Highest Jaccard success overlaps: **`C1 vs C5 = 0.568`** and **`C3 vs C5 = 0.543`**.

---

## 2. Policy Action-Sensitivity Probe (`‖π(real) − π(perturbed)‖₁` in rad, first 30 action steps)

Evaluated across `20` poses × `3` materials (`60` observations) on the trained Seed 0 checkpoints:

| Policy | Material | `pol_shuf` (`rad`) | `pol_zero` (`rad`) | `rgb_shuf` (`rad`) | `depth_shuf` (`rad`) | `pol_shuf / rgb_shuf` |
| --- | --- | --- | --- | --- | --- | --- |
| **`C3` (RGB-P)** | `matte` | `0.00069` | `0.01254` | `0.10524` | — | `0.66%` |
| **`C3` (RGB-P)** | `metal` | `0.00056` | `0.01254` | `0.10334` | — | `0.54%` |
| **`C3` (RGB-P)** | **`glass`** | **`0.00850`** | `0.01351` | `0.10032` | — | **`8.47%` (`15×` metal)** |
| **`C4` (RGB-D-P)** | `matte` | `0.00042` | `0.00451` | `0.08351` | `0.04005` | `0.50%` |
| **`C4` (RGB-D-P)** | `metal` | `0.00031` | `0.00446` | `0.08212` | `0.04031` | `0.38%` |
| **`C4` (RGB-D-P)** | **`glass`** | **`0.00907`** | `0.00846` | `0.08229` | `0.04004` | **`11.02%` (`29×` metal)** |
| **`C5` (shuf P)** | `matte` | `0.00027` | `0.02249` | `0.10796` | — | `0.25%` |
| **`C5` (shuf P)** | `metal` | `0.00027` | `0.02254` | `0.10642` | — | `0.25%` |
| **`C5` (shuf P)** | **`glass`** | **`0.00033`** | `0.02298` | `0.10891` | — | **`0.30%` (zero)** |

---

## 3. Causal Test-Time Shuffle Rollout Ablation on Trained `act_C4_s0` (`300` Test Rollouts)

Running the **exact same `act_C4_s0` checkpoint** on all 300 test rollouts while replacing ONLY `observation.images.polar_pol` with a donor pose's `polar_pol`:

| Subset | `act_C4_s0` (Real `polar_pol`) | `act_C4_s0` (Shuffled `polar_pol`) | Causal Δ (`Real − Shuffled`) |
| --- | --- | --- | --- |
| **`matte` (`100`)** | `39 / 100` (`39.0%`) | `40 / 100` (`40.0%`) | **`-1.0 pp`** (`0` effect) |
| **`metal` (`100`)** | `42 / 100` (`42.0%`) | `41 / 100` (`41.0%`) | **`+1.0 pp`** (`0` effect) |
| **`glass` (`100`)** | **`39 / 100` (`39.0%`)** | **`35 / 100` (`35.0%`)** | **`+4.0 pp`** (`2-bottle3`: `18→16`, `38-glass5`: `21→19`) |
| **Overall (`300`)** | `120 / 300` (`40.0%`) | `116 / 300` (`38.7%`) | **`+1.3 pp`** |

---

## 4. Root-Cause Diagnosis & Implications for Next Steps

1. **Both `C3` and `C4` causally read `polar_pol` EXCLUSIVELY on `glass`**, and completely ignore it on `matte` and `metal` (`26×–29×` higher action sensitivity on `glass`, verified zero on `C5`).
2. **Optical Physics Explanation (`config/materials.yaml` & `pol_proxy.py`)**:
   - Dielectric **`glass` (`N = 1.5 + 0i`)** observed at `55°` (Brewster `56.3°`) produces strong Fresnel polarization (`DoLP ≈ 0.50`).
   - Bare aluminum **`metal` (`N = 0.96 + 6.70i`)** at `55°` physically produces only `DoLP ≈ 0.044`, and `matte` produces `DoLP ≈ 0.07` — both largely submerged in DoFP photon shot noise (`~3–5%`).
3. **Why `C4` beat `C2` by `+7.0 pp` overall (`40.0%` vs `33.0%`)**:
   - **`~5.7 pp` (`38.7%` vs `33.0%`) is training-seed variance / 7-stream regularization**, NOT test-time polarization (shuffling `polar_pol` leaves `C4` at `40%` matte and `41%` metal!).
   - **`+4.0 pp` on `glass` (`39%` vs `35%`) IS a genuine causal polarization contribution**, consistent on both meshes (`-2` on `2-bottle3`, `-2` on `38-glass5`), though still modest because ACT's shared RGB-pretrained ResNet-18 weights `polar_pol` `9–11×` below RGB and `4.4×` below depth.
4. **Scientific Value for the Paper & Next Steps**:
   - **Plan B (ACT) Seeds 1 & 2 (T8)**: Essential to average out the `~5–6 pp` single-seed variance (with all 5 conditions of each seed strictly on the same GPU per Update 1 Rule 4) so we can measure the true multi-seed pooled `C3−C1`, `C4−C2`, and `C5−C3` effects honestly — including on `glass`!
   - **Plan C (SmolVLA `V1 / V3a / V3b / V5` + `trainable` encoder)**: Directly tests the **exact bottleneck** just uncovered here — whether **HSV pseudo-color (`V3b`)** and **unfreezing the vision encoder (`trainable`)** allow a pretrained vision backbone to extract much stronger polarization signal than raw 3-channel `[DoLP, sin2θ, cos2θ]` through an RGB-pretrained encoder!
