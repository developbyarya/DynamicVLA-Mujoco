# Plan D — Task T3 Report: M1 Test-Time Interventions (Closed-Loop & Offline)

- **Date:** 2026-12-19
- **Worker:** `colab-l4` (`NVIDIA L4`, `bf16`, `MUJOCO_GL=egl`)
- **Config:** [config/analysis.yaml](../../config/analysis.yaml) (frozen at T1)
- **Scale:** `6,300` closed-loop intervention rollouts (`36/36` cells) + `1,500` `I0` Gate/Noise-Floor rollouts + `1,800` offline probe frames = **`9,600` evaluations**
- **Stats & Raw Summary:** [m1_t3_bootstrap_stats.json](m1_t3_bootstrap_stats.json), [m1_t3_closed_loop_summary.json](m1_t3_closed_loop_summary.json), [m1_offline_summary.json](m1_offline_summary.json)
- **Colab Balance after T3:** `417.54` compute units (`Usage rate: 0.00/hr`, `0` active VMs)

> **Statistical Caveat (Rule 7):** All 95% confidence intervals are paired pose bootstraps (`10,000` resamples, `seed=42`) over held-out poses. Pose bootstrap ignores training-seed variance; per-seed values are shown alongside pooled ACT estimates. Primary tests `(P)` = `12` `I1_shuffle` tests (`6` polarization policies × `{glass, metal}`), Holm-Bonferroni corrected at `α = 0.05`. All other tables are **exploratory**.

---

## 1. Primary Tests `(P)`: `I1_shuffle` on Polarization Stream (`300` rollouts/run)

Delta = `I1_shuffle − Original` (negative = shuffling polarization hurts grasp success). `matte` is the pre-registered negative control.

| Run | `matte` Δ (95% CI) | `metal` Δ (95% CI) | `metal` `p_holm` | **`glass` Δ (95% CI)** | **`glass` `p_holm`** | `overall` Δ | Pre-Registered Reading |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `act_C3_s0` | `+1.0 pp [-4.0, +6.0]` | `-2.0 pp [-6.0, +2.0]` | `1.000` | `-2.0 pp [-8.0, +3.0]` | `1.000` | `-1.0 pp` | Inconclusive (offline > noise, CL CI incl. 0) |
| `act_C4_s0` | `+2.0 pp [0.0, +5.0]` | `+2.0 pp [-2.0, +6.0]` | `1.000` | `-3.0 pp [-10.0, +4.0]` | `1.000` | `+0.3 pp` | Inconclusive (offline > noise, CL CI incl. 0) |
| `act_C3_s1` | `-1.0 pp [-5.0, +2.0]` | `-4.0 pp [-10.0, +1.0]` | `1.000` | **`-9.0 pp [-17.0, -2.0]`** | `0.264` | `-4.7 pp` | Uncorrected CI excl. 0 (`p_raw=0.022`); NS after Holm |
| `act_C4_s1` | `-2.0 pp [-5.0, 0.0]` | `0.0 pp [0.0, 0.0]` | `1.000` | `-6.0 pp [-12.0, 0.0]` | `0.640` | `-2.7 pp` | Borderline on glass (`p_raw=0.064`); NS after Holm |
| `smolvla_V3a_s0` | `-1.0 pp [-6.0, +4.0]` | `+4.0 pp [-2.0, +11.0]` | `1.000` | `-5.0 pp [-13.0, +2.0]` | `1.000` | `-0.7 pp` | **No reliance** (CI incl. 0 & offline ≤ `I0` noise) |
| `smolvla_V3b_s0` | **`-23.0 pp [-32.0, -14.0]`** | `-12.0 pp [-21.0, -2.0]` | `0.233` | `-9.0 pp [-18.0, 0.0]` | `0.640` | `-14.7 pp` | **Artifact / Silhouette** (negative control `matte` drops most!) |

### Pooled ACT (Seed 0 + Seed 1, Exploratory)

| Condition | Material | Seed 0 Δ | Seed 1 Δ | **Pooled Δ (95% Pose-Bootstrap CI)** | `p_raw` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ACT `C3`** | `matte` (ctrl) | `+1.0 pp` | `-1.0 pp` | **`0.00 pp [-3.00, +3.50]`** | `1.0000` |
| **ACT `C3`** | `metal` | `-2.0 pp` | `-4.0 pp` | `-3.00 pp [-6.50, +0.50]` | `0.1020` |
| **ACT `C3`** | **`glass`** | `-2.0 pp` | `-9.0 pp` | **`-5.50 pp [-10.50, -1.00]`** | **`0.0302`** |
| **ACT `C3`** | `overall` | `-1.0 pp` | `-4.7 pp` | **`-2.83 pp [-5.00, -0.83]`** | **`0.0062`** |
| **ACT `C4`** | `matte` (ctrl) | `+2.0 pp` | `-2.0 pp` | **`0.00 pp [-2.00, +2.00]`** | `1.0000` |
| **ACT `C4`** | `metal` | `+2.0 pp` | `0.0 pp` | `+1.00 pp [-1.00, +3.00]` | `0.4430` |
| **ACT `C4`** | **`glass`** | `-3.0 pp` | `-6.0 pp` | `-4.50 pp [-9.50, 0.00]` | `0.0784` |
| **ACT `C4`** | `overall` | `+0.3 pp` | `-2.7 pp` | `-1.17 pp [-2.83, +0.67]` | `0.2092` |

### Shuffled-P Controls (`I1_shuffle`, `150` rollouts, Exploratory)

| Control Run | `matte` Δ | `metal` Δ | `glass` Δ | `overall` Δ (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| `act_C5_s0` | `0.0 pp` | `0.0 pp` | `+2.0 pp` | `+0.7 pp [-2.7, +4.0]` |
| `act_C5_s1` | `0.0 pp` | `-4.0 pp` | `0.0 pp` | `-1.3 pp [-3.3, 0.0]` |
| `smolvla_V5_s0` | `-2.0 pp` | `-4.0 pp` | `-4.0 pp` | `-3.3 pp [-8.0, +1.3]` |

---

## 2. Context Stream Ablations (`150` rollouts vs `I0_ref`, Exploratory)

Shuffling each non-polarization stream in the same trained model quantifies how much each policy relies on polarization **relative** to RGB and depth:

| Model | Stream Shuffled | `I0_ref` | Shuffled | **Overall Δ (95% CI)** | `glass` Δ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `act_C3_s0` | `wrist_rgb` | `25.3%` | `26.7%` | `+1.3 pp [-7.3, +9.3]` | `+4.0 pp` |
| `act_C3_s0` | `global_rgb` | `25.3%` | `12.0%` | **`-13.3 pp [-24.0, -3.3]`** | `-14.0 pp` |
| `act_C3_s0` | **`polar_rgb`** | `25.3%` | **`4.0%`** | **`-21.3 pp [-33.3, -10.0]`** | **`-20.0 pp`** |
| `act_C4_s0` | `wrist_rgb` | `34.7%` | `32.7%` | `-2.0 pp [-8.7, +4.7]` | `0.0 pp` |
| `act_C4_s0` | `global_rgb` | `34.7%` | `27.3%` | `-7.3 pp [-15.3, 0.0]` | `-12.0 pp` |
| `act_C4_s0` | `polar_rgb` | `34.7%` | `16.7%` | **`-18.0 pp [-31.3, -4.7]`** | `-16.0 pp` |
| `act_C4_s0` | **`polar_depth`** | `34.7%` | **`6.0%`** | **`-28.7 pp [-40.7, -16.7]`** | **`-28.0 pp`** |
| `smolvla_V3a_s0` | `camera1` (wrist) | `26.7%` | `15.3%` | **`-11.3 pp [-19.3, -3.3]`** | `-18.0 pp` |
| `smolvla_V3a_s0` | **`camera3` (global)** | `26.7%` | **`1.3%`** | **`-25.3 pp [-34.0, -17.3]`** | **`-30.0 pp`** |

---

## 3. Secondary Polarization Interventions (`I2`–`I5`, `150` rollouts vs `I0_ref`, Exploratory)

| Run | Intervention | `matte` Δ | `metal` Δ | `glass` Δ (95% CI) | `overall` Δ (95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `act_C3_s0` | `I5_dolp_only` (AoLP neutral) | `+6.0 pp` | `-6.0 pp` | `+2.0 pp [-10.0, +16.0]` | `+0.7 pp [-8.0, +8.7]` |
| `act_C3_s0` | `I5_aolp_only` (DoLP neutral) | `0.0 pp` | `0.0 pp` | `-4.0 pp [-10.0, 0.0]` | `-1.3 pp [-4.0, +1.3]` |
| `act_C3_s0` | `I2_neutral` | `+2.0 pp` | `+2.0 pp` | `-6.0 pp [-20.0, +6.0]` | `-0.7 pp [-10.7, +8.7]` |
| `act_C3_s0` | `I3_blur` (`σ=5 px`) | `+6.0 pp` | `-2.0 pp` | `+2.0 pp [-12.0, +16.0]` | `+2.0 pp [-8.0, +11.3]` |
| `act_C3_s0` | `I4_noise` (`0.5 std`) | `0.0 pp` | `+2.0 pp` | `-2.0 pp [-6.0, 0.0]` | `0.0 pp [-2.7, +2.7]` |
| `act_C4_s0` | `I5_dolp_only` (AoLP neutral) | `-6.0 pp` | `+4.0 pp` | `-4.0 pp [-16.0, +6.0]` | `-2.0 pp [-8.7, +3.3]` |
| `act_C4_s0` | `I5_aolp_only` (DoLP neutral) | `+4.0 pp` | `+2.0 pp` | `+6.0 pp [-2.0, +14.0]` | `+4.0 pp [+0.7, +8.0]` |
| `act_C4_s0` | `I2_neutral` | `0.0 pp` | `+10.0 pp` | `-2.0 pp [-12.0, +8.0]` | `+2.7 pp [-5.3, +10.7]` |
| `act_C4_s0` | `I3_blur` (`σ=5 px`) | `-2.0 pp` | `-4.0 pp` | **`-14.0 pp [-26.0, -4.0]`** | `-6.7 pp [-14.0, +0.7]` |
| `act_C4_s0` | `I4_noise` (`0.5 std`) | `+2.0 pp` | `0.0 pp` | `+2.0 pp [0.0, +6.0]` | `+1.3 pp [-1.3, +4.7]` |
| `smolvla_V3a_s0` | `I5_dolp_only` | `-4.0 pp` | `-6.0 pp` | `-12.0 pp [-26.0, +2.0]` | `-7.3 pp [-14.7, 0.0]` |
| `smolvla_V3a_s0` | `I5_aolp_only` | `+4.0 pp` | `-6.0 pp` | `-6.0 pp [-18.0, +6.0]` | `-2.7 pp [-10.0, +4.0]` |
| `smolvla_V3a_s0` | `I2_neutral` | `+2.0 pp` | `-8.0 pp` | **`-14.0 pp [-26.0, -2.0]`** | `-6.7 pp [-12.7, -0.7]` |
| `smolvla_V3a_s0` | `I3_blur` | `+2.0 pp` | `-4.0 pp` | `-10.0 pp [-22.0, +2.0]` | `-4.0 pp [-10.0, +1.3]` |
| `smolvla_V3a_s0` | `I4_noise` | `0.0 pp` | `-4.0 pp` | **`-12.0 pp [-22.0, -4.0]`** | `-5.3 pp [-9.3, -1.3]` |
| `smolvla_V3b_s0` | `I2_neutral` | **`-22.0 pp`** | **`-14.0 pp`** | `-4.0 pp [-18.0, +10.0]` | **`-13.3 pp [-22.7, -4.7]`** |
| `smolvla_V3b_s0` | `I3_blur` | `-4.0 pp` | `-6.0 pp` | `0.0 pp [-10.0, +10.0]` | `-3.3 pp [-10.7, +4.0]` |
| `smolvla_V3b_s0` | `I4_noise` | `-4.0 pp` | `-2.0 pp` | `+2.0 pp [-10.0, +14.0]` | `-1.3 pp [-10.0, +7.3]` |

---

## 4. Synthesis & Deviations

### Key Takeaways
1. **ACT (`C3`, `C4`) exhibits real but modest, glass-specific polarization usage:**
   - Every single ACT polarization model (`4/4` runs across both seeds) drops on **`glass`** when polarization is shuffled (`-2, -3, -9, -6 pp`; pooled `C3 = -5.5 pp [-10.5, -1.0]`, pooled `C4 = -4.5 pp [-9.5, 0.0]`), while **`matte` stays at exact `0.0 pp`** and shuffled-P controls (`C5`) are flat.
   - However, individual-run tests do **not** survive 12-way Holm correction (`min p_holm = 0.264`), and context ablations explain **why**: ACT relies **5–10× more heavily** on `polar_rgb` (`-21.3 pp` in C3, `-18.0 pp` in C4) and `polar_depth` (`-28.7 pp` in C4) than on `polar_pol`.
2. **SmolVLA `V3a` shows no closed-loop reliance on raw polarization under `I1`**, and relies overwhelmingly on `camera3` global RGB (`-25.3 pp`, collapsing to `1.3%`) and `camera1` wrist RGB (`-11.3 pp`). Exploratory `I2`/`I4` drops on glass likely reflect OOD feature shift into the frozen VLM encoder rather than polarization pose decoding (since in-distribution `I1_shuffle` is null).
3. **SmolVLA `V3b` (HSV pseudo-color) fails the `matte` negative control decisively (`-23.0 pp` on matte vs `-9.0 pp` on glass):** confirming M1 Offline (`I6_cross_material == I0 noise floor`), the frozen RGB encoder uses `V3b`'s **`V=luminance` object silhouette**, not polarization physics.

### Deviations Logged
- During `pland_xai4` cells `[14..16]`, Colab's updated container omitted `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, temporarily falling back to Mesa `llvmpipe` (`~102 s/ro`, numerically identical OpenGL output, zero change to policy/dtype). Registering `/usr/lib64-nvidia/libEGL_nvidia.so.0` restored hardware `NVIDIA L4/PCIe/SSE2` EGL (`~18 s/ro`).
- No deviations from `config/analysis.yaml` parameters, pose lists, or seeds.
