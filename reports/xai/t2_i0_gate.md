# Plan D — Task T2 Report: M1 Offline Action-Shift & Closed-Loop `I0` Gate

- **Date:** 2026-12-15
- **Worker:** `colab-l4` (`NVIDIA L4`, `bf16`, `MUJOCO_GL=egl`, session `pland_xai`)
- **Config:** [config/analysis.yaml](../../config/analysis.yaml) (frozen at T1; zero deviations)
- **Unit Tests:** `tests/test_polgrasp_pland_xai.py` — **26/26 PASSED** (`3.24 s`)
- **Result Files:** `reports/xai/m1_offline_summary.json`, `reports/xai/m1_i0_gate_summary.json`

---

## 1. Closed-Loop `I0` Gate & Noise Floor (`1,500` rollouts)

All 6 polarization policies were re-evaluated with the `I0_none` wrapper on the frozen analysis subset (first 25 poses/mesh × 2 meshes × 3 materials = `150` rollouts) using identical rollout seeds (`offset=0`) and compared against the original Plan B / Plan C JSONL results on the exact same `150` poses. Four Seed 0 runs were also repeated with `rollout_seed_offset=7777` to measure the closed-loop noise floor.

| Run | Orig (`150` subset) | `I0_ref` | Delta (`I0 − Orig`) | `I0_rep` (`+7777`) | Noise Floor (`|rep − ref|`) | Orig (`300` full) | Speed (`s/ro`) | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `act_C3_s0` | 25.3% | 25.3% | **0.0 pp** | 26.7% | 1.3 pp | 32.7% | 17.27 | **PASS** |
| `act_C4_s0` | 34.7% | 34.7% | **0.0 pp** | 35.3% | 0.7 pp | 40.0% | 17.04 | **PASS** |
| `act_C3_s1` | 28.7% | 28.0% | **-0.7 pp** | — | — | 31.0% | ~17.1 | **PASS** |
| `act_C4_s1` | 26.7% | 26.7% | **0.0 pp** | — | — | 29.7% | ~17.1 | **PASS** |
| `smolvla_V3a_s0` | 25.3% | 26.7% | **+1.3 pp** | 19.3% | 7.3 pp | 22.3% | 19.36 | **PASS** |
| `smolvla_V3b_s0` | 20.0% | 18.7% | **-1.3 pp** | 22.0% | 3.3 pp | 23.7% | 21.40 | **PASS** |

**Verdict:** **6/6 PASS.** Every ACT policy reproduces the original evaluation within `0.0–0.7 pp` (`noise floor <= 1.3 pp`), and both SmolVLA policies reproduce within `±1.3 pp` (well inside their flow-matching noise floor of `3.3–7.3 pp`). No pipeline mismatch exists.

---

## 2. M1 Offline Action-Shift Probe (`12/12` runs, `150` held-out frames/run)

Normalized L2 shift across executed action steps (divided by training-split action std per dimension):

| Run | `I0` noise (glass) | `I1_shuffle` (matte / metal / **glass**) | `I2_neutral` (glass) | `I3_blur` (glass) | `I4_noise` (glass) | `I5_dolp_only` (glass) | `I5_aolp_only` (glass) | `I6_cross_mat` (glass) | Top Context Stream (glass) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `act_C3_s0` | 0.0217 | 0.0079 / 0.0067 / **0.1112** | 0.2296 | 0.1744 | 0.0218 | 0.1771 | 0.0336 | 0.0875 | `polar_rgb` 1.568, `global` 0.504, `wrist` 0.190 |
| `act_C3_s1` | 0.0172 | 0.0057 / 0.0044 / **0.0885** | 0.1116 | 0.0864 | 0.0176 | 0.1232 | 0.0236 | 0.0699 | — |
| `act_C4_s0` | 0.0462 | 0.0070 / 0.0058 / **0.1212** | 0.1522 | 0.1185 | 0.0226 | 0.1082 | 0.0312 | 0.0987 | `polar_rgb` 1.114, `depth` 0.628, `global` 0.290 |
| `act_C4_s1` | 0.0277 | 0.0040 / 0.0032 / **0.0708** | 0.0742 | 0.0759 | 0.0161 | 0.1406 | 0.0218 | 0.0602 | — |
| `act_C5_s0` (ctrl) | 0.0037 | 0.0030 / 0.0037 / **0.0056** | 0.2265 | 0.1068 | 0.0027 | 0.1284 | 0.0191 | 0.0048 | — |
| `act_C5_s1` (ctrl) | 0.0024 | 0.0021 / 0.0022 / **0.0054** | 0.0767 | 0.0450 | 0.0026 | 0.0804 | 0.0149 | 0.0051 | — |
| `smolvla_V3a_s0` | 0.3179 | 0.1513 / 0.1496 / **0.2273** | 0.2268 | 0.2057 | 0.1101 | 0.2145 | 0.1350 | 0.2221 | `camera3` 1.346, `camera1` 0.742 |
| `smolvla_V3b_s0` | 0.2772 | 0.7008 / 0.7035 / **0.7522** | 0.7546 | 0.5198 | 0.4854 | — | — | 0.2798 | — |
| `smolvla_V5_s0` (ctrl) | 0.3138 | 0.1077 / 0.1198 / **0.1217** | 0.2183 | 0.2164 | 0.0928 | 0.1878 | 0.1145 | 0.1306 | — |

### Key Mechanism Signals (Offline, Pre-Closed-Loop)
1. **ACT (`C3`, `C4`, replicated across Seed 0 & Seed 1):** Strong, glass-specific polarization sensitivity (`I1_shuffle` is **15–20× larger on glass** than on matte/metal, and **2.6–5.2× above `I0` noise floor**), while shuffled-P controls (`C5`) sit near `0.005`. On `I5`, zeroing AoLP (`I5_dolp_only`) shifts actions **3.5–6.5× more** than zeroing DoLP (`I5_aolp_only`).
2. **SmolVLA `V3b` (HSV pseudo-color):** Massive `I1_shuffle` across all materials (`0.70–0.75`), yet `I6_cross_material = 0.258–0.288` (indistinguishable from `I0` noise floor `0.27`). This indicates the frozen RGB encoder reads `V3b` primarily for its **luminance (`V`) object silhouette**, not polarization contrast.
3. **SmolVLA `V3a` (raw channels):** `I1_shuffle` (`0.227` on glass) remains below SmolVLA's flow-matching `I0` noise floor (`0.318`), though glass is `+51%` higher than matte/metal (`0.150`) and `~1.9×` higher than control `V5` (`0.122`).

---

## 3. Compute Accounting & Next Step
- **Colab Balance after T2:** `339.64` compute units (`~24.2` units spent across T2 setup + 12 offline runs + 1,500 `I0` rollouts; `2.73/hr`).
- **Next:** Proceed directly to **T3 (M1 Closed-Loop Interventions)** on `pland_xai`, followed by the mandatory **T3 STOP** to present the Holm-corrected delta table.
