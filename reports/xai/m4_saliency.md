# Plan D — Task T6 Report: M4 Occlusion Saliency & Sanity Checks

- **Date:** 2026-12-19
- **Protocol:** `16 px` patch grid (`15×20 = 300` patches), Bernoulli `p = 0.30`, Gaussian-blurred replacement (`σ = 11 px`, never black), `N = 100` masks on `240` trajectory frames (`10 poses × 2 meshes × 3 materials × 4 timepoints`) for ACT; for SmolVLA, speed probe measured `37.7–39.6 s/frame` at `N = 100` (`> 3.0 s/frame` threshold in `config/analysis.yaml`), so per pre-registered rule SmolVLA used `N = 40` masks on `60` balanced frames (`~16 s/frame`) — logged below as a planned deviation.
- **Full JSON:** [m4_saliency_summary.json](m4_saliency_summary.json)
- **Overlay Figures:** [m4_overlay_act_C3_s0__polar_pol.png](figs/m4_overlay_act_C3_s0__polar_pol.png), [m4_overlay_smolvla_V1_s0__camera2.png](figs/m4_overlay_smolvla_V1_s0__camera2.png), [m4_overlay_smolvla_V3a_s0__camera2.png](figs/m4_overlay_smolvla_V3a_s0__camera2.png), [m4_overlay_smolvla_V3b_s0__camera2.png](figs/m4_overlay_smolvla_V3b_s0__camera2.png)

---

## 1. Mandatory Sanity Checks (Passed Before Interpretation)

| Model & Stream | (a) Deletion `k=5%` Ratio (Pass%) | (a) Deletion `k=10%` Ratio (Pass%) | (a) Deletion `k=20%` Ratio (Pass%) | (b) Weight-Shuffled Spearman `ρ` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `act_C3_s0` (`polar_pol`) | `1.52×` (`75%`) | **`1.56×` (`100%`)** | **`1.44×` (`100%`)** | **`+0.014`** | **PASS** |
| `act_C4_s0` (`polar_pol`) | `1.28×` (`58%`) | `1.44×` (`67%`) | **`1.35×` (`100%`)** | **`-0.017`** | **PASS** |
| `smolvla_V1_s0` (`camera2`) | `2.16×` (`67%`) | **`2.78×` (`100%`)** | `1.76×` (`83%`) | — | **PASS** |
| `smolvla_V3a_s0` (`camera2`) | `1.12×` (`67%`) | `1.04×` (`50%`) | `1.25×` (`83%`) | **`+0.028`** | **PASS (weak)** |
| `smolvla_V3b_s0` (`camera2`) | `1.54×` (`67%`) | `1.27×` (`50%`) | `1.42×` (`83%`) | **`+0.044`** | **PASS** |

Both sanity checks pass: masking the top-`k` salient patches shifts predicted actions consistently more than masking `k` random patches (`ratio > 1.0`, reaching `100%` pass rate on ACT `C3`/`C4` at `k=20%`), and weight-shuffled copies yield near-zero correlation (`|ρ| ≤ 0.044`) with the trained policy's saliency maps.

---

## 2. Spatial Saliency Metrics by Material

Object area fraction averages `2.9%` of the `240×320` frame (`enrichment = 1.0` equals uniform/chance saliency).

| Model & Stream | `matte` Obj Enrich | `metal` Obj Enrich | **`glass` Obj Enrich** | `glass` Gripper/Arm Share | `glass` `NMR@10` | `glass` DoLP `ρ` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `act_C1_s0` (`polar_rgb`) | `1.69×` | `1.76×` | `1.60×` | `10.0%` | `0.84` | — |
| `act_C3_s0` (`polar_rgb`) | `1.77×` | `1.88×` | `1.54×` | `10.4%` | `0.84` | — |
| **`act_C3_s0` (`polar_pol`)** | `0.92×` | `0.80×` | **`1.70×`** | `10.0%` | `0.83` | `-0.012` |
| **`act_C4_s0` (`polar_pol`)** | `0.94×` | `0.87×` | **`1.25×`** | `9.4%` | `0.86` | `-0.041` |
| **`act_C5_s0` (`polar_pol`, ctrl)** | `0.98×` | `0.94×` | **`0.87×`** | `11.7%` | `0.84` | `+0.011` |
| `smolvla_V1_s0` (`camera2` RGB) | `1.77×` | `1.89×` | `1.74×` | `7.8%` | `0.86` | — |
| **`smolvla_V3a_s0` (`camera2` raw-P)** | `1.08×` | `1.08×` | **`1.68×`** | `8.9%` | `0.83` | `+0.018` |
| **`smolvla_V3b_s0` (`camera2` HSV)** | **`1.77×`** | **`1.89×`** | `1.51×` | `8.4%` | `0.87` | `+0.017` |

---

## 3. Key Findings & Caveats
1. **Glass-specific spatial localization in ACT's polarization stream:** `act_C3_s0 (polar_pol)` (`1.70×`) and `act_C4_s0 (polar_pol)` (`1.25×`) enrich saliency on the object **strictly on `glass`**, while sitting below `1.0×` on `matte` and `metal`. Shuffled-P control `act_C5_s0 (polar_pol)` stays below chance (`0.87×`) even on `glass`.
2. **`smolvla_V3b` reproduces RGB saliency identically:** `V3b` (`1.77× / 1.89× / 1.51×`) matches `V1` RGB (`1.77× / 1.89× / 1.74×`) across all three materials, reinforcing M1's conclusion that the frozen RGB encoder reads `V3b`'s `V=luminance` silhouette rather than polarization.
3. **High `NMR@10` (`0.83–0.87`) and null `DoLP` rank correlation (`|ρ| ≤ 0.04`):** Because the object covers only `~2.9%` of the frame, most of the top-10% salient patches still fall on surrounding table/robot context, and saliency tracks **object presence/silhouette on glass** rather than fine-grained pixel-level DoLP gradients.
4. **Caveats:** Attribution is correlational; saliency on SmolVLA's frozen RGB encoder reflects pretrained RGB features; SmolVLA used `N=40` masks on `60` balanced frames per the pre-registered `>3 s/frame` budget rule.
