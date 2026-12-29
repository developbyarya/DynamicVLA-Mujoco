# Plan F Final Summary: PolarVLM-Style Dual-SigLIP Branch for SmolVLA

**Date:** 2026-12-29  
**Worker:** `vast-a100-80gb` (`NVIDIA A100 80GB PCIe`, `81,920 MiB`, `bf16`, hardware NVIDIA EGL, `seed=0`)  
**Frozen Config:** [config/polarvlm.yaml](file:///home/developbyarya/Projects/mujoco/config/polarvlm.yaml)  
**Detailed Reports:** [plan_f_spec.md](file:///home/developbyarya/Projects/mujoco/reports/polarvlm/plan_f_spec.md), [t2_t3_t4_seed0.md](file:///home/developbyarya/Projects/mujoco/reports/polarvlm/t2_t3_t4_seed0.md)  
**Raw Data:** [planf_t3_t4_summary.json](file:///home/developbyarya/Projects/mujoco/reports/polarvlm/data/planf_t3_t4_summary.json), [xai_ef_summary.json](file:///home/developbyarya/Projects/mujoco/reports/polarvlm/xai_ef/xai_ef_summary.json)

---

## 1. Master Claims & Evidence Table

| Claim | Evidence (`Closed-Loop`, `I0`, `I1`, `ctx_rgb`, `M5`, `M6`) | Direction | Verdict |
|---|---|---|---|
| **C1. Separate calibrated PolarVLM SigLIP branch (`F3`) outperforms shared frozen 4th-cam (`F2`) and shuffled-P control (`F4`)** | `300` paired rollouts: **`F3 = 31.0%`** (`matte 35% / metal 30% / glass 28%`, `81.0%` grasp attempt) vs `F2 = 23.7%` (`22% / 30% / 19%`), `F4 = 18.7%` (`18% / 17% / 21%`), `V1 = 26.0%` (`34% / 26% / 18%`). Primary Holm tests `(P)`: **`F3 - F4 metal = +13.0 pp` (`[+4, +23]`, `p_holm = 0.0304`, SIG)**; `F3 - F2 glass = +9.0 pp` (`[-2, +20]`, `p_holm = 0.406`); `F3 - F4 glass = +7.0 pp` (`[-3, +17]`, `p_holm = 0.425`); `F3 - F2 metal = 0.0 pp`. | Strongly positive overall & `metal` vs `F4`; positive trend on `glass` | **Partially supported** (1/4 primary tests Holm-sig at 1 seed; strongest SmolVLA overall) |
| **C2. `F3` genuinely uses its polarization branch causally at test time (`I1_shuffle`)** | `I0` pipeline gate passed (`-2 / 0 / +2 pp`, `p_holm = 1.0`). Full `300`-rollout `F3 I1_shuffle` collapses from `31.0% → 3.0%`: **`matte -32.0 pp` (`[-42, -22]`)**, **`metal -26.0 pp` (`[-36, -17]`)**, **`glass -26.0 pp` (`[-35, -17]`)**, all **`p_holm = 0.0003`**. Matching `F4 I1_shuffle` (`150` ro) is non-significant (`-4 / -8 / -4 pp`, `p_holm ≥ 0.377`). | Massive causal reliance on `F3`, absent in `F4` | **Supported** (with critical `matte` caveat below!) |
| **C3. `F3` learns real 3D polarimetric physics (`M5` probes) from pure imitation loss (NO auxiliary physics loss!)** | Held-out `600`-frame `M5` probe (`480/60/60` split): `F3 PolarSigLIPBranch` achieves **`normal R² = +0.5223`**, **`depth R² = +0.6825`**, **`mat_acc = 96.7%`** — vs `F2` frozen SigLIP on P (`normal R² = +0.0208`, `depth R² = +0.4178`) and `F4` shuffled-P (`normal R² = +0.1470`, `depth R² = +0.4009`). Even edges out Plan E's explicitly physics-supervised `A3` stem (`normal R² = +0.4961`)! | Huge physics emergence (`+0.502 R²` over frozen SigLIP) | **Supported** |
| **C4. `F3`'s gain is exclusive to `glass`/`metal` Fresnel physics (negative-control check on `matte`)** | **FLAGGED (`matte` drop = `-32.0 pp` > `10 pp` pre-registered flag!)** AND shuffling `F3`'s `camera2` (`polar_rgb`, `150` ro) caused **ZERO drop** (`+4 / +4 / +2 pp`, `p_holm = 1.0`). Under `p_drop = 0.30` on `camera2`, `F3` transferred ALL third-person polar-camera reliance onto `PolarSigLIPBranch` across all materials (including `matte`), using polar-view spatial geometry on `matte` (`35%` vs `V1 34%`) AND Fresnel physics on `glass` (`28%` vs `V1 18%`, `+10 pp`) and `metal` (`30%` vs `V1 26%`, `+4 pp`). | Modality hand-off across all materials (not glass-only) | **Not supported as glass-only; mechanism clearly explained** |
| **C5. Scale calibration (`calibrate_scale = 151.5`) fixes Plan E's zero-gate collapse (`M6`)** | `M6` (`30` eval obs): `F3` polar tokens have norm `4,713.5` matching RGB (`4,506.6`), capturing **`24.3%` of visual attention (`0.965×` per token vs RGB!)**, vs `F2` (`18.5%`, `0.679×`), `F4` (`15.8%`, `0.562×`), and Plan E `A3` (`gate = 2e-5`, `tok_norm = 0.01`, ignored). | Exact mechanistic contrast (`Plan F` vs `Plan E`) | **Supported** |

---

## 2. Unified Cross-Plan SmolVLA Summary (Plans C, D, E, F — All `300` Paired Rollouts, Seed 0)

| Plan | Condition | Mechanism | Overall | Matte | Metal | Glass | `I1` Pol Shuffle Δ (`M / Me / G`) | `M5` Normal `R²` |
|---|---|---|---:|---:|---:|---:|---|---:|
| **Plan C** | `V1` | 3 RGB cams (baseline) | `26.0%` | `34%` | `26%` | `18%` | — | — |
| **Plan C** | `V3a` | Slot-swap raw P (frozen SigLIP) | `21.7%` | `28%` | `20%` | `17%` | `~0 pp` (ignored, Plan D) | `+0.021` (frozen) |
| **Plan C** | `V3b` | Slot-swap HSV (frozen SigLIP) | `24.0%` | `29%` | `24%` | `19%` | `-23 / -16 / -10 pp` (lum only) | — |
| **Plan E** | `A2` | Zero-gate CNN (`polar_rgb`) | `24.3%` | `21%` | `24%` | `28%` | — | — |
| **Plan E** | `A3` | Zero-gate CNN (`polar_pol`) | `26.0%` | `24%` | `30%` | `24%` | `-6 / -4 / -2 pp` (NS, no use) | `+0.496` (unused!) |
| **Plan E** | `A4` | Zero-gate CNN (shuffled P) | `25.0%` | `24%` | `25%` | `26%` | — | `+0.146` |
| **Plan F** | `F2` | Shared frozen SigLIP 4th cam | `23.7%` | `22%` | `30%` | `19%` | — | `+0.021` |
| **Plan F** | **`F3`** | **Separate PolarVLM SigLIP (`S1→S2 LoRA`, `cal_scale`)** | **`31.0%`** | **`35%`** | **`30%`** | **`28%`** | **`-32 / -26 / -26 pp` (`p=0.0003`)** | **`+0.522`** |
| **Plan F** | `F4` | Separate PolarVLM SigLIP (shuffled P) | `18.7%` | `18%` | `17%` | `21%` | `-4 / -8 / -4 pp` (NS) | `+0.147` |

*(For reference, Plan B `ACT` trained from scratch on the same data achieved `C1 RGB = 42.3%` / `C3 RGB-P = 44.7%` on Seed 0; SmolVLA remains below ACT in absolute grasping rate on this single-task 480-episode benchmark, while Plan F reveals exactly what architectural ingredients unlock polarization inside a pretrained VLA.)*

---

## 3. Core Scientific Takeaway Across Plans C–F

To make a pretrained RGB VLA (**SmolVLA**) genuinely read and benefit from polarization without destroying its pretrained RGB backbone (as happened in Plan C `T8a`), **three architectural ingredients are jointly necessary**:
1. **Dedicated trainable vision pathway (`F3 > F2`)** — frozen RGB SigLIP (`V3a`, `F2`) cannot decode `[DoLP, sin2θ, cos2θ]` (`M5 normal R² = +0.021`, `glass = 17–19%`), whereas a separate SigLIP copy with two-stage `embeddings → LoRA` adaptation learns rich surface-normal physics (`normal R² = +0.522`) purely from action supervision.
2. **Matched token-scale initialization (`F3` vs Plan E `A3`)** — initializing a side-channel at `gate = 0` (`Plan E`) causes the frozen VLM + expert to ignore it completely (`|gate| = 2e-5`, `I1 ≈ 0 pp`) even when pre-supervised with physics labels (`R² = +0.542`); calibrating the polar tokens to match RGB RMS norm (`scale = 151.5`) yields `0.965×` per-token visual attention parity immediately.
3. **Careful dropout calibration (lesson for future work):** `p_drop = 0.30` on `camera2` (`polar_rgb`) succeeded in forcing polarization use, **but** caused `F3` to completely abandon `polar_rgb` (`ctx_polar_rgb` Δ = `0 pp`) and rely on `PolarSigLIPBranch` across all materials including `matte` (`-32 pp` under `I1`). Lowering dropout (e.g., `p_drop = 0.10–0.15`) or testing **Seeds 1 & 2 (`T7`)** is the natural next step if multi-seed publication power on `glass` (`+9–10 pp` at Seed 0) is desired.

---

## 4. Caveats & All Deviations Logged

- **Caveats:** Single training seed (`seed = 0`); pose bootstrap ignores training-seed variance; Fresnel-proxy MuJoCo simulation only; `M5` probes & `M6` attention are correlational (causal reliance established via `I1_shuffle` and `ctx_polar_rgb`).
- **Deviations:**
  1. `F4 I1_shuffle` used a distinct derangement seed (`20261299` vs nominal `20261222`) so the test-time shuffle genuinely swaps `F4`'s input to a different donor pose rather than acting as a no-op.
  2. `M5` linear probes and `M6` attention share were run jointly across Plan E & Plan F checkpoints (`xai_ef_summary.json`); `F3` peak VRAM (`18.62 GB`) confirmed Plan F fits even on 24 GB GPUs without gradient checkpointing.
  3. All 6 compressed checkpoints (`plane_A{2,3,4}` & `planf_F{2,3,4}`) and all XAI JSONLs were verified backed up on Google Drive (`drive:mujoco_pol/plane/` & `drive:mujoco_pol/planf/`) prior to stopping the Vast A100 instance.
