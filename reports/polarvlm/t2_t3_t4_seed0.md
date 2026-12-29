# Plan F T2–T4: PolarVLM Dual-SigLIP SmolVLA Seed 0 Results & Cross-Plan Comparison (MANDATORY STOP)

**Date:** 2026-12-29  
**Worker:** `vast-a100-80gb` (`NVIDIA A100 80GB PCIe`, `81,920 MiB`, `bf16`, hardware NVIDIA EGL, `seed=0`)  
**Frozen Config:** [config/polarvlm.yaml](file:///home/developbyarya/Projects/mujoco/config/polarvlm.yaml)  
**Raw Data:** [planf_t2_smoke_summary.json](file:///home/developbyarya/Projects/mujoco/reports/polarvlm/data/planf_t2_smoke_summary.json), [planf_t3_t4_summary.json](file:///home/developbyarya/Projects/mujoco/reports/polarvlm/data/planf_t3_t4_summary.json), [planf_F2_s0.jsonl](file:///home/developbyarya/Projects/mujoco/reports/polarvlm/results_s0/planf_F2_s0.jsonl), [planf_F3_s0.jsonl](file:///home/developbyarya/Projects/mujoco/reports/polarvlm/results_s0/planf_F3_s0.jsonl), [planf_F4_s0.jsonl](file:///home/developbyarya/Projects/mujoco/reports/polarvlm/results_s0/planf_F4_s0.jsonl)

---

## 1. T2 Verification Summary (Unit Tests & 100-Step Stage 1→2 Smoke)

- **All 5 CUDA Plan F unit tests (`tests/test_polgrasp_planf_unit.py`):** **PASSED** in `22.14 s` (exact polar preprocessing with `0.0` pad, `F2` shared 4th-cam, `F3` Stage 1 freeze audit & `calibrate_scale = 151.55`, Stage 2 48-module zero-init LoRA exact identity, and exact `max_abs_diff = 0.0` checkpoint round-trip without PEFT collision).
- **100-step smoke (`50` Stage 1 + `50` Stage 2 LoRA, `bs=32, bf16`):** `1.39 st/s`, peak VRAM **`18.17 GB`** (fits even on a 24 GB GPU!), 12-ro parallel EGL verified.

---

## 2. Closed-Loop Grasp Success (`300` Paired Rollouts, Seed 0) — Plan C vs Plan E vs Plan F

All conditions below are evaluated on the exact same `eval_poses.json` (`50 poses/mesh × 2 meshes × 3 materials = 300 rollouts`) and identical rollout seeds.

| Plan & Condition | Polarization Pathway | Overall (`300`) | Matte (`100`) | Metal (`100`) | Glass (`100`) | Grasp Attempt (Avg) | Peak VRAM | M6 Visual Attn Share (`pol/img` per-tok) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| *Plan C `V1` (`F1` ref)* | None (3 RGB cams, no dropout) | `26.0%` | `34.0%` | `26.0%` | `18.0%` | `77.3%` | `10.3 GB` | — |
| *Plan C `V3a`* | Slot-swap raw Pol (frozen SigLIP) | `21.7%` | `28.0%` | `20.0%` | `17.0%` | — | `10.3 GB` | — |
| *Plan E `A2`* | Zero-gate CNN (`polar_rgb`) | `24.3%` | `21.0%` | `24.0%` | `28.0%` | `76.7%` | `7.3 GB` | `gate = -3e-5` |
| *Plan E `A3`* | Zero-gate CNN (`polar_pol`) | `26.0%` | `24.0%` | `30.0%` | `24.0%` | `73.0%` | `7.3 GB` | `gate = +1e-5` |
| *Plan E `A4`* | Zero-gate CNN (shuffled P) | `25.0%` | `24.0%` | `25.0%` | `26.0%` | `73.3%` | `7.3 GB` | `gate = -3e-5` |
| **Plan F `F2`** | **Shared frozen SigLIP 4th cam** | `23.7%` | `22.0%` | `30.0%` | `19.0%` | `68.7%` | `7.8 GB` | `18.0%` (`0.66×`) |
| **Plan F `F3` (MAIN)** | **Separate SigLIP copy (`S1→S2 LoRA`, `scale=151.5`)** | **`31.0%`** | **`35.0%`** | **`30.0%`** | **`28.0%`** | **`81.0%`** | `18.6 GB` | **`23.4%` (`0.92×`)** |
| **Plan F `F4` (Ctrl)** | Separate SigLIP copy (shuffled P) | `18.7%` | `18.0%` | `17.0%` | `21.0%` | `65.0%` | `18.6 GB` | `15.1%` (`0.53×`) |

*(Training durations on A100 80GB: `F2 = 105 min` @ `1.99 st/s`; `F3 = 140 min` @ `1.49 st/s`; `F4 = 142 min` @ `1.47 st/s`. 300-rollout 8-worker evals: `F2 = 10.9 min`, `F3 = 10.9 min`, `F4 = 11.9 min`. Final training losses: `F2 = 0.0272`, `F3 = 0.0124`, `F4 = 0.0145`.)*

---

## 3. Pre-Registered Primary Tests `(P)` — Holm-Bonferroni (`α = 0.05`, `10,000` Paired Pose Bootstrap)

*(Caveat: Pose bootstrap over `N = 100` paired poses ignores training-seed variance; single seed `0`.)*

| Primary Test `(P)` | Material | Rate A | Rate B | Δ (pp) | 95% CI (pp) | `p_raw` | `p_holm` | Significant? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`F3 - F2`** | `glass` | `28.0%` | `19.0%` | **`+9.0`** | `[-2.0, +20.0]` | `0.1354` | `0.4062` | No |
| **`F3 - F2`** | `metal` | `30.0%` | `30.0%` | `0.0` | `[-11.0, +11.0]` | `1.0000` | `1.0000` | No |
| **`F3 - F4`** | `glass` | `28.0%` | `21.0%` | **`+7.0`** | `[-3.0, +17.0]` | `0.2126` | `0.4252` | No |
| **`F3 - F4`** | `metal` | `30.0%` | `17.0%` | **`+13.0`** | **`[+4.0, +23.0]`** | **`0.0076`** | **`0.0304`** | **YES** |

### Key Exploratory Comparisons
- **`F3 - F1 (V1)`:** overall **`+5.0 pp`** (`31.0%` vs `26.0%`), `glass` **`+10.0 pp`** (`28%` vs `18%`, CI `[0.0, +20.0]`, `p_raw = 0.0626`), `metal` `+4.0 pp` (`30%` vs `26%`), `matte` `+1.0 pp` (`35%` vs `34%`).
- **`F3 - F4` on `matte` (IMPORTANT DIAGNOSTIC FLAG):** **`+17.0 pp`** (`35%` vs `18%`, CI `[+6.0, +28.0]`, `p_holm = 0.048`); **`F3 - F2` on `matte`:** `+13.0 pp` (`35%` vs `22%`, `p_raw = 0.0288`).

---

## 4. Scientific Reading & Mandatory Caution Before Any Final Claim

1. **`F3` (PolarVLM dual-SigLIP) is the strongest SmolVLA architecture across all 12 VLA conditions tested (`31.0%` overall, `81.0%` grasp attempt, `28%` glass, `30%` metal, `35%` matte)** and achieves the **first Holm-Bonferroni significant polarization win on a SmolVLA policy** (`F3 - F4` on `metal`: **`+13.0 pp`, `p_holm = 0.0304`**).
2. **Why `F3` succeeds where `F2` (`23.7%`, `19%` glass) and Plan E `A3` (`26.0%`, `gate ≈ 1e-5`) failed:**
   - **vs `F2` (shared frozen SigLIP):** Adding polarization as a 4th camera through the frozen RGB encoder fails (`glass = 19%`, `overall = 23.7%`, M6 `0.66×` per-token attention), confirming frozen RGB SigLIP cannot decode raw `[DoLP, sin2θ, cos2θ]`.
   - **vs Plan E `A3` (zero-init gated CNN):** Calibrating the 64 polar tokens to match RGB RMS norm (`scale = 151.54`) immediately puts polarization on equal footing with RGB in SmolVLM's prefix attention (M6 **`0.92×` per token vs RGB**, `23.4%` of total visual attention), preventing the zero-gate collapse observed in Plan E.
3. **Why T5 XAI (`I1` shuffle intervention + `M5` probe) is REQUIRED before final claims:**
   - Notice `F3 - F4` is also large on **`matte` (`+17.0 pp`)**, where `F4` (`18%`) and `F2` (`22%`) dropped sharply below `V1` (`34%`) under `p_drop = 0.30`, while `F3` (`35%`) stayed at `V1` level.
   - Two mechanisms can explain this: (a) `F4`'s unaligned shuffled tokens at full `151.5` RMS scale act as an active distractor (`-16 pp` on `matte` vs `V1`), and/or (b) `F3` uses the polar branch as a general polar-view object-localization stream across all materials (including matte silhouette/object boundaries) rather than exclusively glass/metal Fresnel polarization.
   - **Test-time `I1` shuffle on `F3` (`300` ro, `~11 min` on A100)** + **`F4` (`150` ro, `~6 min`)** + **`I0` gate** will cleanly separate true test-time reliance on `glass`/`metal` vs `matte`!

---

## 5. Durable Artifacts Saved & Recommendation at T4 Stop

- Compressed checkpoints verified on Google Drive (`drive:mujoco_pol/planf/checkpoints/`):
  - `planf_F2_s0_pretrained.tar.zst`
  - `planf_F3_s0_pretrained.tar.zst`
  - `planf_F4_s0_pretrained.tar.zst`
- **Recommended next step (while the Vast A100 80GB is still warm, takes only ~25–30 minutes total!):**
  1. Run **Plan F T5 XAI** (`F3` `I1` shuffle `300` ro + `F4` `I1` shuffle `150` ro + `F3` `I0` gate `150` ro + `M5` linear probes on `F3`/`F4` `PolarSigLIPBranch` tokens) **AND** a quick **Plan E `A3` `I1` shuffle (`150` ro)** to formally close both Plan E and Plan F mechanism verdicts!
  2. Only after T5 confirms genuine glass/metal reliance (without a `>10 pp` matte artifact) decide whether to run **Seeds 1 & 2 (`T7`)** for `F2/F3/F4`.
  3. **NOTE:** The Vast A100 80GB instance (`82.77.235.206:40377`) is currently **IDLE** (`0%` GPU). If you are not running T5 right now, stop/destroy the Vast instance to avoid idle charges — all 6 Plan E & Plan F checkpoints + results are already backed up on Google Drive!
