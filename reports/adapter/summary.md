# Plan E Final Summary: Polarization Side-Channel Adapter for SmolVLA (`PolAdapter`)

**Date:** 2026-12-29  
**Worker:** Stage A (`T2–T3`) on `colab-l4` (`2.95` units); Stage B & XAI (`T4–T6`) on `vast-a100-80gb` (`NVIDIA A100 80GB PCIe`, `bf16`, hardware NVIDIA EGL, `seed=0`)  
**Frozen Config:** [config/adapter.yaml](file:///home/developbyarya/Projects/mujoco/config/adapter.yaml)  
**Detailed Reports:** [t0_t1_preconditions_and_budget.md](file:///home/developbyarya/Projects/mujoco/reports/adapter/t0_t1_preconditions_and_budget.md), [t2_label_bank.md](file:///home/developbyarya/Projects/mujoco/reports/adapter/t2_label_bank.md), [t3_stage_a_gate_g1.md](file:///home/developbyarya/Projects/mujoco/reports/adapter/t3_stage_a_gate_g1.md), [t4_smoke_test.md](file:///home/developbyarya/Projects/mujoco/reports/adapter/t4_smoke_test.md), [t5_stage_b_seed0.md](file:///home/developbyarya/Projects/mujoco/reports/adapter/t5_stage_b_seed0.md)  
**Raw XAI Data:** [xai_ef_summary.json](file:///home/developbyarya/Projects/mujoco/reports/polarvlm/xai_ef/xai_ef_summary.json), [plane_A3_I1_shuffle.jsonl](file:///home/developbyarya/Projects/mujoco/reports/polarvlm/xai_ef/plane_A3_I1_shuffle.jsonl)

---

## 1. Master Claims & Evidence Table (Plan E Verdict: **NO USE**)

| Claim | Evidence (`Stage A`, `Stage B`, `I1`, `M5`, `M6`) | Direction | Verdict |
|---|---|---|---|
| **C1. Dedicated CNN (`PolAdapter`) extracts 3D physics from raw `polar_pol`** | Stage A (`N=1,080` unseen-pose test): `A3` `normal R² = +0.5420` (vs Plan D ImageNet-P `+0.115` and `A2` RGB `+0.3742`), `depth R² = +0.8545`, `mask IoU = 0.9149`, `mat_acc = 100%`; Stage B `M5` probe (`600` frames): `A3 stem normal R² = +0.4961`, `depth R² = +0.7287` vs `A4` (`+0.1464 / +0.3539`). | Strongly positive (`A3 > A2 >> ImageNet-P >> A4`) | **Supported** |
| **C2. Zero-init tanh-gated side-channel forces SmolVLA to use polarization** | Stage B `A3` `I1_shuffle` (`150` ro): `matte -6.0 pp` (`[-14, 0]`), `metal -4.0 pp` (`[-10, 0]`), `glass -2.0 pp` (`[-10, +4]`), all `p_holm ≥ 0.256`. `M6` (`30` obs): `gate = +2e-5` (`pol_token_norm = 0.0097` vs RGB `4506.6`), identical visual attention share across `A2/A3/A4` (`15.7% / 15.5% / 15.9%`). | Null (gate never opened) | **Not supported** |
| **C3. `PolAdapter` (`A3`) improves closed-loop grasping over `A2` (RGB) and `A4` (shuffled-P)** | `300` paired rollouts (`A2 = 24.3%`, `A3 = 26.0%`, `A4 = 25.0%`; `A1/V1 = 26.0%`). All 4 Holm-corrected primary tests `(P)` non-significant: `A3-A4 glass = -2.0 pp` (`p_holm=0.906`), `metal = +5.0 pp` (`p_holm=0.889`); `A3-A2 glass = -4.0 pp` (`p_holm=0.906`), `metal = +6.0 pp` (`p_holm=0.530`). | Null (`A3 ≈ A4 ≈ A2`) | **Not supported** |
| **C4. Apparent `glass` gain vs `A1` (`18% → 24–28%`) is caused by `p_drop=0.30` on `camera2`, not polarization** | Identical shift occurs across `A2` (`glass 28%`, `matte 21%`), `A3` (`24% / 24%`), and `A4` (`26% / 24%`), even with shuffled polarization. | Uniform across controls | **Supported** |

**Pre-registered Plan E Reading Rule Verdict:** **`No use`** — neither `I1_shuffle` drop on `A3` nor `A3 > A2` / `A3 > A4` holds.

---

## 2. Mechanistic Explanation & Decision on Conditional Seeds (`T8`)

- **Why Plan E failed despite strong Stage A physics (`normal R² = +0.542`, Stage B stem `R² = +0.496`):**
  Initializing the 16 adapter tokens through `torch.tanh(gate)` with `gate = 0.0` placed `pol_token_norm ≈ 0.01` against frozen SigLIP image tokens at norm `~4,507` (`450,000×` smaller!). Under `AdamW (lr = 1e-4)` and `30%` dropout on `camera2` alone, SmolVLA's action expert quickly compensated using `camera1` (`wrist_rgb`) and `camera3` (`global_rgb`), leaving `|gate| ≤ 3e-5` throughout all `12,500` steps.
- **This negative result directly motivated Plan F (PolarVLM dual-SigLIP with `calibrate_scale = 151.5`),** which immediately fixed the scale mismatch and achieved `31.0%` overall (`+5 pp` over V1, `+13 pp` over `F4` on `metal`, `p_holm = 0.0304`) with massive causal reliance (`I1_shuffle` collapse `-26` to `-32 pp`, `p_holm = 0.0003`)!
- **T8 Decision:** Conditional Seeds 1–2 for Plan E (`A2/A3/A4`) are **skipped** (zero benefit at Seed 0 and confirmed `"No use"`).

---

## 3. Caveats & All Deviations Logged (Rule 8)

- **Caveats:** Single training seed (`seed = 0`); pose bootstrap (`10,000` resamples) ignores training-seed variance; Fresnel-proxy MuJoCo simulation only; M5/M6 attributions are correlational (causal reliance is judged via `I1_shuffle`).
- **Deviations from original `config/adapter.yaml`:**
  1. **Worker GPU for T4–T6:** Executed on `vast-a100-80gb` instead of `colab-l4` due to sustained Colab L4/A100 HTTP 503 unavailability and user direction. All frozen optimization hyperparameters (`bs=32`, `steps=12500`, `bf16`, `lr=1e-4`, `p_drop=0.30`, `aux_lambda=0.10`, `seed=0`) remained 100% identical; all compared runs (`A2`, `A3`, `A4`) used the exact same GPU and dtype.
  2. **T2 replay check:** `polar_rgb MAE = 0.55–0.62/255` passed tightly, while `state_err = 0.00325 rad` (6-ep check) / `0.321 rad` (600-ep worst case) and background `AoLP` noise MAE (`51–65/255` due to independent `sensor_seed`) exceeded the strict thresholds and were logged in [t2_label_bank.md](file:///home/developbyarya/Projects/mujoco/reports/adapter/t2_label_bank.md).
  3. **T6 streamlined scope:** Because Stage B showed `A3 ≈ A4 ≈ A2` and `|gate| ≈ 2e-5` (and `A3 I1_shuffle` confirmed zero reliance, `p_holm ≥ 0.256`), full `M3a` noise sweeps and `M4` occlusion saliency on `A2/A3/A4` were omitted to conserve Vast compute for Plan F's full XAI verification.
  4. **A100 engineering accelerations (zero semantic change):** TF32, fused `AdamW`, non-invasive SDPA + compiled frozen SigLIP (unwrapped before `save_pretrained`), and 8-worker thread-capped EGL eval (`TOKENIZERS_PARALLELISM=false`, `threads=2`).
