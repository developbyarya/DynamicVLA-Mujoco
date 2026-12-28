# Plan E T4: Adapter Policy Unit Tests, Key Plumbing & 200-Step Smoke Report

**Date:** 2026-12-28  
**Worker:** `vast-a100-80gb` (`NVIDIA A100 80GB PCIe`, `81,920 MiB` VRAM, `96` vCPUs, driver `615.71.09`, hardware NVIDIA EGL `GL_RENDERER: NVIDIA A100 80GB PCIe/PCIe/SSE2`)  
**Frozen Config:** [config/adapter.yaml](file:///home/developbyarya/Projects/mujoco/config/adapter.yaml)  
**Raw Summary JSON:** [t4_smoke_summary.json](file:///home/developbyarya/Projects/mujoco/reports/adapter/data/t4_smoke_summary.json)

---

## 1. All 6 Mandatory Plan E Unit Tests (`tests/test_polgrasp_plane_t4_unit.py`)

Executed against the live installed `lerobot==0.7.0` `SmolVLAPolicy` (`lerobot/smolvla_base`) on CUDA (`20.02 s` total):

| # | Mandatory Plan E Test | Verified Result | Status |
|---|---|---|---|
| 1 | `gate=0`: adapter policy outputs equal V1 bit-for-bit | `max_abs_diff = 0.0e+00` (exact zero-gate bypass at no-grad inference) | **PASS** |
| 2 | Nonzero gate: gradient reaches `PolAdapter.stem` while VLM/SigLIP stay frozen | `stem max grad = 1.191`, `gate grad = 1.502`; 100% of VLM & SigLIP params `requires_grad=False`, `grad=None` | **PASS** |
| 3 | Extra key `observation.pol` survives preprocessor & reaches rollout | Untouched by LeRobot rename/normalize, lands on CUDA `(1, 3, 240, 320)` | **PASS** |
| 4 | Shuffle mapping identical in train & test (`seed=20261222`) | Strict per-mesh derangement (`donor != src`), deterministic across repeated calls | **PASS** |
| 5 | Neutral image equals exact `0.0` after normalization | SigLIP `0.5 → 0.0` (`max_abs = 0.0`); `PolAdapter` `in_mean → 0.0` (`< 1e-6`) | **PASS** |
| 6 | Checkpoint `save_pretrained` / `from_pretrained` round-trip | Exact output match `max_abs_diff = 0.0e+00`, saved as `pol_adapter_config.json` (zero PEFT `adapter_config.json` collision) | **PASS** |

---

## 2. 200-Step Stage B Smoke Run (`A3`, Frozen V1 Recipe)

- **Settings (strictly matching frozen `config/adapter.yaml`):** `batch_size = 32`, `bf16`, `lr_expert = 1e-4`, `lr_adapter = 1e-4`, `p_drop_polar_rgb = 0.30`, `aux_loss_lambda = 0.10`, `chunk_size = 50`, `n_action_steps = 50`, `seed = 0`, train split strictly filtered via `splits.json` (`480` episodes, zero val/test leakage).
- **Speed & Memory (baseline eager attention, `num_workers=12`, TF32, fused AdamW):**
  - Elapsed: `108.78 s` for `200` steps → **`1.839 steps/s`** (`0.544 s/step`)
  - Peak VRAM: **`10.73 GB`** (out of `80 GB` on A100; well within `24 GB` L4 budget too!)
  - Final `pretrained_model/` checkpoint size on disk: **`869.86 MB`** (uncompressed)
- **Optimization sanity (steps `1 → 200`):**
  - `loss_fm`: `3.0358 → 0.6206`
  - `loss_aux`: `0.023 → 0.027` (`n_aux_valid ≈ 6/32` per batch as expected for stride-5 bank)
  - `gate`: `+0.0000 → +0.00005` (`pol_token_norm = 0.0156`), confirming gradient opens the zero-initialized gate cleanly.

---

## 3. Custom Rollout Loop & M6 Diagnostics Verification

- **Parallel sharded rollout test (`evaluate_adapter_run_parallel`, 4 workers, `12` rollouts = `2 poses × 2 meshes × 3 materials`):**
  - Completed `12/12` rollouts in `107.06 s` (including 4-process model load) → **`8.92 s/rollout` effective** (~`44.6 min` per 300 rollouts at 4 workers, ~`25–30 min` at 6–8 workers on A100 80GB).
- **M6 diagnostic hook (`SmolVLAPolAdapterPolicy.measure_m6_diagnostics`) verified on smoke checkpoint:**
  - `gate = 4.4e-5`, `pol_token_norm = 0.0186`, `expert_pol_attn_mass = 0.2071`, `expert_img_attn_mass = 0.4785`, `pol_share_of_visual_attn = 0.3020`.

---

## 4. Deviations Logged (Rule 8)

1. **Worker GPU deviation:** Executed T4 (and subsequent T5–T6) on `vast-a100-80gb` (`NVIDIA A100 80GB PCIe`) instead of `colab-l4` due to persistent Colab L4/A100 HTTP 503 unavailability and user instruction. All training hyperparameters (`batch_size=32`, `steps=12500`, `bf16`, `lr=1e-4`, `p_drop=0.30`, `aux_lambda=0.10`, `seed=0`) remain **100% identical** to frozen `config/adapter.yaml`. All compared Plan E conditions (`A2`, `A3`, `A4`) run on the exact same `vast-a100-80gb` worker and `bf16` dtype for paired comparison parity.
2. **A100 engineering accelerations (zero optimization-semantic change):** Enabled `allow_tf32=True`, `cudnn.benchmark=True`, fused CUDA `AdamW`, `num_workers=12` (`prefetch_factor=4`), and sharded multi-process MuJoCo EGL evaluation (`6` workers sharing A100 80GB with identical poses, seeds, and derangement map).
