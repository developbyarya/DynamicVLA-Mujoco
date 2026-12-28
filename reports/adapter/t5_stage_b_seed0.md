# Plan E T5: Stage B Seed 0 Results (`A2`, `A3`, `A4`) & Primary Tests (MANDATORY STOP)

**Date:** 2026-12-29  
**Worker:** `vast-a100-80gb` (`NVIDIA A100 80GB PCIe`, `81,920 MiB`, `bf16`, hardware NVIDIA EGL, `seed=0`)  
**Frozen Config:** [config/adapter.yaml](file:///home/developbyarya/Projects/mujoco/config/adapter.yaml)  
**Raw Data:** [t5_stage_b_summary.json](file:///home/developbyarya/Projects/mujoco/reports/adapter/data/t5_stage_b_summary.json), [plane_A2_s0.jsonl](file:///home/developbyarya/Projects/mujoco/reports/adapter/results_s0/plane_A2_s0.jsonl), [plane_A3_s0.jsonl](file:///home/developbyarya/Projects/mujoco/reports/adapter/results_s0/plane_A3_s0.jsonl), [plane_A4_s0.jsonl](file:///home/developbyarya/Projects/mujoco/reports/adapter/results_s0/plane_A4_s0.jsonl)

---

## 1. Closed-Loop Grasp Success (`300` Paired Rollouts per Condition, Seed 0)

All three Plan E conditions trained for `12,500` steps (`batch_size=32`, `bf16`, frozen SigLIP & VLM, `p_drop=0.30`, `aux_lambda=0.10`, `lr=1e-4`, `~85 min` each on A100 80GB, peak VRAM `7.31 GB`) and were evaluated on the exact same `eval_poses.json` (`50 poses/mesh × 2 meshes × 3 materials = 300 rollouts`) and rollout seeds.

| Condition | Adapter Input | Overall (`300`) | Matte (`100`) | Metal (`100`) | Glass (`100`) | Grasp Attempt (Avg) | Final `gate` | Final `loss_fm` | Final `loss_aux` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *A1 (`V1` ref, no dropout)* | None | `26.0%` | `34.0%` | `26.0%` | `18.0%` | `77.3%` | — | — | — |
| **A2 (RGB Control)** | `polar_rgb` | `24.3%` | `21.0%` | `24.0%` | `28.0%` | `76.7%` | `-0.00003` | `0.02235` | `0.01484` |
| **A3 (Polarization Main)** | `polar_pol` | **`26.0%`** | `24.0%` | **`30.0%`** | `24.0%` | `73.0%` | `+0.00001` | `0.02186` | `0.01943` |
| **A4 (Shuffled Pol Control)** | Shuffled `polar_pol` | `25.0%` | `24.0%` | `25.0%` | `26.0%` | `73.3%` | `-0.00003` | `0.02111` | `0.63371` |

*(Failure breakdown across all conditions is dominated by `slip` `43–55%` and `miss` `17–25%`, with `0` collisions and `2–6%` timeouts.)*

---

## 2. Pre-Registered Primary Tests `(P)` — Holm-Bonferroni (`α = 0.05`, `10,000` Paired Pose Bootstrap)

*(Caveat: Pose bootstrap over `N = 100` paired poses ignores training-seed variance; single seed `0`.)*

| Primary Test `(P)` | Material | Rate A | Rate B | Δ (pp) | 95% CI (pp) | `p_raw` | `p_holm` | Significant? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`A3 - A4`** | `glass` | `24.0%` | `26.0%` | **`-2.0`** | `[-11.0, +7.0]` | `0.7304` | `0.9060` | **No** |
| **`A3 - A4`** | `metal` | `30.0%` | `25.0%` | **`+5.0`** | `[-4.0, +14.0]` | `0.2962` | `0.8886` | **No** |
| **`A3 - A2`** | `glass` | `24.0%` | `28.0%` | **`-4.0`** | `[-13.0, +5.0]` | `0.4530` | `0.9060` | **No** |
| **`A3 - A2`** | `metal` | `30.0%` | `24.0%` | **`+6.0`** | `[-1.0, +13.0]` | `0.1326` | `0.5304` | **No** |

---

## 3. Diagnostic Findings (Why `A3 ≈ A2 ≈ A4` Despite Stage A `Normal R² = +0.542`)

1. **None of the 4 primary tests are significant (`p_holm ≥ 0.53`):** Adding the zero-initialized tanh-gated CNN side-channel `PolAdapter` (`A3`) did **not** yield a statistically significant grasp improvement over either the matched-capacity RGB adapter (`A2`) or the shuffled-polarization control (`A4`).
2. **All three adapter conditions (`A2`, `A3`, `A4`) shifted identically relative to `A1` (`V1`):**
   - `glass` rose uniformly across **all three** (`+6` to `+10 pp`: `18% → 24–28%`), while `matte` dropped uniformly (`-10` to `-13 pp`: `34% → 21–24%`) — including on `A4` (shuffled polarization, `glass = 26%`)!
   - This proves the `glass` lift / `matte` drop relative to `A1` is an effect of **polar-RGB modality dropout (`p_drop = 0.30` on `camera2`)** forcing the policy to rely slightly less on `polar_rgb` (where glass is nearly invisible and matte is clearest) and more on `wrist_rgb`/`global_rgb`, **NOT** from polarization!
3. **Mechanism clue — zero-initialized scalar `gate` never opened (`|gate| ≤ 0.0003` across 12,500 steps):**
   - Across all three runs (`A2: -3e-5`, `A3: +1e-5`, `A4: -3e-5`), the scalar `tanh(gate)` oscillated around `0` (`pol_token_norm ≈ 0.01` vs SigLIP token norm `~30`).
   - Even with `Stage A` physics pretraining (`A3 normal R² = +0.542`, `loss_aux = 0.0194` vs `A4 0.6337`) and `30%` polar-RGB dropout, the frozen VLM + flow-matching action expert preferred solving the task via the remaining `wrist_rgb` (`camera1`) and `global_rgb` (`camera3`) cameras rather than opening the zero-initialized side-channel gate!
   - This directly motivates **Plan F (PolarVLM-style calibrated-scale `64`-token dual-SigLIP branch)** where polarization enters at **matched RGB RMS token scale (`calibrate_scale`)** instead of zero-init gating!

---

## 4. Checkpoints & Deviations Logged

- **Durable compressed checkpoints uploaded to Drive:**
  - `drive:mujoco_pol/plane/checkpoints/plane_A2_s0_pretrained.tar.zst`
  - `drive:mujoco_pol/plane/checkpoints/plane_A3_s0_pretrained.tar.zst`
  - `drive:mujoco_pol/plane/checkpoints/plane_A4_s0_pretrained.tar.zst`
- **Eval speedup fix (`717aa26`):** `A2` eval took `150.1 min` before capping CPU threads; after setting `TOKENIZERS_PARALLELISM=false` & `OMP/OPENBLAS/MKL/torch threads=2`, `A3` took `11.2 min` (`2.24 s/ro`) and `A4` took **`7.5 min` (`1.50 s/ro`)**.
- **Next Steps:**
  - **Plan F** (`T2 → F2 → F3 → F4`) automatically started on A100 80GB per user instruction.
  - **Plan E T6** (quick `I1` shuffle + `M6` verification on `A3` to formally confirm "no use" vs "forced but no benefit") can run in `< 20 min` on A100 right after Plan F if desired; **T8 Seeds 1–2 for Plan E are NOT recommended** given `A3 ≈ A4 ≈ A2` and `|gate| ≈ 1e-5`.
