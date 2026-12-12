# Plan B — ACT 2-Seed Pooled Results (`Seed 0 + Seed 1`, 3,000 Test Rollouts)

- **Date:** 2026-12-12
- **Evaluation protocol:** `100` held-out feasible poses (`50` per mesh × `2` meshes) × `3` materials (`matte`, `metal`, `glass`) = `300` rollouts per run × `5` conditions × `2` seeds = **`3,000` test rollouts**.
- **Hardware / Parity:**
  - Seed 1 (`act_C1_s1`..`act_C5_s1`): **100% same-GPU NVIDIA L4 (`bf16`)**, `dataset_sha256` verified.
  - Seed 0 (`act_C1_s0`..`act_C5_s0`): L4 for `C1, C2, C4, C5`; T4* mixed-GPU deviation on `C3` (flagged in `t7_seed0_review.md`).
- **Bootstrap method:** 10,000 pose-resampled paired bootstrap iterations (resample poses within each training seed, average across seeds). Raw stats: `reports/planb/seed01_bootstrap_stats.json`.

## 1. Per-Seed and Pooled Grasp Success (with 95% Bootstrap CI)

| Cond | Modality | Seed 0 | Seed 1 (all L4) | **Pooled Overall [95% CI]** | `matte` | `metal` | `glass` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `C1` | RGB | `29.0%` | `30.7%` | **`29.8%` `[24.3%, 35.7%]`** | `28.0%` | `30.5%` | `31.0%` |
| `C2` | RGB-D | `33.0%` | `30.0%` | **`31.5%` `[25.8%, 37.5%]`** | `31.0%` | `32.0%` | `31.5%` |
| `C3` | RGB-P | `32.7%`* | `31.0%` | **`31.8%` `[26.0%, 37.5%]`** | `32.0%` | `35.0%` | `28.5%` |
| `C4` | RGB-D-P | `40.0%` | `29.7%` | **`34.8%` `[29.0%, 40.5%]`** | `35.5%` | `35.0%` | `34.0%` |
| `C5` | RGB + shuf P | `32.7%` | `24.3%` | **`28.5%` `[23.0%, 34.0%]`** | `26.0%` | `31.0%` | `28.5%` |

## 2. Primary Paired Comparisons (2-Seed Pooled)

| Comparison | Overall Δ [95% CI] | `p` (2-sided) | Seed 0 Δ | Seed 1 Δ | `matte` Δ | `metal` Δ | `glass` Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`C3 − C1`** (P over RGB) | `+2.0 pp` `[-2.7, +6.8]` | `0.423` | `+3.7 pp` | `+0.3 pp` | `+4.0 pp` | `+4.5 pp` | `-2.5 pp` |
| **`C4 − C2`** (P over RGB-D) | `+3.3 pp` `[-1.8, +8.3]` | `0.203` | `+7.0 pp` | `-0.3 pp` | `+4.5 pp` | `+3.0 pp` | `+2.5 pp` |
| **`C3 − C5`** (Real vs Shuf P) | `+3.3 pp` `[-0.8, +7.5]` | `0.126` | `0.0 pp` | `+6.7 pp` | `+6.0 pp` | `+4.0 pp` | `0.0 pp` |
| **`C4 − C5`** (RGB-D-P vs Shuf) | `+6.3 pp` `[+0.7, +12.0]` | `0.030` | `+7.3 pp` | `+5.3 pp` | `+9.5 pp` | `+4.0 pp` | `+5.5 pp` |

## 3. Reading of 2-Seed ACT Results (Per Plan B Reporting Rules)

1. **Seed-to-seed spread exceeds the condition gap:** On `C4`, Seed 0 scored `40.0%` while Seed 1 scored `29.7%` (`10.3 pp` spread), and on `C5` Seed 0 scored `32.7%` vs Seed 1 `24.3%` (`8.4 pp` spread). Both spreads are larger than the pooled `C3 − C1` (`+2.0 pp`) and `C4 − C2` (`+3.3 pp`) differences. Therefore, **with 2 seeds we do NOT claim a statistically significant polarization gain for ACT**.
2. **Consistent with Seed 0 causal ablation (`seed0_investigation.md`):** On `glass` specifically, `C3 − C1` is `-2.5 pp` (`p=0.483`) and `C4 − C2` is `+2.5 pp` (`p=0.566`), matching the modest `+4.0 pp` causal shuffle-ablation effect measured directly on `act_C4_s0`.
3. **Colab billing status:** `colab stop -s planb_s1c` executed immediately upon `act_C5_s1` completion (`0.00/hr`, `393.21` units remaining). Seed 2 (`act_C1_s2`..`act_C5_s2`) is deferred pending user review alongside Plan C SmolVLA Seed 0 results.
