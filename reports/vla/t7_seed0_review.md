# Plan C — T7 Review: SmolVLA Seed 0 (4 Conditions, 1,200 Test Rollouts)

- **Date:** 2026-12-12
- **Worker:** `vast-4090` (`NVIDIA GeForce RTX 4090`, `49,140 MiB`, Driver `580.126.09`) — **100% same-GPU** across all four conditions.
- **Frozen Config (`config/vla_train.yaml`):** `lerobot/smolvla_base`, `steps=12,500`, `batch_size=32`, `dtype=bfloat16`, `chunk_size=50`, `n_action_steps=50`, `encoder=frozen` (`freeze_vision_encoder=true`, `train_expert_only=true`).
- **Evaluation Protocol:** `100` held-out test poses (`50` per mesh × `2` meshes) × `3` materials = `300` rollouts per condition (`1,200` total), identical `eval_poses.json` and `PolSimEnv` to Plan B ACT.
- **Artifacts Status:** All 4 compressed checkpoints (`smolvla_{V1,V3a,V3b,V5}_s0_pretrained.tar.zst`, `674.8 MB` each), `.jsonl` files, summaries, logs, and sample `.mp4` videos verified on Google Drive (`drive:mujoco_pol/planc/`) and pulled locally (`reports/vla/results_s0/`). **`artifacts_pulled = true` for all 4 runs.**
- **Total T6 Seed 0 Compute:** **`10.04 GPU-hours`** on RTX 4090 (`V1: 2.245 h`, `V3a: 2.680 h`, `V3b: 2.819 h`, `V5: 2.299 h`).

## 1. Closed-Loop Grasp Success & Failure Breakdown (95% Pose-Resampled Bootstrap CI)

| Cond | `camera2` (Polar Slot) | **Overall [95% CI]** | `matte` | `metal` | **`glass`** | `slip` | `miss` | `timeout` | Val `arm_l1` / `grip_l1` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `V1` | RGB baseline | **`26.0%` `[20.0%, 32.3%]`** | **`34.0%`** | **`26.0%`** | `18.0%` | `154` | `58` | `10` | `0.0235 / 0.0394` |
| `V3a` | Raw `[DoLP, sin2θ, cos2θ]` | `22.3%` `[16.3%, 28.3%]` | `23.0%` | `16.0%` | **`28.0%`** | `139` | `79` | `15` | `0.0229 / 0.0421` |
| `V3b` | HSV (`H=2θ, S=DoLP, V=lum`) | `23.7%` `[18.0%, 29.7%]` | `30.0%` | `23.0%` | `18.0%` | `145` | `67` | `17` | `0.0233 / 0.0342` |
| `V5` | Shuffled `V3a` (control) | `20.7%` `[15.0%, 26.7%]` | `20.0%` | `18.0%` | `24.0%` | `134` | `90` | `14` | `0.0231 / 0.0425` |

## 2. Primary Paired Bootstrap Comparisons (10,000 Pose Resamples)

| Comparison | Overall Δ [95% CI] | `p` | `matte` Δ (`p`) | `metal` Δ (`p`) | **`glass` Δ [95% CI] (`p`)** |
| --- | --- | --- | --- | --- | --- |
| **`V3a − V1`** (Raw Pol vs RGB) | `-3.7 pp` `[-10.7, +3.0]` | `0.298` | `-11.0 pp` (`0.066`) | `-10.0 pp` (`0.054`) | **`+10.0 pp` `[0.0, +21.0]` (`0.071`)** |
| **`V3b − V1`** (HSV Pol vs RGB) | `-2.3 pp` `[-7.3, +2.3]` | `0.341` | `-4.0 pp` (`0.451`) | `-3.0 pp` (`0.569`) | `0.0 pp` `[-9.0, +9.0]` (`1.000`) |
| **`V3a − V5`** (Real vs Shuf Pol) | `+1.7 pp` `[-2.0, +5.3]` | `0.411` | `+3.0 pp` (`0.397`) | `-2.0 pp` (`0.629`) | **`+4.0 pp` `[-3.0, +11.0]` (`0.343`)** |
| **`V3b − V5`** (HSV vs Shuf Pol) | `+3.0 pp` `[-3.3, +9.3]` | `0.335` | `+10.0 pp` (`0.043`) | `+5.0 pp` (`0.287`) | `-6.0 pp` `[-16.0, +4.0]` (`0.287`) |
| **`V5 − V1`** (Slot-swap effect) | `-5.3 pp` `[-12.0, +1.7]` | `0.127` | `-14.0 pp` (`0.011`) | `-8.0 pp` (`0.142`) | `+6.0 pp` `[-3.0, +16.0]` (`0.247`) |

## 3. Comparison Against ACT (Plan B 2-Seed Pooled, 3,000 Rollouts)

| Comparison | Overall Δ [95% CI] (`p`) | `matte` Δ (`p`) | `metal` Δ (`p`) | `glass` Δ (`p`) |
| --- | --- | --- | --- | --- |
| `SmolVLA V1 − ACT C1` (RGB) | `-3.8 pp` `[-10.3, +2.8]` (`0.257`) | `+6.0 pp` (`0.211`) | `-4.5 pp` (`0.364`) | **`-13.0 pp` (`0.0044`)** |
| `SmolVLA V3a − ACT C3` (Pol) | `-9.5 pp` `[-17.8, -1.2]` (`0.025`) | `-9.0 pp` (`0.109`) | **`-19.0 pp` (`0.0004`)** | **`-0.5 pp` (`0.950`)** |

## 4. Plan C Outcomes Reading & T7 Gate Recommendation

1. **Why `V5` (shuffled control) was essential:** On `glass`, `V3a` jumped `+10.0 pp` over `V1` (`18% → 28%`, `p=0.071`), **but** the shuffled control `V5` also rose `+6.0 pp` over `V1` (`18% → 24%`, `p=0.247`), leaving a net **`V3a − V5 = +4.0 pp` (`p=0.343`)** genuine polarization signal on `glass`. Per Plan C's interpretation table, **with a frozen RGB vision encoder, we do NOT claim a statistically significant polarization gain yet** — most of the `V3a − V1` glass shift (`+6 pp`) is a slot-swap effect (removing confusing transparent glass RGB from `camera2`), while the remaining `+4.0 pp` signal is modest and below significance on 1 seed (matching ACT `C4`'s `+4.0 pp` causal glass ablation).
2. **Encoding trade-off (`V3a` vs `V3b`):** Swapping RGB out of `camera2` (`V3a`/`V5`) significantly harmed `matte` (`-11` to `-14 pp`) and `metal` (`-8` to `-10 pp`). `V3b` (HSV with `V=luminance`) recovered `matte` (`30%`) and `metal` (`23%`) but erased the `glass` effect (`18%`).
3. **SmolVLA vs ACT:** On RGB, pretrained SmolVLA matched or edged ACT on `matte` (`34%` vs `28%`) but suffered a highly significant **`-13.0 pp` (`p=0.0044`)** deficit on transparent `glass` (`18%` vs `31%`). `V3a` closed SmolVLA's `glass` gap (`28.0%` vs ACT `C3` `28.5%`) at the cost of `matte`/`metal`.
4. **Next-step decision at T7 Gate (waiting for user):**
   - **Option A (Test Frozen-Encoder Hypothesis — Plan C T8a):** Run the **Trainable Vision Encoder** factor (`freeze_vision_encoder=false, train_expert_only=false`) on `V1` and `V3a` (`2` runs, `~5–6 h` total on RTX 4090) to test whether unfreezing the RGB-pretrained VLM lets SmolVLA read polarization cleanly (`V3a > V5` & `V3a > V1`).
   - **Option B (Close Study & Write T9 Final Report):** Stop/destroy the Vast.ai RTX 4090 instance now (all artifacts already synced to Drive!) and produce the **Plan B + Plan C T9 Final Report** (tables, CIs, failure analysis, plots, and deviations) from the `4,200` held-out test rollouts already collected (`3,000` ACT + `1,200` SmolVLA).
