# Plan C — T8a Report: Trainable Vision Encoder Factor (`V1` vs `V3a`, Seed 0)

- **Date:** 2026-12-15
- **Worker:** `colab-l4` (`NVIDIA L4`, `23,034 MiB`, Driver `580.82.07`) — **100% same-GPU** for both T8a runs.
- **Flags:** `--policy.freeze_vision_encoder=false --policy.train_expert_only=false` (`393M` learnable / `450M` total params), `steps=12,500`, `dtype=bfloat16`, `n_action_steps=50`, `batch_size=8` (reduced from `32` to fit 24 GB L4 without gradient checkpointing; `12.9–14.1 GB` VRAM).
- **Compute & Artifacts:** `V1_trainable` (`3.462 h`) + `V3a_trainable` (`4.326 h`) = **`7.79 L4 hours`** (`~21` Colab units; Colab stopped at `0.00/hr`, `363.87` units remaining). Both compressed checkpoints (`~674 MB` `.tar.zst`), `.jsonl` (`600` test rollouts), and summaries synced to `drive:mujoco_pol/planc_t8a/` and pulled locally to `reports/vla/results_t8a/`.

## 1. Closed-Loop Grasp Success (`300` Held-Out Test Rollouts per Run)

| Run | Encoder | GPU / BS | **Overall** | `matte` | `metal` | `glass` | `miss / slip / to` | Val `arm_l1` / `grip_l1` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `V1` (frozen ref) | Frozen (`100M`) | 4090 / `32` | **`26.0%`** | **`34.0%`** | **`26.0%`** | `18.0%` | `58 / 154 / 10` | `0.0235 / 0.0394` |
| `V3a` (frozen ref) | Frozen (`100M`) | 4090 / `32` | `22.3%` | `23.0%` | `16.0%` | **`28.0%`** | `79 / 139 / 15` | `0.0229 / 0.0421` |
| **`V1_trainable`** | Trainable (`393M`) | L4 / `8` | **`8.0%`** | `7.0%` | `11.0%` | `6.0%` | `167 / 89 / 20` | `0.0319 / 0.0268` |
| **`V3a_trainable`** | Trainable (`393M`) | L4 / `8` | **`2.3%`** | `2.0%` | `3.0%` | `2.0%` | `226 / 40 / 27` | `0.0302 / 0.0241` |

## 2. Paired Bootstrap Comparisons (`10,000` Pose Resamples)

| Comparison | Overall Δ [95% CI] (`p`) | `matte` Δ (`p`) | `metal` Δ (`p`) | `glass` Δ (`p`) |
| --- | --- | --- | --- | --- |
| **`V3a_tr − V1_tr`** (same-GPU L4) | **`-5.7 pp` `[-10.3, -1.3]` (`0.0108`)** | `-5.0 pp` (`0.111`) | `-8.0 pp` (`0.020`) | `-4.0 pp` (`0.195`) |
| `V1_tr − V1_fr` (cross-GPU/BS*) | **`-18.0 pp` `[-24.7, -11.0]` (`<0.0001`)** | `-27.0 pp` (`<0.0001`) | `-15.0 pp` (`0.0066`) | `-12.0 pp` (`0.0108`) |
| `V3a_tr − V3a_fr` (cross-GPU/BS*) | **`-20.0 pp` `[-26.0, -14.3]` (`<0.0001`)** | `-21.0 pp` (`<0.0001`) | `-13.0 pp` (`0.0026`) | **`-26.0 pp` (`<0.0001`)** |

*\*Cross-factor comparisons mix GPU (`colab-l4` vs `vast-4090`) and batch size (`8` vs `32`, i.e. `100k` vs `400k` samples over `12.5k` steps).*

## 3. Interpretation

- **Unfreezing all `393M` VLM parameters at `lr=1e-4` and `bs=8` severely degraded performance on both RGB (`26.0% → 8.0%`) and raw polarization (`22.3% → 2.3%`)**, shifting the dominant failure mode from lift `slip` (`51%`) to pre-grasp localization `miss` (`56%` on `V1_tr`, `75%` on `V3a_tr`).
- On only `480` training episodes, full VLM unfreezing without a lower backbone LR or LoRA/adapter destabilizes pretrained visual representations rather than helping the encoder read polarization. Keeping the VLM frozen (or using a lightweight dedicated polarization adapter) is strongly preferred.
