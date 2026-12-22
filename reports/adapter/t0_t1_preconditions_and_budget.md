# Plan E — T0 & T1 Report: Preconditions, SmolVLA Internals & Frozen Adapter Budget

- **Date:** 2026-12-22
- **Frozen Config:** [config/adapter.yaml](../../config/adapter.yaml)
- **Installed LeRobot `0.7.0` Technical Notes:** [env/smolvla_adapter_notes.md](../../env/smolvla_adapter_notes.md)
- **Colab Balance:** `361.26` compute units (`Usage rate: 0.00/hr`, `0` active VMs)

## 1. T0 Key Verifications
- Confirmed frozen `V1` settings (`config/vla_train.yaml`: `steps=12,500`, `bs=32`, `bf16`, `chunk_size=50`, `n_action_steps=50`, `freeze_vision_encoder=true`, `train_expert_only=true`, `lr=1e-4`), `V1` checkpoint (`26.0%` overall / `18.0%` glass), and Plan D ImageNet ResNet-18 `polar_pol` probe baseline (`normal R² = +0.115`, `normal cos = 0.941`, `depth R² = +0.372`, `material acc = 72.5%`).
- Inspected installed LeRobot `0.7.0` SmolVLA source directly:
  - VLM prefix hidden size = **`960`** (`vlm_with_expert.config.text_config.hidden_size`); expert hidden size = **`720`**.
  - Image tokens are scaled by `sqrt(960)` with `att_masks = 0`; `state_emb` introduces `att_masks = 1`.
  - Extra batch key **`observation.pol`** survives `make_smolvla_pre_post_processors` cleanly (untouched by rename & normalize, moved to CUDA by `to_device`, bypassed by `prepare_images()`).
  - SmolVLA visual normalization is `IDENTITY` in preprocessor + `img * 2.0 - 1.0` inside `prepare_images()`, so neutral `camera2` = `0.5` (`0.0` after `[-1, 1]`), while `PolAdapter` normalizes `observation.pol` by training-split `(mean, std)` so neutral = `train_mean` (`0.0` after normalization).
  - Architecture choice: **`SmolVLAPolAdapterPolicy`** wrapper in `polgrasp/adapter/model.py` + short custom Stage B training loop (`polgrasp/adapter/train_stage_b.py`) reusing LeRobot's exact `LeRobotDataset`, pre/post-processors, `AdamW`, and cosine warmup schedule (enabling per-frame sidecar `L_aux`, modality dropout `p_drop=0.3`, separate adapter LR, and M6 attention logging without editing installed `lerobot`).

## 2. T1 Projected Compute Budget (`colab-l4`, `2.73 units/hr`)

| Stage | Scope | Rollouts | Est. L4 Hours | Est. Units |
| :--- | :--- | :---: | :---: | :---: |
| **T2** | Label bank (every 5th frame = `10,800` frames) + replay determinism check | `0` | `0.4 h` | `1.1` |
| **T3** | Stage A (`A2, A3, A4`, 40 epochs) + Gate **G1** (`normal R² ≥ 0.30`) | `0` | `0.3 h` | `0.8` |
| **T4** | Adapter unit tests (6/6) + `200`-step L4 smoke run (exact `s/step` & VRAM) | `0` | `0.15 h` | `0.4` |
| **T5** | Stage B Seed 0 (`A2, A3, A4` × `12.5k` steps + `3×300` test rollouts) | `900` | `17.7 h` | `48.3` |
| **T6** | Plan D analysis (`I0`, `I1`, context ablations, `M3a`, `M2`, `M5`, `M4`) + `M6` | `2,100` | `12.8 h` | `34.9` |
| **Total Firm (T2–T6)** | **Complete Plan E Seed 0 study** | **`3,000`** | **`31.4 h`** | **`85.5` units** |
| *(Optional)* `A5` / `A6` | 6-ch `[RGB, P]` & frozen-adapter Stage B (only if approved) | `+600` | `+11.8 h` | `+32.2` |
| *(Conditional)* **T8** | Seeds 1 & 2 for `A2, A3, A4` (only if `A3` shows reliance/benefit & approved) | `+1,800` | `+35.4 h` | `+96.6` |

## 3. Primary Tests `(P)` (Holm-Bonferroni Corrected, `α = 0.05`, `4` Tests)
1. `A3 vs A4` on `glass` (`300` paired rollouts)
2. `A3 vs A4` on `metal` (`300` paired rollouts)
3. `A3 vs A2` on `glass` (`300` paired rollouts)
4. `A3 vs A2` on `metal` (`300` paired rollouts)

*Note: Pose bootstrap (`10,000` resamples) ignores training-seed variance; all other tests are exploratory and labelled as such. Waiting for user approval at **T1 STOP** before executing T2.*
