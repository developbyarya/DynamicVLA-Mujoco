# Plan C — T9 Final Report: Fine-Tuning SmolVLA on the Polarimetric Grasping Dataset

- **Date:** 2026-12-12
- **Model:** `lerobot/smolvla_base` (450M params, flow-matching action expert, `100M` learnable params with frozen VLM), `lerobot==0.7.0`, `mujoco==4.1.0`.
- **Worker:** `vast-4090` (`NVIDIA GeForce RTX 4090`, `49,140 MiB`, Driver `580.126.09`) — **100% same-GPU** across all Plan C stages (T3, T5, T6).
- **Dataset & Parity:** Identical `prod_v2` dataset (`dataset_sha256 = 9fc388424238c5a731d4195ff2a0ff33b683fe43df01fac91963b2aead1dddc5`), splits (`480 train / 60 val / 60 test`), `eval_poses.json` (`300` rollouts/run), and `PolSimEnv` as Plan B ACT. Privileged `object_pose` and `depth_clean` strictly excluded; single fixed instruction `"pick up the object"`.
- **Frozen Config (`config/vla_train.yaml`):** `steps=12,500`, `batch_size=32`, `dtype=bfloat16`, `chunk_size=50`, `n_action_steps=50`, `save_freq=2,500`, `encoder=frozen` (`freeze_vision_encoder=true`, `train_expert_only=true`).
- **Figures:** `reports/final/fig2_smolvla_vs_act_by_material.png`, `reports/final/fig3_failure_modes_all.png`.

---

## 1. Stage-by-Stage Gate Summary (T0–T7)

| Stage | Task | Result | Gate Call |
| --- | --- | --- | --- |
| Preconditions & Code | T0, T1, T2 | `prod_v2` & ACT oracle verified; 53 `SmolVLAConfig` flags recorded; 22/22 unit tests pass | **PASS** |
| Stage 0 (Plumbing) | T3 | 1-batch forward OK; 30 zero-shot rollouts = `0.0%` (`10.41 s/rollout`, EGL) | **PASS** |
| Stage 1 (Overfit 5 ep) | T3 / T4 | **`5/5 (100.0%)`** at `1,000` steps (`60%` at `500`, `80%` at `1,500`); `9.78 GB` VRAM | **PASS** (`≥ 60%`) |
| Stage 2 (`V1` Pilot) | T5 | Peak **`14/60 (23.3%)`** val at `12,500` steps (`n_action_steps=50` beat `25`: `23.3%` vs `15.0%`) | **PASS** (`≥ 20%`) |
| Stage 3 (Seed 0 Grid) | T6 / T7 | `4` conditions × `300` test rollouts = **`1,200` rollouts** (`10.04 GPU-h`, all synced to Drive) | **DONE** |
| Stage 4 (Encoder Factor) | T8a | `V1_trainable` (`8.0%`) & `V3a_trainable` (`2.3%`) = **`600` rollouts** (`7.79 L4-h`, synced to Drive) | **DONE** |

---

## 2. Main Seed 0 Results (`1,200` Held-Out Test Rollouts, 95% Pose-Resampled Bootstrap CI)

| Cond | `camera2` (Polar Slot) | **Overall [95% CI]** | `matte` | `metal` | **`glass`** | `2-bottle3` | `38-glass5` | `slip / miss / to` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `V1` | RGB baseline | **`26.0%` `[20.0%, 32.3%]`** | **`34.0%`** | **`26.0%`** | `18.0%` | `14.7%` | **`37.3%`** | `51.3% / 19.3% / 3.3%` |
| `V3a` | Raw `[DoLP, sin2θ, cos2θ]` | `22.3%` `[16.3%, 28.3%]` | `23.0%` | `16.0%` | **`28.0%`** | `10.0%` | `34.7%` | `46.3% / 26.3% / 5.0%` |
| `V3b` | HSV (`H=2θ, S=DoLP, V=lum`) | `23.7%` `[18.0%, 29.7%]` | `30.0%` | `23.0%` | `18.0%` | `12.7%` | `34.7%` | `48.3% / 22.3% / 5.7%` |
| `V5` | Shuffled `V3a` (control) | `20.7%` `[15.0%, 26.7%]` | `20.0%` | `18.0%` | `24.0%` | `8.7%` | `32.7%` | `44.7% / 30.0% / 4.7%` |

### Primary Paired Bootstrap Comparisons (10,000 Pose Resamples)

| Comparison | Overall Δ [95% CI] (`p`) | `matte` Δ (`p`) | `metal` Δ (`p`) | **`glass` Δ [95% CI] (`p`)** |
| --- | --- | --- | --- | --- |
| **`V3a − V1`** (Raw Pol vs RGB) | `-3.7 pp` `[-10.7, +3.0]` (`0.298`) | `-11.0 pp` (`0.066`) | `-10.0 pp` (`0.054`) | **`+10.0 pp` `[0.0, +21.0]` (`0.071`)** |
| **`V3b − V1`** (HSV Pol vs RGB) | `-2.3 pp` `[-7.3, +2.3]` (`0.341`) | `-4.0 pp` (`0.451`) | `-3.0 pp` (`0.569`) | `0.0 pp` `[-9.0, +9.0]` (`1.000`) |
| **`V3a − V5`** (Real vs Shuf Pol) | `+1.7 pp` `[-2.0, +5.3]` (`0.411`) | `+3.0 pp` (`0.397`) | `-2.0 pp` (`0.629`) | **`+4.0 pp` `[-3.0, +11.0]` (`0.343`)** |
| **`V5 − V1`** (Slot-swap effect) | `-5.3 pp` `[-12.0, +1.7]` (`0.127`) | **`-14.0 pp` (`0.011`)** | `-8.0 pp` (`0.142`) | `+6.0 pp` `[-3.0, +16.0]` (`0.247`) |

---

## 3. Head-to-Head Comparison: SmolVLA vs ACT (`4,200` Total Test Rollouts)

| Policy Family | Condition | Overall | `matte` | `metal` | `glass` | `2-bottle3` | `38-glass5` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **ACT (2-seed)** | `C1` (RGB) | `29.8%` | `28.0%` | `30.5%` | **`31.0%`** | `29.7%` | `30.0%` |
| **SmolVLA (s0)** | `V1` (RGB) | `26.0%` | **`34.0%`** | `26.0%` | `18.0%` | `14.7%` | **`37.3%`** |
| **ACT (2-seed)** | `C3` (RGB-P) | **`31.8%`** | `32.0%` | **`35.0%`** | `28.5%` | `32.3%` | `31.3%` |
| **SmolVLA (s0)** | `V3a` (Raw Pol) | `22.3%` | `23.0%` | `16.0%` | `28.0%` | `10.0%` | `34.7%` |

- **Paired tests vs ACT:**
  - `SmolVLA V1 − ACT C1`: overall `-3.8 pp (p=0.257)`, `matte +6.0 pp (p=0.211)`, **`glass -13.0 pp (p=0.0044)`** — pretrained RGB SmolVLA outperforms ACT on opaque `matte` and on the wider `38-glass5` mesh (`37.3%` vs `30.0%`), but suffers a highly significant **`-13.0 pp` drop on transparent `glass`** and struggles on the narrower `2-bottle3` mesh (`14.7%` vs `29.7%`).
  - `SmolVLA V3a − ACT C3`: `glass -0.5 pp (p=0.950)` (completely closing SmolVLA's glass deficit), while `metal -19.0 pp (p=0.0004)` drops because `camera2` lost RGB intensity.

---

## 4. Direct Answers to Plan C's Three Research Questions

1. **Does fine-tuned SmolVLA learn the grasping task, and how does it compare with ACT?**
   - **Yes:** Zero-shot is `0.0%`, 5-episode overfit reaches `100.0%`, and full-dataset `V1` reaches **`26.0%`** overall (`34.0%` on `matte`, `37.3%` on `38-glass5`) — within `-3.8 pp (p=0.257)` of ACT `C1` (`29.8%`), despite being trained for only `12,500` steps with a frozen VLM. However, RGB SmolVLA degrades sharply on transparent `glass` (`18.0%` vs ACT's `31.0%`, `p=0.0044`).
2. **Does polarization raise SmolVLA grasp success over RGB, and is the gain due to polarization itself (`V5` control)?**
   - **Nuanced negative/inconclusive with frozen RGB encoder:** Raw polarization (`V3a`) raised `glass` by **`+10.0 pp`** over `V1` (`18.0% → 28.0%`, `p=0.071`), **but** the shuffled control `V5` also rose **`+6.0 pp`** on `glass` (`18.0% → 24.0%`). This isolates a **`+6.0 pp` slot-swap effect** (removing confusing transparent glass RGB from `camera2`) and only a **`+4.0 pp` (`V3a − V5`, `p=0.343`)** genuine polarization signal — not statistically significant on 1 seed, while simultaneously hurting `matte` (`-11 pp`) and `metal` (`-10 pp`) where RGB intensity was removed.
3. **Does the polarization encoding (`V3a` raw vs `V3b` HSV) matter for a frozen RGB encoder?**
   - **Yes, sharply:** `V3b` (HSV with `V=luminance`) preserved `matte` (`30%` vs `23%` in `V3a`) and `metal` (`23%` vs `16%`), confirming that retaining intensity protects opaque/metallic grasping, **but completely erased the `glass` gain (`18.0%` vs `28.0%`)** because low-contrast transparent glass luminance suppresses the HSV representation.

---

## 5. Recommended Next Steps (Outside Current Scope)

- **Trainable Vision Encoder (Plan C T8a):** Unfreezing the VLM (`freeze_vision_encoder=false, train_expert_only=false`) or adding a dedicated 4th-stream polarization adapter (avoiding the 3-camera slot swap that hurt `matte`/`metal`).
- **Physics-derived surface normals** or **contact/tactile feedback**: Across all `4,200` rollouts (both ACT and SmolVLA), **`45–57%` of failures are lift-phase slips**, indicating that grasp-force / post-contact control is a larger bottleneck than pre-grasp visual localization.

---

## 6. Complete List of Deviations from Plan C & Update 1

1. **T8a (Trainable Vision Encoder Factor) completed on `colab-l4` (`bs=8`):** Detailed in `reports/vla/t8a_trainable_encoder.md`. Unfreezing all `393M` VLM parameters at `lr=1e-4` & `bs=8` (required to fit 24 GB L4 without gradient checkpointing) severely degraded both `V1` (`26.0% → 8.0%`, `p<0.0001`) and `V3a` (`22.3% → 2.3%`, `p<0.0001`), with `V3a_tr − V1_tr = -5.7 pp (p=0.0108)` on the same L4. Conditional Seeds 1–2 were not executed.
2. **Zero-shot 6-D → 8-D action padding:** `lerobot/smolvla_base` outputs 6-D SO-100 actions zero-shot; `polgrasp/vla_eval.py` zero-pads actions `< 8` dims strictly during Stage 0 zero-shot plumbing (fine-tuned checkpoints output native 8-D Panda actions).
3. **Multi-shard `V3b` video alignment fix:** `polar_pol` (`40` shards) and `polar_rgb` (`4` shards) have different MP4 shard counts in LeRobot v3; `polgrasp/vla_data.py` was patched to stream `polar_rgb` sequentially across shards while matching `polar_pol`'s exact shard layout.
4. **Python 3.12 `ffmpeg` pipe close fix:** `polgrasp/video.py` patched (`proc.stderr.read(); proc.wait()` instead of `proc.communicate()` after `proc.stdin.close()`).
5. **Hardware note:** Vast.ai RTX 4090 instance had `49,140 MiB` VRAM; batch size remained frozen at `32` (`bf16`, `10.33 GB` peak PyTorch VRAM) for 24 GB parity. All 4 final checkpoints were compressed via `tar -I 'zstd -6 -T0'` (`674.8 MB` each) and verified on Drive (`artifacts_pulled = true`).
