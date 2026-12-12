# Plan C — T5 Report: `V1` (RGB) Pilot & Frozen Settings

- **Date:** 2026-12-11
- **Worker:** `vast-4090` (`NVIDIA GeForce RTX 4090`, `49,140 MiB`, Driver `580.126.09`)
- **Split:** `480` training episodes (`train`), evaluated strictly on `60` validation rollouts (`val_poses.json`, `10` poses/mesh × `2` meshes × `3` materials). Test poses were never touched.
- **Overall Gate Call:** **GO (PASS)** — `V1` peaked at **`14 / 60 (23.3%)`** at `12,500` steps (`58.3%` of ACT `C1`'s `40.0%` validation success, exceeding Plan C's `≥ 50%` gate threshold of `20.0%`).

## 1. Measured RTX 4090 Speed, VRAM & Storage

| Metric | Measured Value |
| --- | --- |
| Training throughput (`bs=32, bf16`, frozen VLM) | **`2.47 steps/s`** (`20,000` steps in `2.25 h`) |
| Peak PyTorch VRAM | **`10.33 GB`** (`11.4 GB` in `nvidia-smi` — fits 24 GB L4/4090) |
| Full checkpoint size (with optimizer) | `1,261.7 MB` (`pretrained_model/` = `868.1 MB`) |
| Evaluation speed (`n_action_steps=50`, EGL) | **`~9.5 s/rollout`** (`~9.5 min` per 60 val; `~47 min` per 300 test) |
| Projected time per `12,500`-step Seed 0 run on 4090 | **`~1.40 h` train + `~0.80 h` eval = `~2.20 h` total** |

## 2. Checkpoint Sweep on Held-Out Validation Poses (`60` Rollouts) & Per-Group Action Error

| Step | Val Success | `matte` | `metal` | `glass` | `slip` | `miss` | `timeout` | `arm_l1` | `grip_l1` | `arm_mse` | `grip_mse` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `2,500` | `6/60 (10.0%)` | `10%` | `10%` | `10%` | `22` | `27` | `5` | `0.0402` | `0.0480` | `0.005919` | `0.012023` |
| `5,000` | `11/60 (18.3%)` | `25%` | `25%` | `5%` | `27` | `22` | `0` | `0.0325` | `0.0356` | `0.005596` | `0.014276` |
| `7,500` | `9/60 (15.0%)` | `15%` | `10%` | `20%` | `27` | `21` | `3` | `0.0279` | `0.0332` | `0.004894` | `0.019244` |
| `10,000` | `10/60 (16.7%)` | `20%` | `15%` | `15%` | `28` | `20` | `2` | `0.0266` | `0.0462` | `0.005111` | `0.030876` |
| **`12,500`** | **`14/60 (23.3%)`** | **`25%`** | **`25%`** | **`20%`** | **`30`** | **`10`** | **`6`** | **`0.0245`** | **`0.0335`** | **`0.004678`** | **`0.022867`** |
| `15,000` | `11/60 (18.3%)` | `25%` | `15%` | `15%` | `33` | `15` | `1` | `0.0237` | `0.0348` | `0.004733` | `0.025133` |
| `17,500` | `11/60 (18.3%)` | `25%` | `15%` | `15%` | `29` | `18` | `2` | `0.0232` | `0.0398` | `0.004765` | `0.029728` |
| `20,000` | `11/60 (18.3%)` | `15%` | `20%` | `20%` | `37` | `10` | `2` | `0.0233` | `0.0349` | `0.004727` | `0.026840` |

**Key diagnostic finding (confirming Plan C's per-group error hypothesis):**
Offline `arm_l1` continued decreasing slightly past `12,500` (`0.0245 → 0.0233`), but `arm_mse` bottomed at **`12,500`** (`0.004678`) while `gripper_mse` and lift-`slip` failures increased (`30 → 37`) at `15k–20k`. Closed-loop validation success peaked cleanly at **`12,500` steps (`23.3%`)**.

## 3. Action-Chunk Execution Length Ablation (`012500` Checkpoint, `60` Val Rollouts)

| `n_action_steps` | Val Success | `matte` | `metal` | `glass` | Speed |
| --- | --- | --- | --- | --- | --- |
| **`50` (installed default)** | **`14/60 (23.3%)`** | **`25%`** | **`25%`** | **`20%`** | **`8.62 s/rollout`** |
| `25` (shorter replan) | `9/60 (15.0%)` | `10%` | `20%` | `15%` | `11.26 s/rollout` |

## 4. Frozen Configuration (`config/vla_train.yaml`)

- `policy_path`: `lerobot/smolvla_base`
- `batch_size`: `32`, `dtype`: `bfloat16`
- `steps`: **`12,500`**, `save_freq`: `2,500`
- `chunk_size`: `50`, `n_action_steps`: **`50`**
- `encoder`: `frozen` (`freeze_vision_encoder=true`, `train_expert_only=true`) for T6 Seed 0 (`V1`, `V3a`, `V3b`, `V5`).
- All four T6 Seed 0 conditions (`V1`, `V3a`, `V3b`, `V5`) will train fresh with `steps=12500` so they share an identical cosine LR schedule.

## 5. Deviations Recorded

- During `020000` video export, `polgrasp/video.py` hit a Python 3.12 `ValueError: flush of closed file` (`proc.communicate()` after `proc.stdin.close()`); patched to `proc.stderr.read(); proc.wait()`.
- User pre-approved auto-proceeding from T5 into T6 (`V1 → V3a → V3b → V5` Seed 0) overnight if T5 Gate passed (`≥ 20%`).
