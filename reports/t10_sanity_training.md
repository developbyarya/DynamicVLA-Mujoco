# Sanity Check Pelatihan ACT (Tahap T10)

Catatan: Tahap ini hanya memastikan dataloader, pemilihan kanal kondisi (C2 RGB-D & C3 RGB-P), anti-kebocoran, pelatihan CUDA, dan reload checkpoint berjalan tanpa galat — **bukan** klaim hasil eksperimen.

| Kondisi | Jumlah Kunci Input | Train Eps / Frames | Steps | Batch | Loss Awal (avg20) | Loss Akhir (avg50) | Speed (steps/s) | Peak VRAM (GB) | Reload & Infer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `C2` | 7 | 48 / 4320 | 1000 | 16 | `14.7020` | `0.2396` | `2.8` | `4.99` | **OK** |
| `C3` | 5 | 48 / 4320 | 1000 | 16 | `14.8844` | `0.2168` | `3.9` | `3.36` | **OK** |

## Detail JSON
```json
[
  {
    "condition": "C2",
    "train_episodes": 48,
    "train_frames": 4320,
    "input_keys": [
      "observation.state",
      "observation.images.wrist_rgb",
      "observation.images.polar_rgb",
      "observation.images.global_rgb",
      "observation.images.wrist_depth",
      "observation.images.polar_depth",
      "observation.images.global_depth"
    ],
    "steps": 1000,
    "batch_size": 16,
    "chunk_size": 40,
    "init_loss_avg20": 14.701964771747589,
    "final_loss_avg50": 0.2395823422074318,
    "loss_dropped": true,
    "steps_per_sec": 2.7801651357369144,
    "elapsed_seconds": 359.6908640949987,
    "peak_vram_gb": 4.988377094268799,
    "checkpoint_reload_ok": true,
    "pred_action_shape": [
      1,
      8
    ],
    "checkpoint_dir": "/workspace/DynamicVLA-Mujoco/outputs/sanity_t10/act/C2"
  },
  {
    "condition": "C3",
    "train_episodes": 48,
    "train_frames": 4320,
    "input_keys": [
      "observation.state",
      "observation.images.wrist_rgb",
      "observation.images.polar_rgb",
      "observation.images.global_rgb",
      "observation.images.polar_pol"
    ],
    "steps": 1000,
    "batch_size": 16,
    "chunk_size": 40,
    "init_loss_avg20": 14.884370350837708,
    "final_loss_avg50": 0.2167994636297226,
    "loss_dropped": true,
    "steps_per_sec": 3.8888781371507846,
    "elapsed_seconds": 257.1435680760769,
    "peak_vram_gb": 3.3635683059692383,
    "checkpoint_reload_ok": true,
    "pred_action_shape": [
      1,
      8
    ],
    "checkpoint_dir": "/workspace/DynamicVLA-Mujoco/outputs/sanity_t10/act/C3"
  }
]
```
