# Training Plan T0 — Inventory & Verify-Items

Tanggal: 2026-12-07
Status Tahap T0: **TERBLOKIR (PRASYARAT BELUM TERSEDIA DI MESIN LOKAL)**

Sesuai aturan rencana pelatihan ("If something cannot be resolved from the installed code or the documents, stop, write down what is missing in `reports/train/`, and ask me instead of guessing"), eksekusi dihentikan di T0 sebelum menulis kode pelatihan atau menebak konfigurasi LeRobot.

---

## 1. Prasyarat yang Hilang di Workspace Saat Ini

| Prasyarat Training Plan | Status | Keterangan |
| --- | --- | --- |
| Dataset polarimetrik (`data/lerobot_pol/`, `data/pol_sidecar/`, `data/labels/`) | **TIDAK ADA** | Direktori `data/` belum ada; pipeline pengambilan data polarimetrik (Data Plan T2–T9) belum dijalankan. |
| Split file berdasarkan pose seed (train / val / test) | **TIDAK ADA** | Belum dibuat karena dataset belum direkam. |
| `pol_env.py` (`PolSimEnv`) + `pol_proxy.py` + korupsi depth | **TIDAK ADA** | Baru selesai T0 audit `sim.py` (`reports/sim_audit.md`); belum diimplementasikan. |
| Paket `lerobot` (termasuk `lerobot-train`, `ACTConfig`, `DiffusionConfig`, `modeling_act.py`) | **TIDAK TERPASANG** | Tidak ditemukan di mesin ini (`Python 3.14.9` env `base` bentrok `numpy 2.5.4` vs `lerobot` `numpy<2.3.0`; lihat `reports/environment.md`). |
| `torch` & GPU NVIDIA | **RUSAK / TIDAK ADA GPU** | `torch 2.14.1` gagal impor (`libcudart.so.13` / `libcublasLt.so` hilang) dan mesin lokal hanya punya Intel Integrated Graphics. |

---

## 2. Daftar Verify-Items yang Belum Dapat Diselesaikan (Harus Dibaca dari `lerobot` Terpasang)

Tidak ada item di bawah ini yang ditebak; seluruhnya harus diverifikasi langsung dari kode sumber `lerobot` setelah env remote GPU (`scripts/setup_remote_gpu.sh`) terpasang:

1. **Dataset loading (`LeRobotDataset`)**:
   - Verifikasi struktur kunci, shape tensor, `fps`, file split, dan jumlah episode di `data/lerobot_pol/`.
2. **ACT defaults (`configuration_act.py` / `ACTConfig`)**:
   - Default `chunk_size` dan `n_action_steps`.
   - Default optimizer (jenis optimizer, `lr`, `lr_backbone`, weight decay, scheduler).
   - Flag `pretrained_backbone_weights` (atau nama flag aktual untuk ImageNet ResNet-18 pada versi terpasang).
3. **ACT backbone sharing (`modeling_act.py`)**:
   - Apakah vision backbone ResNet-18 dibagi antar kamera (`shared`) atau terpisah per kamera (`per-camera`).
4. **Diffusion Policy config (`configuration_diffusion.py` / `DiffusionConfig`)**:
   - Konfirmasi `use_separate_rgb_encoder_per_camera`, `horizon`, `n_obs_steps`, `n_action_steps`, `pretrained_backbone_weights`, `num_inference_steps`, serta keberadaan paket `diffusers` (memerlukan extra `lerobot[diffusion]`).
5. **Cara membatasi/memilih subset kunci gambar per kondisi (C1–C5)**:
   - Verifikasi mekanisme resmi di versi `lerobot` terpasang (apakah via `rename_map` / empty cameras / CLI flags `lerobot-train`, atau wrapper `Dataset` tipis read-only).
6. **Image augmentation pada `lerobot-train`**:
   - Verifikasi apakah augmentasi warna/hue aktif secara default dan bagaimana mengecualikan kunci `polar_pol` serta `*_depth` dari augmentasi warna.

---

## 3. Pembaruan Terkait Remote GPU Setup

- `scripts/setup_remote_gpu.sh` telah diperbarui untuk memasang **`lerobot[dataset,training,diffusion]`** (sebelumnya `lerobot[dataset,training]`), karena pengecekan metadata PyPI `lerobot==0.7.0` menunjukkan Diffusion Policy memerlukan extra `diffusion` (`diffusers>=0.38.0,<0.40.0`).

---

## 4. Langkah Selanjutnya yang Diperlukan dari Pengguna

1. Jalankan setup di remote server GPU:
   ```bash
   bash scripts/setup_remote_gpu.sh
   ```
2. Setelah env GPU (`pol_mujoco`, Python 3.12 + CUDA + MuJoCo EGL + `lerobot[dataset,training,diffusion]`) aktif, tentukan apakah kita melanjutkan dari:
   - **Data Collection Plan (T2–T10)** untuk membangun `pol_env.py`, `pol_proxy.py`, `expert.py`, dan merekam `data/lerobot_pol/`, **lalu**
   - **Training Plan (T0–T7)** untuk membaca kode `lerobot` terpasang, mengisi seluruh verify-items di atas, dan menjalankan training & evaluasi ACT + Diffusion Policy.
3. Atau, jika dataset `data/lerobot_pol/` dan `pol_env.py` sudah ada di remote server / Google Drive, arahkan saya ke lokasi/branch tersebut saat berjalan di remote server.
