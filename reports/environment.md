# Pemeriksaan Lingkungan (Tahap T1)

Tanggal: 2026-12-07
Commit Git: `6eb7adf4cb270827bb33e60b973f5adfb268768b`
Daftar paket lengkap: [`reports/pip_freeze.txt`](pip_freeze.txt)

## Status Tahap T1: **TERBLOKIR (GAGAL IMPOR `lerobot` & `torch`)**

Sesuai aturan rencana ("tidak menginstal ulang apa pun" dan "berhenti serta catat apa yang kurang bila paket hilang / tidak bisa dijalankan"), eksekusi dihentikan di akhir T1 sebelum melanjutkan ke T2–T10.

---

## Ringkasan Sistem & Python

- **Interpreter aktif**: `/home/developbyarya/miniconda3/bin/python` (`Python 3.14.9`, conda env `base`)
- **Conda env lain yang ditemukan**: `gaprl` (`Python 3.9.25`, tidak memiliki `mujoco`, `lerobot`, `trimesh`, maupun `torch`)
- **GPU**: Tidak ada GPU NVIDIA (`nvidia-smi` tidak ditemukan; `lspci` menunjukkan `Intel Corporation 2nd Generation Core Processor Family Integrated Graphics Controller`)
- **FFmpeg / FFprobe**: `/usr/bin/ffmpeg` & `/usr/bin/ffprobe` tersedia (mendukung `libsvtav1`, `libx264`, `libx264rgb`, `libx265`, `ffv1`)

---

## Hasil Pemeriksaan Asap

| Pemeriksaan | Status | Keluaran / Keterangan |
| --- | --- | --- |
| `import mujoco` | **LULUS** | `mujoco 4.0.1` |
| Render dasar `sim.ConveyorEnv` (`MUJOCO_GL=egl`) | **LULUS** | `wrist_cam` RGB `(240, 320, 3) uint8` & `depth` `(240, 320) float32` (`[0.061, 0.676] m`) |
| `import numpy, scipy` | **LULUS** | `numpy 2.5.4`, `scipy 1.18.1` |
| `import trimesh, coacd, fast_simplification` | **LULUS (dipasang baru)** | Awalnya belum terpasang; dipasang tanpa instalasi ulang paket lain: `trimesh 5.2.2`, `coacd 1.0.14`, `fast-simplification 0.2.0` |
| `from lerobot.datasets import LeRobotDataset` | **GAGAL** | `ModuleNotFoundError: No module named 'lerobot'`. Tidak ditemukan di conda env maupun direktori lain. |
| `import torch` | **GAGAL** | `torch 2.14.1` terpasang tetapi gagal dimuat (`OSError: libcudart.so.13: cannot open shared object file` / `ValueError: libcublasLt.so.*[0-9] not found`) — build CUDA pada mesin tanpa GPU NVIDIA & tanpa pustaka runtime CUDA. |
| `import mitsuba as mi` | **DITUNDA (sesuai rencana)** | `ModuleNotFoundError: No module named 'mitsuba'`. Rencana menunda T5 bila Mitsuba belum terpasang. |

---

## Paket yang Dipasang di T1

Hanya tiga paket geometri yang hilang (sesuai izin eksplisit di bagian Prasyarat rencana) tanpa mengubah/menginstal ulang paket yang sudah ada:
```bash
pip install trimesh coacd fast-simplification
# Terpasang: trimesh==5.2.2, coacd==1.0.14, fast-simplification==0.2.0
```

---

## Analisis Akar Masalah Pemblokiran

1. **`lerobot` tidak terpasang dan tidak kompatibel dengan Python 3.14 + NumPy 2.5.4 di env `base`**:
   - Versi terbaru `lerobot==0.7.0` (PyPI) mensyaratkan `numpy<2.3.0,>=2.0.0` dan `torch<2.16.0,>=2.7`.
   - Uji `pip install --dry-run lerobot` mencoba menurunkan versi dan mengompilasi `numpy<2.3.0` dari source pada Python 3.14.9, yang gagal kompilasi (`error: metadata-generation-failed -> numpy`), selain melanggar aturan larangan instalasi ulang/downgrade.
   - `lerobot[dataset]` juga mensyaratkan `datasets`, `pyarrow`, `av`, `torchcodec`, serta `torch` yang bisa diimpor.
2. **`torch==2.14.1` rusak saat impor pada mesin tanpa CUDA**:
   - Diperlukan `torch` versi CPU (atau pustaka CUDA runtime yang sesuai) agar `lerobot` (T7/T8/T9) dan sanity check pelatihan ACT (T10) dapat berjalan.
3. **Catatan persiapan T2 (aset TransCG)**:
   - File `assets/transcg/transcg-info.zip` belum ditemukan di workspace maupun `~/Downloads/`. Karena halaman TransCG (`https://graspnet.net/transcg`) menautkan unduhan via Google Drive/Baidu, file ini kemungkinan perlu diunduh manual atau disediakan path-nya oleh pengguna.

---

## Opsi untuk Melanjutkan

1. **(Disarankan) Buat conda env baru Python 3.12 khusus proyek ini** (tanpa menyentuh env `base`), misalnya `conda create -n pol_mujoco python=3.12` lalu pasang `mujoco`, `torch` (CPU), `lerobot[dataset]`, `trimesh`, `coacd`, `fast-simplification`, `pyyaml`, `opencv-python`, `pillow`, `scipy`, `matplotlib`.
2. **Atau**, jika pengguna sudah memiliki env/mesin lain yang memuat `lerobot` + `torch` yang berfungsi, beri tahu path interpreter Python-nya.
3. **Alternatif sementara**: jika pengguna ingin lanjut T2–T6 dulu (aset, `PolSimEnv`, proxy polarisasi, expert grasp) menggunakan `base` saat ini sambil menunda integrasi `LeRobotDataset` (T7–T10), mohon konfirmasi eksplisit agar tidak melanggar urutan berurutan T0→T10.
