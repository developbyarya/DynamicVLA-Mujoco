# MuJoCo Conveyor Manipulation & Pluggable VLA Framework

Environment simulasi konveyor + lengan robot **Franka Emika Panda (7-DoF)** + gripper **Robotiq 2F-85** di MuJoCo dengan arsitektur policy **Vision-Language-Action (VLA)** modular berbasis konfigurasi YAML tunggal ([`configs/default.yaml`](configs/default.yaml)).

Model VLA yang didukung secara native:
- **Physical Intelligence $\pi_{0.5}$ (`pi05`)** — default terkonfigurasi untuk **OpenPI `pi05_droid`** (via WebSocket `openpi_client`), serta mendukung backend lokal PyTorch **LeRobot** (`lerobot`).
- **DynamicVLA (`dynamic_vla`)** — mendukung bridge ZeroMQ (`zmq`, kompatibel dengan `DynamicVLA/scripts/inference.py` & remote Kaggle via `relay.py`) serta inferensi checkpoint lokal (`local`).

Mengganti model, checkpoint, kamera, frekuensi kontrol, atau parameter inferensi cukup dilakukan melalui file YAML atau flag CLI tanpa mengubah kode `sim.py`.

---

## Daftar Isi

1. [Struktur Repositori](#struktur-repositori)
2. [Arsitektur & Kontrak Policy](#arsitektur--kontrak-policy)
3. [Instalasi](#instalasi)
4. [Cara Menjalankan (Quick Start)](#cara-menjalankan-quick-start)
5. [Referensi Konfigurasi YAML (`configs/default.yaml`)](#referensi-konfigurasi-yaml-configsdefaultyaml)
6. [Kamera & Konfigurasi `corner_cam` (DROID / ZED 2i)](#kamera--konfigurasi-corner_cam-droid--zed-2i)
7. [Referensi Argumen CLI](#referensi-argumen-cli)
8. [Penggunaan Programatik & Ekstensi Policy Baru](#penggunaan-programatik--ekstensi-policy-baru)
9. [Pengujian (Unit Test)](#pengujian-unit-test)
10. [Troubleshooting](#troubleshooting)

---

## Struktur Repositori

```text
.
├── sim.py                       # Environment ConveyorEnv + entry point utama simulasi & loop VLA
├── sim_config.py                # Loader YAML terpusat (mendukung pewarisan `extends`)
├── dynamicvla_cams.py           # Pemasangan site ee/tcp & kamera (wrist, opst, side, corner_cam)
├── panda_ctrl.py                # Differential IK (DLS) controller untuk bridge DynamicVLA
├── configs/
│   ├── default.yaml             # Konfigurasi tunggal default (env MuJoCo + OpenPI pi05_droid + dynamic_vla)
│   ├── pi05_droid.yaml          # Preset eksplisit OpenPI pi0.5-DROID (15 Hz, joint_vel)
│   └── dynamic_vla.yaml         # Preset DynamicVLA (25 Hz, ZMQ bridge)
├── policies/
│   ├── __init__.py              # Export public API & kompatibilitas namespace DynamicVLA
│   ├── base.py                  # Abstract base class BaseVLAPolicy
│   ├── kinematics.py            # Utilitas quaternion, DLS IK, safety clamping, & resize_with_pad
│   ├── pi05_policy.py           # Adapter Pi05Policy (openpi_client & lerobot, RHC chunk queue)
│   ├── dynamic_vla_policy.py    # Wrapper DynamicVLAPolicy (zmq & local, backward-compatible)
│   └── factory.py               # Registry & factory create_policy(config)
├── tests/
│   └── test_policy_factory.py   # Unit test & integrasi ringan dengan mock backend (tanpa GPU)
├── bridge.py                    # Runner legacy ZeroMQ khusus DynamicVLA
├── relay.py                     # Relay ZeroMQ <-> WebSocket (untuk remote GPU / Kaggle + Cloudflare)
├── sub_cam.py                   # Viewer ZeroMQ SUB untuk live stream wrist_cam (OpenCV / Tkinter)
├── fake_client.py               # Dummy client ZMQ untuk menguji protokol bridge tanpa model
├── kaggle_dynamicvla_relay.ipynb# Notebook Kaggle untuk menjalankan server inferensi DynamicVLA
├── franka_emika_panda/          # Aset MJCF lengan Franka Emika Panda
├── robotiq_2f85/                # Aset MJCF gripper Robotiq 2F-85
├── scanned_objects_mini/        # Sampel objek 3D hasil scan (Google Scanned Objects)
├── DynamicVLA/                  # Sub-repositori DynamicVLA (training & scripts/inference.py)
└── requirements.txt             # Daftar paket Python simulasi
```

---

## Arsitektur & Kontrak Policy

Loop simulasi di `sim.py` sepenuhnya terpisah dari logika model VLA dan hanya berinteraksi melalui interface seragam `BaseVLAPolicy`:

```text
ConveyorEnv.get_observation() ──► BaseVLAPolicy.act(obs, prompt) ──► ConveyorEnv.apply_action(action)
     (RGB uint8 + state)           (adapter + RHC deque + safety)        ([q1..q7 (rad), gripper 0..1])
```

### 1. Kontrak Observasi Standar (`obs: dict`)
Dihasilkan oleh `ConveyorEnv.get_observation()`:
- `obs["images"]`: `dict[str, np.ndarray]` berisi gambar RGB tegak `uint8` shape `(H, W, 3)` per nama kamera MuJoCo.
- `obs["state"]`:
  - `joint_pos`: `(7,) float32` sudut sendi `joint1..joint7` (rad).
  - `joint_vel`: `(7,) float32` kecepatan sendi (rad/s).
  - `gripper_pos`: `float` ternormalisasi di `[0.0, 1.0]` (`0.0` = buka penuh, `1.0` = tutup penuh).
  - `gripper_ctrl`: `float` nilai aktuator mentah (`0..255`).
  - `ee_pos` `(3,)` & `ee_quat` `(4, wxyz)`: pose site `ee` dalam frame base lengan (`link0`).
  - `ee_pos_world`, `tcp_pos_world`, `tcp_quat_world`, `base_pos`, `base_quat`, `jacobian` `(6, 7)`: data kinematika untuk konversi aksi EEF ke target sendi via DLS IK.
- `obs["joint_limits"]`: tuple `(low (7,), high (7,))` dari `actuator_ctrlrange` MuJoCo.
- `obs["sim_time"]`, `obs["step_idx"]`, `obs["dt_ctrl"]`, `obs["dt_scale"]`.

### 2. Kontrak Aksi Standar (`np.ndarray`)
Setiap implementasi `BaseVLAPolicy.act(obs, prompt)` selalu mengembalikan vektor `float32` berdimensi `(8,)`:
- `action[:7]`: target posisi 7 sendi lengan Panda (rad), sudah melalui safety clamping (`max_step_delta` & `joint_limits`).
- `action[7]`: perintah gripper ternormalisasi di `[0.0, 1.0]` (`0.0` = buka penuh, `1.0` = tutup penuh), otomatis dipetakan `ConveyorEnv` ke polaritas aktuator (`0..255` pada Robotiq 2F-85, atau `255..0` bila memakai Franka Hand).

### 3. Sinkronisasi Frekuensi Kontrol
Jumlah langkah fisika MuJoCo per aksi dihitung otomatis dari `sim.control_hz` dan `simulation.timestep` (`dt = 0.002 s`):

$$\text{substeps} = \max\left(1,\; \operatorname{round}\!\left(\frac{1}{\text{control\_hz} \times dt}\right)\right)$$

- `15 Hz` (`pi05_droid`): `substeps = 33` (efektif `15.15 Hz`).
- `25 Hz` (`dynamic_vla`): `substeps = 20` (efektif `25.00 Hz`).

---

## Instalasi

### 1. Environment Simulasi Utama (MuJoCo)
Disarankan menggunakan Conda atau virtualenv Python 3.10+.

```bash
# Install dependensi inti simulasi
pip install mujoco numpy pyyaml pillow pyzmq scipy websockets

# (Opsional) Untuk viewer stream kamera sub_cam.py via OpenCV
pip install opencv-python

# Atau install seluruh paket lingkungan pengembangan dari requirements.txt
pip install -r requirements.txt
```

### 2. Backend $\pi_{0.5}$ — Opsi A: OpenPI WebSocket Client (Direkomendasikan)
Pisahkan environment simulasi (laptop/CPU) dan environment server model (mesin GPU):

**Di mesin simulasi (repo ini):**
```bash
# Clone repositori OpenPI lalu install hanya paket client yang ringan
git clone https://github.com/Physical-Intelligence/openpi.git
pip install -e openpi/packages/openpi-client
```

**Di mesin GPU (untuk melayani checkpoint `pi05_droid`):**
Ikuti setup `uv` di repositori `openpi`, lalu jalankan policy server:
```bash
cd openpi
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_droid \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_droid

# Atau shorthand:
# uv run scripts/serve_policy.py --env=DROID
```
Secara default server mendengarkan WebSocket di port `8000` (sesuai `policy.pi05.host` dan `policy.pi05.port` di YAML). Jika server berada di mesin terpisah, arahkan `host` ke IP server atau gunakan SSH port forwarding (`ssh -L 8000:localhost:8000 user@gpu-server`).

### 3. Backend $\pi_{0.5}$ — Opsi B: LeRobot Lokal (PyTorch)
Jika ingin menjalankan inferensi $\pi_{0.5}$ langsung di GPU lokal tanpa server terpisah:
```bash
pip install "lerobot[pi]"
```

### 4. Backend DynamicVLA
- **Mode ZMQ (default — direkomendasikan bila GPU di environment/mesin terpisah):** jalankan server inferensi dari direktori `DynamicVLA/` (install `DynamicVLA/requirements.txt` di env GPU terpisah) atau gunakan notebook [`kaggle_dynamicvla_relay.ipynb`](kaggle_dynamicvla_relay.ipynb) bersama `relay.py`.
- **Mode Lokal (`backend: "local"`):** pasang dependensi `DynamicVLA/requirements.txt` di environment yang sama lalu arahkan `policy.dynamic_vla.checkpoint_path` ke folder checkpoint lokal.

---

## Cara Menjalankan (Quick Start)

### 1. Mode Standalone / Demo / Headless (Tanpa VLA)
```bash
# Viewer interaktif (lengan diam di pose home)
python sim.py

# Viewer interaktif dengan gerakan demo menyapu sabuk konveyor
python sim.py --demo

# Mode headless (tanpa GUI) selama 10 detik sambil cetak statistik
python sim.py --headless --demo --duration 10

# Lihat daftar objek primitif dan model 3D scan yang tersedia
python sim.py --list-objects

# Spawn objek 3D scan tertentu dengan skala 0.65 agar pas di bukaan gripper 85 mm
python sim.py --demo --object Cup Bowl --object-scale 0.65 --batch-size 1,2
```

### 2. Menjalankan OpenPI `pi0.5-DROID` (`pi05`)
Pastikan server `openpi` (`serve_policy.py`) sudah aktif di `host:port` target.
```bash
# Jalankan dengan konfigurasi default (sudah memakai OpenPI pi05_droid + corner_cam @ 15 Hz)
python sim.py --config configs/default.yaml

# Atau gunakan preset eksplisit pi05_droid dengan override prompt & mode headless
python sim.py --config configs/pi05_droid.yaml \
  --prompt "pick up the cup and put it aside" \
  --max-steps 300 \
  --headless

# Override cepat ke backend LeRobot lokal
python sim.py --config configs/default.yaml --policy pi05 --backend lerobot
```

### 3. Menjalankan `DynamicVLA` (`dynamic_vla`)
**Langkah A — Jalankan simulasi (binding ZMQ `PUB:3186` & `PULL:3188`):**
```bash
# Via sim.py terpadu dengan preset 25 Hz
python sim.py --config configs/dynamic_vla.yaml --prompt "pick up the apple."

# Atau ganti cepat dari default.yaml lewat CLI flag
python sim.py --config configs/default.yaml --policy dynamic_vla --control-hz 25 --prompt "pick up the apple."
```
**Langkah B — Di terminal/mesin GPU (direktori `DynamicVLA/`):**
```bash
python3 scripts/inference.py -p /path/to/dynamicvla_checkpoint -r euler -d -s
```

*(Jika menggunakan GPU remote seperti Kaggle, jalankan `python relay.py laptop`, buat tunnel `cloudflared tunnel --url http://localhost:8765`, lalu jalankan `relay.py remote --url <URL> --token <TOKEN>` sebelum menjalankan `inference.py`. Skrip legacy `bridge.py` juga tetap tersedia dan kompatibel.)*

### 4. Streaming Kamera ZeroMQ (`wrist_cam` RGB / RGB-D)
**Terminal 1 (Publisher di `sim.py`):**
```bash
python sim.py --demo --stream --depth --stream-fps 30 --stream-size 320x240
```
**Terminal 2 (Viewer `sub_cam.py`):**
```bash
python sub_cam.py --addr tcp://127.0.0.1:5555 --topic wrist_cam
```

### 5. Inspeksi Gambar Kamera Otomatis
Setiap kali `sim.py` dijalankan (mode apa pun), snapshot PNG dari semua kamera aktif otomatis disimpan ke `debug_frames/` **sebelum** loop simulasi dimulai:
- Mode `pi05` (default): `debug_frames/corner_cam.png` (`640×360`), `debug_frames/wrist_cam.png` (`480×360`), ditambah frame input pasca-preprocessing model `debug_frames/pi05_exterior_step0.png` & `pi05_wrist_step0.png` (`224×224`) saat `sim.debug.save_first_frames: true`.
- Mode `dynamic_vla`: `debug_frames/wrist_cam.png` & `debug_frames/opst_cam.png`.
- Mode non-policy (`python sim.py` / `--demo`): seluruh kamera (`opst_cam.png`, `side_cam.png`, `corner_cam.png`, `wrist_cam.png`).

---

## Referensi Konfigurasi YAML (`configs/default.yaml`)

Seluruh konfigurasi simulasi dan VLA dikonsolidasikan ke format YAML (`.yaml`/`.yml`). File override (seperti `configs/pi05_droid.yaml` dan `configs/dynamic_vla.yaml`) mendukung kunci `extends: "default.yaml"` untuk mewarisi lalu menimpa field tertentu secara rekursif (*deep merge*).

### 1. `simulation` — Opsi Fisika MuJoCo
| Key | Default | Deskripsi |
|---|---|---|
| `timestep` | `0.002` | Langkah waktu fisika MuJoCo dalam detik (500 Hz). |
| `gravity` | `[0.0, 0.0, -9.81]` | Vektor gravitasi dunia ($m/s^2$). |
| `integrator` | `"implicitfast"` | Integrator MuJoCo: `"euler"`, `"rk4"`, `"implicit"`, atau `"implicitfast"`. |
| `cone` | `"elliptic"` | Kerucut gesekan kontak: `"pyramidal"` atau `"elliptic"`. |
| `impratio` | `10.0` | Rasio impedansi gesek-normal (nilai `10.0` disarankan untuk grasp Robotiq 2F-85). |
| `seed` | `0` | Seed RNG untuk spawn objek & orientasi acak. |
| `duration` | `30.0` | Durasi default mode `--headless` non-policy (detik). |
| `offwidth` / `offheight` | `1280` / `720` | Resolusi maksimum framebuffer renderer offscreen MuJoCo. |

### 2. `conveyor` — Dimensi & Kecepatan Sabuk
| Key | Default | Deskripsi |
|---|---|---|
| `length` | `1.0` | Panjang sabuk sepanjang sumbu X dunia (m). Juga otomatis menentukan posisi `corner_cam`. |
| `width` | `0.5` | Lebar sabuk sepanjang sumbu Y dunia (m). Juga otomatis menentukan posisi & target `corner_cam`. |
| `speed` | `0.05` | Kecepatan kinematik sabuk sepanjang `+X` (m/s). |
| `gain` | `0.2` | Penguatan tarikan kecepatan objek menuju `speed` tiap step fisika. |
| `spawn_x_offset` | `0.15` | Jarak titik spawn dari ujung kiri sabuk (`start_x = -length/2 + spawn_x_offset`). |

### 3. `objects` — Pool & Spawn Objek
| Key | Default | Deskripsi |
|---|---|---|
| `n_pool` | `3` | Jumlah maksimum objek aktif bersamaan di scene. |
| `spawn_interval` | `3.0` | Interval waktu antar batch spawn (detik). |
| `batch_size` | `[1, 3]` | Rentang `[min, max]` jumlah objek yang di-spawn per batch. |
| `scanned_root` | `""` | Path ke repositori `mujoco_scanned_objects` (kosong = pakai primitif kecuali `objects` berisi nama scan). |
| `default_scanned_root` | `"scanned_objects_mini"` | Folder fallback berisi sampel objek 3D scan bawaan. |
| `objects` | `[]` | `[]` = semua primitif (`box`, `sphere`, `cylinder`, `capsule`), atau daftar primitif / substring nama model scan. |
| `n_distinct` | `15` | Maksimum variasi model scan berbeda dalam pool. |
| `max_extent` | `0.12` | Filter buang objek scan dengan sisi terpanjang > nilai ini (m) saat pemilihan acak. |
| `collision` | `"hull"` | `"hull"` (1 convex hull, cepat) atau `"submeshes"` (dekomposisi V-HACD, akurat). |
| `mass` / `primitive_mass` | `0.1` / `0.05` | Massa objek scan / objek primitif (kg). |
| `scale` | `1.0` | Faktor skala ukuran objek (mis. `0.65` agar cangkir ~10 cm muat di gripper 85 mm). |
| `friction` | `[0.8, 0.01, 0.001]` | Koefisien gesekan `[sliding, torsional, rolling]`. |

### 4. `robot` (`robot.arm` & `robot.gripper`)
| Key | Default | Deskripsi |
|---|---|---|
| `base_x`, `base_y_offset`, `base_z` | `0.0`, `-0.2`, `0.0` | Posisi pemasangan base lengan (`base_y = -conveyor.width/2 + base_y_offset = -0.45 m`). |
| `base_quat` | `[0.7071, 0, 0, 0.7071]` | Orientasi base lengan (+90° Z sehingga `+X` base menghadap sabuk `+Y` dunia). |
| `gravcomp` | `true` | Kompensasi gravitasi penuh pada seluruh body lengan & gripper. |
| `arm.model_xml` | `"franka_emika_panda/panda_nohand.xml"` | Path MJCF lengan Panda. |
| `arm.joints` / `arm.actuators` | `joint1..7` / `actuator1..7` | Daftar nama 7 sendi & 7 aktuator posisi lengan. |
| `arm.home_qpos` | `[0, -0.05, 0, -2.25, 0, 2.20, 0.7854]` | Sudut sendi awal (`ARM_HOME`, gripper menghadap ke bawah di atas sabuk). |
| `gripper.type` | `"robotiq_2f85"` | Tipe gripper (`"robotiq_2f85"` atau `"panda_hand"`). |
| `gripper.model_xml` | `"robotiq_2f85/2f85.xml"` | Path MJCF gripper eksternal (set `null`/kosong jika memakai `panda.xml` bawaan). |
| `gripper.actuator` | `"gripper/fingers_actuator"` | Nama aktuator gripper di MuJoCo (`actuator8` untuk Franka Hand). |
| `gripper.open_ctrl` / `close_ctrl` | `0.0` / `255.0` | Polaritas aktuator: Robotiq 2F-85 `0=open, 255=close` (Franka Hand kebalikannya: `255=open, 0=close`). |
| `gripper.sensor_body` | `"gripper/base"` | Body tempat memasang site `ee`, site `tcp`, dan `wrist_cam`. |
| `gripper.ee_pos` / `tcp_pos` | `[0, 0, 0.145]` / `[0, 0, 0.1486]` | Offset titik tengah pinch (`ee`) dan titik kontrol IK (`tcp`) pada frame `sensor_body`. |

### 5. `camera`, `stream`, dan `viewer`
| Key | Default | Deskripsi |
|---|---|---|
| `camera.fovy` | `73.74` | Default vertical FOV (deg) untuk `wrist_cam`, `opst_cam`, `side_cam` (setara 90° HFOV @ 4:3). |
| `camera.depth` | `false` | Aktifkan render RGB-D (depth dalam meter) secara default. |
| `camera.width` / `height` | `320` / `240` | Resolusi default `env.render()` bila tidak dioverride kamera/policy. |
| `camera.wrist` / `opst` / `side` | lihat YAML | `name`, `pos`, `quat` (wxyz), opsional `fovy`, `width`, `height`. |
| `camera.corner` | lihat [bagian kamera](#kamera--konfigurasi-corner_cam-droid--zed-2i) | Kamera sudut otomatis mengikuti dimensi konveyor (default `640×360`, `fovy=68°`). |
| `stream.*` | `enabled: false`, `tcp://*:5555`, `30 fps` | Konfigurasi default ZeroMQ PUB streaming `wrist_cam`. |
| `viewer.*` | `wrist_cam: false`, `distance: 2.8` | Sudut pandang awal jendela MuJoCo viewer interaktif. |

### 6. `sim` & `sim.debug` — Loop Evaluasi Policy
| Key | Default | Deskripsi |
|---|---|---|
| `sim.control_hz` | `15` | Frekuensi kontrol policy (Hz). `15` untuk `pi05_droid`, `25` untuk `dynamic_vla`. |
| `sim.max_steps` | `500` | Jumlah maksimum control step per episode. |
| `sim.prompt` | `"pick up the plastic bottle..."` | Instruksi bahasa alami untuk model VLA. |
| `sim.image_width` / `image_height` | `480` / `360` | Resolusi fallback render kamera pada loop policy (kamera dengan `width`/`height` sendiri seperti `corner_cam` tetap memakai resolusi nativenya). |
| `sim.realtime` | `true` | Menyelaraskan kecepatan loop dengan waktu nyata (`--no-realtime` untuk mematikan). |
| `sim.debug.save_first_frames` | `true` | Simpan frame pasca-preprocessing yang masuk ke model pada step 0. |
| `sim.debug.output_dir` | `"debug_frames"` | Direktori penyimpanan snapshot kamera & debug frames. |
| `sim.debug.log_action_stats` | `true` | Cetak shape & nilai state/action selama `log_steps` langkah pertama. |
| `sim.debug.log_steps` | `5` | Jumlah langkah awal yang dicetak oleh `log_action_stats`. |

### 7. `policy.pi05` — Parameter Model $\pi_{0.5}$
| Key | Default (`default.yaml`) | Opsi / Deskripsi |
|---|---|---|
| `backend` | `"openpi_client"` | `"openpi_client"` (alias `"openpi"`) atau `"lerobot"`. |
| `host` / `port` | `"localhost"` / `8000` | Alamat OpenPI WebSocket policy server (`backend: "openpi_client"`). |
| `policy_config` / `checkpoint_dir` | `"pi05_droid"` / `"gs://openpi-assets/checkpoints/pi05_droid"` | Referensi checkpoint server OpenPI. |
| `pretrained_path` / `device` / `dtype` | `"lerobot/pi05_base"` / `"cuda"` / `"bfloat16"` | Parameter inferensi lokal PyTorch (digunakan saat `backend: "lerobot"`). |
| `checkpoint_profile` | `"droid_jointvel"` | `"droid_jointvel"` (`pi05_droid`), `"droid_jointpos"` (`pi05_droid_jointpos`), `"libero"`, atau `"custom"`. |
| `replan_steps` | `8` | Jumlah langkah yang dieksekusi dari satu chunk (`open_loop_horizon`) sebelum inferensi ulang. |
| `action_space` | `"joint_vel"` | `"joint_vel"` (integrasi $q + v \cdot \text{vel\_scale} \cdot dt$), `"joint_pos"`, atau `"delta_eef"` (DLS IK). |
| `action_clip` | `1.0` | Clipping simetris `[-val, +val]` pada output kecepatan sendi mentah (`joint_vel`, sesuai `examples/droid/main.py`). |
| `vel_scale` | `1.0` | Faktor pengali saat mengintegrasikan kecepatan sendi (`joint_vel`). |
| `invert_gripper` | `false` | Membalik polaritas output gripper (`1.0 - g`). |
| `gripper_range` | `"unit"` | `"auto"`, `"unit"` (`[0, 1]`), atau `"signed"` (`[-1, 1]`, mis. LIBERO). |
| `gripper_binarize_threshold` | `0.5` | `null` untuk kontinu, atau ambang biner (`> 0.5` -> `1.0` tutup, `<= 0.5` -> `0.0` buka). |
| `max_step_delta` | `0.15` | Batas keamanan perubahan maksimum sudut tiap sendi per control step (rad). |
| `joint_limits` | `null` | `null` = otomatis pakai `actuator_ctrlrange` MuJoCo, atau isi `[[lo, hi], ...]` (7×2) / `{low: [...], high: [...]}`. |
| `image_size` | `[224, 224]` | `[width, height]` target resize (`null` = tanpa resize). |
| `pad_images` | `true` | `true` = `resize_with_pad` (letterbox tanpa distorsi rasio aspek), `false` = stretch. |
| `eef_pos_scale`, `eef_rot_scale`, `eef_frame`, `ik_damping` | `1.0`, `1.0`, `"base"`, `0.05` | Parameter tambahan bila memakai `action_space: "delta_eef"`. |
| `cameras.<alias>.sim_key` | `"corner_cam"`, `"wrist_cam"` | Nama kamera di MuJoCo (`corner_cam`, `opst_cam`, `side_cam`, `wrist_cam`). |
| `cameras.<alias>.model_key` | `"observation/exterior_image_1_left"`, `"observation/wrist_image_left"` | Key observasi yang diharapkan checkpoint model. |
| `cameras.<alias>.flip_vertical` | `false` | Balik gambar secara vertikal jika orientasi perlu disesuaikan. |

### 8. `policy.dynamic_vla` — Parameter Model DynamicVLA
| Key | Default (`default.yaml`) | Deskripsi |
|---|---|---|
| `backend` | `"zmq"` | `"zmq"` (PUB/PULL ke `inference.py` / `relay.py`) atau `"local"` (muat checkpoint lokal). |
| `checkpoint_path` | `""` | Path direktori checkpoint DynamicVLA (wajib saat `backend: "local"`). |
| `replan_steps` | `5` | Jumlah langkah per chunk saat mode lokal/mock. |
| `host`, `img_port`, `act_port` | `"127.0.0.1"`, `3186`, `3188` | Endpoint bind ZeroMQ PUB (observasi) dan PULL (aksi). |
| `handshake_delay` | `1.0` | Jeda setelah handshake ZMQ sebelum mengirim pesan `{"task": prompt}` (detik). |
| `wait_for_action` / `action_timeout_ms` | `false` / `5000` | Mode non-blocking (default `bridge.py`) atau tunggu aksi pertama. |
| `rotation`, `use_delta_action`, `streaming` | `"euler"`, `true`, `false` | Pengaturan representasi rotasi & streaming pada backend `"local"`. |
| `cameras` / `camera_flips` | `["wrist_cam", "opst_cam"]` | Daftar kamera & flag flip vertikal untuk DynamicVLA. |
| `image_width` / `image_height` | `480` / `360` | Resolusi input kamera DynamicVLA. |
| `init_pose` | `[0.4659, 0.0, 0.3830, 0.0086, 0.9218, 0.0204, 0.3871, 1.0]` | Pose EEF default `[x,y,z,qw,qx,qy,qz,grip]` sebelum aksi pertama diterima. |
| `ik_damping` / `max_dq` | `0.05` / `0.2` | Damping & batas langkah DLS Differential IK (`PandaController`). |
| `max_step_delta`, `joint_limits`, `invert_gripper` | `null`, `null`, `false` | Safety clamping tambahan & pembalik polaritas gripper. |

---

## Kamera & Konfigurasi `corner_cam` (DROID / ZED 2i)

Simulasi menyediakan **4 kamera** di MuJoCo (`wrist_cam` pada `gripper/base`, serta 3 kamera eksternal fixed pada `link0`):

| Nama Kamera | Posisi (Frame Base `link0`) | Resolusi Native | `fovy` | Kegunaan Utama |
|---|---|---|---|---|
| `corner_cam` | Otomatis di sudut ujung konveyor (`[+0.15, ±0.60, +0.55]` default) | `640×360` (16:9) | `68.0°` (HFOV `~100.4°`) | Kamera eksternal default **OpenPI `pi05_droid`** (meniru ZED 2i) |
| `opst_cam` | `[1.0, 0.0, 0.6]` (di seberang/depan lengan) | `480×360` (4:3) | `73.74°` (HFOV `90°`) | Kamera eksternal default **DynamicVLA** |
| `side_cam` | `[0.5, 1.0, 0.35]` (samping konveyor) | `480×360` (4:3) | `73.74°` (HFOV `90°`) | Alternatif kamera eksternal lateral |
| `wrist_cam` | `[0.065, 0.0, 0.0]` pada `gripper/base` | `480×360` (4:3) | `73.74°` | Kamera pergelangan tangan (dipakai `pi05` & `dynamic_vla`) |

### Geometri Otomatis `corner_cam`
Posisi dan orientasi `corner_cam` dihitung otomatis dari `conveyor.length` ($L$), `conveyor.width` ($W$), dan `robot.base_y_offset` ($y_0$) dalam frame base Franka (`+X` maju ke konveyor, `+Y` kiri robot, `+Z` atas):
- `x = -base_y_offset + x_offset` (default `+0.15 m`)
- `y = ±(length / 2 + y_margin)` (`+0.60 m` untuk `side: "left"`, `-0.60 m` untuk `side: "right"`)
- `z = 0.55 m`
- Titik pandang (*look-at*): `(width/2 - base_y_offset + target_x_offset, target_y, target_z)` = `(0.50, 0.00, 0.08) m`
- Sudut yang dihasilkan (default): **pitch `34.1°` menunduk**, **yaw `59.7°` dari `+X`**, **roll `0.0°`** (horizon sejajar).

Untuk memindahkan kamera ke sudut kanan konveyor, ubah satu baris di `configs/default.yaml`:
```yaml
camera:
  corner:
    side: "right"   # "left" atau "right"
```

---

## Referensi Argumen CLI

### 1. `sim.py`

#### Konfigurasi & VLA Policy
| Flag | Tipe / Default | Deskripsi |
|---|---|---|
| `--config`, `-c` | `path` (`None`) | File YAML konfigurasi (jika memuat blok `policy`, otomatis masuk mode VLA policy; tanpa `--config` memuat env dari `configs/default.yaml` dalam mode manual/`--demo`). |
| `--policy` | `str` (`None`) | Override `policy.type` (`pi05` atau `dynamic_vla`). Otomatis memakai `configs/default.yaml` jika `--config` tidak diberikan. |
| `--backend` | `str` (`None`) | Override backend policy aktif (`openpi_client`, `lerobot`, `zmq`, `local`). |
| `--prompt` | `str` (`None`) | Override instruksi bahasa (`sim.prompt`). |
| `--control-hz`, `--control_hz` | `float` (`None`) | Override frekuensi kontrol policy (Hz). |
| `--max-steps`, `--max_steps` | `int` (`None`) | Override jumlah maksimum control step per episode. |
| `--no-realtime`, `--no_realtime` | flag | Jalankan loop policy secepat mungkin tanpa jeda wall-clock. |

#### Simulasi, Konveyor & Objek
| Flag | Tipe / Default | Deskripsi |
|---|---|---|
| `--headless` | flag | Jalankan tanpa jendela GUI MuJoCo. |
| `--demo` | flag | Gerakkan lengan secara periodik menyapu sabuk (menonaktifkan VLA policy). |
| `--duration` | `float` (`30.0`) | Durasi simulasi (detik) untuk mode `--headless` non-policy. |
| `--speed` | `float` (`0.05`) | Kecepatan sabuk konveyor (m/s). |
| `--interval` | `float` (`3.0`) | Jeda detik antar batch spawn objek. |
| `--seed` | `int` (`0`) | RNG seed. |
| `--scanned`, `--scanned-root` | `path` (`None`) | Path ke folder `mujoco_scanned_objects`. |
| `--object`, `--objects` | `str...` (`None`) | Pilih objek spawn: primitif (`box`, `sphere`, `cylinder`, `capsule`) atau nama/substring model scan. |
| `--names` | `str` (`None`) | Alias lama untuk `--object` (dipisah koma). |
| `--list-objects` | flag | Cetak daftar objek primitif & model scan yang tersedia lalu keluar. |
| `--batch-size` | `str` (`1,3`) | Jumlah objek per batch: `'N'` atau `'MIN,MAX'`. |
| `--object-scale` | `float` (`1.0`) | Faktor skala ukuran objek. |
| `--collision` | `hull` \| `submeshes` | Mode geometri kolisi objek scan. |
| `--max-extent` | `float` (`0.12`) | Ukuran maksimum sisi objek scan saat sampling acak (m). |

#### Kamera, Inspeksi, Viewer & Streaming ZeroMQ
| Flag | Tipe / Default | Deskripsi |
|---|---|---|
| `--save-cams` / `--no-save-cams` | bool (`True`) | Simpan snapshot PNG dari setiap kamera yang digunakan saat simulasi mulai. |
| `--save-cams-dir` | `path` (`debug_frames`) | Direktori output snapshot inspeksi kamera. |
| `--wrist-cam` / `--no-wrist-cam` | bool (`False`) | Mulai viewer terkunci ke kamera `wrist_cam`. |
| `--depth` / `--no-depth` | bool (`False`) | Aktifkan data depth (RGB-D, meter) pada render & streaming. |
| `--stream` / `--no-stream` | bool (`False`) | Aktifkan ZeroMQ PUB streaming dari `wrist_cam`. |
| `--stream-addr` | `str` (`tcp://*:5555`) | Alamat bind ZMQ PUB. |
| `--stream-topic` | `str` (`wrist_cam`) | Nama topik ZMQ PUB. |
| `--stream-fps` | `float` (`30.0`) | Target FPS streaming. |
| `--stream-size` | `str` (`320x240`) | Resolusi streaming `WxH`. |

### 2. `sub_cam.py` (Viewer Stream Kamera ZeroMQ)
```bash
python sub_cam.py [--addr tcp://127.0.0.1:5555] [--topic wrist_cam] [--backend auto|cv2|tk]
```
Tekan `q` atau `Esc` untuk menutup jendela.

### 3. `relay.py` (Relay Remote GPU via WebSocket / Cloudflare Tunnel)
```bash
# Di laptop (terhubung ke sim.py / bridge.py lokal)
python relay.py laptop [--port 8765] [--token TOKEN] [--img_port 3186] [--act_port 3188] [--jpeg_quality 90]

# Di mesin remote GPU (sebelum menjalankan DynamicVLA/scripts/inference.py)
python relay.py remote --url https://xxxx.trycloudflare.com --token TOKEN [--img_port 3186] [--act_port 3188]
```

### 4. `bridge.py` (Legacy DynamicVLA Bridge)
```bash
python bridge.py [--config configs/default.yaml] [--task "pick up the apple."] \
  [--host 127.0.0.1] [--img_port 3186] [--act_port 3188] [--duration 30.0] \
  [--cams wrist_cam opst_cam] [--viewer] [--no_realtime]
```

---

## Penggunaan Programatik & Ekstensi Policy Baru

### Memakai `ConveyorEnv` Langsung
```python
from sim import ConveyorEnv
from policies.factory import create_policy
from sim_config import load_runtime_config

cfg, _ = load_runtime_config("configs/default.yaml")
env = ConveyorEnv(config="configs/default.yaml")
policy = create_policy(cfg)

env.reset()
policy.reset()
for step in range(100):
    obs = env.get_observation(cameras=policy.required_cameras(), step_idx=step, dt_ctrl=33 * 0.002)
    action = policy.act(obs, cfg["sim"]["prompt"])
    env.apply_action(action)
    for _ in range(33):
        env.step()

policy.close()
env.close()
```

### Menambah Model VLA Baru
1. Buat file baru di `policies/` dengan subclass `BaseVLAPolicy` yang mengimplementasikan `reset()` dan `act(obs, prompt) -> np.ndarray` (shape `(8,)`, `float32`).
2. Daftarkan lewat `register_policy("nama_model", KelasPolicy)` di [`policies/factory.py`](policies/factory.py).
3. Tambahkan blok `policy.nama_model` dan ubah `policy.type: "nama_model"` di `configs/default.yaml`.

---

## Pengujian (Unit Test)

Seluruh unit test menggunakan **mock backend** sehingga berjalan cepat tanpa GPU, tanpa download checkpoint, dan tanpa server eksternal:

```bash
python -m unittest -v tests/test_policy_factory.py
# atau jika pytest terpasang:
pytest -v tests/test_policy_factory.py
```

Cakupan pengujian:
- Parsing YAML & pewarisan `extends` (`default.yaml`, `pi05_droid.yaml`, `dynamic_vla.yaml`) serta factory `create_policy`.
- Antrean Receding Horizon Control (`replan_steps`), `reset()`, dan output shape `(8,)` `float32` pada `Pi05Policy`.
- Observation adapter (`sim_key -> model_key`, `flip_vertical`, `resize_with_pad` 224×224).
- Action translator (`joint_vel` + `action_clip`, `joint_pos`, `delta_eef` via DLS IK), polaritas gripper, serta safety clamping (`max_step_delta`, `joint_limits`).
- Geometri `corner_cam` (`left`/`right`, penskalaan dimensi konveyor, pitch/yaw/roll, VFOV `68°`, HFOV `~100.4°`, render 16:9 `640×360`, dan `save_camera_snapshots`).
- Kompatibilitas balik `DynamicVLAPolicy` (kesesuaian payload `bridge.py` & akurasi numerik DLS IK terhadap `PandaController.apply`).

---

## Troubleshooting

- **`ImportError: PyYAML is not installed`**: Pastikan `pip install pyyaml` sudah dijalankan pada interpreter Python / conda env yang aktif (`which python`).
- **Koneksi `openpi_client` gagal (`ConnectionRefusedError`)**: Pastikan `scripts/serve_policy.py` sudah berjalan dan `policy.pi05.host` / `port` pada YAML cocok (default `localhost:8000`).
- **Gambar kamera terbalik secara vertikal**: Periksa hasil snapshot di `debug_frames/`, lalu set `flip_vertical: true` pada kamera terkait di `configs/default.yaml`.
- **Gripper bergerak terbalik (buka saat seharusnya menutup)**: Ubah `invert_gripper: true` pada blok policy di YAML, atau pastikan `robot.gripper.open_ctrl` / `close_ctrl` sesuai tipe gripper (`0/255` untuk Robotiq 2F-85, `255/0` untuk Franka Hand).
- **Objek 3D scan terlalu besar untuk dijepit**: Bukaan maksimum Robotiq 2F-85 adalah ~85 mm. Gunakan `--object-scale 0.65` atau ubah `objects.scale: 0.65` di YAML.
- **`sub_cam.py` crash Qt/Wayland di Linux**: Jalankan dengan `python sub_cam.py --backend tk` atau pastikan paket `python3-tk` terpasang.
