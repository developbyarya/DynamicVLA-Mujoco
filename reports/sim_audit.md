# Audit `sim.py` (Tahap T0)

Tanggal: 2026-12-07
Target audit: [`sim.py`](../sim.py), [`sim_config.py`](../sim_config.py), [`configs/default.yaml`](../configs/default.yaml), [`dynamicvla_cams.py`](../dynamicvla_cams.py), [`panda_ctrl.py`](../panda_ctrl.py), serta utilitas eksisting di [`data_collection/`](../data_collection/).

## Ringkasan Kelayakan

**Status: KOMPATIBEL (tidak ada ketidakcocokan fatal).**
- Robot adalah **Franka Emika Panda 7-DOF** (`franka_emika_panda/panda_nohand.xml`, `gravcomp=true`).
- Gripper bawaan adalah **Robotiq 2F-85** (`robotiq_2f85/2f85.xml`), yaitu gripper **parallel-jaw 2 jari** dengan bukaan maksimum **~85 mm** (`open_ctrl=0.0`, `close_ctrl=255.0`). Catatan: rencana menyebut bukaan Panda Hand 80 mm; karena `sim.py` memakai Robotiq 2F-85 (85 mm parallel-jaw), seluruh batas lebar grasp dan deteksi kontak jari akan memakai geometri aktual Robotiq 2F-85 (dengan margin 5 mm -> lebar maksimum 80 mm, atau 75 mm konservatif).
- Seluruh state MuJoCo (`model`, `data`, `qpos`, `qvel`, `ctrl`, Jacobian, renderer offscreen) dapat diakses penuh tanpa memodifikasi `sim.py`.

---

## 1. Observasi yang Sudah Disediakan

Metode `ConveyorEnv.get_observation(cameras=None, width=None, height=None, step_idx=0, dt_ctrl=0.0, dt_scale=1.0)` mengembalikan dictionary:

| Kunci | Bentuk & Tipe | Satuan / Konvensi | Catatan |
| --- | --- | --- | --- |
| `images[cam]` | `(H, W, 3) uint8` | RGB `[0..255]` | Default `width=320, height=240` (`corner_cam` override ke `640×360`). `get_observation()` selalu memanggil `render(..., depth=False)`. |
| `state.joint_pos` | `(7,) float32` | radian | `joint1..joint7` |
| `state.joint_vel` | `(7,) float32` | rad/s | `joint1..joint7` |
| `state.gripper_pos` | `float` | ternormalisasi `[0.0 = buka penuh, 1.0 = tutup penuh]` | Rata-rata `gripper/right_driver_joint` & `left_driver_joint` dibagi `0.8` rad (~85 mm saat 0.0, ~0 mm saat 1.0). |
| `state.gripper_ctrl` | `float` | satuan kontrol aktuator (`0..255`) | Nilai mentah `data.ctrl[grip_act]`. |
| `state.ee_pos` | `(3,) float32` | meter | Posisi site `ee` di frame base robot (`link0`). |
| `state.ee_quat` | `(4,) float32` | quaternion unit `wxyz` | Orientasi site `ee` di frame base robot (`link0`). |
| `state.ee_pos_world` | `(3,) float32` | meter | Posisi site `ee` di frame dunia. |
| `state.tcp_pos_world` | `(3,) float32` | meter | Posisi site `tcp` di frame dunia (berbeda 3,6 mm sepanjang +Z alat dari `ee`). |
| `state.tcp_quat_world` | `(4,) float32` | quaternion unit `wxyz` | Orientasi site `tcp` di frame dunia. |
| `state.base_pos`, `state.base_quat` | `(3,)`, `(4,) float32` | meter, `wxyz` | Pose body `link0` di frame dunia. |
| `state.jacobian` | `(6, 7) float64` | m/rad, rad/rad (world frame) | Jacobian posisi + rotasi pada site `tcp` untuk 7 sendi lengan. |
| `joint_limits` | `((7,), (7,)) float32` | radian | `(arm_ctrl_lo, arm_ctrl_hi)` dari `actuator_ctrlrange`. |
| `sim_time`, `step_idx`, `dt_ctrl`, `dt_scale` | skalar | detik, int, detik, rasio | Metadata waktu kontrol. |

**Depth dan Segmentasi di `sim.py`:**
- **Depth bersih (`depth_clean`)**: **sudah ada** melalui `env.render(..., depth=True)`, `env.render_depth(...)`, `env.render_rgbd(...)`, `env.get_wrist_depth()`, `env.get_wrist_rgbd()`. Mengembalikan `(H, W) float32` dalam **meter** (z-buffer MuJoCo bersih tanpa korupsi kaca/logam).
- **Intrinsics kamera**: **sudah ada** via `env.get_camera_intrinsics(camera, width, height)` -> `{"fx", "fy", "cx", "cy", "fovy"}`.
- **Segmentasi**: **belum ada** di `sim.py` (`Renderer.enable_segmentation_rendering()` belum dipanggil dan pemetaan `geom_id -> material_id` belum tersedia).

**Kamera yang Sudah Ada (dipasang oleh `dynamicvla_cams.add_dynamicvla_sensors`):**

| Kamera | Pemasangan | Posisi (frame parent) | Resolusi Default | FOVY | Catatan |
| --- | --- | --- | --- | --- | --- |
| `wrist_cam` | body `gripper/base` | `[0.065, 0.0, 0.0]` | `320×240` | `73.74°` | Menghadap ke arah jari & area kerja. Sesuai untuk kamera `wrist`. |
| `opst_cam` | body `link0` (tetap) | `[1.0, 0.0, 0.6]` | `320×240` | `73.74°` | Jarak ~0,8 m dari pusat sabuk, sudut ~45–50°. |
| `side_cam` | body `link0` (tetap) | `[0.5, 1.0, 0.35]` | `320×240` | `73.74°` | Pandangan samping konveyor, jarak ~1,0 m. |
| `corner_cam` | body `link0` (tetap) | `[+0.15, +0.60, +0.55]` | `640×360` | `68.0°` | Jarak ~0,83 m dari pusat sabuk, pitch ~34,1° (sudut dari vertikal ~55,9°), rasio 16:9. |

---

## 2. Mode Kontrol, `timestep`, dan Frekuensi Kontrol

- **Mode kontrol**: **Target posisi sendi absolut** (`actuator1..actuator7`, `<general biastype="affine">` dalam radian, dengan `gravcomp=True` di seluruh body lengan & gripper) + **target posisi gripper ternormalisasi** via `env.apply_action(action)`:
  - Input `action`: vektor 8-D `[q1..q7 (rad), grip_norm (0.0=buka..1.0=tutup)]`.
  - `q` otomatis di-clip ke `[arm_ctrl_lo, arm_ctrl_hi]`; `grip_norm` dipetakan linier ke `0..255` (`gripper/fingers_actuator`).
- **Physics `timestep`**: `0.002 s` (500 Hz), integrator `implicitfast`, friction cone `elliptic`, `impratio = 10.0`.
- **Frekuensi kontrol**: `run_policy_loop` memakai default `15 Hz` dan menyediakan helper `compute_substeps(control_hz, timestep)`. Untuk target rencana **20 fps (20 Hz)** pada `dt = 0.002 s`: `substeps = 25` langkah fisika per frame (tepat 0,050 s).

---

## 3. Cara Menambahkan Objek & Mengganti Material Visual

- **Menambahkan objek di `sim.py`**:
  - `ConveyorEnv._build_xml()` memuat objek hasil scan dari `<scanned_root>/models/<nama>/` berisi `model.obj`, `texture.png`, dan (jika `collision="submeshes"`) `model_collision_*.obj`.
  - Objek diberi `<freejoint name="obj{i}_j"/>`, 1 geom visual (`group="2"`, `contype="0"`, `conaffinity="0"`, `mass="0"`) dan `K` geom collision (`group="3"`, `mass = object_mass / K`, `friction = object_friction`).
  - **Catatan scene bawaan**: `ConveyorEnv` membuat sabuk konveyor bergerak (`belt_speed=0.05`, `belt_gain=0.2`), rel samping (`rail_l`, `rail_r`), kotak biru (`place_box`), dan melakukan auto-spawn berkala di `step()`.
- **Mengganti material visual**:
  - `sim.py` belum punya API ganti material visual (hanya `rgba0` untuk aktivasi/deaktivasi slot).
  - Pada MuJoCo, material visual dapat diganti secara aman pada runtime tanpa membangun ulang fisika melalui array `model.geom_matid`, `model.geom_rgba`, `model.mat_rgba`, `model.mat_specular`, `model.mat_shininess`, `model.mat_reflectance`, dan pencahayaan melalui `model.light_pos`, `model.light_dir`, `model.light_diffuse`, `model.light_specular` (pola yang sudah teruji di `data_collection/domain_randomization.py`).
  - Di `PolSimEnv` (membungkus `ConveyorEnv` tanpa mengubah `sim.py`), kita dapat mewarisi/membungkus `ConveyorEnv` dengan `belt_speed=0.0`, `belt_gain=0.0`, `place_box=False`, `n_pool=1`, dan menyuntikkan meja datar bertekstur, aset mesh TransCG + submesh collision CoACD, tiga material (`matte`, `metal`, `glass`), serta kamera `polar` dan `global` ke `MjSpec` sebelum `compile()`.

---

## 4. Utilitas yang Bisa Dipakai Ulang

- Dari `sim.py`:
  - `ConveyorEnv` (pembangunan robot Panda + Robotiq 2F-85 + `gravcomp` + `add_dynamicvla_sensors`), `apply_action()`, `set_arm_targets()`, `set_gripper_position()`, `get_arm_qpos()`, `get_arm_qvel()`, `get_gripper_position()`, `get_ee_pose_base()`, `get_tcp_jacobian()`, `get_camera_intrinsics()`, `render()`, `render_depth()`, `render_rgbd()`, `compute_substeps()`.
- Dari `dynamicvla_cams.py`:
  - `lookat_camera_quat_wxyz()`, `_rotmat_to_quat_wxyz()` untuk menempatkan kamera `polar` dan `global` dengan presisi nol-roll.
- Dari `panda_ctrl.py`:
  - `PandaController` menyediakan referensi DLS differential IK 1-langkah (tetapi memodifikasi `data.ctrl` langsung dan tidak melakukan iterasi penuh non-destruktif; tidak cukup untuk penyaringan IK statis kandidat grasp dan trajektori min-jerk).
- Dari `data_collection/` (referensi & pola yang sudah teruji di repo ini):
  - `data_collection/domain_randomization.py`: pola snapshot/restore parameter visual & lampu MuJoCo.
  - `data_collection/antipodal_sampler.py` & `conveyor_rollout.py`: konvensi frame TCP Robotiq 2F-85 (`+Z` = pendekatan, `±Y` = sumbu tutup jari, `±X` = lebar jari).
- **Belum ada di `sim.py`**: `snapshot()` / `restore()` untuk `MjData`, solver IK damped-least-squares multi-iterasi non-destruktif (`ik.py`), rendering segmentasi material, korupsi depth, dan proxy polarisasi.

---

## 5. Pemetaan Kebutuhan Rencana

| Kebutuhan Rencana | Status | Keterangan |
| --- | --- | --- |
| Robot Franka Panda 7-DOF | **sudah ada** | `panda_nohand.xml`, 7 sendi & 7 aktuator posisi, `gravcomp=True`. |
| Gripper parallel-jaw | **sudah ada** | Robotiq 2F-85 (parallel-jaw, bukaan ~85 mm). Catatan: sedikit lebih lebar dari Panda Hand (80 mm); konvensi dicatat di config. |
| Kamera `wrist` (RGB + `depth_clean`) | **sudah ada** | `wrist_cam` di `gripper/base`, `render_rgbd("wrist_cam", width=320, height=240)`. |
| Kamera `polar` (tetap, ~55° dari normal meja, jarak ~0,6 m) | **perlu ditambah** | Kamera tetap eksisting (`opst_cam`, `side_cam`, `corner_cam`) tidak berjarak 0,6 m pada sudut Brewster ~55° di resolusi 240×320. |
| Kamera `global` (tetap, azimuth ~90° dari `polar`) | **perlu ditambah** | Ditambahkan agar tepat 90° azimuth dari `polar` dengan framing area kerja 240×320. |
| RGB rendering (semua kamera) | **sudah ada** | `env.render(camera=..., width=320, height=240, depth=False)`. |
| `depth_clean` rendering (ground truth, meter) | **sudah ada** | `env.render_depth(...)` / `env.render_rgbd(...)`. |
| Segmentasi `geom_id -> material_id` | **perlu ditambah** | Perlu `Renderer.enable_segmentation_rendering()` dan tabel pemetaan geom ke ID material optik (`0=latar/meja`, `1=matte`, `2=logam`, `3=kaca`, `4=robot`). |
| `observation.state` (7 joint + 1 gripper) | **sudah ada** | `joint_pos` (7) + `gripper_pos` (1). |
| `observation.ee_pose` (7: pos + quat) | **sudah ada** | `ee_pos` (3) + `ee_quat` (4) di frame base (juga tersedia frame world). |
| `action` (7 target joint absolut + 1 target gripper) | **sudah ada** | `env.apply_action(action)` 8-D. |
| Scene meja datar bertekstur, 1 objek statis per episode, pencahayaan acak per seed | **perlu ditambah** | Di `PolSimEnv` (membungkus `sim.py`): matikan dorongan sabuk & auto-spawn, sembunyikan rel/blue bin, beri tekstur meja, pasang 1 objek pada kotak 20×20 cm + randomisasi lampu per seed. |
| Pemasangan mesh TransCG + collision CoACD + 3 material (`matte`, `logam`, `kaca`) | **perlu ditambah** | Selalu ditambahkan di `PolSimEnv` dengan fisika identik di ketiga material. |
| Proxy polarisasi (`pol_proxy.py`) + sensor DoFP | **perlu ditambah** | Selalu ditambahkan. |
| Modul korupsi depth (`depth_sensor` dari `depth_clean`) | **perlu ditambah** | `sim.py` hanya memberi z-buffer bersih; korupsi kaca/logam/Gaussian/tepi ditambahkan dan dikonfigurasi di `config/depth_corruption.yaml`. |
| `snapshot()` dan `restore()` untuk `MjData` | **perlu ditambah** | Diperlukan untuk verifikasi fisika 5 percobaan terganggu dan replay berpasangan 3 material. |
| IK damped-least-squares (`ik.py`) | **perlu ditambah** | Diperlukan solver IK multi-iterasi non-destruktif (tidak memodifikasi `data` live) dengan kontinuitas sendi dan penjagaan batas sendi untuk expert & trajektori min-jerk. |
