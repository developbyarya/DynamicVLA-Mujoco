# Data Collection Toolkit (`data_collection/`)

Two data collection pipelines built directly on top of [`sim.py`](../sim.py) (`ConveyorEnv`):

1. **LeRobot v2.1 Grasping Demonstrations (`collect_lerobot.py`)** — Unified Offline Antipodal Sampling on raw object meshes -> Sim-in-the-Loop Verification (Floating Robotiq 2F-85 Gripper) -> Privileged Conveyor Rollout with Visual Domain Randomization, exported in LeRobot v2.1 format (Parquet + synchronized multi-camera MP4 videos at controllable `fps`, default 30 FPS) with `--preview` inspection mode.
2. **Wrist-Camera RGB-D & Segmentation (`collect_rgbd.py`)** — Multi-object-count synchronized RGB + lossless 16-bit Depth + Segmentation collection.

---

## 1. LeRobot v2.1 Grasping Data Collection (`collect_lerobot.py`)

### Pipeline Stages

1. **Unified Offline Antipodal Sampling on Raw Object Meshes (`mesh_utils.py`, `antipodal_sampler.py`)**
   - Loads raw Wavefront `.obj` meshes directly (e.g. `scanned_objects_mini/models/<name>/model.obj`) or builds exact analytical triangle meshes for MuJoCo primitives (`box`, `sphere`, `cylinder`, `capsule`).
   - Runs area-weighted surface sampling + AABB-pruned Möller–Trumbore ray-triangle intersections, Coulomb friction-cone force-closure filtering, Robotiq 2F-85 pinch-depth compensation, open-gripper collision pre-filtering, and spatial/angular diversity NMS.
2. **Sim-in-the-Loop Verification with Floating Gripper (`floating_gripper_verifier.py`)**
   - Spawns a standalone MuJoCo mocap-welded floating `robotiq_2f85/2f85.xml` gripper + target object (matching exact `submeshes`/`hull` collision, scale, mass, and friction).
   - Verifies pre-grasp clearance -> approach -> finger closure -> gravity + lift + multi-axis shake stability.
   - Caches verified grasp banks per object mesh in `data_collection/grasp_cache/`.
3. **Privileged Conveyor Rollout + Visual Domain Randomization (`conveyor_rollout.py`, `domain_randomization.py`)**
   - Runs directly on `sim.ConveyorEnv` (preserving `conveyor.length` and `conveyor.width`).
   - Applies per-episode visual domain randomization (lighting position/color/intensity, belt/rail/floor/pedestal colors, material specular/shininess, small camera extrinsics/FOV jitter, and photometric sensor augmentation).
   - **Lock-step synchronous stepping**: all planning, nullspace DLS IK, multi-camera rendering, and state extraction finish completely before advancing MuJoCo physics timesteps, then export frames, observations, states, and actions at exact controllable `fps` (default `30`).

### Quick Start (`collect_lerobot.py`)

```bash
# 1. Preview mode: run once and produce a single LeRobot episode + inspection video & keyframes
python data_collection/collect_lerobot.py --preview

# 2. Pick/grasp + lift ONLY a specific target object (supports exact name, substring, or primitive)
#    Other objects stay on the conveyor as clutter/distractors (ignored by the robot).
python data_collection/collect_lerobot.py --preview --objects Triceratops
python data_collection/collect_lerobot.py --episodes 10 --fps 30 --objects Ecoforms_Cup_B4_SAN

# 3. Spawn ONLY the specified target object without distractors on the belt
python data_collection/collect_lerobot.py --episodes 10 --fps 30 --objects Bowl --no-distractors

# 4. Pick-and-place into the blue box in sim.py (using direct IK after grasping)
python data_collection/collect_lerobot.py --preview --place --objects AllergenFree_JarroDophilus

# 5. Multi-object pick-and-place for a fixed simulation duration OR object count (objects passing)
python data_collection/collect_lerobot.py --preview --place --episode-duration 16 --fps 30
python data_collection/collect_lerobot.py --preview --place --object-count 3 --fps 30

# 6. Default (--objects omitted): targets ALL available objects (balanced round-robin across episodes;
#    each episode strictly picks/grasps + lifts its designated target object)
python data_collection/collect_lerobot.py --episodes 10 --fps 30 --gl-backend egl

# 7. Upload directly to Google Drive via rclone (incremental per-episode + final sync)
python data_collection/collect_lerobot.py --episodes 10 --fps 30 --gl-backend egl \
  --drive-dest gdrive:mujoco_datasets/lerobot_run1 --drive-per-episode
```

### Direct Google Drive Upload (`drive_uploader.py`)

Both `collect_lerobot.py` and `collect_rgbd.py` support direct Google Drive upload via CLI flags or the `drive_upload:` block in `lerobot_config.yaml` / `config.yaml`:

- **rclone backend (recommended for remote GPU servers):** configure once with `rclone config` (or copy `~/.config/rclone/rclone.conf` from your local machine), then pass `--drive-dest gdrive:folder/run1`.
- **Google Drive API v3 backend:** pass `--drive-backend gdrive_api --drive-folder-id <FOLDER_ID> --drive-credentials /path/to/service_account.json`.
- **Spot/preemptible GPU safety:** pass `--drive-per-episode` to sync incrementally after every episode.
- **Archive & disk cleanup:** pass `--drive-archive tar.gz` (or `zip`) and optionally `--drive-delete-local` (deletes local files only after a verified successful upload).
- **Standalone upload:** `python -m data_collection.drive_uploader --src data/lerobot_pol --dest gdrive:mujoco_datasets/pol`

### LeRobot v2.1 Output Layout

```text
lerobot_output/
├── meta/
│   ├── info.json                  # LeRobot v2.1 schema, fps, features, splits
│   ├── tasks.jsonl                # Task instructions per target object
│   ├── episodes.jsonl             # Episode lengths & task links
│   ├── episodes_stats.jsonl       # Per-episode min/max/mean/std/count stats
│   └── camera.jsonl               # Camera intrinsics, VDR params, grasp & lift metrics
├── data/
│   └── chunk-000/
│       └── episode_000000.parquet # Synchronized states, ee_pose, joint_vel, env_state, action, timestamp
├── videos/
│   └── chunk-000/
│       ├── observation.images.wrist_cam/episode_000000.mp4
│       └── observation.images.corner_cam/episode_000000.mp4
└── preview_inspection/            # Created in --preview mode
    ├── preview_cameras.mp4        # Tiled multi-camera HUD inspection video at `fps`
    ├── preview_keyframes.png      # 6-frame visual storyboard
    └── preview_summary.json       # Grasp bank stats, VDR draw, video probes & lift metrics
```

---

## 2. Wrist-Camera RGB-D & Segmentation Data Collection (`collect_rgbd.py`)

Data collection toolkit built directly on top of [`sim.py`](../sim.py) (`ConveyorEnv`).
It runs the MuJoCo conveyor environment across configurable **maximum object counts** (`n_pool`) while keeping **`conveyor.length` and `conveyor.width` strictly untouched** from [`configs/default.yaml`](../configs/default.yaml), recording synchronized **RGB + Depth + Segmentation (`wrist_cam`)** videos, camera extrinsics, and telemetry.

By default, exact MuJoCo segmentation masks are rendered on every frame to **cleanly strip robot/gripper pixels from the saved depth maps** (`0.0 m`) and label individual conveyor object instances for PointNet++ / grasp generation pipelines.

## Files

- `collect_rgbd.py` — Main CLI & programmatic data collection runner.
- `config.yaml` — Default multi-object-count YAML configuration.
- `io_utils.py` — Streaming RGB (`rgb.mp4`), lossless 16-bit metric depth (`depth.mkv`), lossless 16-bit segmentation (`seg.mkv`), visualization videos, loaders, and `rgbd_to_pointcloud()` helper.

## Quick Start

```bash
# 1. Inspect the resolved plan without running MuJoCo
python data_collection/collect_rgbd.py --dry-run

# 2. Collect using data_collection/config.yaml (max_objects: 1, 3, 5, 10; gripper stripped from depth)
python data_collection/collect_rgbd.py

# 3. Override maximum object counts, episodes, duration, and FPS from CLI
python data_collection/collect_rgbd.py \
  --max-objects 1 3 5 10 \
  --episodes 3 \
  --duration 20 \
  --fps 30 \
  --output-dir data_collection/output

# 4. Sweep the arm with scanned objects + 3-panel [RGB | Depth | Seg] preview
python data_collection/collect_rgbd.py \
  --max-objects 2 6 12 \
  --motion sweep \
  --objects Cup Bowl \
  --object-scale 0.65 \
  --batch-size 2,4 \
  --spawn-interval 2.0 \
  --width 480 --height 360 \
  --depth-colormap turbo \
  --side-by-side

# 5. Keep raw unstripped depth while still saving exact segmentation masks
python data_collection/collect_rgbd.py --no-strip-gripper --segmentation

# 6. Headless Linux servers without DISPLAY/WAYLAND_DISPLAY (explicit EGL backend)
python data_collection/collect_rgbd.py --gl-backend egl --max-objects 1 5 10
```

## Conveyor Dimension Guarantee

- `conveyor.length` (`1.0 m`) and `conveyor.width` (`0.5 m`) are loaded exclusively from the base `sim.py` config (`configs/default.yaml` or `--sim-config`).
- `ConveyorEnv` is always instantiated with `belt_length=None, belt_width=None` and verified at runtime against the base config.
- Any attempt to place `belt_length`, `belt_width`, `length`, or `width` in `data_collection/config.yaml` is rejected with a `ValueError`.

## Segmentation Labels & Gripper Stripping

Every pixel in `seg.mkv` / `seg.npz` / `seg_png/` carries an exact `uint16` label:

| Label | Constant | Meaning |
|---|---|---|
| `0` | `SEG_BACKGROUND` | Sky / no geometry hit |
| `1` | `SEG_ROBOT` | Robot arm & gripper (`link0` and all descendants) — **stripped (`0.0 m`) from saved depth when `--strip-gripper` is enabled** |
| `2` | `SEG_CONVEYOR` | Conveyor belt & side rails (`belt`, `rail_l`, `rail_r`) |
| `3` | `SEG_STATIC` | Static environment (`floor`, `pedestal`) |
| `10 + i` | `SEG_OBJECT_OFFSET + i` | Individual conveyor object instance `obj{i}` (`10`, `11`, `12`, ...) |

## Output Layout

```text
output/
├── manifest.json                 # Dataset-level index of all collected episodes
├── max_obj_01/
│   ├── ep_000/
│   │   ├── rgb.mp4               # Wrist-cam RGB video (H.264 yuv420p)
│   │   ├── depth.mkv             # Lossless 16-bit metric depth video (gripper stripped to 0.0 m by default)
│   │   ├── depth_vis.mp4         # Playable 8-bit depth visualization video
│   │   ├── seg.mkv               # Lossless 16-bit semantic/instance segmentation video
│   │   ├── seg_vis.mp4           # Playable colorized segmentation visualization video
│   │   ├── telemetry.npz         # Per-frame sim_time, n_active, joint_pos, gripper_pos, ee_pos, cam_xpos, cam_xmat
│   │   └── metadata.json         # Intrinsics, depth scale, seg label spec, untouched belt dims, object stats
│   └── ep_001/
├── max_obj_03/
├── max_obj_05/
└── max_obj_10/
```

### Depth & Segmentation Format Options (`--depth-format`)

| Format | Output Artifacts | Notes |
|---|---|---|
| `mkv` *(default)* | `depth.mkv`, `seg.mkv` | Lossless 16-bit FFV1 (`gray16le`) video, O(1) RAM streaming, `depth_m = u16 * depth_scale` (default `0.001` = 1 mm). Falls back to `npz` if `ffmpeg` is missing. |
| `npz` | `depth.npz`, `seg.npz` | Compressed NumPy arrays (`float32` meters, `uint16` labels). |
| `png` | `depth_png/`, `seg_png/` | Lossless 16-bit PNG sequences (`000000.png`, ...). |
| `both` | `.mkv` + `.npz` | Writes both lossless 16-bit video and NumPy archives. |

## Loading Episodes & Building PointNet++ Point Clouds

```python
from data_collection import load_episode, rgbd_to_pointcloud

ep = load_episode("data_collection/output/max_obj_05/ep_000")
t = 20

# Scene point cloud with gripper excluded (keeps conveyor + objects for grasp collision checking)
pc_scene = rgbd_to_pointcloud(
    depth_m=ep["depth_m"][t],
    intrinsics=ep["metadata"]["camera"]["intrinsics"],
    rgb=ep["rgb"][t],
    seg=ep["seg"][t],
    exclude_robot=True,
    cam_xpos=ep["telemetry"]["cam_xpos"][t],  # omit for camera frame
    cam_xmat=ep["telemetry"]["cam_xmat"][t],  # omit for camera frame
    num_points=4096,
    rng=0,
)
xyz = pc_scene["xyz"]        # (4096, 3) float32 in world meters (0 gripper points)
points = pc_scene["points"]  # (4096, 6) float32 [x, y, z, r, g, b] for PointNet++
labels = pc_scene["seg"]     # (4096,) uint16 (2 = conveyor, >=10 = object instance IDs)

# Or foreground objects only (e.g. grasp target points)
pc_objs = rgbd_to_pointcloud(
    depth_m=ep["depth_m"][t],
    intrinsics=ep["metadata"]["camera"]["intrinsics"],
    rgb=ep["rgb"][t],
    seg=ep["seg"][t],
    objects_only=True,
    num_points=2048,
    rng=0,
)
```
