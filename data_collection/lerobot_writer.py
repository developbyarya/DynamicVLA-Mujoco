"""LeRobot v2.1 dataset writer (Parquet episodes + synchronized MP4 videos + metadata).

Writes standard LeRobot v2.1 directory structure:
  <output_dir>/
    ├── meta/
    │   ├── info.json
    │   ├── tasks.jsonl
    │   ├── episodes.jsonl
    │   ├── episodes_stats.jsonl
    │   └── camera.jsonl
    ├── data/
    │   └── chunk-000/
    │       └── episode_000000.parquet
    └── videos/
        └── chunk-000/
            ├── observation.images.wrist_cam/
            │   └── episode_000000.mp4
            └── observation.images.corner_cam/
                └── episode_000000.mp4

Also provides preview inspection artifact generators (`preview_cameras.mp4`,
`preview_keyframes.png`, `preview_summary.json`) for `--preview` mode.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from data_collection.conveyor_rollout import EpisodeRolloutResult
from data_collection.parquet_writer import write_parquet

LEROBOT_CODEBASE_VERSION = "v2.1"
DEFAULT_CHUNKS_SIZE = 1000
DATA_PATH_TEMPLATE = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH_TEMPLATE = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"

FEATURE_NAMES: dict[str, list[str]] = {
    "action": [
        "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "gripper"
    ],
    "observation.state": [
        "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "gripper"
    ],
    "observation.state.ee_pose": [
        "ee_pos_x", "ee_pos_y", "ee_pos_z",
        "ee_rot_qw", "ee_rot_qx", "ee_rot_qy", "ee_rot_qz",
    ],
    "observation.state.joint_vel": [
        "joint1_vel", "joint2_vel", "joint3_vel", "joint4_vel",
        "joint5_vel", "joint6_vel", "joint7_vel",
    ],
    "observation.environment_state": [
        "object_pos_x", "object_pos_y", "object_pos_z",
        "object_rot_qw", "object_rot_qx", "object_rot_qy", "object_rot_qz",
        "object_vel_x", "object_vel_y", "object_vel_z",
    ],
}


def _codec_ffmpeg_args(video_codec: str) -> tuple[str, list[str], str]:
    """Map user codec name ('h264' | 'av1') to (ffmpeg_encoder, extra_args, info_codec_name)."""
    c = str(video_codec).strip().lower()
    if c in ("h264", "libx264", "avc"):
        return (
            "libx264",
            ["-preset", "medium", "-crf", "20", "-g", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
            "h264",
        )
    if c in ("av1", "libsvtav1"):
        return (
            "libsvtav1",
            ["-crf", "30", "-g", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
            "av1",
        )
    raise ValueError(f"Unsupported video_codec {video_codec!r}. Choose 'h264' or 'av1'.")


def encode_rgb_video(
    frames: list[np.ndarray],
    output_path: str | Path,
    fps: float,
    video_codec: str = "h264",
) -> Path:
    """Encode a list of `(H, W, 3)` uint8 RGB frames into an MP4 video at exact `fps`."""
    if not frames:
        raise ValueError("Cannot encode video with 0 frames.")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = int(frames[0].shape[0]), int(frames[0].shape[1])

    # yuv420p requires even width & height
    if (w % 2 != 0) or (h % 2 != 0):
        raise ValueError(f"Video dimensions must be even for yuv420p, got {w}x{h}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        encoder, extra_args, _ = _codec_ffmpeg_args(video_codec)
        fps_str = f"{int(round(fps))}" if abs(fps - round(fps)) < 1e-6 else f"{fps:.6f}"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}",
            "-r", fps_str,
            "-i", "-",
            "-an",
            "-vcodec", encoder,
            "-r", fps_str,
            *extra_args,
            str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for fr in frames:
                arr = np.ascontiguousarray(fr, dtype=np.uint8)
                if arr.shape != (h, w, 3):
                    raise ValueError(f"Frame shape mismatch: expected {(h, w, 3)}, got {arr.shape}")
                proc.stdin.write(arr.tobytes())
        finally:
            proc.stdin.close()
        stderr = ""
        if proc.stderr is not None:
            try:
                stderr = proc.stderr.read().decode("utf-8", errors="ignore")
            finally:
                proc.stderr.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}) writing {out}: {stderr}")
        return out

    # Fallback: OpenCV VideoWriter if ffmpeg binary is missing
    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {out}")
    try:
        for fr in frames:
            writer.write(np.ascontiguousarray(fr[:, :, ::-1], dtype=np.uint8))
    finally:
        writer.release()
    return out


def probe_video_info(video_path: str | Path) -> dict[str, Any] | None:
    """Inspect an MP4 video with `ffprobe` (returns codec, width, height, fps, nb_frames)."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None:
        return None
    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_read_frames",
        "-of", "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return None
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        return None
    s = streams[0]
    fps_str = str(s.get("r_frame_rate") or s.get("avg_frame_rate") or "0/1")
    num, _, den = fps_str.partition("/")
    fps_val = float(num) / max(float(den or 1.0), 1e-9)
    return {
        "codec": s.get("codec_name"),
        "width": int(s.get("width", 0)),
        "height": int(s.get("height", 0)),
        "fps": fps_val,
        "nb_frames": int(s.get("nb_read_frames") or 0),
    }


def _compute_vector_stats(arr: np.ndarray) -> dict[str, Any]:
    """Compute LeRobot-format `{min, max, mean, std, count}` along axis 0."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        return {
            "min": [float(a.min())],
            "max": [float(a.max())],
            "mean": [float(a.mean())],
            "std": [float(a.std())],
            "count": [int(a.shape[0])],
        }
    return {
        "min": [float(v) for v in a.min(axis=0)],
        "max": [float(v) for v in a.max(axis=0)],
        "mean": [float(v) for v in a.mean(axis=0)],
        "std": [float(v) for v in a.std(axis=0)],
        "count": [int(a.shape[0])],
    }


def _compute_image_stats(frames: list[np.ndarray]) -> dict[str, Any]:
    """Compute LeRobot-format normalized `[0, 1]` per-channel `(3, 1, 1)` image stats."""
    # Subsample up to 64 frames evenly for fast accurate episode stats
    n = len(frames)
    if n <= 64:
        sample = frames
    else:
        idxs = np.linspace(0, n - 1, 64, dtype=int)
        sample = [frames[int(i)] for i in idxs]

    stack = np.stack(sample, axis=0).astype(np.float64) / 255.0  # (N, H, W, 3)
    # Reduce over (N, H, W) -> shape (3,) then format as (3, 1, 1) nested lists
    mn = stack.min(axis=(0, 1, 2))
    mx = stack.max(axis=(0, 1, 2))
    mean = stack.mean(axis=(0, 1, 2))
    std = stack.std(axis=(0, 1, 2))
    return {
        "min": [[[float(c)]] for c in mn],
        "max": [[[float(c)]] for c in mx],
        "mean": [[[float(c)]] for c in mean],
        "std": [[[float(c)]] for c in std],
        "count": [int(len(sample))],
    }


class LeRobotDatasetWriter:
    """Incremental LeRobot v2.1 dataset writer."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        fps: float = 30.0,
        robot_type: str = "franka_panda_robotiq_2f85",
        video_codec: str = "h264",
        chunks_size: int = DEFAULT_CHUNKS_SIZE,
        overwrite: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.fps = float(fps)
        self.robot_type = str(robot_type)
        self.video_codec = str(video_codec)
        self.chunks_size = int(chunks_size)
        _, _, self._info_codec = _codec_ffmpeg_args(self.video_codec)

        if overwrite and self.output_dir.exists():
            shutil.rmtree(self.output_dir)

        (self.output_dir / "meta").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "data").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "videos").mkdir(parents=True, exist_ok=True)

        self.tasks: list[str] = []
        self.episodes_meta: list[dict[str, Any]] = []
        self.episodes_stats: list[dict[str, Any]] = []
        self.camera_records: list[dict[str, Any]] = []
        self.camera_shapes: dict[str, tuple[int, int]] = {}
        self.total_frames: int = 0
        self.total_episodes: int = 0

    def _get_or_add_task(self, task_prompt: str) -> int:
        if task_prompt in self.tasks:
            return self.tasks.index(task_prompt)
        tid = len(self.tasks)
        self.tasks.append(task_prompt)
        return tid

    def add_episode(self, result: EpisodeRolloutResult) -> dict[str, Any]:
        """Write one completed episode (Parquet + camera MP4 videos + stats) into the dataset."""
        if not result.frames:
            raise ValueError("Cannot add empty episode to LeRobot dataset.")

        ep_idx = self.total_episodes
        ep_chunk = ep_idx // self.chunks_size
        n_frames = len(result.frames)
        task_idx = self._get_or_add_task(result.task_prompt)

        # Build aligned per-frame arrays matching exact `fps`
        frame_indices = np.arange(n_frames, dtype=np.int64)
        timestamps = (frame_indices.astype(np.float64) / self.fps).astype(np.float32)
        episode_indices = np.full(n_frames, ep_idx, dtype=np.int64)
        global_indices = frame_indices + self.total_frames
        task_indices = np.full(n_frames, task_idx, dtype=np.int64)

        action_arr = np.stack([f["action"] for f in result.frames], axis=0).astype(np.float32)
        state_arr = np.stack([f["observation.state"] for f in result.frames], axis=0).astype(np.float32)
        ee_pose_arr = np.stack([f["observation.state.ee_pose"] for f in result.frames], axis=0).astype(np.float32)
        jvel_arr = np.stack([f["observation.state.joint_vel"] for f in result.frames], axis=0).astype(np.float32)
        env_state_arr = np.stack([f["observation.environment_state"] for f in result.frames], axis=0).astype(np.float32)

        columns = {
            "observation.state": state_arr,
            "observation.state.ee_pose": ee_pose_arr,
            "observation.state.joint_vel": jvel_arr,
            "observation.environment_state": env_state_arr,
            "action": action_arr,
            "timestamp": timestamps,
            "frame_index": frame_indices,
            "episode_index": episode_indices,
            "index": global_indices,
            "task_index": task_indices,
        }

        # 1. Write Parquet data file
        parquet_rel = DATA_PATH_TEMPLATE.format(episode_chunk=ep_chunk, episode_index=ep_idx)
        parquet_path = self.output_dir / parquet_rel
        write_parquet(columns, parquet_path)

        # 2. Encode synchronized MP4 videos at exact `fps` for every camera
        ep_stats: dict[str, Any] = {
            "observation.state": _compute_vector_stats(state_arr),
            "observation.state.ee_pose": _compute_vector_stats(ee_pose_arr),
            "observation.state.joint_vel": _compute_vector_stats(jvel_arr),
            "observation.environment_state": _compute_vector_stats(env_state_arr),
            "action": _compute_vector_stats(action_arr),
            "timestamp": _compute_vector_stats(timestamps),
            "frame_index": _compute_vector_stats(frame_indices),
            "episode_index": _compute_vector_stats(episode_indices),
            "index": _compute_vector_stats(global_indices),
            "task_index": _compute_vector_stats(task_indices),
        }

        video_paths: dict[str, str] = {}
        for cam_name, cam_frames in result.images.items():
            if len(cam_frames) != n_frames:
                raise ValueError(
                    f"Camera {cam_name!r} frame count ({len(cam_frames)}) != state frames ({n_frames})"
                )
            h, w = int(cam_frames[0].shape[0]), int(cam_frames[0].shape[1])
            self.camera_shapes[cam_name] = (h, w)
            video_key = f"observation.images.{cam_name}"
            video_rel = VIDEO_PATH_TEMPLATE.format(
                episode_chunk=ep_chunk, episode_index=ep_idx, video_key=video_key
            )
            video_abs = self.output_dir / video_rel
            encode_rgb_video(cam_frames, video_abs, fps=self.fps, video_codec=self.video_codec)
            video_paths[video_key] = str(video_abs)
            ep_stats[video_key] = _compute_image_stats(cam_frames)

        # 3. Record episode metadata
        self.episodes_meta.append(
            {
                "episode_index": ep_idx,
                "tasks": [result.task_prompt],
                "length": n_frames,
            }
        )
        self.episodes_stats.append(
            {
                "episode_index": ep_idx,
                "stats": ep_stats,
            }
        )
        self.camera_records.append(
            {
                "episode_index": ep_idx,
                "target_object": result.target_object_name,
                "cameras": result.camera_metadata,
                "vdr": result.vdr_metadata,
                "chosen_grasp": result.chosen_grasp,
                "metrics": result.metrics,
            }
        )

        self.total_frames += n_frames
        self.total_episodes += 1

        return {
            "episode_index": ep_idx,
            "length": n_frames,
            "fps": self.fps,
            "parquet_path": str(parquet_path),
            "video_paths": video_paths,
            "task_index": task_idx,
            "task": result.task_prompt,
        }

    def finalize(self) -> dict[str, Any]:
        """Write `meta/info.json`, `tasks.jsonl`, `episodes.jsonl`, `episodes_stats.jsonl`, `camera.jsonl`."""
        meta_dir = self.output_dir / "meta"
        fps_val: int | float = int(round(self.fps)) if abs(self.fps - round(self.fps)) < 1e-6 else float(self.fps)

        features: dict[str, Any] = {}
        for feat_key, names in FEATURE_NAMES.items():
            features[feat_key] = {
                "dtype": "float32",
                "shape": [len(names)],
                "names": list(names),
            }

        for cam_name, (h, w) in sorted(self.camera_shapes.items()):
            video_key = f"observation.images.{cam_name}"
            features[video_key] = {
                "dtype": "video",
                "shape": [int(h), int(w), 3],
                "names": ["height", "width", "channel"],
                "video_info": {
                    "video.fps": fps_val,
                    "video.codec": self._info_codec,
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
                "info": {
                    "video.height": int(h),
                    "video.width": int(w),
                    "video.channel": 3,
                    "video.fps": fps_val,
                    "video.codec": self._info_codec,
                    "video.pix_fmt": "yuv420p",
                    "has_audio": False,
                },
            }

        for scalar_key, dtype in (
            ("timestamp", "float32"),
            ("frame_index", "int64"),
            ("episode_index", "int64"),
            ("index", "int64"),
            ("task_index", "int64"),
        ):
            features[scalar_key] = {
                "dtype": dtype,
                "shape": [1],
                "names": None,
            }

        info = {
            "codebase_version": LEROBOT_CODEBASE_VERSION,
            "robot_type": self.robot_type,
            "total_episodes": int(self.total_episodes),
            "total_frames": int(self.total_frames),
            "total_tasks": int(len(self.tasks)),
            "total_videos": int(self.total_episodes * len(self.camera_shapes)),
            "total_chunks": int(math.ceil(max(1, self.total_episodes) / self.chunks_size)),
            "chunks_size": int(self.chunks_size),
            "fps": fps_val,
            "splits": {"train": f"0:{self.total_episodes}"},
            "data_path": DATA_PATH_TEMPLATE,
            "video_path": VIDEO_PATH_TEMPLATE,
            "features": features,
        }

        (meta_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

        with (meta_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
            for tid, task in enumerate(self.tasks):
                f.write(json.dumps({"task_index": tid, "task": task}) + "\n")

        with (meta_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
            for rec in self.episodes_meta:
                f.write(json.dumps(rec) + "\n")

        with (meta_dir / "episodes_stats.jsonl").open("w", encoding="utf-8") as f:
            for rec in self.episodes_stats:
                f.write(json.dumps(rec) + "\n")

        with (meta_dir / "camera.jsonl").open("w", encoding="utf-8") as f:
            for rec in self.camera_records:
                f.write(json.dumps(rec) + "\n")

        return info


def write_preview_inspection(
    preview_dir: str | Path,
    result: EpisodeRolloutResult,
    episode_record: dict[str, Any],
    grasp_bank_stats: dict[str, Any],
    video_codec: str = "h264",
) -> dict[str, str]:
    """Generate human-inspectable preview artifacts (`preview_cameras.mp4`, `preview_keyframes.png`, `preview_summary.json`)."""
    from PIL import Image, ImageDraw

    out_dir = Path(preview_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cam_names = list(result.images.keys())
    n_frames = len(result.frames)
    target_h = 360
    hud_h = 34

    tiled_frames: list[np.ndarray] = []
    for k in range(n_frames):
        panels: list[np.ndarray] = []
        for cname in cam_names:
            im = Image.fromarray(result.images[cname][k])
            ow, oh = im.size
            nw = max(2, int(round(ow * (target_h / float(oh)))))
            if nw % 2 != 0:
                nw += 1
            im_r = im.resize((nw, target_h), Image.Resampling.BILINEAR)
            draw_p = ImageDraw.Draw(im_r)
            draw_p.rectangle([0, 0, min(nw, 140), 22], fill=(15, 18, 24))
            draw_p.text((6, 4), cname, fill=(240, 245, 255))
            panels.append(np.asarray(im_r, dtype=np.uint8))

        row = np.concatenate(panels, axis=1)
        total_w = row.shape[1]
        if total_w % 2 != 0:
            row = np.pad(row, ((0, 0), (0, 1), (0, 0)), mode="edge")
            total_w = row.shape[1]

        hud = Image.new("RGB", (total_w, hud_h), (20, 24, 32))
        draw = ImageDraw.Draw(hud)
        fr = result.frames[k]
        grip_val = float(fr["observation.state"][7])
        obj_z = float(fr["observation.environment_state"][2])
        txt = (
            f"frame {k:03d}/{n_frames - 1:03d} | t={fr['timestamp']:.2f}s ({result.fps:.0f} fps) | "
            f"phase={fr['phase']} | grip={grip_val:.2f} | obj_z={obj_z:.3f}m | {result.target_object_name}"
        )
        draw.text((10, 9), txt, fill=(235, 245, 255))
        canvas = np.vstack([np.asarray(hud, dtype=np.uint8), row])
        if canvas.shape[0] % 2 != 0:
            canvas = canvas[:-1]
        tiled_frames.append(canvas)

    preview_video_path = out_dir / "preview_cameras.mp4"
    encode_rgb_video(tiled_frames, preview_video_path, fps=result.fps, video_codec=video_codec)

    # Save a 6-panel keyframe storyboard PNG for instant visual inspection
    key_indices = sorted(set(np.linspace(0, max(0, n_frames - 1), min(6, n_frames), dtype=int).tolist()))
    key_imgs = [Image.fromarray(tiled_frames[i]) for i in key_indices]
    kw, kh = key_imgs[0].size
    cols = 2
    rows = int(math.ceil(len(key_imgs) / cols))
    sheet = Image.new("RGB", (kw * cols, kh * rows), (10, 12, 16))
    for idx, im in enumerate(key_imgs):
        r, c = divmod(idx, cols)
        sheet.paste(im, (c * kw, r * kh))
    keyframes_path = out_dir / "preview_keyframes.png"
    sheet.save(keyframes_path)

    # Probe written LeRobot MP4 videos to confirm exact FPS & frame count
    probed_videos = {
        vkey: probe_video_info(vpath)
        for vkey, vpath in episode_record.get("video_paths", {}).items()
    }

    summary = {
        "preview_mode": True,
        "success": bool(result.success),
        "reason": result.reason,
        "fps": float(result.fps),
        "n_frames": int(n_frames),
        "duration_s": float(n_frames / result.fps),
        "task_prompt": result.task_prompt,
        "target_object_name": result.target_object_name,
        "metrics": result.metrics,
        "chosen_grasp": result.chosen_grasp,
        "grasp_bank_stats": grasp_bank_stats,
        "vdr_metadata": result.vdr_metadata,
        "lerobot_episode": episode_record,
        "probed_videos": probed_videos,
        "inspection_artifacts": {
            "tiled_video": str(preview_video_path),
            "keyframes_sheet": str(keyframes_path),
        },
    }
    summary_path = out_dir / "preview_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "preview_video": str(preview_video_path),
        "preview_keyframes": str(keyframes_path),
        "preview_summary": str(summary_path),
    }
