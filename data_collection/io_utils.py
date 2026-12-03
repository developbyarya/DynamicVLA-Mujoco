"""Streaming RGB, metric Depth, and Segmentation video writers, loaders, and PointCloud helpers.

Design goals:
- Constant O(1) memory when streaming RGB (`rgb.mp4`), lossless 16-bit metric depth
  (`depth.mkv` via FFmpeg FFV1 `gray16le`), and lossless 16-bit segmentation masks (`seg.mkv`).
- Exact metric depth preservation (default `depth_scale = 0.001` m/unit -> 1 mm resolution,
  range 0..65.535 m), matching standard RGB-D dataset conventions (RealSense / TUM / Open3D).
- Pixel-exact semantic/instance segmentation labels to strip the robot arm & gripper cleanly
  from depth maps and PointNet++ / grasp-generation point clouds:
    - 0       : background / sky
    - 1       : robot arm & gripper (`SEG_ROBOT`)
    - 2       : conveyor belt & rails (`SEG_CONVEYOR`)
    - 3       : other static environment (`SEG_STATIC`)
    - 10 + i  : conveyor object instance `obj{i}` (`SEG_OBJECT_OFFSET + i`)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Any

import numpy as np

VALID_DEPTH_FORMATS = ("mkv", "npz", "png", "both")
VALID_COLORMAPS = ("gray", "turbo", "inferno", "viridis", "jet", "plasma", "magma")

# Canonical semantic / instance segmentation IDs
SEG_BACKGROUND = 0
SEG_ROBOT = 1
SEG_CONVEYOR = 2
SEG_STATIC = 3
SEG_OBJECT_OFFSET = 10

SEG_LABEL_SPEC = {
    "background": SEG_BACKGROUND,
    "robot_gripper": SEG_ROBOT,
    "conveyor": SEG_CONVEYOR,
    "static": SEG_STATIC,
    "object_id_offset": SEG_OBJECT_OFFSET,
}

# Vivid deterministic RGB palette for conveyor object instances (10 + i)
_OBJECT_PALETTE = np.array(
    [
        [0, 210, 255],    # cyan
        [80, 235, 90],    # bright green
        [255, 220, 40],   # yellow
        [255, 135, 30],   # orange
        [215, 70, 255],   # magenta
        [60, 145, 255],   # sky blue
        [255, 95, 165],   # pink
        [165, 255, 60],   # lime
        [60, 240, 190],   # mint
        [255, 185, 110],  # peach
        [155, 120, 255],  # lavender
        [255, 245, 140],  # cream yellow
    ],
    dtype=np.uint8,
)


def has_ffmpeg() -> bool:
    """Return True if the `ffmpeg` binary is available on PATH."""
    return shutil.which("ffmpeg") is not None


def _import_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None


def _import_pil_image():
    try:
        from PIL import Image
        return Image
    except ImportError:
        return None


def _normalize_depth_2d(depth_m: np.ndarray, expected_hw: tuple[int, int] | None = None) -> np.ndarray:
    arr = np.asarray(depth_m, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D depth map (H, W), got shape {arr.shape}")
    if expected_hw is not None and arr.shape != expected_hw:
        raise ValueError(f"Depth shape {arr.shape} does not match expected {expected_hw}")
    return arr


def _normalize_seg_2d(seg: np.ndarray, expected_hw: tuple[int, int] | None = None) -> np.ndarray:
    arr = np.asarray(seg, dtype=np.uint16)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D segmentation map (H, W), got shape {arr.shape}")
    if expected_hw is not None and arr.shape != expected_hw:
        raise ValueError(f"Segmentation shape {arr.shape} does not match expected {expected_hw}")
    return arr


def depth_meters_to_uint16(depth_m: np.ndarray, depth_scale: float = 0.001) -> np.ndarray:
    """Convert metric depth in meters (float32) to little-endian uint16 units.

    Non-finite (NaN/Inf) and negative pixels are mapped to 0.
    """
    if depth_scale <= 0.0:
        raise ValueError(f"depth_scale must be > 0, got {depth_scale}")
    arr = _normalize_depth_2d(depth_m)
    clean = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    scaled = np.rint(clean / float(depth_scale))
    return np.clip(scaled, 0.0, 65535.0).astype("<u2", copy=False)


def uint16_to_depth_meters(depth_u16: np.ndarray, depth_scale: float = 0.001) -> np.ndarray:
    """Convert quantized uint16 depth units back to metric float32 meters."""
    if depth_scale <= 0.0:
        raise ValueError(f"depth_scale must be > 0, got {depth_scale}")
    return np.asarray(depth_u16, dtype=np.float32) * float(depth_scale)


def strip_gripper_depth(
    depth_m: np.ndarray,
    seg: np.ndarray,
    robot_label: int = SEG_ROBOT,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Return a copy of `depth_m` with robot/gripper pixels (`seg == robot_label`) zeroed out."""
    d_arr = _normalize_depth_2d(depth_m)
    s_arr = _normalize_seg_2d(seg, expected_hw=d_arr.shape)
    out = d_arr.copy()
    out[s_arr == int(robot_label)] = float(fill_value)
    return out


def colorize_depth(
    depth_m: np.ndarray,
    depth_min_m: float = 0.05,
    depth_max_m: float = 0.85,
    colormap: str = "gray",
    invert: bool = True,
) -> np.ndarray:
    """Convert a metric depth map (H, W) float32 into an 8-bit RGB visualization (H, W, 3).

    Pixels with depth <= 0 or non-finite values (including stripped gripper pixels) are rendered black.
    """
    if depth_max_m <= depth_min_m:
        raise ValueError(
            f"depth_max_m ({depth_max_m}) must be greater than depth_min_m ({depth_min_m})"
        )
    arr = _normalize_depth_2d(depth_m)
    valid = np.isfinite(arr) & (arr > 0.0)
    clipped = np.clip(arr, float(depth_min_m), float(depth_max_m))
    norm = (clipped - float(depth_min_m)) / float(depth_max_m - depth_min_m)
    if invert:
        norm = 1.0 - norm
    norm = np.where(valid, norm, 0.0)
    u8 = np.clip(np.rint(norm * 255.0), 0.0, 255.0).astype(np.uint8)

    cmap = str(colormap).strip().lower()
    if cmap not in VALID_COLORMAPS:
        raise ValueError(f"Unsupported depth colormap {colormap!r}. Choose from {VALID_COLORMAPS}.")

    if cmap != "gray":
        cv2 = _import_cv2()
        if cv2 is not None:
            cmap_attr = {
                "turbo": "COLORMAP_TURBO",
                "inferno": "COLORMAP_INFERNO",
                "viridis": "COLORMAP_VIRIDIS",
                "jet": "COLORMAP_JET",
                "plasma": "COLORMAP_PLASMA",
                "magma": "COLORMAP_MAGMA",
            }[cmap]
            cv_code = getattr(cv2, cmap_attr, None)
            if cv_code is not None:
                bgr = cv2.applyColorMap(u8, cv_code)
                rgb = bgr[:, :, ::-1].copy()
                if not np.all(valid):
                    rgb[~valid] = 0
                return rgb
        warnings.warn(
            f"OpenCV colormap {cmap!r} is unavailable; falling back to grayscale depth visualization.",
            RuntimeWarning,
            stacklevel=2,
        )

    return np.repeat(u8[:, :, None], 3, axis=2)


def colorize_segmentation(seg: np.ndarray) -> np.ndarray:
    """Convert a 2D uint16 segmentation mask `(H, W)` into a colorized RGB visualization `(H, W, 3)`."""
    s_arr = _normalize_seg_2d(seg)
    h, w = s_arr.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    vis[s_arr == SEG_BACKGROUND] = (15, 15, 20)
    vis[s_arr == SEG_ROBOT] = (220, 45, 45)
    vis[s_arr == SEG_CONVEYOR] = (70, 80, 95)
    vis[s_arr == SEG_STATIC] = (150, 155, 165)

    obj_mask = s_arr >= SEG_OBJECT_OFFSET
    if np.any(obj_mask):
        obj_idx = (s_arr[obj_mask] - SEG_OBJECT_OFFSET) % len(_OBJECT_PALETTE)
        vis[obj_mask] = _OBJECT_PALETTE[obj_idx]
    return vis


def rgbd_to_pointcloud(
    depth_m: np.ndarray,
    intrinsics: dict[str, float],
    rgb: np.ndarray | None = None,
    seg: np.ndarray | None = None,
    *,
    exclude_robot: bool = True,
    exclude_background: bool = True,
    objects_only: bool = False,
    depth_min_m: float = 0.01,
    depth_max_m: float | None = None,
    cam_xpos: np.ndarray | None = None,
    cam_xmat: np.ndarray | None = None,
    num_points: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> dict[str, np.ndarray]:
    """Back-project a wrist_cam depth frame into a PointNet++-ready 3D point cloud.

    Coordinate convention:
    - When `cam_xpos` and `cam_xmat` are omitted: returns **optical camera frame**
      (`+X` right, `+Y` down, `+Z` forward into scene, in meters).
    - When `cam_xpos` (3,) and `cam_xmat` (3, 3) from MuJoCo `data.cam_xpos` /
      `data.cam_xmat` are supplied: converts through MuJoCo's OpenGL camera axes
      (`+X` right, `+Y` up, `-Z` forward) into the **world frame** (meters).

    Returns a dictionary containing:
    - `xyz`: `(N, 3)` float32 point coordinates in meters
    - `rgb`: `(N, 3)` float32 normalized colors in `[0, 1]` (if `rgb` is provided)
    - `seg`: `(N,)` uint16 per-point segmentation labels (if `seg` is provided)
    - `points`: `(N, 6)` float32 `[x, y, z, r, g, b]` if `rgb` provided, else `(N, 3)` `xyz`
    """
    d_arr = _normalize_depth_2d(depth_m)
    h, w = d_arr.shape

    mask = np.isfinite(d_arr) & (d_arr > float(depth_min_m))
    if depth_max_m is not None:
        mask &= d_arr < float(depth_max_m)

    s_arr: np.ndarray | None = None
    if seg is not None:
        s_arr = _normalize_seg_2d(seg, expected_hw=(h, w))
        if exclude_robot:
            mask &= s_arr != SEG_ROBOT
        if exclude_background:
            mask &= s_arr != SEG_BACKGROUND
        if objects_only:
            mask &= s_arr >= SEG_OBJECT_OFFSET

    rgb_arr: np.ndarray | None = None
    if rgb is not None:
        rgb_arr = np.asarray(rgb, dtype=np.float32)
        if rgb_arr.shape != (h, w, 3):
            raise ValueError(f"RGB shape {rgb_arr.shape} does not match depth shape {(h, w)}")
        if rgb_arr.max() > 1.0:
            rgb_arr = rgb_arr / 255.0

    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])

    v_idx, u_idx = np.nonzero(mask)
    z = d_arr[v_idx, u_idx].astype(np.float32, copy=False)
    x = ((u_idx.astype(np.float32) + 0.5) - cx) * z / fx
    y = ((v_idx.astype(np.float32) + 0.5) - cy) * z / fy

    if (cam_xpos is None) != (cam_xmat is None):
        raise ValueError("Provide both `cam_xpos` and `cam_xmat`, or neither.")

    if cam_xpos is not None and cam_xmat is not None:
        # Optical (+X right, +Y down, +Z forward) -> MuJoCo OpenGL (+X right, +Y up, -Z forward)
        p_gl = np.stack([x, -y, -z], axis=-1).astype(np.float64)
        rot = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)
        pos = np.asarray(cam_xpos, dtype=np.float64).reshape(3)
        xyz = (p_gl @ rot.T + pos).astype(np.float32)
    else:
        xyz = np.stack([x, y, z], axis=-1).astype(np.float32)

    pts_rgb = rgb_arr[v_idx, u_idx].astype(np.float32, copy=False) if rgb_arr is not None else None
    pts_seg = s_arr[v_idx, u_idx].astype(np.uint16, copy=False) if s_arr is not None else None

    if num_points is not None:
        n_target = int(num_points)
        if n_target < 0:
            raise ValueError(f"num_points must be >= 0, got {n_target}")
        n_avail = xyz.shape[0]
        if n_target == 0 or n_avail == 0:
            xyz = np.zeros((0, 3), dtype=np.float32)
            if pts_rgb is not None:
                pts_rgb = np.zeros((0, 3), dtype=np.float32)
            if pts_seg is not None:
                pts_seg = np.zeros((0,), dtype=np.uint16)
        else:
            generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
            sel = generator.choice(n_avail, size=n_target, replace=(n_avail < n_target))
            xyz = xyz[sel]
            if pts_rgb is not None:
                pts_rgb = pts_rgb[sel]
            if pts_seg is not None:
                pts_seg = pts_seg[sel]

    result: dict[str, np.ndarray] = {"xyz": xyz}
    if pts_rgb is not None:
        result["rgb"] = pts_rgb
        result["points"] = np.concatenate([xyz, pts_rgb], axis=-1)
    else:
        result["points"] = xyz
    if pts_seg is not None:
        result["seg"] = pts_seg
    return result


class RGBVideoWriter:
    """Stream uint8 RGB frames (H, W, 3) to an MP4 video file via FFmpeg or OpenCV."""

    def __init__(self, path: str | Path, width: int, height: int, fps: float) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid video dimensions: {self.width}x{self.height}")
        if self.fps <= 0.0:
            raise ValueError(f"Invalid fps: {self.fps}")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: Any = None
        self._closed = False
        self.backend: str = ""
        self.frames_written = 0

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            out_pix_fmt = "yuv420p" if (self.width % 2 == 0 and self.height % 2 == 0) else "yuv444p"
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                f"{self.fps:g}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                out_pix_fmt,
                "-crf",
                "18",
                "-preset",
                "fast",
                "-movflags",
                "+faststart",
                str(self.path),
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self.backend = "ffmpeg:libx264"
        else:
            cv2 = _import_cv2()
            if cv2 is None:
                raise RuntimeError(
                    "Neither `ffmpeg` nor `opencv-python` (cv2) is available to write RGB video."
                )
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (self.width, self.height))
            if not writer.isOpened():
                raise RuntimeError(f"OpenCV VideoWriter failed to open {self.path}")
            self._cv_writer = writer
            self.backend = "opencv:mp4v"

    def write(self, rgb: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("Cannot write to a closed RGBVideoWriter.")
        frame = np.ascontiguousarray(rgb, dtype=np.uint8)
        if frame.shape != (self.height, self.width, 3):
            raise ValueError(
                f"RGB frame shape {frame.shape} does not match expected "
                f"{(self.height, self.width, 3)}"
            )
        if self._proc is not None:
            assert self._proc.stdin is not None
            try:
                self._proc.stdin.write(frame.tobytes())
            except BrokenPipeError as exc:
                err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
                raise RuntimeError(f"FFmpeg RGB encoding failed for {self.path}: {err}") from exc
        else:
            self._cv_writer.write(frame[:, :, ::-1])
        self.frames_written += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._proc is not None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
            stderr_bytes = self._proc.stderr.read() if self._proc.stderr is not None else b""
            rc = self._proc.wait()
            if self._proc.stderr is not None:
                self._proc.stderr.close()
            self._proc = None
            if rc != 0:
                err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"FFmpeg exited with code {rc} while writing {self.path}: {err_msg}"
                )
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> "RGBVideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class _Gray16FFV1Writer:
    """Internal base streamer for lossless 16-bit FFV1 (`gray16le`, `.mkv`) videos."""

    def __init__(self, path: str | Path, width: int, height: int, fps: float) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("`ffmpeg` is required to write lossless 16-bit FFV1 videos.")

        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid video dimensions: {self.width}x{self.height}")
        if self.fps <= 0.0:
            raise ValueError(f"Invalid fps: {self.fps}")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "gray16le",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:g}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-coder",
            "1",
            "-context",
            "1",
            "-slicecrc",
            "1",
            str(self.path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._closed = False
        self.backend = "ffmpeg:ffv1_gray16le"
        self.frames_written = 0

    def _write_u16(self, frame_u16: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError(f"Cannot write to a closed writer ({self.path}).")
        arr = np.ascontiguousarray(frame_u16, dtype="<u2")
        if arr.shape != (self.height, self.width):
            raise ValueError(
                f"uint16 frame shape {arr.shape} does not match expected {(self.height, self.width)}"
            )
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(arr.tobytes())
        except BrokenPipeError as exc:
            err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
            raise RuntimeError(f"FFmpeg 16-bit encoding failed for {self.path}: {err}") from exc
        self.frames_written += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
        stderr_bytes = self._proc.stderr.read() if self._proc.stderr is not None else b""
        rc = self._proc.wait()
        if self._proc.stderr is not None:
            self._proc.stderr.close()
        if rc != 0:
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"FFmpeg exited with code {rc} while writing {self.path}: {err_msg}"
            )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class Depth16VideoWriter(_Gray16FFV1Writer):
    """Stream metric float32 depth frames into a lossless 16-bit FFV1 video (`gray16le`, `.mkv`)."""

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        fps: float,
        depth_scale: float = 0.001,
    ) -> None:
        if depth_scale <= 0.0:
            raise ValueError(f"depth_scale must be > 0, got {depth_scale}")
        self.depth_scale = float(depth_scale)
        super().__init__(path=path, width=width, height=height, fps=fps)

    def write(self, depth_m: np.ndarray) -> None:
        arr = _normalize_depth_2d(depth_m, expected_hw=(self.height, self.width))
        u16 = depth_meters_to_uint16(arr, depth_scale=self.depth_scale)
        self._write_u16(u16)


class Seg16VideoWriter(_Gray16FFV1Writer):
    """Stream uint16 segmentation masks into a lossless 16-bit FFV1 video (`gray16le`, `.mkv`)."""

    def write(self, seg: np.ndarray) -> None:
        arr = _normalize_seg_2d(seg, expected_hw=(self.height, self.width))
        self._write_u16(arr)


class DepthNPZWriter:
    """Buffer float32 metric depth frames and write compressed `depth.npz` on close."""

    def __init__(self, path: str | Path, width: int, height: int) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._frames: list[np.ndarray] = []
        self._closed = False
        self.frames_written = 0

    def write(self, depth_m: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("Cannot write to a closed DepthNPZWriter.")
        arr = _normalize_depth_2d(depth_m, expected_hw=(self.height, self.width))
        self._frames.append(arr.copy())
        self.frames_written += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._frames:
            stack = np.stack(self._frames, axis=0).astype(np.float32, copy=False)
        else:
            stack = np.zeros((0, self.height, self.width), dtype=np.float32)
        np.savez_compressed(self.path, depth_m=stack, unit=np.array("meters"))
        self._frames.clear()

    def __enter__(self) -> "DepthNPZWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class SegNPZWriter:
    """Buffer uint16 segmentation mask frames and write compressed `seg.npz` on close."""

    def __init__(self, path: str | Path, width: int, height: int) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._frames: list[np.ndarray] = []
        self._closed = False
        self.frames_written = 0

    def write(self, seg: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("Cannot write to a closed SegNPZWriter.")
        arr = _normalize_seg_2d(seg, expected_hw=(self.height, self.width))
        self._frames.append(arr.copy())
        self.frames_written += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._frames:
            stack = np.stack(self._frames, axis=0).astype(np.uint16, copy=False)
        else:
            stack = np.zeros((0, self.height, self.width), dtype=np.uint16)
        np.savez_compressed(self.path, seg=stack)
        self._frames.clear()

    def __enter__(self) -> "SegNPZWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class _PNG16SequenceWriter:
    """Write lossless 16-bit PNG frames (`000000.png`, ...)."""

    def __init__(self, directory: str | Path, width: int, height: int) -> None:
        self.directory = Path(directory)
        self.width = int(width)
        self.height = int(height)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._cv2 = _import_cv2()
        self._pil_image = _import_pil_image() if self._cv2 is None else None
        if self._cv2 is None and self._pil_image is None:
            raise RuntimeError("Writing 16-bit PNGs requires either `opencv-python` or `Pillow`.")
        self._closed = False
        self.frames_written = 0

    def _write_u16(self, frame_u16: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError(f"Cannot write to a closed PNG sequence writer ({self.directory}).")
        u16 = np.ascontiguousarray(frame_u16, dtype=np.uint16)
        out_path = self.directory / f"{self.frames_written:06d}.png"
        if self._cv2 is not None:
            ok = self._cv2.imwrite(str(out_path), u16)
            if not ok:
                raise RuntimeError(f"Failed to write 16-bit PNG: {out_path}")
        else:
            assert self._pil_image is not None
            self._pil_image.fromarray(u16).save(out_path)
        self.frames_written += 1

    def close(self) -> None:
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class DepthPNGSequenceWriter(_PNG16SequenceWriter):
    """Write lossless 16-bit metric depth PNG frames (`000000.png`, ...)."""

    def __init__(
        self,
        directory: str | Path,
        width: int,
        height: int,
        depth_scale: float = 0.001,
    ) -> None:
        if depth_scale <= 0.0:
            raise ValueError(f"depth_scale must be > 0, got {depth_scale}")
        self.depth_scale = float(depth_scale)
        super().__init__(directory=directory, width=width, height=height)

    def write(self, depth_m: np.ndarray) -> None:
        arr = _normalize_depth_2d(depth_m, expected_hw=(self.height, self.width))
        u16 = depth_meters_to_uint16(arr, depth_scale=self.depth_scale)
        self._write_u16(u16)


class SegPNGSequenceWriter(_PNG16SequenceWriter):
    """Write lossless 16-bit segmentation PNG frames (`000000.png`, ...)."""

    def write(self, seg: np.ndarray) -> None:
        arr = _normalize_seg_2d(seg, expected_hw=(self.height, self.width))
        self._write_u16(arr)


class RGBDEpisodeWriter:
    """Coordinate writing RGB video, metric depth, optional segmentation masks, and previews."""

    def __init__(
        self,
        episode_dir: str | Path,
        width: int,
        height: int,
        fps: float,
        depth_format: str = "mkv",
        depth_scale: float = 0.001,
        save_depth_vis: bool = True,
        depth_min_m: float = 0.05,
        depth_max_m: float = 0.85,
        depth_vis_colormap: str = "gray",
        save_side_by_side: bool = False,
        save_segmentation: bool = False,
        save_seg_vis: bool = False,
        strip_gripper_from_depth: bool = False,
    ) -> None:
        fmt = str(depth_format).strip().lower()
        if fmt not in VALID_DEPTH_FORMATS:
            raise ValueError(
                f"Unsupported depth_format {depth_format!r}. Choose from {VALID_DEPTH_FORMATS}."
            )

        self.episode_dir = Path(episode_dir)
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.depth_scale = float(depth_scale)
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)
        self.depth_vis_colormap = str(depth_vis_colormap)
        self.requested_depth_format = fmt
        self.effective_depth_format = fmt
        self.save_segmentation = bool(save_segmentation)
        self.save_seg_vis = bool(save_seg_vis and save_segmentation)
        self.strip_gripper_from_depth = bool(strip_gripper_from_depth)

        self.files: dict[str, str] = {}
        self._rgb_writer = RGBVideoWriter(self.episode_dir / "rgb.mp4", self.width, self.height, self.fps)
        self.files["rgb"] = "rgb.mp4"

        self._depth_mkv_writer: Depth16VideoWriter | None = None
        self._depth_npz_writer: DepthNPZWriter | None = None
        self._depth_png_writer: DepthPNGSequenceWriter | None = None
        self._depth_vis_writer: RGBVideoWriter | None = None

        self._seg_mkv_writer: Seg16VideoWriter | None = None
        self._seg_npz_writer: SegNPZWriter | None = None
        self._seg_png_writer: SegPNGSequenceWriter | None = None
        self._seg_vis_writer: RGBVideoWriter | None = None

        self._sbs_writer: RGBVideoWriter | None = None

        if fmt in ("mkv", "both"):
            if has_ffmpeg():
                self._depth_mkv_writer = Depth16VideoWriter(
                    self.episode_dir / "depth.mkv",
                    self.width,
                    self.height,
                    self.fps,
                    depth_scale=self.depth_scale,
                )
                self.files["depth_mkv"] = "depth.mkv"
                if self.save_segmentation:
                    self._seg_mkv_writer = Seg16VideoWriter(
                        self.episode_dir / "seg.mkv",
                        self.width,
                        self.height,
                        self.fps,
                    )
                    self.files["seg_mkv"] = "seg.mkv"
            else:
                warnings.warn(
                    "`ffmpeg` not found; falling back from lossless .mkv to compressed .npz.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.effective_depth_format = "npz"
                fmt = "npz"

        if fmt in ("npz", "both"):
            self._depth_npz_writer = DepthNPZWriter(
                self.episode_dir / "depth.npz", self.width, self.height
            )
            self.files["depth_npz"] = "depth.npz"
            if self.save_segmentation:
                self._seg_npz_writer = SegNPZWriter(
                    self.episode_dir / "seg.npz", self.width, self.height
                )
                self.files["seg_npz"] = "seg.npz"

        if fmt == "png":
            self._depth_png_writer = DepthPNGSequenceWriter(
                self.episode_dir / "depth_png",
                self.width,
                self.height,
                depth_scale=self.depth_scale,
            )
            self.files["depth_png_dir"] = "depth_png"
            if self.save_segmentation:
                self._seg_png_writer = SegPNGSequenceWriter(
                    self.episode_dir / "seg_png",
                    self.width,
                    self.height,
                )
                self.files["seg_png_dir"] = "seg_png"

        if save_depth_vis:
            self._depth_vis_writer = RGBVideoWriter(
                self.episode_dir / "depth_vis.mp4", self.width, self.height, self.fps
            )
            self.files["depth_vis"] = "depth_vis.mp4"

        if self.save_seg_vis:
            self._seg_vis_writer = RGBVideoWriter(
                self.episode_dir / "seg_vis.mp4", self.width, self.height, self.fps
            )
            self.files["seg_vis"] = "seg_vis.mp4"

        if save_side_by_side:
            sbs_panels = 3 if self.save_segmentation else 2
            self._sbs_writer = RGBVideoWriter(
                self.episode_dir / "rgbd_preview.mp4", self.width * sbs_panels, self.height, self.fps
            )
            self.files["rgbd_preview"] = "rgbd_preview.mp4"

        self.frames_written = 0
        self.depth_min_observed_m: float | None = None
        self.depth_max_observed_m: float | None = None
        self._robot_frac_sum = 0.0
        self._object_frac_sum = 0.0
        self._seg_frame_count = 0
        self._closed = False

    @property
    def mean_robot_pixel_fraction(self) -> float | None:
        if self._seg_frame_count == 0:
            return None
        return float(self._robot_frac_sum / self._seg_frame_count)

    @property
    def mean_object_pixel_fraction(self) -> float | None:
        if self._seg_frame_count == 0:
            return None
        return float(self._object_frac_sum / self._seg_frame_count)

    def write_frame(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        seg: np.ndarray | None = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("Cannot write to a closed RGBDEpisodeWriter.")
        rgb_arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        depth_arr = _normalize_depth_2d(depth_m, expected_hw=(self.height, self.width))

        seg_arr: np.ndarray | None = None
        if seg is not None:
            seg_arr = _normalize_seg_2d(seg, expected_hw=(self.height, self.width))
            total_px = float(self.height * self.width)
            self._robot_frac_sum += float(np.count_nonzero(seg_arr == SEG_ROBOT)) / total_px
            self._object_frac_sum += float(np.count_nonzero(seg_arr >= SEG_OBJECT_OFFSET)) / total_px
            self._seg_frame_count += 1
        elif self.save_segmentation or self.strip_gripper_from_depth:
            raise ValueError(
                "`seg` mask must be provided to write_frame() when save_segmentation or "
                "strip_gripper_from_depth is enabled."
            )

        if self.strip_gripper_from_depth and seg_arr is not None:
            depth_to_save = strip_gripper_depth(depth_arr, seg_arr, robot_label=SEG_ROBOT)
        else:
            depth_to_save = depth_arr

        finite = depth_to_save[np.isfinite(depth_to_save) & (depth_to_save > 0.0)]
        if finite.size > 0:
            cur_min = float(finite.min())
            cur_max = float(finite.max())
            self.depth_min_observed_m = (
                cur_min
                if self.depth_min_observed_m is None
                else min(self.depth_min_observed_m, cur_min)
            )
            self.depth_max_observed_m = (
                cur_max
                if self.depth_max_observed_m is None
                else max(self.depth_max_observed_m, cur_max)
            )

        self._rgb_writer.write(rgb_arr)
        if self._depth_mkv_writer is not None:
            self._depth_mkv_writer.write(depth_to_save)
        if self._depth_npz_writer is not None:
            self._depth_npz_writer.write(depth_to_save)
        if self._depth_png_writer is not None:
            self._depth_png_writer.write(depth_to_save)

        if seg_arr is not None:
            if self._seg_mkv_writer is not None:
                self._seg_mkv_writer.write(seg_arr)
            if self._seg_npz_writer is not None:
                self._seg_npz_writer.write(seg_arr)
            if self._seg_png_writer is not None:
                self._seg_png_writer.write(seg_arr)

        depth_vis: np.ndarray | None = None
        if self._depth_vis_writer is not None or self._sbs_writer is not None:
            depth_vis = colorize_depth(
                depth_to_save,
                depth_min_m=self.depth_min_m,
                depth_max_m=self.depth_max_m,
                colormap=self.depth_vis_colormap,
            )
            if self._depth_vis_writer is not None:
                self._depth_vis_writer.write(depth_vis)

        seg_vis: np.ndarray | None = None
        if seg_arr is not None and (
            self._seg_vis_writer is not None or (self._sbs_writer is not None and self.save_segmentation)
        ):
            seg_vis = colorize_segmentation(seg_arr)
            if self._seg_vis_writer is not None:
                self._seg_vis_writer.write(seg_vis)

        if self._sbs_writer is not None:
            assert depth_vis is not None
            panels = [rgb_arr, depth_vis]
            if self.save_segmentation:
                assert seg_vis is not None
                panels.append(seg_vis)
            self._sbs_writer.write(np.concatenate(panels, axis=1))

        self.frames_written += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        errors: list[Exception] = []
        for writer in (
            self._rgb_writer,
            self._depth_mkv_writer,
            self._depth_npz_writer,
            self._depth_png_writer,
            self._depth_vis_writer,
            self._seg_mkv_writer,
            self._seg_npz_writer,
            self._seg_png_writer,
            self._seg_vis_writer,
            self._sbs_writer,
        ):
            if writer is not None:
                try:
                    writer.close()
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise errors[0]

    def __enter__(self) -> "RGBDEpisodeWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# --------------------------------------------------------------------- Readers
def _probe_video_size(path: Path) -> tuple[int, int]:
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None:
        raise RuntimeError(
            f"`ffprobe` is required to auto-detect video dimensions for {path}. "
            "Pass explicit `width` and `height`."
        )
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "csv=s=x:p=0",
        str(path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    parts = res.stdout.strip().splitlines()[0].split("x")
    return int(parts[0]), int(parts[1])


def _load_gray16_mkv(
    path: str | Path,
    width: int | None = None,
    height: int | None = None,
) -> np.ndarray:
    """Decode a lossless 16-bit FFV1 (`gray16le`, `.mkv`) video into `(T, H, W)` uint16."""
    video_path = Path(path)
    if not video_path.is_file():
        raise FileNotFoundError(f"16-bit video not found: {video_path}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("Decoding 16-bit .mkv videos requires `ffmpeg`.")

    if width is None or height is None:
        width, height = _probe_video_size(video_path)

    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(video_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray16le",
        "-",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True)
    raw = np.frombuffer(res.stdout, dtype="<u2")
    frame_elems = int(height) * int(width)
    if frame_elems == 0 or raw.size % frame_elems != 0:
        raise RuntimeError(
            f"Unexpected raw 16-bit length {raw.size} pixels for {video_path} ({width}x{height})"
        )
    n_frames = raw.size // frame_elems
    return raw.reshape(n_frames, int(height), int(width)).astype(np.uint16, copy=True)


def _load_png16_dir(directory: str | Path) -> np.ndarray:
    png_dir = Path(directory)
    files = sorted(png_dir.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"No 16-bit PNG files found in {png_dir}")

    cv2 = _import_cv2()
    pil_image = _import_pil_image() if cv2 is None else None
    if cv2 is None and pil_image is None:
        raise RuntimeError("Loading 16-bit PNGs requires `opencv-python` or `Pillow`.")

    frames: list[np.ndarray] = []
    for f in files:
        if cv2 is not None:
            u16 = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        else:
            assert pil_image is not None
            with pil_image.open(f) as im:
                u16 = np.asarray(im)
        frames.append(np.asarray(u16, dtype=np.uint16))
    return np.stack(frames, axis=0)


def load_rgb_mp4(
    path: str | Path,
    width: int | None = None,
    height: int | None = None,
) -> np.ndarray:
    """Load an RGB video file into a numpy array of shape `(T, H, W, 3)` uint8."""
    video_path = Path(path)
    if not video_path.is_file():
        raise FileNotFoundError(f"RGB video not found: {video_path}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        if width is None or height is None:
            width, height = _probe_video_size(video_path)
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(video_path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        res = subprocess.run(cmd, check=True, capture_output=True)
        raw = np.frombuffer(res.stdout, dtype=np.uint8)
        frame_elems = int(height) * int(width) * 3
        if frame_elems == 0 or raw.size % frame_elems != 0:
            raise RuntimeError(
                f"Unexpected raw RGB byte length {raw.size} for {video_path} ({width}x{height})"
            )
        n_frames = raw.size // frame_elems
        return raw.reshape(n_frames, int(height), int(width), 3).copy()

    cv2 = _import_cv2()
    if cv2 is None:
        raise RuntimeError("Loading RGB video requires `ffmpeg` or `opencv-python`.")
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(bgr[:, :, ::-1].copy())
    finally:
        cap.release()
    if not frames:
        h = 0 if height is None else int(height)
        w = 0 if width is None else int(width)
        return np.zeros((0, h, w, 3), dtype=np.uint8)
    return np.stack(frames, axis=0)


def load_depth_mkv(
    path: str | Path,
    depth_scale: float = 0.001,
    width: int | None = None,
    height: int | None = None,
) -> np.ndarray:
    """Decode a lossless 16-bit depth video (`depth.mkv`) into `(T, H, W)` float32 meters."""
    u16 = _load_gray16_mkv(path, width=width, height=height)
    return uint16_to_depth_meters(u16, depth_scale=depth_scale)


def load_seg_mkv(
    path: str | Path,
    width: int | None = None,
    height: int | None = None,
) -> np.ndarray:
    """Decode a lossless 16-bit segmentation video (`seg.mkv`) into `(T, H, W)` uint16 labels."""
    return _load_gray16_mkv(path, width=width, height=height)


def load_depth_png_dir(directory: str | Path, depth_scale: float = 0.001) -> np.ndarray:
    """Load a directory of 16-bit depth PNG frames into `(T, H, W)` float32 meters."""
    u16 = _load_png16_dir(directory)
    return uint16_to_depth_meters(u16, depth_scale=depth_scale)


def load_seg_png_dir(directory: str | Path) -> np.ndarray:
    """Load a directory of 16-bit segmentation PNG frames into `(T, H, W)` uint16 labels."""
    return _load_png16_dir(directory)


def load_episode(episode_dir: str | Path) -> dict[str, Any]:
    """Load an episode directory containing RGB video, metric depth, optional seg mask, and telemetry."""
    ep_dir = Path(episode_dir)
    meta_path = ep_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Episode metadata not found: {meta_path}")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    cam = metadata["camera"]
    w, h = int(cam["width"]), int(cam["height"])
    files = metadata.get("files", {})
    depth_scale = float(metadata.get("depth", {}).get("scale_m_per_unit", 0.001))

    rgb = load_rgb_mp4(ep_dir / files["rgb"], width=w, height=h)

    if "depth_mkv" in files and (ep_dir / files["depth_mkv"]).is_file():
        depth_m = load_depth_mkv(ep_dir / files["depth_mkv"], depth_scale=depth_scale, width=w, height=h)
    elif "depth_npz" in files and (ep_dir / files["depth_npz"]).is_file():
        with np.load(ep_dir / files["depth_npz"]) as z:
            depth_m = z["depth_m"].astype(np.float32, copy=False)
    elif "depth_png_dir" in files and (ep_dir / files["depth_png_dir"]).is_dir():
        depth_m = load_depth_png_dir(ep_dir / files["depth_png_dir"], depth_scale=depth_scale)
    else:
        raise FileNotFoundError(f"No metric depth artifact found in {ep_dir}")

    seg: np.ndarray | None = None
    if "seg_mkv" in files and (ep_dir / files["seg_mkv"]).is_file():
        seg = load_seg_mkv(ep_dir / files["seg_mkv"], width=w, height=h)
    elif "seg_npz" in files and (ep_dir / files["seg_npz"]).is_file():
        with np.load(ep_dir / files["seg_npz"]) as z:
            seg = z["seg"].astype(np.uint16, copy=False)
    elif "seg_png_dir" in files and (ep_dir / files["seg_png_dir"]).is_dir():
        seg = load_seg_png_dir(ep_dir / files["seg_png_dir"])

    telemetry: dict[str, np.ndarray] = {}
    if "telemetry" in files and (ep_dir / files["telemetry"]).is_file():
        with np.load(ep_dir / files["telemetry"]) as z:
            telemetry = {k: z[k] for k in z.files}

    return {
        "metadata": metadata,
        "rgb": rgb,
        "depth_m": depth_m,
        "seg": seg,
        "telemetry": telemetry,
    }
