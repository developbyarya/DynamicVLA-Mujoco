"""Lightweight rollout video exporter for Plan B validation & inspection.

Composes a clean 2x2 multi-view dashboard (global_rgb, polar_rgb, wrist_rgb, polar_pol)
with a compact HUD banner (run_id, mesh, material, step, lift_cm, outcome) and writes a
standard browser-compatible H.264 `.mp4` via `ffmpeg` (or PyAV fallback).

Designed to export ONLY a small stratified subset of validation rollouts (e.g., 4-6
videos: both meshes x materials / success + failure), never all 300 evaluation rollouts.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def _ensure_rgb_u8(img: np.ndarray | None, h: int, w: int) -> np.ndarray:
    if img is None:
        return np.zeros((h, w, 3), dtype=np.uint8)
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        scale = 255.0 if float(arr.max()) <= 1.05 else 1.0
        arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
    if arr.shape[0] != h or arr.shape[1] != w:
        from PIL import Image

        arr = np.asarray(Image.fromarray(arr).resize((w, h), Image.BILINEAR), dtype=np.uint8)
    return np.ascontiguousarray(arr)


def compose_rollout_frame(
    *,
    global_rgb: np.ndarray | None,
    polar_rgb: np.ndarray | None = None,
    wrist_rgb: np.ndarray | None = None,
    polar_pol: np.ndarray | None = None,
    header_text: str = "",
    panel_h: int = 240,
    panel_w: int = 320,
) -> np.ndarray:
    """Compose a 2x2 (or 1x2 when only global+polar) RGB uint8 frame with HUD banner."""
    from PIL import Image, ImageDraw

    panels = [
        ("global_rgb", global_rgb),
        ("polar_rgb", polar_rgb),
        ("wrist_rgb", wrist_rgb),
        ("polar_pol", polar_pol),
    ]
    has_bottom = (wrist_rgb is not None) or (polar_pol is not None)
    bar_h = 26

    if has_bottom:
        canvas = np.zeros((bar_h + 2 * panel_h, 2 * panel_w, 3), dtype=np.uint8)
        slots = [
            (bar_h, 0, "global_rgb", global_rgb),
            (bar_h, panel_w, "polar_rgb", polar_rgb),
            (bar_h + panel_h, 0, "wrist_rgb", wrist_rgb),
            (bar_h + panel_h, panel_w, "polar_pol", polar_pol),
        ]
    else:
        canvas = np.zeros((bar_h + panel_h, 2 * panel_w, 3), dtype=np.uint8)
        slots = [
            (bar_h, 0, "global_rgb", global_rgb),
            (bar_h, panel_w, "polar_rgb", polar_rgb),
        ]

    for y0, x0, _lbl, img in slots:
        canvas[y0 : y0 + panel_h, x0 : x0 + panel_w] = _ensure_rgb_u8(img, panel_h, panel_w)

    pil_img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil_img)
    draw.rectangle([(0, 0), (pil_img.width, bar_h)], fill=(20, 24, 30))
    if header_text:
        draw.text((8, 7), header_text[:110], fill=(240, 244, 248))
    for y0, x0, lbl, _img in slots:
        draw.rectangle([(x0 + 4, y0 + 4), (x0 + 92, y0 + 20)], fill=(0, 0, 0))
        draw.text((x0 + 8, y0 + 6), lbl, fill=(255, 255, 255))

    return np.asarray(pil_img, dtype=np.uint8)


def write_mp4_frames(
    frames: list[np.ndarray],
    out_mp4: Path,
    *,
    fps: int = 20,
    crf: int = 20,
) -> Path:
    """Encode RGB uint8 frames to a browser-playable H.264 yuv420p `.mp4`."""
    if not frames:
        raise ValueError("Cannot write MP4 from empty frame list.")
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    # Ensure even dimensions for yuv420p
    h_even = h - (h % 2)
    w_even = w - (w % 2)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{w_even}x{h_even}",
            "-r", str(int(fps)),
            "-i", "-",
            "-an",
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", str(int(crf)),
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for fr in frames:
            arr = np.ascontiguousarray(fr[:h_even, :w_even, :3], dtype=np.uint8)
            proc.stdin.write(arr.tobytes())
        proc.stdin.close()
        err = proc.stderr.read() if proc.stderr is not None else b""
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed (rc={proc.returncode}): {err.decode(errors='ignore')[-400:]}")
        return out_mp4

    # Fallback via PyAV if ffmpeg CLI is absent
    import av

    container = av.open(str(out_mp4), mode="w")
    try:
        stream = container.add_stream("libx264", rate=int(fps))
        stream.width = w_even
        stream.height = h_even
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(int(crf))}
        for fr in frames:
            vframe = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(fr[:h_even, :w_even, :3], dtype=np.uint8),
                format="rgb24",
            )
            for pkt in stream.encode(vframe):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    finally:
        container.close()
    return out_mp4


def select_video_sample_keys(
    eval_data: dict[str, Any],
    *,
    materials: tuple[str, ...] = ("matte", "metal", "glass"),
    max_videos: int = 6,
) -> set[tuple[str, int, str]]:
    """Deterministically select a small stratified subset of `(mesh, pose_id, material)` rollouts to record.

    Spreads the budget evenly across meshes and materials (never recording all rollouts).
    """
    if max_videos <= 0:
        return set()
    meshes = list(eval_data.get("meshes", {}).keys())
    if not meshes:
        return set()

    selected: set[tuple[str, int, str]] = set()
    pose_idx = 0
    while len(selected) < max_videos:
        added_any = False
        for mat in materials:
            for m_name in meshes:
                poses = eval_data["meshes"][m_name]["poses"]
                if pose_idx < len(poses):
                    pose_id = int(poses[pose_idx].get("pose_seed", pose_idx))
                    key = (m_name, pose_id, mat)
                    if key not in selected:
                        selected.add(key)
                        added_any = True
                        if len(selected) >= max_videos:
                            return selected
        if not added_any:
            break
        pose_idx += 1
    return selected
