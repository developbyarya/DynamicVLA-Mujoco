#!/usr/bin/env python3
"""Verifikasi lingkungan Python, GPU CUDA, LeRobot v3, Mitsuba, dan render MuJoCo EGL.

Dipanggil otomatis oleh `scripts/setup_remote_gpu.sh` dan dapat dijalankan mandiri:
    source .env.gpu
    python scripts/verify_env_and_render.py --write-report

Keluar dengan exit code 0 jika semua pemeriksaan wajib Tahap T1 lolos
(Mitsuba bersifat opsional sesuai rencana: ditunda jika belum terpasang).
"""

from __future__ import annotations

import argparse
import inspect
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _run_cmd(cmd: list[str]) -> str:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        return (res.stdout or res.stderr).strip()
    except Exception as exc:
        return f"error: {exc}"


def check_imports() -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}

    # 1. MuJoCo
    try:
        import mujoco
        results["mujoco"] = {"ok": True, "detail": f"mujoco {mujoco.__version__}"}
    except Exception as exc:
        results["mujoco"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}

    # 2. PyTorch & CUDA
    try:
        import torch
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            dev_name = torch.cuda.get_device_name(0)
            mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            # Uji operasi tensor singkat di GPU
            x = torch.randn((256, 256), device="cuda")
            _ = (x @ x.T).sum().item()
            detail = f"torch {torch.__version__} | CUDA {torch.version.cuda} | GPU[0]: {dev_name} ({mem_gb:.1f} GB)"
        else:
            detail = f"torch {torch.__version__} | CUDA tidak aktif (CPU-only)"
        results["torch"] = {"ok": True, "cuda": cuda_ok, "detail": detail}
    except Exception as exc:
        results["torch"] = {"ok": False, "cuda": False, "detail": f"{type(exc).__name__}: {exc}"}

    # 3. LeRobot & inspeksi API LeRobotDataset
    lerobot_cls = None
    lerobot_ver = "?"
    lerobot_path = ""
    try:
        import lerobot
        lerobot_ver = getattr(lerobot, "__version__", "unknown")
        for mod_name in ("lerobot.datasets", "lerobot.datasets.lerobot_dataset"):
            try:
                mod = __import__(mod_name, fromlist=["LeRobotDataset"])
                if hasattr(mod, "LeRobotDataset"):
                    lerobot_cls = getattr(mod, "LeRobotDataset")
                    lerobot_path = f"{mod_name}.LeRobotDataset"
                    break
            except Exception:
                continue
        if lerobot_cls is None:
            raise ImportError("LeRobotDataset tidak ditemukan di lerobot.datasets maupun lerobot.datasets.lerobot_dataset")
        create_sig = str(inspect.signature(lerobot_cls.create)) if hasattr(lerobot_cls, "create") else "N/A"
        add_sig = str(inspect.signature(lerobot_cls.add_frame)) if hasattr(lerobot_cls, "add_frame") else "N/A"
        results["lerobot"] = {
            "ok": True,
            "detail": f"lerobot {lerobot_ver} ({lerobot_path})",
            "create_sig": create_sig,
            "add_frame_sig": add_sig,
        }
    except Exception as exc:
        results["lerobot"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}

    # 4. Geometri (trimesh, numpy, scipy, coacd, fast_simplification)
    try:
        import coacd
        import fast_simplification
        import numpy as np
        import scipy
        import trimesh

        results["geometry"] = {
            "ok": True,
            "detail": (
                f"numpy {np.__version__}, scipy {scipy.__version__}, "
                f"trimesh {trimesh.__version__}, coacd ok, fast_simplification ok"
            ),
        }
    except Exception as exc:
        results["geometry"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}

    # 5. Vision & Config (yaml, cv2, PIL)
    try:
        import cv2
        import PIL
        import yaml

        results["vision_io"] = {
            "ok": True,
            "detail": f"PyYAML {yaml.__version__}, OpenCV {cv2.__version__}, Pillow {PIL.__version__}",
        }
    except Exception as exc:
        results["vision_io"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}

    # 6. Mitsuba (opsional untuk T5)
    try:
        import mitsuba as mi

        variants = list(mi.variants())
        pol_variants = [v for v in variants if "polarized" in v]
        results["mitsuba"] = {
            "ok": True,
            "optional": True,
            "detail": f"mitsuba {mi.__version__} | polarized variants: {pol_variants or 'NONE'} (total {len(variants)})",
            "variants": variants,
        }
    except Exception as exc:
        results["mitsuba"] = {
            "ok": False,
            "optional": True,
            "detail": f"Belum terpasang ({type(exc).__name__}: {exc}) — T5 ditunda sesuai rencana",
        }

    return results


def check_ffmpeg() -> dict[str, Any]:
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin:
        return {"ok": False, "detail": "ffmpeg tidak ditemukan di PATH"}
    enc_out = _run_cmd([ffmpeg_bin, "-hide_banner", "-encoders"])
    wanted = ["libsvtav1", "libx264", "libx265", "ffv1"]
    found = [e for e in wanted if e in enc_out]
    missing = [e for e in wanted if e not in enc_out]
    return {
        "ok": True,
        "ffmpeg": ffmpeg_bin,
        "ffprobe": ffprobe_bin or "tidak ditemukan",
        "encoders_found": found,
        "encoders_missing": missing,
        "detail": f"{ffmpeg_bin} | encoders tersedia: {', '.join(found)}"
        + (f" | kurang: {', '.join(missing)}" if missing else ""),
    }


def check_mujoco_render(n_bench_frames: int = 50, save_preview: Path | None = None) -> dict[str, Any]:
    """Uji render RGB + depth + segmentasi offscreen menggunakan sim.ConveyorEnv."""
    try:
        import mujoco
        import numpy as np
        import sim

        gl_backend = os.environ.get("MUJOCO_GL", "<default>")
        env = sim.ConveyorEnv(n_pool=1, place_box=False, belt_speed=0.0, belt_gain=0.0)
        try:
            env.reset()
            w, h = 320, 240

            # 1. Render RGB + depth lewat API sim.py
            rgb, depth = env.render_rgbd("wrist_cam", width=w, height=h)
            assert rgb.shape == (h, w, 3) and rgb.dtype == np.uint8
            assert depth.shape == (h, w) and depth.dtype == np.float32
            assert float(rgb.std()) > 1.0, "Frame RGB tampak kosong/datar (std <= 1.0)"
            assert np.isfinite(depth).all() and float(depth.max()) > float(depth.min())

            # 2. Uji segmentasi offscreen MuJoCo (diperlukan untuk proxy polarisasi T4)
            renderer = mujoco.Renderer(env.model, height=h, width=w)
            try:
                renderer.enable_segmentation_rendering()
                renderer.update_scene(env.data, camera="wrist_cam", scene_option=env._render_opt)
                seg = renderer.render()
                assert seg.shape == (h, w, 2)
                n_unique_geoms = int(len(np.unique(seg[:, :, 0])))
            finally:
                renderer.close()

            # 3. Benchmark kecepatan render RGB+Depth (untuk estimasi durasi produksi T9)
            t0 = time.perf_counter()
            for _ in range(n_bench_frames):
                _rgb, _d = env.render_rgbd("wrist_cam", width=w, height=h)
            elapsed = max(time.perf_counter() - t0, 1e-6)
            fps = n_bench_frames / elapsed

            # 4. Simpan gambar bukti smoke check (RGB | Depth | Seg)
            if save_preview is not None:
                from PIL import Image

                d_clip = np.clip(depth, 0.05, 1.5)
                d_norm = ((d_clip - d_clip.min()) / max(float(d_clip.max() - d_clip.min()), 1e-6) * 255).astype(np.uint8)
                d_vis = np.stack([d_norm, d_norm, d_norm], axis=-1)

                geom_ids = seg[:, :, 0].astype(np.int32)
                seg_vis = np.stack(
                    [
                        ((geom_ids * 53) % 255).astype(np.uint8),
                        ((geom_ids * 97) % 255).astype(np.uint8),
                        ((geom_ids * 193) % 255).astype(np.uint8),
                    ],
                    axis=-1,
                )
                seg_vis[geom_ids < 0] = 0

                panel = np.concatenate([rgb, d_vis, seg_vis], axis=1)
                save_preview.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(panel).save(save_preview)

            return {
                "ok": True,
                "backend": gl_backend,
                "fps": fps,
                "rgb_shape": list(rgb.shape),
                "depth_range_m": [float(depth.min()), float(depth.max())],
                "unique_seg_geoms": n_unique_geoms,
                "preview_path": str(save_preview) if save_preview else None,
                "detail": (
                    f"MUJOCO_GL={gl_backend} | RGB {tuple(rgb.shape)} uint8 | "
                    f"Depth [{depth.min():.3f}, {depth.max():.3f}] m | "
                    f"Seg geoms={n_unique_geoms} | {fps:.1f} FPS ({n_bench_frames} frames)"
                ),
            }
        finally:
            env.close()
    except Exception as exc:
        return {
            "ok": False,
            "backend": os.environ.get("MUJOCO_GL", "<default>"),
            "detail": f"{type(exc).__name__}: {exc}",
        }


def write_environment_report(
    imports: dict[str, dict[str, Any]],
    ffmpeg_info: dict[str, Any],
    render_info: dict[str, Any],
    all_mandatory_ok: bool,
) -> None:
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Simpan pip freeze
    freeze_out = _run_cmd([sys.executable, "-m", "pip", "freeze"])
    (reports_dir / "pip_freeze.txt").write_text(freeze_out + "\n", encoding="utf-8")

    git_commit = _run_cmd(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"])
    gpu_csv = _run_cmd(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"]
    )
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    status_label = "**LULUS**" if all_mandatory_ok else "**GAGAL / TERBLOKIR**"
    rows = [
        ("`mujoco`", imports["mujoco"]["ok"], imports["mujoco"]["detail"]),
        ("Render offscreen `sim.ConveyorEnv`", render_info["ok"], render_info["detail"]),
        ("`torch` (CUDA)", imports["torch"]["ok"], imports["torch"]["detail"]),
        ("`lerobot` (`LeRobotDataset`)", imports["lerobot"]["ok"], imports["lerobot"]["detail"]),
        ("Geometri (`trimesh`, `coacd`, `fast-simplification`, `numpy`, `scipy`)", imports["geometry"]["ok"], imports["geometry"]["detail"]),
        ("Vision & IO (`PyYAML`, `cv2`, `PIL`)", imports["vision_io"]["ok"], imports["vision_io"]["detail"]),
        ("FFmpeg / FFprobe", ffmpeg_info["ok"], ffmpeg_info["detail"]),
        ("`mitsuba` (opsional, T5)", imports["mitsuba"]["ok"], imports["mitsuba"]["detail"]),
    ]

    lines = [
        "# Pemeriksaan Lingkungan (Tahap T1)",
        "",
        f"Waktu: {now_str}  ",
        f"Commit Git: `{git_commit}`  ",
        "Daftar paket lengkap: [`reports/pip_freeze.txt`](pip_freeze.txt)",
        "",
        f"## Status Tahap T1: {status_label}",
        "",
        "## Sistem & Hardware",
        f"- **Interpreter**: `{sys.executable}` (`Python {platform.python_version()}`)",
        f"- **OS**: `{platform.platform()}`",
        f"- **MUJOCO_GL**: `{os.environ.get('MUJOCO_GL', '<unset>')}` (EGL_DEVICE_ID=`{os.environ.get('EGL_DEVICE_ID', '<unset>')}`)",
        f"- **GPU (`nvidia-smi`)**: `{gpu_csv}`",
        "",
        "## Hasil Pemeriksaan Asap",
        "",
        "| Pemeriksaan | Status | Keluaran / Keterangan |",
        "| --- | --- | --- |",
    ]
    for name, ok_flag, detail in rows:
        badge = "**LULUS**" if ok_flag else ("**DITUNDA**" if "opsional" in name else "**GAGAL**")
        lines.append(f"| {name} | {badge} | {detail} |")

    if imports["lerobot"].get("ok"):
        lines += [
            "",
            "## Inspeksi API `LeRobotDataset` (Referensi Tahap T7)",
            f"- `LeRobotDataset.create{imports['lerobot'].get('create_sig', '')}`",
            f"- `LeRobotDataset.add_frame{imports['lerobot'].get('add_frame_sig', '')}`",
        ]

    if render_info.get("ok") and render_info.get("preview_path"):
        rel_prev = Path(render_info["preview_path"]).name
        lines += [
            "",
            "## Bukti Render Offscreen",
            f"Panel `[RGB | Depth | Segmentasi]` tersimpan di [`reports/{rel_prev}`]({rel_prev}).",
        ]

    (reports_dir / "environment.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verifikasi environment & render offscreen GPU untuk pipeline polarimetrik.")
    ap.add_argument("--write-report", action="store_true", help="Tulis reports/environment.md dan reports/pip_freeze.txt")
    ap.add_argument("--bench-frames", type=int, default=50, help="Jumlah frame benchmark render RGB-D")
    ap.add_argument("--require-cuda", action="store_true", help="Gagal jika torch.cuda.is_available() == False")
    args = ap.parse_args()

    print(f"Python   : {sys.executable} ({platform.python_version()})")
    print(f"MUJOCO_GL: {os.environ.get('MUJOCO_GL', '<unset>')}")

    imports = check_imports()
    ffmpeg_info = check_ffmpeg()
    preview_path = (PROJECT_ROOT / "reports" / "gpu_render_smoke.png") if args.write_report else None
    render_info = check_mujoco_render(n_bench_frames=args.bench_frames, save_preview=preview_path)

    for key, info in imports.items():
        tag = "OK" if info["ok"] else ("SKIP" if info.get("optional") else "FAIL")
        print(f"[{tag:4s}] {key:10s}: {info['detail']}")
    print(f"[{'OK' if ffmpeg_info['ok'] else 'FAIL':4s}] {'ffmpeg':10s}: {ffmpeg_info['detail']}")
    print(f"[{'OK' if render_info['ok'] else 'FAIL':4s}] {'render':10s}: {render_info['detail']}")

    mandatory_ok = all(
        [
            imports["mujoco"]["ok"],
            imports["torch"]["ok"],
            imports["lerobot"]["ok"],
            imports["geometry"]["ok"],
            imports["vision_io"]["ok"],
            ffmpeg_info["ok"],
            render_info["ok"],
        ]
    )
    if args.require_cuda and not imports["torch"].get("cuda", False):
        print("[FAIL] --require-cuda aktif tetapi torch.cuda.is_available() == False")
        mandatory_ok = False

    if args.write_report:
        write_environment_report(imports, ffmpeg_info, render_info, mandatory_ok)
        print(f"Laporan ditulis ke: {PROJECT_ROOT / 'reports' / 'environment.md'}")

    return 0 if mandatory_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
