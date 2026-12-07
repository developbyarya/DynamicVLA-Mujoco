#!/usr/bin/env python3
"""Tahap T8: Uji round-trip kompresi video pada 50 frame kanal polarisasi (`polar_pol`).

Mengukur galat DoLP (MAE) dan galat sudut AoLP (periodik pi, hanya piksel DoLP > 0.05)
terhadap sidecar lossless serta membandingkannya dengan lantai derau sensor DoFP.
Menulis laporan `reports/compression_test.md`.

Pemakaian:
  # Dari sidecar hasil perekaman pilot:
  python tools/compression_test.py --sidecar-dir data/pol_sidecar --n-frames 50

  # Atau render 50 frame langsung dari PolSimEnv (misal uji lokal sebelum pilot):
  python tools/compression_test.py --from-sim scanned_objects_mini/models/Ecoforms_Cup_B4_SAN --n-frames 50
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pol_proxy import angular_error_pi, decode_pol_image, encode_pol_image

CODEC_PROFILES: list[dict[str, Any]] = [
    {"name": "libsvtav1_yuv420p_crf30_default", "vcodec": "libsvtav1", "pix_fmt": "yuv420p", "extra": ["-crf", "30"]},
    {"name": "libsvtav1_yuv420p_crf15", "vcodec": "libsvtav1", "pix_fmt": "yuv420p", "extra": ["-crf", "15"]},
    {"name": "libx264_yuv444p_crf18", "vcodec": "libx264", "pix_fmt": "yuv444p", "extra": ["-crf", "18", "-preset", "medium"]},
    {"name": "libx264_yuv444p_crf12", "vcodec": "libx264", "pix_fmt": "yuv444p", "extra": ["-crf", "12", "-preset", "medium"]},
    {"name": "libx264_yuv444p_crf6", "vcodec": "libx264", "pix_fmt": "yuv444p", "extra": ["-crf", "6", "-preset", "medium"]},
    {"name": "libx264_yuv444p_lossless", "vcodec": "libx264", "pix_fmt": "yuv444p", "extra": ["-crf", "0", "-preset", "medium"]},
    {"name": "libx264rgb_lossless", "vcodec": "libx264rgb", "pix_fmt": "rgb24", "extra": ["-crf", "0", "-preset", "medium"]},
    {"name": "libx265_yuv444p_crf10", "vcodec": "libx265", "pix_fmt": "yuv444p", "extra": ["-crf", "10"]},
]


def _encode_decode_roundtrip(frames_rgb: np.ndarray, profile: dict[str, Any], fps: int = 20) -> tuple[np.ndarray, int]:
    """Encode `(N, H, W, 3) uint8` ke MP4 lalu decode kembali ke RGB24; kembalikan `(decoded, file_bytes)`."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg tidak ditemukan di PATH.")
    n, h, w, c = frames_rgb.shape
    assert c == 3

    with tempfile.TemporaryDirectory() as tmp:
        mp4 = Path(tmp) / "test.mp4"
        enc_cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "-",
            "-c:v", profile["vcodec"],
            "-pix_fmt", profile["pix_fmt"],
            *profile["extra"],
            str(mp4),
        ]
        p_enc = subprocess.run(enc_cmd, input=np.ascontiguousarray(frames_rgb, dtype=np.uint8).tobytes(), capture_output=True)
        if p_enc.returncode != 0:
            raise RuntimeError(p_enc.stderr.decode("utf-8", errors="ignore").strip())

        file_bytes = mp4.stat().st_size

        dec_cmd = [
            ffmpeg, "-loglevel", "error",
            "-i", str(mp4),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        p_dec = subprocess.run(dec_cmd, capture_output=True)
        if p_dec.returncode != 0:
            raise RuntimeError(p_dec.stderr.decode("utf-8", errors="ignore").strip())

        raw_out = np.frombuffer(p_dec.stdout, dtype=np.uint8)
        expected = n * h * w * 3
        if raw_out.size != expected:
            raise RuntimeError(f"Decoded bytes {raw_out.size} != expected {expected}")
        return raw_out.reshape(n, h, w, 3), file_bytes


def _load_frames_from_sidecar(sidecar_dir: Path, n_frames: int) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Ambil `n_frames` tersebar merata lintas seluruh episode sidecar (mencakup matte, metal, glass & 2 mesh)."""
    files = sorted(sidecar_dir.glob("ep_*.npz"))
    if not files:
        raise FileNotFoundError(f"Tidak ada ep_*.npz di {sidecar_dir}")
    dolps, aolps = [], []
    # Ambil frame secara round-robin dari tiap episode (mencakup semua material & kedua mesh)
    n_files = len(files)
    if n_files >= n_frames:
        picked = [files[int(i)] for i in np.linspace(0, n_files - 1, n_frames, dtype=int)]
        for idx, f in enumerate(picked):
            with np.load(f) as z:
                t_len = len(z["DoLP"])
                fi = (idx * 7) % t_len
                dolps.append(z["DoLP"][fi])
                aolps.append(z["AoLP"][fi])
    else:
        per_file = max(1, int(np.ceil(n_frames / n_files)))
        for f in files:
            with np.load(f) as z:
                t_len = len(z["DoLP"])
                for fi in np.linspace(0, t_len - 1, min(per_file, t_len), dtype=int):
                    dolps.append(z["DoLP"][int(fi)])
                    aolps.append(z["AoLP"][int(fi)])
                    if len(dolps) >= n_frames:
                        break
            if len(dolps) >= n_frames:
                break
    return np.stack(dolps[:n_frames], axis=0), np.stack(aolps[:n_frames], axis=0), {}


def _render_frames_from_sim(mesh_dir: Path, n_frames: int) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    from pol_env import PolSimEnv

    env = PolSimEnv(mesh_dir=mesh_dir, material="glass")
    dolps, aolps = [], []
    dofp_dolp_errs, dofp_aolp_errs = [], []
    mats = ["matte", "metal", "glass"]
    try:
        for i in range(n_frames):
            mat = mats[i % 3]
            env.reset_seed(500 + i, material=mat, settle=False)
            obs = env.get_pol_observation(sensor_seed=900 + i, include_polar=True)
            p = obs["cameras"]["polar"]
            dolps.append(p["DoLP"])
            aolps.append(p["AoLP"])
            valid = p["DoLP_clean"] > 0.05
            if np.any(valid):
                dofp_dolp_errs.append(float(np.mean(np.abs(p["DoLP"][valid] - p["DoLP_clean"][valid]))))
                dofp_aolp_errs.append(float(np.degrees(np.mean(angular_error_pi(p["AoLP"][valid], p["AoLP_clean"][valid])))))
    finally:
        env.close()

    sensor_floor = {
        "dofp_dolp_mae": float(np.mean(dofp_dolp_errs)) if dofp_dolp_errs else 0.01,
        "dofp_aolp_mae_deg": float(np.mean(dofp_aolp_errs)) if dofp_aolp_errs else 2.0,
    }
    return np.stack(dolps, axis=0), np.stack(aolps, axis=0), sensor_floor


def run_compression_test(
    dolp_gt: np.ndarray,
    aolp_gt: np.ndarray,
    *,
    sensor_floor: dict[str, float] | None = None,
    report_path: Path = PROJECT_ROOT / "reports" / "compression_test.md",
) -> list[dict[str, Any]]:
    pol_frames = np.stack([encode_pol_image(d, a) for d, a in zip(dolp_gt, aolp_gt)], axis=0)
    valid_mask = dolp_gt > 0.05

    # Lantai kuantisasi 8-bit saja (sebelum kompresi video)
    q_dolp, q_aolp = decode_pol_image(pol_frames)
    q_dolp_mae = float(np.mean(np.abs(q_dolp - dolp_gt)))
    q_aolp_deg = float(np.degrees(np.mean(angular_error_pi(q_aolp[valid_mask], aolp_gt[valid_mask])))) if np.any(valid_mask) else 0.0

    # Ambang derau sensor DoFP
    floor_dolp = float((sensor_floor or {}).get("dofp_dolp_mae", 0.015))
    floor_aolp = float((sensor_floor or {}).get("dofp_aolp_mae_deg", 2.0))

    results: list[dict[str, Any]] = []
    for prof in CODEC_PROFILES:
        try:
            dec_frames, fbytes = _encode_decode_roundtrip(pol_frames, prof)
            dec_dolp, dec_aolp = decode_pol_image(dec_frames)
            dolp_mae = float(np.mean(np.abs(dec_dolp - dolp_gt)))
            aolp_deg = (
                float(np.degrees(np.mean(angular_error_pi(dec_aolp[valid_mask], aolp_gt[valid_mask]))))
                if np.any(valid_mask)
                else 0.0
            )
            passes = (dolp_mae < floor_dolp) and (aolp_deg < floor_aolp)
            results.append(
                {
                    "name": prof["name"],
                    "vcodec": prof["vcodec"],
                    "pix_fmt": prof["pix_fmt"],
                    "kb_per_frame": fbytes / 1024.0 / len(pol_frames),
                    "dolp_mae": dolp_mae,
                    "aolp_mae_deg": aolp_deg,
                    "passes_sensor_floor": passes,
                    "status": "OK",
                }
            )
        except Exception as exc:
            results.append(
                {
                    "name": prof["name"],
                    "vcodec": prof["vcodec"],
                    "pix_fmt": prof["pix_fmt"],
                    "kb_per_frame": float("nan"),
                    "dolp_mae": float("nan"),
                    "aolp_mae_deg": float("nan"),
                    "passes_sensor_floor": False,
                    "status": f"ERROR: {exc}",
                }
            )

    passing = [r for r in results if r["passes_sensor_floor"]]
    chosen = min(passing, key=lambda r: r["kb_per_frame"]) if passing else None

    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Uji Kompresi Video Polarisasi (Tahap T8)",
        "",
        f"- Jumlah frame diuji: **{len(pol_frames)}** ({pol_frames.shape[1]}×{pol_frames.shape[2]})",
        f"- Lantai kuantisasi 8-bit (tanpa kompresi video): DoLP MAE = `{q_dolp_mae:.5f}`, AoLP MAE (DoLP>0.05) = `{q_aolp_deg:.3f}°`",
        f"- Ambang derau sensor DoFP: DoLP MAE < `{floor_dolp:.5f}`, AoLP MAE < `{floor_aolp:.3f}°`",
        f"- **Pengaturan terpilih**: `{chosen['name']}` ({chosen['kb_per_frame']:.2f} KB/frame)" if chosen else "- **Pengaturan terpilih**: TIDAK ADA yang lolos — latih langsung dari sidecar lossless (`data/pol_sidecar/`).",
        "",
        "| Profil | Codec | pix_fmt | KB/frame | MAE DoLP | Galat AoLP (DoLP>0.05) | Lolos (< derau DoFP) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        if r["status"] != "OK":
            lines.append(f"| `{r['name']}` | `{r['vcodec']}` | `{r['pix_fmt']}` | - | - | - | {r['status']} |")
        else:
            lines.append(
                f"| `{r['name']}` | `{r['vcodec']}` | `{r['pix_fmt']}` | {r['kb_per_frame']:.2f} | "
                f"{r['dolp_mae']:.5f} | {r['aolp_mae_deg']:.3f}° | {'**YA**' if r['passes_sensor_floor'] else 'Tidak'} |"
            )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[compression] Laporan ditulis ke {report_path}")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Uji kompresi round-trip kanal polar_pol (Tahap T8).")
    ap.add_argument("--sidecar-dir", type=Path, default=None, help="Direktori data/pol_sidecar")
    ap.add_argument("--from-sim", type=Path, default=None, help="Render frame uji langsung dari mesh di PolSimEnv")
    ap.add_argument("--n-frames", type=int, default=50)
    ap.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "compression_test.md")
    args = ap.parse_args(argv)

    if args.sidecar_dir is not None:
        dolp, aolp, floor = _load_frames_from_sidecar(args.sidecar_dir, args.n_frames)
    elif args.from_sim is not None:
        dolp, aolp, floor = _render_frames_from_sim(args.from_sim, args.n_frames)
    else:
        raise ValueError("Berikan --sidecar-dir atau --from-sim.")

    run_compression_test(dolp, aolp, sensor_floor=floor, report_path=args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
