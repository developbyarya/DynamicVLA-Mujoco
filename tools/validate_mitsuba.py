#!/usr/bin/env python3
"""Tahap T5: Validasi proxy polarisasi Fresnel (`pol_proxy.py`) terhadap Mitsuba 3 pada 20 frame.

Mengekspor mesh, pose objek, kamera `polar_cam`, dan pencahayaan HDRI (atau envmap seragam
bila HDRI belum tersedia) ke scene Mitsuba 3 dengan integrator `stokes` membungkus `path`
pada varian `*_spectral_polarized`. Membandingkan MAE DoLP dan galat sudut AoLP (periodik pi,
pada piksel objek dengan DoLP > 0.05) per material, lalu menulis `reports/proxy_vs_mitsuba.md`.

Pemakaian (di remote GPU server dengan Mitsuba 3 terpasang):
  python tools/validate_mitsuba.py --mesh-dir assets/transcg_mini/bottle --n-frames 20 --hdri assets/hdri/studio.exr
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pol_env import MAT_GLASS, MAT_MATTE, MAT_METAL, PolSimEnv
from pol_proxy import angular_error_pi


def _select_polarized_variant(mi: Any) -> str:
    variants = list(mi.variants())
    for pref in (
        "cuda_ad_spectral_polarized",
        "cuda_spectral_polarized",
        "llvm_ad_spectral_polarized",
        "llvm_spectral_polarized",
        "scalar_spectral_polarized",
    ):
        if pref in variants:
            return pref
    raise RuntimeError(f"Tidak ada varian *_spectral_polarized pada Mitsuba terpasang: {variants}")


def _build_mitsuba_bsdf(material: str) -> dict[str, Any]:
    if material == "matte":
        return {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.76, 0.68, 0.58]}}
    if material == "metal":
        return {"type": "roughconductor", "material": "Al", "alpha": 0.08}
    if material == "glass":
        return {"type": "dielectric", "int_ior": 1.5, "ext_ior": 1.0}
    raise ValueError(f"Material tidak dikenal: {material!r}")


def _render_mitsuba_stokes(
    mi: Any,
    mesh_obj_path: Path,
    obj_pos: np.ndarray,
    obj_quat_wxyz: np.ndarray,
    cam_pos: np.ndarray,
    cam_xmat: np.ndarray,
    fovy_deg: float,
    width: int,
    height: int,
    material: str,
    hdri_path: Path | None,
    spp: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render scene di Mitsuba 3 dan ekstrak `(S0, DoLP, AoLP)` di frame kamera."""
    R_obj = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(R_obj, obj_quat_wxyz)
    T_obj = np.eye(4, dtype=np.float64)
    T_obj[:3, :3] = R_obj.reshape(3, 3)
    T_obj[:3, 3] = obj_pos

    # Konversi kamera MuJoCo (-Z forward, +Y up) ke Mitsuba look_at (origin, target, up)
    R_cam = cam_xmat.reshape(3, 3)
    cam_forward = -R_cam[:, 2]
    cam_up = R_cam[:, 1]
    cam_target = cam_pos + cam_forward

    # Mitsuba memakai horizontal FOV jika fov_axis="x"; gunakan fov_axis="y" agar tepat sama dengan MuJoCo fovy
    emitter: dict[str, Any]
    if hdri_path is not None and hdri_path.is_file():
        emitter = {"type": "envmap", "filename": str(hdri_path)}
    else:
        emitter = {"type": "constant", "radiance": {"type": "rgb", "value": [0.9, 0.9, 0.9]}}

    scene_dict: dict[str, Any] = {
        "type": "scene",
        "integrator": {
            "type": "stokes",
            "nested": {"type": "path", "max_depth": 6},
        },
        "sensor": {
            "type": "perspective",
            "fov": float(fovy_deg),
            "fov_axis": "y",
            "to_world": mi.ScalarTransform4f.look_at(
                origin=cam_pos.tolist(),
                target=cam_target.tolist(),
                up=cam_up.tolist(),
            ),
            "sampler": {"type": "independent", "sample_count": int(spp)},
            "film": {
                "type": "hdrfilm",
                "width": int(width),
                "height": int(height),
                "pixel_format": "rgb",
                "rfilter": {"type": "box"},
            },
        },
        "env": emitter,
        "table": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f.scale([1.0, 1.0, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.68, 0.65, 0.60]}},
        },
        "target_object": {
            "type": "obj",
            "filename": str(mesh_obj_path),
            "to_world": mi.ScalarTransform4f(T_obj.tolist()),
            "bsdf": _build_mitsuba_bsdf(material),
        },
    }

    scene = mi.load_dict(scene_dict)
    _ = mi.render(scene)
    bitmap = scene.sensors()[0].film().bitmap()
    channels = dict(bitmap.split())

    def _to_lum(bm) -> np.ndarray:
        arr = np.asarray(bm, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[-1] >= 3:
            return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        return arr.squeeze()

    s0 = _to_lum(channels["S0"])
    s1 = _to_lum(channels["S1"])
    s2 = _to_lum(channels["S2"])
    dolp = np.clip(np.sqrt(s1**2 + s2**2) / np.maximum(s0, 1e-6), 0.0, 1.0)
    # Konversi frame Stokes Mitsuba (+Y ke atas) ke frame citra pol_proxy (+v ke bawah): S2 -> -S2
    aolp = 0.5 * np.arctan2(-s2, s1) % np.pi
    return s0, dolp, aolp


def run_validation(
    mesh_dirs: list[Path],
    *,
    n_frames: int = 24,
    hdri_path: Path | None = None,
    spp: int = 128,
    report_path: Path = PROJECT_ROOT / "reports" / "proxy_vs_mitsuba.md",
) -> dict[str, Any]:
    try:
        import mitsuba as mi
    except ImportError as exc:
        raise RuntimeError(
            "Mitsuba 3 belum terpasang. Tahap T5 ditunda sesuai rencana (pasang di remote GPU via setup_remote_gpu.sh)."
        ) from exc

    variant = _select_polarized_variant(mi)
    mi.set_variant(variant)
    print(f"[mitsuba] Menggunakan varian: {variant}")

    mats = ["matte", "metal", "glass"]
    mat_id_map = {"matte": MAT_MATTE, "metal": MAT_METAL, "glass": MAT_GLASS}
    per_mat_dolp: dict[str, list[float]] = {m: [] for m in mats}
    per_mat_aolp: dict[str, list[float]] = {m: [] for m in mats}
    per_mat_proxy_mean: dict[str, list[float]] = {m: [] for m in mats}
    per_mat_mi_mean: dict[str, list[float]] = {m: [] for m in mats}
    vis_rows: dict[str, np.ndarray] = {}

    frames_per_mesh = max(3, int(np.ceil(n_frames / len(mesh_dirs))))
    total_done = 0

    for m_idx, mesh_dir in enumerate(mesh_dirs):
        env = PolSimEnv(mesh_dir=mesh_dir, material="matte")
        polar_cam_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, env.pol_cam_names["polar"])
        fovy = float(env.model.cam_fovy[polar_cam_id])
        mesh_obj = (mesh_dir / "model.obj").resolve()

        try:
            for local_i in range(frames_per_mesh):
                if total_done >= n_frames:
                    break
                mat = mats[total_done % len(mats)]
                seed = 7000 + m_idx * 100 + local_i
                env.reset_seed(seed, material=mat, settle=True)
                obs = env.get_pol_observation(sensor_seed=8000 + total_done, include_polar=True)
                p = obs["cameras"]["polar"]
                obj_pos, obj_quat = env.get_object_pose()
                cam_pos = env.data.cam_xpos[polar_cam_id].copy()
                cam_xmat = env.data.cam_xmat[polar_cam_id].copy()

                _s0_m, dolp_m, aolp_m = _render_mitsuba_stokes(
                    mi=mi,
                    mesh_obj_path=mesh_obj,
                    obj_pos=obj_pos,
                    obj_quat_wxyz=obj_quat,
                    cam_pos=cam_pos,
                    cam_xmat=cam_xmat,
                    fovy_deg=fovy,
                    width=env.pol_width,
                    height=env.pol_height,
                    material=mat,
                    hdri_path=hdri_path,
                    spp=spp,
                )

                obj_mask = p["mask_mat"] == mat_id_map[mat]
                if not np.any(obj_mask):
                    total_done += 1
                    continue

                dolp_mae = float(np.mean(np.abs(p["DoLP_clean"][obj_mask] - dolp_m[obj_mask])))
                per_mat_dolp[mat].append(dolp_mae)
                per_mat_proxy_mean[mat].append(float(p["DoLP_clean"][obj_mask].mean()))
                per_mat_mi_mean[mat].append(float(dolp_m[obj_mask].mean()))

                pol_sel = obj_mask & (dolp_m > 0.05)
                aolp_str = "N/A"
                if np.any(pol_sel):
                    aolp_err = float(np.degrees(np.mean(angular_error_pi(p["AoLP_clean"][pol_sel], aolp_m[pol_sel]))))
                    per_mat_aolp[mat].append(aolp_err)
                    aolp_str = f"{aolp_err:.2f} deg"

                if mat not in vis_rows:
                    d_p = np.repeat(np.rint(np.clip(p["DoLP_clean"], 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=-1)
                    d_m = np.repeat(np.rint(np.clip(dolp_m, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=-1)
                    a_p = np.repeat(np.rint((p["AoLP_clean"] / np.pi) * 255).astype(np.uint8)[..., None], 3, axis=-1)
                    a_m = np.repeat(np.rint((aolp_m / np.pi) * 255).astype(np.uint8)[..., None], 3, axis=-1)
                    vis_rows[mat] = np.concatenate([p["rgb"], d_p, d_m, a_p, a_m], axis=1)

                total_done += 1
                print(
                    f"[mitsuba] frame {total_done:02d}/{n_frames} ({mesh_dir.name:10s} | {mat:5s}): "
                    f"DoLP MAE={dolp_mae:.4f} | AoLP={aolp_str}"
                )
        finally:
            env.close()

    if vis_rows:
        from PIL import Image

        grid = np.concatenate([vis_rows[m] for m in mats if m in vis_rows], axis=0)
        vis_path = report_path.parent / "proxy_vs_mitsuba_samples.png"
        vis_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(grid).save(vis_path)
        print(f"[mitsuba] Visualisasi perbandingan disimpan ke {vis_path}")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Validasi Proxy Polarisasi vs Mitsuba 3 (Tahap T5)",
        "",
        f"- Varian Mitsuba: `{variant}` (`spp={spp}`)",
        f"- Mesh uji: `{', '.join(d.name for d in mesh_dirs)}`",
        f"- HDRI: `{hdri_path}`" if hdri_path else "- HDRI: constant uniform env emitter",
        f"- Jumlah frame: **{total_done}**",
        "- Konvensi frame Stokes: Stokes Mitsuba (+Y ke atas) dikonversi ke frame citra `pol_proxy.py` (+v ke bawah) dengan `S2 -> -S2`.",
        "",
        "## Asumsi & Keterbatasan Proxy (`pol_proxy.py`)",
        "- Cahaya datang dianggap tak terpolarisasi (tidak memodelkan peta lingkungan terpolarisasi).",
        "- Tidak memodelkan inter-refleksi antar-permukaan maupun refraksi multi-pantul di dalam kaca.",
        "- Transmisi latar melalui kaca diperlakukan sebagai komponen tak terpolarisasi dengan bobot tetap `w_spec` di `config/materials.yaml`, sedangkan pada Mitsuba BSDF `dielectric` menghitung refraksi ganda + refleksi internal total (TIR) secara penuh.",
        "- BSDF `diffuse` murni di Mitsuba 3 tidak memodelkan polarisasi difus (DoLP Mitsuba = 0 untuk `diffuse`), sementara `pol_proxy.py` menambahkan komponen polarisasi difus Fresnel (`diffuse_rho`) untuk permukaan dielektrik matte.",
        "",
        "## Hasil Perbandingan pada Mask Objek",
        "",
        "| Material | Frame | Mean DoLP (Proxy) | Mean DoLP (Mitsuba) | MAE DoLP (target < 0.05 matte/logam) | Galat AoLP (DoLP > 0.05) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    summary: dict[str, Any] = {}
    for mat in mats:
        dm = float(np.mean(per_mat_dolp[mat])) if per_mat_dolp[mat] else float("nan")
        am = float(np.mean(per_mat_aolp[mat])) if per_mat_aolp[mat] else float("nan")
        pm = float(np.mean(per_mat_proxy_mean[mat])) if per_mat_proxy_mean[mat] else float("nan")
        mm = float(np.mean(per_mat_mi_mean[mat])) if per_mat_mi_mean[mat] else float("nan")
        summary[mat] = {
            "n_frames": len(per_mat_dolp[mat]),
            "proxy_dolp_mean": pm,
            "mitsuba_dolp_mean": mm,
            "dolp_mae": dm,
            "aolp_mae_deg": am,
        }
        am_s = f"`{am:.2f}°`" if np.isfinite(am) else "N/A (DoLP Mitsuba <= 0.05)"
        lines.append(f"| `{mat}` | {len(per_mat_dolp[mat])} | `{pm:.4f}` | `{mm:.4f}` | `{dm:.4f}` | {am_s} |")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[mitsuba] Laporan ditulis ke {report_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validasi proxy polarisasi vs Mitsuba 3 (Tahap T5).")
    ap.add_argument("--mesh-dir", type=Path, nargs="+", required=True, help="Satu atau lebih folder mesh (berisi model.obj)")
    ap.add_argument("--n-frames", type=int, default=24)
    ap.add_argument("--hdri", type=Path, default=None)
    ap.add_argument("--spp", type=int, default=128)
    ap.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "proxy_vs_mitsuba.md")
    args = ap.parse_args(argv)

    run_validation(args.mesh_dir, n_frames=args.n_frames, hdri_path=args.hdri, spp=args.spp, report_path=args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
