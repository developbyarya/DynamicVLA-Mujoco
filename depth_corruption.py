"""Modul korupsi depth (`depth_clean` -> `depth_sensor`) untuk kamera RGB-D MuJoCo.

MuJoCo mencatat z-buffer kaca sebagai permukaan padat sehingga `depth_clean` tidak
realistis untuk kaca maupun highlight spekular logam. Modul ini menyimulasikan:
  - Kaca: ~60% piksel mask objek diganti depth latar (tipe I), ~20% jadi nol/invalid (tipe II)
  - Logam: ~20% piksel highlight spekular (normal dekat arah pandang) jadi nol/invalid
  - Semua material: derau Gaussian ~2 mm dan dropout pada tepi loncatan depth

Seluruh angka diambil dari `config/depth_corruption.yaml` (ditandai sebagai ASUMSI
sampai dikalibrasi terhadap statistik TransCG `depth1.png` vs `depth1-gt.png`).
`depth_clean` selalu disimpan terpisah di sidecar dan TIDAK PERNAH dipakai sebagai input kebijakan.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from pol_proxy import normals_from_depth


@dataclass(frozen=True)
class DepthCorruptionConfig:
    min_valid_depth_m: float = 0.05
    max_valid_depth_m: float = 2.50
    gaussian_noise_std_m: float = 0.002
    edge_dropout_prob: float = 0.35
    edge_grad_threshold_m: float = 0.015
    glass_type1_bg_replace_prob: float = 0.60
    glass_type2_invalid_zero_prob: float = 0.20
    glass_patch_sigma_px: float = 2.5
    metal_specular_dropout_prob: float = 0.20
    metal_specular_cos_threshold: float = 0.85
    metal_patch_sigma_px: float = 1.5
    matte_extra_dropout_prob: float = 0.0
    is_assumption: bool = True


def load_depth_corruption_config(
    path: str | Path = "config/depth_corruption.yaml",
) -> DepthCorruptionConfig:
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    g = raw.get("global") or {}
    gl = raw.get("glass") or {}
    me = raw.get("metal") or {}
    ma = raw.get("matte") or {}
    return DepthCorruptionConfig(
        min_valid_depth_m=float(raw.get("min_valid_depth_m", 0.05)),
        max_valid_depth_m=float(raw.get("max_valid_depth_m", 2.50)),
        gaussian_noise_std_m=float(g.get("gaussian_noise_std_m", 0.002)),
        edge_dropout_prob=float(g.get("edge_dropout_prob", 0.35)),
        edge_grad_threshold_m=float(g.get("edge_grad_threshold_m", 0.015)),
        glass_type1_bg_replace_prob=float(gl.get("type1_bg_replace_prob", 0.60)),
        glass_type2_invalid_zero_prob=float(gl.get("type2_invalid_zero_prob", 0.20)),
        glass_patch_sigma_px=float(gl.get("spatial_patch_sigma_px", 2.5)),
        metal_specular_dropout_prob=float(me.get("specular_dropout_prob", 0.20)),
        metal_specular_cos_threshold=float(me.get("specular_cos_threshold", 0.85)),
        metal_patch_sigma_px=float(me.get("spatial_patch_sigma_px", 1.5)),
        matte_extra_dropout_prob=float(ma.get("extra_dropout_prob", 0.0)),
        is_assumption=bool(raw.get("is_assumption", True)),
    )


def _spatially_correlated_uniform(shape: tuple[int, int], sigma_px: float, rng: np.random.Generator) -> np.ndarray:
    """Bangkitkan medan skalar berkorelasi spasial dengan marginal mendekati seragam [0, 1]."""
    field = rng.normal(0.0, 1.0, size=shape)
    if sigma_px > 0.1:
        field = gaussian_filter(field, sigma=float(sigma_px))
    # Ranking cepat ke [0, 1] menjaga proporsi piksel tepat sesuai probabilitas target
    flat = field.ravel()
    order = np.argsort(flat, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = (np.arange(flat.size, dtype=np.float64) + 0.5) / float(flat.size)
    return ranks.reshape(shape)


def corrupt_depth(
    depth_clean: np.ndarray,
    mask_mat: np.ndarray,
    *,
    bg_depth: np.ndarray | None = None,
    intrinsics: dict[str, float] | None = None,
    cfg: DepthCorruptionConfig | None = None,
    rng: np.random.Generator | None = None,
    mat_id_matte: int = 1,
    mat_id_metal: int = 2,
    mat_id_glass: int = 3,
) -> np.ndarray:
    """Hasilkan `depth_sensor` (float32 meter, 0.0 = piksel tidak valid) dari `depth_clean`."""
    cfg = cfg or DepthCorruptionConfig()
    rng = rng if rng is not None else np.random.default_rng()

    d_clean = np.asarray(depth_clean, dtype=np.float64)
    h, w = d_clean.shape
    out = d_clean.copy()

    # 1. Korupsi Kaca (mask_mat == mat_id_glass): Tipe I (depth latar) & Tipe II (0 / invalid)
    glass_mask = mask_mat == mat_id_glass
    if np.any(glass_mask):
        u_glass = _spatially_correlated_uniform((h, w), cfg.glass_patch_sigma_px, rng)
        # Re-rank di dalam mask kaca agar proporsi tepat p1 (tipe I) dan p2 (tipe II)
        g_vals = u_glass[glass_mask]
        order = np.argsort(g_vals)
        local_u = np.empty_like(g_vals)
        local_u[order] = (np.arange(g_vals.size, dtype=np.float64) + 0.5) / float(g_vals.size)

        p1 = float(np.clip(cfg.glass_type1_bg_replace_prob, 0.0, 1.0))
        p2 = float(np.clip(cfg.glass_type2_invalid_zero_prob, 0.0, 1.0 - p1))

        type1_sel = local_u < p1
        type2_sel = (local_u >= p1) & (local_u < (p1 + p2))

        g_idx = np.flatnonzero(glass_mask.ravel())
        out_flat = out.ravel()
        if bg_depth is not None:
            bg_flat = np.asarray(bg_depth, dtype=np.float64).ravel()
            out_flat[g_idx[type1_sel]] = bg_flat[g_idx[type1_sel]]
        else:
            # Fallback jika depth latar tanpa objek tidak tersedia: estimasi bidang latar + offset
            est_bg = float(np.median(d_clean[~glass_mask])) if np.any(~glass_mask) else float(d_clean.max())
            out_flat[g_idx[type1_sel]] = np.maximum(out_flat[g_idx[type1_sel]] + 0.08, est_bg)
        out_flat[g_idx[type2_sel]] = 0.0

    # 2. Korupsi Logam (highlight spekular: |n . v| tinggi)
    metal_mask = mask_mat == mat_id_metal
    if np.any(metal_mask):
        if intrinsics is not None:
            n, P = normals_from_depth(
                d_clean,
                fx=float(intrinsics["fx"]),
                fy=float(intrinsics["fy"]),
                cx=float(intrinsics["cx"]),
                cy=float(intrinsics["cy"]),
            )
            v = -P / (np.linalg.norm(P, axis=-1, keepdims=True) + 1e-9)
            cos_nv = np.abs((n * v).sum(-1))
            spec_zone = metal_mask & (cos_nv >= cfg.metal_specular_cos_threshold)
        else:
            spec_zone = metal_mask

        if np.any(spec_zone):
            u_metal = _spatially_correlated_uniform((h, w), cfg.metal_patch_sigma_px, rng)
            m_vals = u_metal[spec_zone]
            order = np.argsort(m_vals)
            local_u = np.empty_like(m_vals)
            local_u[order] = (np.arange(m_vals.size, dtype=np.float64) + 0.5) / float(m_vals.size)
            drop_sel = local_u < float(np.clip(cfg.metal_specular_dropout_prob, 0.0, 1.0))
            m_idx = np.flatnonzero(spec_zone.ravel())
            out.ravel()[m_idx[drop_sel]] = 0.0

    # 3. Dropout opsional matte (default 0.0)
    if cfg.matte_extra_dropout_prob > 0.0:
        matte_mask = mask_mat == mat_id_matte
        if np.any(matte_mask):
            drop = matte_mask & (rng.random((h, w)) < cfg.matte_extra_dropout_prob)
            out[drop] = 0.0

    # 4. Dropout di tepi objek (loncatan gradien depth besar)
    if cfg.edge_dropout_prob > 0.0:
        gx = np.abs(np.diff(d_clean, axis=1, prepend=d_clean[:, :1]))
        gy = np.abs(np.diff(d_clean, axis=0, prepend=d_clean[:1, :]))
        edges = np.maximum(gx, gy) > cfg.edge_grad_threshold_m
        edge_drop = edges & (rng.random((h, w)) < cfg.edge_dropout_prob)
        out[edge_drop] = 0.0

    # 5. Derau Gaussian pada piksel valid
    valid = (out >= cfg.min_valid_depth_m) & (out <= cfg.max_valid_depth_m) & np.isfinite(out)
    if cfg.gaussian_noise_std_m > 0.0 and np.any(valid):
        out[valid] += rng.normal(0.0, cfg.gaussian_noise_std_m, size=int(valid.sum()))
    out[~valid] = 0.0
    out = np.where((out >= cfg.min_valid_depth_m) & (out <= cfg.max_valid_depth_m), out, 0.0)
    return out.astype(np.float32)


def depth_to_policy_rgb(depth_sensor: np.ndarray, max_depth_m: float = 2.0) -> np.ndarray:
    """Konversi `depth_sensor` (H, W) float32 menjadi citra uint8 3-kanal sesuai Training Plan:
    `[normalized_depth, validity_mask, normalized_depth]` dengan piksel invalid = 0.
    """
    d = np.asarray(depth_sensor, dtype=np.float32)
    valid = (d > 0.0) & np.isfinite(d)
    norm = np.where(valid, np.clip(d / max(float(max_depth_m), 1e-6), 0.0, 1.0), 0.0)
    mask = valid.astype(np.float32)
    stacked = np.stack([norm, mask, norm], axis=-1)
    return np.rint(stacked * 255.0).astype(np.uint8)


def calibrate_from_transcg_scene(scene_dir: Path, depth_scale: float = 0.001) -> dict[str, Any]:
    """Kalibrasi statistik kegagalan depth dari pasangan `depth1.png` vs `depth1-gt.png` TransCG."""
    from PIL import Image

    pairs = sorted(scene_dir.rglob("depth1.png"))
    if not pairs:
        raise FileNotFoundError(f"Tidak ada depth1.png di {scene_dir}")

    zero_fracs, bg_err_fracs, noise_stds = [], [], []
    for raw_p in pairs:
        gt_p = raw_p.with_name("depth1-gt.png")
        mask_p = raw_p.with_name("rgb1-mask.png")
        if not gt_p.is_file():
            continue
        raw_d = np.asarray(Image.open(raw_p), dtype=np.float64) * depth_scale
        gt_d = np.asarray(Image.open(gt_p), dtype=np.float64) * depth_scale
        if mask_p.is_file():
            mask = np.asarray(Image.open(mask_p)) > 0
        else:
            mask = gt_d > 0.05
        if not np.any(mask):
            continue
        r = raw_d[mask]
        g = gt_d[mask]
        zero = r <= 0.01
        err = np.abs(r - g)
        bg_fail = (~zero) & (err > 0.03)
        good = (~zero) & (~bg_fail)
        zero_fracs.append(float(zero.mean()))
        bg_err_fracs.append(float(bg_fail.mean()))
        if np.any(good):
            noise_stds.append(float(np.std(r[good] - g[good])))

    return {
        "n_frames": len(zero_fracs),
        "type1_bg_replace_prob_est": float(np.mean(bg_err_fracs)) if bg_err_fracs else 0.0,
        "type2_invalid_zero_prob_est": float(np.mean(zero_fracs)) if zero_fracs else 0.0,
        "inlier_noise_std_m_est": float(np.mean(noise_stds)) if noise_stds else 0.0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Uji atau kalibrasi modul korupsi depth.")
    ap.add_argument("--calibrate", type=Path, default=None, help="Direktori scene TransCG untuk kalibrasi")
    args = ap.parse_args()
    if args.calibrate is not None:
        print(json.dumps(calibrate_from_transcg_scene(args.calibrate), indent=2))
    else:
        cfg = load_depth_corruption_config()
        d = np.full((240, 320), 0.65, dtype=np.float32)
        bg = np.full((240, 320), 0.85, dtype=np.float32)
        m = np.zeros((240, 320), dtype=np.int32)
        m[60:180, 100:220] = 3  # glass
        d[m == 3] = 0.55
        out = corrupt_depth(d, m, bg_depth=bg, cfg=cfg, rng=np.random.default_rng(0))
        g = out[m == 3]
        print(
            f"Glass self-test: type1_bg~={(np.abs(g - 0.85) < 0.03).mean():.3f} "
            f"(target {cfg.glass_type1_bg_replace_prob:.2f}), "
            f"type2_zero={(g == 0).mean():.3f} (target {cfg.glass_type2_invalid_zero_prob:.2f})"
        )
