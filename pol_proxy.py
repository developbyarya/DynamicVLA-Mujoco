"""Proxy polarisasi Fresnel analitik + model sensor DoFP (Division of Focal Plane).

Asumsi yang didokumentasikan sesuai rencana:
  - Cahaya datang dianggap tak terpolarisasi.
  - Tidak ada pantulan antar-objek (single-bounce surface proxy).
  - Bagian kaca yang meneruskan latar diperlakukan sebagai komponen tak terpolarisasi.

Validasi sintetis (jalankan langsung `python pol_proxy.py`):
  - Pada bola kaca (N = 1.5 + 0j, w_spec = 1, w_diff = 0):
    DoLP == 0 pada datang tegak lurus (theta = 0 deg) dan DoLP == 1 pada sudut Brewster (~56.3 deg).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def fresnel_rho(theta: np.ndarray, N: complex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """DoLP spekular untuk cahaya tak terpolarisasi; N kompleks (n + i*k)."""
    ct = np.cos(theta).astype(complex)
    st = np.sin(theta)
    ctt = np.sqrt(1 - (st / N) ** 2)
    rs = (ct - N * ctt) / (ct + N * ctt)
    rp = (N * ct - ctt) / (N * ct + ctt)
    Rs, Rp = np.abs(rs) ** 2, np.abs(rp) ** 2
    return (Rs - Rp) / (Rs + Rp + 1e-12), Rs, Rp


def diffuse_rho(theta: np.ndarray, n: float) -> np.ndarray:
    """DoLP komponen difus dielektrik untuk indeks bias n."""
    st2 = np.sin(theta) ** 2
    num = (n - 1 / n) ** 2 * st2
    den = (
        2
        + 2 * n**2
        - (n + 1 / n) ** 2 * st2
        + 4 * np.cos(theta) * np.sqrt(np.clip(n**2 - st2, 0, None))
    )
    return num / den


def normals_from_depth(
    depth: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Hitung normal permukaan (H, W, 3) dan titik 3D P (H, W, 3) di frame kamera (+Z ke depan)."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z = np.asarray(depth, dtype=np.float64)
    P = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], -1)
    dx = np.gradient(P, axis=1)
    dy = np.gradient(P, axis=0)
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    n[n[..., 2] > 0] *= -1  # normal menghadap kamera (kamera melihat ke +z)
    return n, P


def stokes_proxy(
    S0: np.ndarray,
    depth: np.ndarray,
    mask_mat: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    mats: dict[int, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hitung Stokes S1, S2, DoLP, AoLP dari depth bersih + mask material.

    `mats`: `{mat_id: dict(N=complex, w_spec=float, w_diff=float, n_diff=float)}`.
    Sisa intensitas `(1 - w_spec - w_diff)` diperlakukan tak terpolarisasi.
    """
    S0_f = np.asarray(S0, dtype=np.float64)
    n, P = normals_from_depth(depth, fx, fy, cx, cy)
    v = -P / (np.linalg.norm(P, axis=-1, keepdims=True) + 1e-9)
    theta = np.arccos(np.clip((n * v).sum(-1), -1.0, 1.0))
    phi = np.arctan2(n[..., 1], n[..., 0])

    S1 = np.zeros_like(S0_f)
    S2 = np.zeros_like(S0_f)
    for k, m in mats.items():
        sel = mask_mat == k
        if not np.any(sel):
            continue
        rs = fresnel_rho(theta[sel], m["N"])[0]
        rd = diffuse_rho(theta[sel], m["n_diff"])
        I = S0_f[sel]
        S1[sel] = I * (
            m["w_spec"] * rs * np.cos(2 * (phi[sel] + np.pi / 2))
            + m["w_diff"] * rd * np.cos(2 * phi[sel])
        )
        S2[sel] = I * (
            m["w_spec"] * rs * np.sin(2 * (phi[sel] + np.pi / 2))
            + m["w_diff"] * rd * np.sin(2 * phi[sel])
        )

    dolp = np.sqrt(S1**2 + S2**2) / np.maximum(S0_f, 1e-6)
    aolp = 0.5 * np.arctan2(S2, S1) % np.pi
    return S1, S2, np.clip(dolp, 0.0, 1.0), aolp


def dofp_sensor(
    S0: np.ndarray,
    S1: np.ndarray,
    S2: np.ndarray,
    loss: float = 0.4,
    gain: float = 2000.0,
    read_sd: float = 3.0,
    rng: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Model sensor DoFP 4-sudut (0, 45, 90, 135 deg) dengan derau foton (Poisson) & derau baca."""
    if rng is None:
        rng = np.random
    S0_f = np.asarray(S0, dtype=np.float64)
    S1_f = np.asarray(S1, dtype=np.float64)
    S2_f = np.asarray(S2, dtype=np.float64)
    I = [
        0.5 * (S0_f + S1_f * np.cos(2 * np.radians(a)) + S2_f * np.sin(2 * np.radians(a)))
        for a in (0, 45, 90, 135)
    ]
    I = [rng.poisson(np.clip(i, 0.0, None) * gain * loss) + rng.normal(0.0, read_sd, i.shape) for i in I]
    I0, I45, I90, I135 = I
    s0 = (I0 + I45 + I90 + I135) / 2.0
    s1, s2 = I0 - I90, I45 - I135
    dolp = np.clip(np.sqrt(s1**2 + s2**2) / np.maximum(s0, 1e-6), 0.0, 1.0)
    aolp = 0.5 * np.arctan2(s2, s1) % np.pi
    return s0, dolp, aolp, np.stack(I, 0)


def rgb_to_luminance(rgb: np.ndarray) -> np.ndarray:
    """Konversi RGB uint8 [0..255] atau float [0..1] menjadi intensitas S0 float64 [0..1]."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.max() > 1.5:
        arr = arr / 255.0
    if arr.ndim == 2:
        return np.clip(arr, 0.0, 1.0)
    return np.clip(0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2], 0.0, 1.0)


def encode_pol_image(dolp: np.ndarray, aolp: np.ndarray) -> np.ndarray:
    """Kemas (DoLP, AoLP) menjadi citra uint8 3-kanal: [DoLP, 0.5*sin(2*AoLP)+0.5, 0.5*cos(2*AoLP)+0.5]."""
    c0 = np.clip(dolp, 0.0, 1.0)
    c1 = np.clip(0.5 * np.sin(2.0 * aolp) + 0.5, 0.0, 1.0)
    c2 = np.clip(0.5 * np.cos(2.0 * aolp) + 0.5, 0.0, 1.0)
    img = np.stack([c0, c1, c2], axis=-1)
    return np.rint(img * 255.0).astype(np.uint8)


def decode_pol_image(pol_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dekode citra uint8 3-kanal `polar_pol` kembali menjadi (DoLP [0..1], AoLP [0..pi))."""
    f = np.asarray(pol_uint8, dtype=np.float64) / 255.0
    dolp = np.clip(f[..., 0], 0.0, 1.0)
    sin2 = 2.0 * f[..., 1] - 1.0
    cos2 = 2.0 * f[..., 2] - 1.0
    aolp = 0.5 * np.arctan2(sin2, cos2) % np.pi
    return dolp, aolp


def angular_error_pi(aolp_a: np.ndarray, aolp_b: np.ndarray) -> np.ndarray:
    """Galat sudut AoLP periodik pi dalam radian [0, pi/2]."""
    diff = np.abs((aolp_a - aolp_b + np.pi / 2.0) % np.pi - np.pi / 2.0)
    return diff


def load_optical_materials_config(
    config_path: str | Path = "config/materials.yaml",
) -> tuple[dict[int, dict[str, Any]], dict[str, float]]:
    """Muat tabel material optik dan parameter DoFP dari `config/materials.yaml`."""
    import yaml

    p = Path(config_path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    mats: dict[int, dict[str, Any]] = {}
    for _name, entry in (raw.get("materials") or {}).items():
        mid = int(entry["id"])
        opt = entry["optical"]
        mats[mid] = {
            "N": complex(float(opt["n_real"]), float(opt.get("n_imag", 0.0))),
            "w_spec": float(opt["w_spec"]),
            "w_diff": float(opt["w_diff"]),
            "n_diff": float(opt.get("n_diff", 1.5)),
        }
    dofp_raw = raw.get("dofp_sensor") or {}
    dofp_params = {
        "loss": float(dofp_raw.get("loss", 0.4)),
        "gain": float(dofp_raw.get("gain", 2000.0)),
        "read_sd": float(dofp_raw.get("read_sd", 3.0)),
    }
    return mats, dofp_params


def render_polarimetric_frame(
    rgb: np.ndarray,
    depth_clean: np.ndarray,
    mask_mat: np.ndarray,
    intrinsics: dict[str, float],
    mats: dict[int, dict[str, Any]],
    dofp_params: dict[str, float] | None = None,
    rng: Any = None,
) -> dict[str, np.ndarray]:
    """Pipeline lengkap 1 frame kamera `polar`: Stokes analitik -> sensor DoFP -> encoding."""
    S0_clean = rgb_to_luminance(rgb)
    S1_clean, S2_clean, dolp_clean, aolp_clean = stokes_proxy(
        S0_clean,
        depth_clean,
        mask_mat,
        fx=float(intrinsics["fx"]),
        fy=float(intrinsics["fy"]),
        cx=float(intrinsics["cx"]),
        cy=float(intrinsics["cy"]),
        mats=mats,
    )
    dp = dofp_params or {}
    s0_noisy, dolp_noisy, aolp_noisy, raw_angles = dofp_sensor(
        S0_clean,
        S1_clean,
        S2_clean,
        loss=float(dp.get("loss", 0.4)),
        gain=float(dp.get("gain", 2000.0)),
        read_sd=float(dp.get("read_sd", 3.0)),
        rng=rng,
    )
    pol_img = encode_pol_image(dolp_noisy, aolp_noisy)
    return {
        "S0_clean": S0_clean.astype(np.float32),
        "S0": s0_noisy.astype(np.float32),
        "DoLP_clean": dolp_clean.astype(np.float32),
        "AoLP_clean": aolp_clean.astype(np.float32),
        "DoLP": dolp_noisy.astype(np.float32),
        "AoLP": aolp_noisy.astype(np.float32),
        "raw_angles": raw_angles.astype(np.float32),   # (4, H, W): I0, I45, I90, I135
        "pol_img": pol_img,                            # (H, W, 3) uint8
    }


def run_synthetic_sphere_test() -> dict[str, float]:
    """Uji wajib Tahap T4: bola kaca sintetis -> DoLP(0 deg) ~= 0, DoLP(Brewster 56.3 deg) ~= 1."""
    h, w = 240, 320
    fx = fy = 400.0
    cx, cy = w / 2.0, h / 2.0
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))

    # Bola radius R=0.10 m pada z_c=0.50 m
    R = 0.10
    zc = 0.50
    dx = (u - cx) / fx
    dy = (v - cy) / fy
    # Sinar p = t * [dx, dy, 1], ||p - [0, 0, zc]||^2 = R^2
    a = dx**2 + dy**2 + 1.0
    b = -2.0 * zc
    c = zc**2 - R**2
    disc = b**2 - 4.0 * a * c
    hit = disc >= 0.0
    depth = np.full((h, w), 2.0, dtype=np.float64)
    depth[hit] = (-b - np.sqrt(np.clip(disc[hit], 0.0, None))) / (2.0 * a[hit])

    S0 = np.ones((h, w), dtype=np.float64) * 0.8
    mask_mat = np.zeros((h, w), dtype=np.int32)
    mask_mat[hit] = 3  # kaca murni spekular untuk uji Brewster

    mats = {3: {"N": 1.5 + 0.0j, "w_spec": 1.0, "w_diff": 0.0, "n_diff": 1.5}}
    _s1, _s2, dolp, aolp = stokes_proxy(S0, depth, mask_mat, fx, fy, cx, cy, mats)

    # Normal analitik & sudut datang
    n, P = normals_from_depth(depth, fx, fy, cx, cy)
    view = -P / (np.linalg.norm(P, axis=-1, keepdims=True) + 1e-9)
    theta_deg = np.degrees(np.arccos(np.clip((n * view).sum(-1), -1.0, 1.0)))

    center_dolp = float(dolp[h // 2, w // 2])
    brewster_deg = float(np.degrees(np.arctan(1.5)))  # 56.31 deg
    brewster_band = hit & (np.abs(theta_deg - brewster_deg) < 1.5)
    brewster_dolp = float(dolp[brewster_band].mean())

    # Uji round-trip encoding/decoding
    pol_u8 = encode_pol_image(dolp, aolp)
    dolp_dec, aolp_dec = decode_pol_image(pol_u8)
    valid_pol = hit & (dolp > 0.05)
    enc_dolp_mae = float(np.mean(np.abs(dolp_dec[valid_pol] - dolp[valid_pol])))
    enc_aolp_mae_deg = float(np.degrees(np.mean(angular_error_pi(aolp_dec[valid_pol], aolp[valid_pol]))))

    assert center_dolp < 0.01, f"DoLP normal incidence terlalu besar: {center_dolp}"
    assert brewster_dolp > 0.99, f"DoLP sudut Brewster terlalu kecil: {brewster_dolp}"
    return {
        "center_dolp": center_dolp,
        "brewster_angle_deg": brewster_deg,
        "brewster_dolp": brewster_dolp,
        "encode_decode_dolp_mae": enc_dolp_mae,
        "encode_decode_aolp_mae_deg": enc_aolp_mae_deg,
    }


if __name__ == "__main__":
    res = run_synthetic_sphere_test()
    print("Synthetic glass sphere test PASSED:")
    for k, v in res.items():
        print(f"  {k}: {v:.6f}")
