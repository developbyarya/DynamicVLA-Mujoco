"""Test-time observation intervention wrappers for Plan D (M1).

Exact Wrapper Placement (Plan D Global Rule 3):
  PolSimEnv.get_pol_observation()
    -> build_policy_obs_dict / build_vla_obs_from_pol_env (uint8 HxWx3 or float32 pre-norm)
    -> [APPLY INTERVENTION WRAPPER HERE: polgrasp.analysis.interventions.apply_intervention]
    -> policy preprocessor (scale [0,255]->[0,1] + normalize with training-split mean/std)
    -> policy.select_action(...)

"Neutral" definition (Rule 3):
  Per-channel training-split mean from the condition's `meta/stats.json`.
  When passed through standard `(x - mean) / std` normalization, a neutral image maps to
  exact zeros (within uint8 quantization <= 0.5/255 if represented as uint8, or exact 0.0
  in float32 [0, 1]).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

INTERVENTION_NAMES = (
    "I0_none",
    "I1_shuffle",
    "I2_neutral",
    "I3_blur",
    "I4_noise",
    "I5_dolp_only",
    "I5_aolp_only",
    "I6_cross_material",
    "context_shuffle",
)


def resolve_polar_key(policy_family: str) -> str:
    """Return the exact observation key holding the polarization stream for a policy family."""
    fam = str(policy_family).strip().lower()
    if fam == "act":
        return "observation.images.polar_pol"
    if fam == "smolvla":
        return "observation.images.camera2"
    raise ValueError(f"Unknown policy_family={policy_family!r}; expected 'act' or 'smolvla'.")


def build_fixed_shuffle_map(n_items: int, *, seed: int = 20261215) -> list[int]:
    """Deterministic derangement mapping index i -> donor[i] with donor[i] != i for all i."""
    n = int(n_items)
    if n < 2:
        raise ValueError(f"Need >= 2 items for shuffle derangement, got {n}")
    rng = np.random.default_rng(int(seed))
    idx = list(range(n))
    for _ in range(128):
        perm = list(rng.permutation(n).tolist())
        if all(int(p) != i for i, p in enumerate(perm)):
            return [int(p) for p in perm]
    # Guaranteed fallback derangement: cyclic shift by ~n//3
    shift = max(1, n // 3)
    return [(i + shift) % n for i in idx]


def _extract_channel_vec(vec: Any, default: float) -> np.ndarray:
    if vec is None:
        return np.array([default, default, default], dtype=np.float32)
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 1:
        return np.repeat(arr, 3).astype(np.float32)
    if arr.size != 3:
        raise ValueError(f"Expected 3-channel stats vector, got shape {arr.shape}")
    return arr.astype(np.float32)


def make_neutral_image(
    shape_hw3: tuple[int, int, int],
    train_mean: Any,
    *,
    dtype: np.dtype | type = np.uint8,
) -> np.ndarray:
    """Create a constant HxWx3 neutral image equal to the training-split per-channel mean.

    `train_mean` is expected in [0, 1] (LeRobot `meta/stats.json` image convention).
    If `dtype` is uint8, scales to [0, 255] via rounding; if float32, keeps exact [0, 1]
    so `(img - mean) / std == 0.0` identically.
    """
    h, w, c = int(shape_hw3[0]), int(shape_hw3[1]), int(shape_hw3[2])
    if c != 3:
        raise ValueError(f"Expected 3 channels, got {shape_hw3}")
    mean_01 = _extract_channel_vec(train_mean, default=0.5)
    # Handle case where stats were provided in [0, 255]
    if float(np.max(mean_01)) > 1.5:
        mean_01 = mean_01 / 255.0
    out_f = np.broadcast_to(mean_01.reshape(1, 1, 3), (h, w, 3)).astype(np.float32).copy()
    if np.dtype(dtype) == np.uint8:
        return np.clip(np.rint(out_f * 255.0), 0.0, 255.0).astype(np.uint8)
    return out_f.astype(np.dtype(dtype))


def _to_float01(img: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(img)
    is_u8 = arr.dtype == np.uint8
    if is_u8:
        return arr.astype(np.float32) / 255.0, True
    f = arr.astype(np.float32)
    if f.size > 0 and float(np.max(f)) > 1.5:
        return f / 255.0, False
    return f.copy(), False


def _from_float01(f01: np.ndarray, as_u8: bool, orig_dtype: np.dtype) -> np.ndarray:
    clipped = np.clip(f01, 0.0, 1.0)
    if as_u8:
        return np.clip(np.rint(clipped * 255.0), 0.0, 255.0).astype(np.uint8)
    return clipped.astype(orig_dtype)


def apply_intervention(
    obs_dict: dict[str, Any],
    *,
    intervention: str,
    policy_family: str,
    target_key: str | None = None,
    donor_img: np.ndarray | None = None,
    train_mean: Any = None,
    train_std: Any = None,
    blur_sigma_px: float = 5.0,
    noise_std_norm: float = 0.5,
    rng: np.random.Generator | None = None,
    preserve_float_neutral: bool = False,
) -> dict[str, Any]:
    """Return a shallow-copied observation dict with the requested Plan D intervention applied.

    Never mutates `obs_dict` or any image arrays in place.
    """
    iv = str(intervention).strip()
    if iv not in INTERVENTION_NAMES:
        raise ValueError(f"Unknown intervention {iv!r}; valid: {INTERVENTION_NAMES}")

    out = dict(obs_dict)
    if iv == "I0_none":
        return out

    key = target_key if target_key is not None else resolve_polar_key(policy_family)
    if key not in out:
        raise KeyError(f"Target observation key {key!r} missing from obs_dict keys={sorted(out.keys())}")

    orig = np.asarray(out[key])
    if orig.ndim != 3 or orig.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 image at {key!r}, got shape {orig.shape}")

    if iv in ("I1_shuffle", "I6_cross_material", "context_shuffle"):
        if donor_img is None:
            raise ValueError(f"Intervention {iv!r} requires `donor_img` for key {key!r}.")
        d = np.asarray(donor_img)
        if d.shape != orig.shape:
            raise ValueError(f"Donor shape {d.shape} != target shape {orig.shape} for {key!r}")
        out[key] = d.copy()
        return out

    if iv == "I2_neutral":
        if train_mean is None:
            raise ValueError("I2_neutral requires `train_mean` from training-split stats.json.")
        dt = np.float32 if preserve_float_neutral else orig.dtype
        out[key] = make_neutral_image(orig.shape, train_mean, dtype=dt)
        return out

    if iv == "I3_blur":
        f01, is_u8 = _to_float01(orig)
        blurred = np.empty_like(f01)
        for ch in range(3):
            blurred[..., ch] = gaussian_filter(f01[..., ch], sigma=float(blur_sigma_px))
        out[key] = _from_float01(blurred, is_u8, orig.dtype)
        return out

    if iv == "I4_noise":
        if train_std is None:
            raise ValueError("I4_noise requires `train_std` from training-split stats.json.")
        f01, is_u8 = _to_float01(orig)
        std_01 = _extract_channel_vec(train_std, default=0.25)
        if float(np.max(std_01)) > 1.5:
            std_01 = std_01 / 255.0
        gen = rng if rng is not None else np.random.default_rng(0)
        eps = gen.normal(0.0, float(noise_std_norm), size=f01.shape).astype(np.float32)
        noisy = f01 + eps * std_01.reshape(1, 1, 3)
        out[key] = _from_float01(noisy, is_u8, orig.dtype)
        return out

    if iv in ("I5_dolp_only", "I5_aolp_only"):
        if train_mean is None:
            raise ValueError(f"{iv!r} requires `train_mean` from training-split stats.json.")
        dt = np.float32 if preserve_float_neutral else orig.dtype
        neutral = make_neutral_image(orig.shape, train_mean, dtype=dt)
        base = orig.astype(np.float32) / 255.0 if (preserve_float_neutral and orig.dtype == np.uint8) else orig.copy()
        if iv == "I5_dolp_only":
            # Keep channel 0 (DoLP); neutralize channels 1 & 2 (sin2*AoLP, cos2*AoLP)
            base[..., 1] = neutral[..., 1]
            base[..., 2] = neutral[..., 2]
        else:
            # Neutralize channel 0 (DoLP); keep channels 1 & 2 (AoLP)
            base[..., 0] = neutral[..., 0]
        out[key] = base
        return out

    raise AssertionError(f"Unhandled intervention: {iv}")
