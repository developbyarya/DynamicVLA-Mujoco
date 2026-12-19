"""Plan D M4: Random-mask occlusion saliency with blurred replacement and mandatory sanity checks.

- Patch grid: 16 px (15 x 20 = 300 patches on 240 x 320)
- Bernoulli mask p = 0.30, N = 100 masks/frame (auto-reduces to 40 if SmolVLA > 3s/frame and logs deviation)
- Masked patches replaced with Gaussian-blurred copy (sigma = 11 px, NOT black)
- Saliency[r, c] = mean(action_shift | patch masked) - mean(action_shift | patch unmasked)
- Metrics: object saliency enrichment, gripper/arm saliency fraction, NMR@10, DoLP Spearman rho
- Mandatory sanity checks: (a) deletion test (top-k vs random-k), (b) weight-shuffled model comparison
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr


def make_blurred_copy(img_hwc: np.ndarray, sigma_px: float = 11.0) -> np.ndarray:
    """Return a spatially Gaussian-blurred copy of an (H, W, 3) uint8 or float image."""
    arr = np.asarray(img_hwc)
    is_u8 = arr.dtype == np.uint8
    f = arr.astype(np.float32)
    out = np.empty_like(f)
    for ch in range(f.shape[2]):
        out[..., ch] = gaussian_filter(f[..., ch], sigma=float(sigma_px))
    if is_u8:
        return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
    return out.astype(arr.dtype)


def expand_patch_mask(patch_mask_rc: np.ndarray, h: int, w: int, patch_size: int) -> np.ndarray:
    """Expand (R, C) boolean patch mask to (H, W) boolean pixel mask."""
    up = np.repeat(np.repeat(patch_mask_rc, patch_size, axis=0), patch_size, axis=1)
    return up[:h, :w]


def apply_patch_blur_mask(
    img_hwc: np.ndarray,
    blurred_hwc: np.ndarray,
    patch_mask_rc: np.ndarray,
    patch_size: int = 16,
) -> np.ndarray:
    """Replace masked patches (True in patch_mask_rc) with blurred_hwc."""
    h, w = img_hwc.shape[:2]
    px_mask = expand_patch_mask(patch_mask_rc, h, w, patch_size)
    out = img_hwc.copy()
    out[px_mask] = blurred_hwc[px_mask]
    return out


def compute_occlusion_saliency_map(
    img_hwc: np.ndarray,
    batch_shift_fn: Callable[[list[np.ndarray]], np.ndarray],
    *,
    patch_size: int = 16,
    n_masks: int = 100,
    mask_p: float = 0.30,
    blur_sigma_px: float = 11.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Compute (R, C) patch occlusion saliency map via batched random Bernoulli masks."""
    rng = rng if rng is not None else np.random.default_rng(42)
    h, w = img_hwc.shape[:2]
    n_rows = int(np.ceil(h / patch_size))
    n_cols = int(np.ceil(w / patch_size))

    blurred = make_blurred_copy(img_hwc, sigma_px=blur_sigma_px)
    masks = rng.random((n_masks, n_rows, n_cols)) < float(mask_p)
    masked_imgs = [apply_patch_blur_mask(img_hwc, blurred, masks[i], patch_size=patch_size) for i in range(n_masks)]
    shifts = np.asarray(batch_shift_fn(masked_imgs), dtype=np.float64).reshape(n_masks)

    saliency = np.zeros((n_rows, n_cols), dtype=np.float64)
    for r in range(n_rows):
        for c in range(n_cols):
            m_col = masks[:, r, c]
            n_m = int(np.sum(m_col))
            n_u = n_masks - n_m
            if n_m > 0 and n_u > 0:
                saliency[r, c] = float(np.mean(shifts[m_col]) - np.mean(shifts[~m_col]))
            else:
                saliency[r, c] = 0.0
    return saliency


def compute_saliency_metrics(
    saliency_rc: np.ndarray,
    mask_mat: np.ndarray,
    *,
    dolp_map: np.ndarray | None = None,
    patch_size: int = 16,
) -> dict[str, float]:
    """Compute object enrichment, gripper/arm share, NMR@10, and DoLP Spearman rank correlation."""
    sal = np.asarray(saliency_rc, dtype=np.float64)
    pos_sal = np.maximum(sal, 0.0)
    total_pos = float(np.sum(pos_sal))

    h, w = mask_mat.shape
    n_rows, n_cols = sal.shape
    patch_obj_frac = np.zeros((n_rows, n_cols), dtype=np.float64)
    patch_rob_frac = np.zeros((n_rows, n_cols), dtype=np.float64)
    patch_bg_frac = np.zeros((n_rows, n_cols), dtype=np.float64)
    patch_dolp = np.zeros((n_rows, n_cols), dtype=np.float64)

    for r in range(n_rows):
        r0, r1 = r * patch_size, min((r + 1) * patch_size, h)
        for c in range(n_cols):
            c0, c1 = c * patch_size, min((c + 1) * patch_size, w)
            sub = mask_mat[r0:r1, c0:c1]
            patch_obj_frac[r, c] = float(np.mean((sub >= 1) & (sub <= 3)))
            patch_rob_frac[r, c] = float(np.mean(sub == 4))
            patch_bg_frac[r, c] = float(np.mean(sub == 0))
            if dolp_map is not None:
                patch_dolp[r, c] = float(np.mean(dolp_map[r0:r1, c0:c1]))

    obj_area_frac = float(np.mean((mask_mat >= 1) & (mask_mat <= 3)))
    if total_pos > 1e-12:
        obj_sal_frac = float(np.sum(pos_sal * patch_obj_frac) / total_pos)
        rob_sal_frac = float(np.sum(pos_sal * patch_rob_frac) / total_pos)
    else:
        obj_sal_frac = 0.0
        rob_sal_frac = 0.0

    enrichment = float(obj_sal_frac / obj_area_frac) if obj_area_frac > 1e-6 else 0.0

    # NMR@10: share of top 10% salient patches lying predominantly on background/table
    flat_sal = sal.ravel()
    k10 = max(1, int(round(0.10 * flat_sal.size)))
    top_idx = np.argsort(flat_sal)[-k10:]
    flat_bg = patch_bg_frac.ravel()
    nmr_at_10 = float(np.mean(flat_bg[top_idx] > 0.5))

    out: dict[str, float] = {
        "object_area_frac": round(obj_area_frac, 4),
        "object_saliency_frac": round(obj_sal_frac, 4),
        "object_saliency_enrichment": round(enrichment, 4),
        "gripper_arm_saliency_frac": round(rob_sal_frac, 4),
        "nmr_at_10": round(nmr_at_10, 4),
    }

    if dolp_map is not None:
        rho, pval = spearmanr(sal.ravel(), patch_dolp.ravel())
        out["dolp_spearman_rho"] = round(float(rho) if np.isfinite(rho) else 0.0, 4)
        out["dolp_spearman_p"] = round(float(pval) if np.isfinite(pval) else 1.0, 5)
    return out


def run_deletion_sanity_check(
    img_hwc: np.ndarray,
    saliency_rc: np.ndarray,
    batch_shift_fn: Callable[[list[np.ndarray]], np.ndarray],
    *,
    top_k_fracs: list[float] | None = None,
    patch_size: int = 16,
    blur_sigma_px: float = 11.0,
    n_random_trials: int = 5,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Mandatory sanity check (a): masking top-k salient patches must shift actions more than k random patches."""
    rng = rng if rng is not None else np.random.default_rng(123)
    fracs = top_k_fracs or [0.05, 0.10, 0.20]
    n_rows, n_cols = saliency_rc.shape
    n_tot = n_rows * n_cols
    blurred = make_blurred_copy(img_hwc, sigma_px=blur_sigma_px)
    order = np.argsort(saliency_rc.ravel())[::-1]

    imgs_to_eval: list[np.ndarray] = []
    meta: list[tuple[float, str]] = []

    for frac in fracs:
        k = max(1, int(round(float(frac) * n_tot)))
        top_mask = np.zeros(n_tot, dtype=bool)
        top_mask[order[:k]] = True
        imgs_to_eval.append(apply_patch_blur_mask(img_hwc, blurred, top_mask.reshape(n_rows, n_cols), patch_size))
        meta.append((float(frac), "top"))
        for _ in range(n_random_trials):
            rand_mask = np.zeros(n_tot, dtype=bool)
            rand_mask[rng.choice(n_tot, size=k, replace=False)] = True
            imgs_to_eval.append(apply_patch_blur_mask(img_hwc, blurred, rand_mask.reshape(n_rows, n_cols), patch_size))
            meta.append((float(frac), "rand"))

    shifts = np.asarray(batch_shift_fn(imgs_to_eval), dtype=np.float64).reshape(len(imgs_to_eval))
    res: dict[str, Any] = {}
    for frac in fracs:
        top_s = float(np.mean([shifts[i] for i, (f, kind) in enumerate(meta) if f == float(frac) and kind == "top"]))
        rnd_s = float(np.mean([shifts[i] for i, (f, kind) in enumerate(meta) if f == float(frac) and kind == "rand"]))
        res[f"k_{int(round(frac*100))}pct"] = {
            "top_k_shift": round(top_s, 5),
            "random_k_shift": round(rnd_s, 5),
            "ratio": round(top_s / max(rnd_s, 1e-9), 3),
            "passed": bool(top_s > rnd_s),
        }
    return res


def make_weight_shuffled_policy(policy: Any, seed: int = 999) -> Any:
    """Mandatory sanity check (b): return a deep copy of `policy` with weight tensors randomly permuted."""
    import torch

    shuffled = copy.deepcopy(policy)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    with torch.no_grad():
        for p in shuffled.parameters():
            if p.numel() > 1:
                flat = p.data.reshape(-1)
                perm = torch.randperm(flat.numel(), generator=gen, device="cpu").to(flat.device)
                p.data.copy_(flat[perm].view_as(p.data))
    shuffled.eval()
    return shuffled


def save_saliency_overlay_grid(
    examples: list[dict[str, Any]],
    out_png: Path,
    title: str = "M4 Occlusion Saliency Overlays",
) -> None:
    """Save a publication-ready figure of (RGB/Polar image + saliency heatmap overlay) panels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(examples)
    if n == 0:
        return
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.2 * rows), squeeze=False)
    for idx in range(rows * cols):
        ax = axes[idx // cols][idx % cols]
        if idx >= n:
            ax.axis("off")
            continue
        ex = examples[idx]
        img = np.asarray(ex["image"])
        sal = np.asarray(ex["saliency_rc"], dtype=np.float64)
        h, w = img.shape[:2]
        ps = int(ex.get("patch_size", 16))
        sal_up = np.repeat(np.repeat(sal, ps, axis=0), ps, axis=1)[:h, :w]
        ax.imshow(img)
        vmax = float(np.percentile(np.abs(sal_up), 98)) + 1e-9
        ax.imshow(sal_up, cmap="jet", alpha=0.45, vmin=0.0, vmax=vmax)
        ax.set_title(str(ex.get("label", "")), fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
