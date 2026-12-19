"""Unit tests for Plan D M2 (physics-stratified), M5 (linear probes), and M4 (occlusion saliency)."""
from __future__ import annotations

import numpy as np

from polgrasp.analysis.m2_physics import (
    cluster_ols_interaction,
    compute_frame_physics_covariates,
    run_m2_stratified_analysis,
)
from polgrasp.analysis.m4_saliency import (
    apply_patch_blur_mask,
    compute_occlusion_saliency_map,
    compute_saliency_metrics,
    make_blurred_copy,
    run_deletion_sanity_check,
)
from polgrasp.analysis.m5_probes import fit_and_evaluate_probes


def test_m2_covariates_and_clustered_ols():
    h, w = 64, 64
    mask = np.zeros((h, w), dtype=np.int32)
    mask[16:48, 16:48] = 3  # glass object
    depth_clean = np.full((h, w), 0.8, dtype=np.float64)
    depth_sensor = depth_clean.copy()
    depth_sensor[16:32, 16:48] = 0.0  # 50% dropout
    dolp = np.zeros((h, w), dtype=np.float64)
    dolp[16:48, 16:48] = 0.6
    polar_cam = {
        "mask_mat": mask,
        "dolp": dolp,
        "depth_clean": depth_clean,
        "depth_sensor": depth_sensor,
        "intrinsics": {"fx": 300.0, "fy": 300.0, "cx": 32.0, "cy": 32.0},
    }
    cov = compute_frame_physics_covariates(polar_cam, {"dolp_high_threshold": 0.25})
    assert cov["obj_pixel_count"] == 32 * 32
    assert abs(cov["mean_dolp"] - 0.6) < 1e-6
    assert abs(cov["frac_dolp_gt_025"] - 1.0) < 1e-6
    assert abs(cov["depth_valid_frac"] - 0.5) < 1e-6

    # Clustered OLS interaction recovers strong positive cond*cov effect
    rng = np.random.default_rng(7)
    n_clusters = 50
    cl = np.repeat(np.arange(n_clusters), 4)
    cond = np.tile([0.0, 1.0, 0.0, 1.0], n_clusters)
    cov_v = rng.normal(0.0, 1.0, size=len(cl))
    y = 0.2 + 0.05 * cond + 0.02 * cov_v + 0.30 * cond * cov_v + rng.normal(0.0, 0.05, size=len(cl))
    res = cluster_ols_interaction(y, cond, cov_v, cl)
    inter = res["params"]["cond_x_cov_z"]
    assert inter["beta"] > 0.20
    assert inter["p"] < 0.001


def test_m5_probes_beat_shuffled_baseline():
    rng = np.random.default_rng(42)
    n_tr, n_va, n_te, d = 180, 60, 60, 32
    X_tr = rng.normal(size=(n_tr, d))
    X_va = rng.normal(size=(n_va, d))
    X_te = rng.normal(size=(n_te, d))

    w_pos = rng.normal(size=(d, 3))
    w_nrm = rng.normal(size=(d, 3))
    w_dep = rng.normal(size=(d,))
    w_grp = rng.normal(size=(d, 7))
    w_cls = rng.normal(size=(d, 3))

    def _mk(X):
        nrm = X @ w_nrm
        nrm = nrm / (np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9)
        return {
            "mean_object_normal_cam": nrm,
            "mean_object_depth_m": X @ w_dep + 0.5,
            "material_class": np.argmax(X @ w_cls, axis=1),
            "object_position_xyz": X @ w_pos,
            "expert_grasp_pose": X @ w_grp,
        }

    t_tr, t_va, t_te = _mk(X_tr), _mk(X_va), _mk(X_te)
    real = fit_and_evaluate_probes(X_tr, X_va, X_te, t_tr, t_va, t_te, shuffle_labels=False)
    shuf = fit_and_evaluate_probes(X_tr, X_va, X_te, t_tr, t_va, t_te, shuffle_labels=True)

    assert real["object_position_xyz"]["test_r2"] > 0.90
    assert shuf["object_position_xyz"]["test_r2"] < 0.20
    assert real["material_class"]["test_accuracy"] > 0.70
    assert shuf["material_class"]["test_accuracy"] < 0.55
    assert real["mean_object_normal_cam"]["test_cosine_sim"] > 0.75


def test_m4_saliency_blur_enrichment_and_deletion_sanity():
    h, w, ps = 64, 64, 16
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    # High-contrast checkerboard inside object box [16:32, 16:32] (patch (1, 1))
    yy, xx = np.mgrid[16:32, 16:32]
    img[16:32, 16:32, 0] = np.where((xx + yy) % 2 == 0, 250, 10)
    mask_mat = np.zeros((h, w), dtype=np.int32)
    mask_mat[16:32, 16:32] = 3  # object at patch (1,1)
    mask_mat[48:64, 0:32] = 4   # robot
    dolp = np.zeros((h, w), dtype=np.float64)
    dolp[16:32, 16:32] = 0.85

    # Verify blur replacement is NOT black
    blurred = make_blurred_copy(img, sigma_px=11.0)
    assert float(np.mean(blurred)) > 100.0
    masked = apply_patch_blur_mask(img, blurred, np.ones((4, 4), dtype=bool), patch_size=ps)
    assert float(np.min(masked)) > 80.0

    # Synthetic policy whose action depends strongly on high-frequency contrast inside patch (1, 1)
    ref_val = float(np.std(img[16:32, 16:32, 0]))

    def batch_shift_fn(imgs: list[np.ndarray]) -> np.ndarray:
        return np.array([abs(float(np.std(im[16:32, 16:32, 0])) - ref_val) for im in imgs], dtype=np.float64)

    sal = compute_occlusion_saliency_map(
        img, batch_shift_fn, patch_size=ps, n_masks=80, mask_p=0.30, blur_sigma_px=11.0, rng=np.random.default_rng(0)
    )
    assert sal.shape == (4, 4)
    assert sal[1, 1] == np.max(sal)

    metrics = compute_saliency_metrics(sal, mask_mat, dolp_map=dolp, patch_size=ps)
    assert metrics["object_saliency_enrichment"] > 5.0
    assert metrics["nmr_at_10"] == 0.0
    assert metrics["dolp_spearman_rho"] > 0.25

    del_res = run_deletion_sanity_check(
        img, sal, batch_shift_fn, top_k_fracs=[0.10, 0.20], patch_size=ps, blur_sigma_px=11.0, rng=np.random.default_rng(1)
    )
    assert del_res["k_10pct"]["passed"] is True
    assert del_res["k_20pct"]["passed"] is True
