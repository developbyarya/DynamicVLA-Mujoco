"""Plan D M2: Physics-stratified analysis of polarimetric grasping policies.

Renders each eval pose x material initial observation once (no policy), extracts
object-mask Fresnel/depth covariates, joins with existing closed-loop rollouts,
stratifies into terciles, fits pose-clustered OLS interaction models
`success ~ condition * covariate`, and repeats for failure types.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from pol_proxy import normals_from_depth

MATERIALS = ("matte", "metal", "glass")
MAT_SEED_OFFSET = {"matte": 1, "metal": 2, "glass": 3}
FAILURE_TYPES = ("miss", "slip", "collision", "timeout")


def compute_frame_physics_covariates(
    polar_cam: dict[str, Any],
    m2_cfg: dict[str, Any],
) -> dict[str, float]:
    """Compute M2 object-mask physics covariates from one `obs['cameras']['polar']` dict."""
    mask_mat = np.asarray(polar_cam["mask_mat"], dtype=np.int32)
    obj_mask = (mask_mat >= 1) & (mask_mat <= 3)
    n_obj = int(np.sum(obj_mask))

    dolp_raw = polar_cam["DoLP"] if "DoLP" in polar_cam else polar_cam["dolp"]
    dolp = np.asarray(dolp_raw, dtype=np.float64)
    depth_clean = np.asarray(polar_cam["depth_clean"], dtype=np.float64)
    depth_sensor = np.asarray(polar_cam["depth_sensor"], dtype=np.float64)
    intr = polar_cam["intrinsics"]

    dolp_thr = float(m2_cfg.get("dolp_high_threshold", 0.25))
    brewster_deg = float(m2_cfg.get("brewster_angle_deg", 56.3))
    brewster_win = float(m2_cfg.get("brewster_window_deg", 10.0))
    spec_cos_thr = float(m2_cfg.get("specular_cos_threshold", 0.85))

    if n_obj == 0:
        return {
            "obj_pixel_count": 0.0,
            "mean_dolp": 0.0,
            "frac_dolp_gt_025": 0.0,
            "median_aoi_deg": 0.0,
            "frac_near_brewster": 0.0,
            "specular_frac": 0.0,
            "depth_valid_frac": 0.0,
        }

    # Surface normals and angle of incidence theta in camera frame (+Z forward)
    n, P = normals_from_depth(
        depth_clean,
        float(intr["fx"]),
        float(intr["fy"]),
        float(intr["cx"]),
        float(intr["cy"]),
    )
    v = -P / (np.linalg.norm(P, axis=-1, keepdims=True) + 1e-9)
    cos_theta = np.clip((n * v).sum(-1), -1.0, 1.0)
    aoi_deg = np.rad2deg(np.arccos(cos_theta))

    obj_dolp = dolp[obj_mask]
    obj_aoi = aoi_deg[obj_mask]
    obj_cos = cos_theta[obj_mask]
    obj_d_sens = depth_sensor[obj_mask]
    obj_d_clean = depth_clean[obj_mask]

    # Valid depth after corruption: non-zero, within sensor range, and not replaced by far background (>3cm error)
    depth_valid = (obj_d_sens > 0.05) & (obj_d_sens < 2.50) & (np.abs(obj_d_sens - obj_d_clean) < 0.03)

    return {
        "obj_pixel_count": float(n_obj),
        "mean_dolp": float(np.mean(obj_dolp)),
        "frac_dolp_gt_025": float(np.mean(obj_dolp > dolp_thr)),
        "median_aoi_deg": float(np.median(obj_aoi)),
        "frac_near_brewster": float(np.mean(np.abs(obj_aoi - brewster_deg) <= brewster_win)),
        "specular_frac": float(np.mean(obj_cos >= spec_cos_thr)),
        "depth_valid_frac": float(np.mean(depth_valid)),
    }


def extract_eval_physics_covariates(
    *,
    eval_poses_file: Path,
    repo_root: Path,
    analysis_cfg: dict[str, Any],
    out_jsonl: Path,
) -> list[dict[str, Any]]:
    """Render all 300 eval pose x material initial frames once and save M2 covariates JSONL."""
    from pol_env import PolSimEnv

    eval_data = json.loads(Path(eval_poses_file).read_text(encoding="utf-8"))
    m2_cfg = analysis_cfg["m2_physics_stratified"]
    rows: list[dict[str, Any]] = []

    for m_name, m_info in eval_data["meshes"].items():
        m_dir = Path(m_info["mesh_dir"])
        if not m_dir.is_absolute():
            m_dir = (Path(repo_root) / m_dir).resolve()
        env = PolSimEnv(mesh_dir=m_dir, material="matte", object_scale=float(m_info.get("scale", 1.0)))
        try:
            for p_i, p_e in enumerate(m_info["poses"]):
                p_seed = int(p_e.get("pose_seed", p_i))
                p_arr = np.asarray(p_e["object_pose"], dtype=np.float64)
                for mat in MATERIALS:
                    env.reset_seed(p_seed, material=mat, object_pose=(p_arr[:3], p_arr[3:7]), settle=False)
                    r_seed = p_seed * 10 + MAT_SEED_OFFSET[mat]
                    obs = env.get_pol_observation(sensor_seed=r_seed * 10000, include_polar=True, step_idx=0)
                    cov = compute_frame_physics_covariates(obs["cameras"]["polar"], m2_cfg)
                    rows.append({"mesh": str(m_name), "pose_id": p_seed, "material": mat, **cov})
        finally:
            env.close()

    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return rows


def cluster_ols_interaction(
    y: np.ndarray,
    cond_bin: np.ndarray,
    cov: np.ndarray,
    cluster_ids: np.ndarray,
) -> dict[str, Any]:
    """OLS `y ~ 1 + cond + cov_z + cond*cov_z` with CR1 pose-clustered sandwich standard errors."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    c = np.asarray(cond_bin, dtype=np.float64).reshape(-1)
    z_raw = np.asarray(cov, dtype=np.float64).reshape(-1)
    sd = float(np.std(z_raw))
    z = (z_raw - float(np.mean(z_raw))) / (sd if sd > 1e-12 else 1.0)
    X = np.column_stack([np.ones_like(y), c, z, c * z])
    n, k = X.shape

    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta

    # CR1 cluster-robust covariance
    uniq_clusters = np.unique(cluster_ids)
    g = len(uniq_clusters)
    meat = np.zeros((k, k), dtype=np.float64)
    for cl in uniq_clusters:
        sel = cluster_ids == cl
        s_g = X[sel].T @ resid[sel]
        meat += np.outer(s_g, s_g)
    scale = (g / max(g - 1, 1)) * ((n - 1) / max(n - k, 1))
    vcov = scale * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-18))
    t_stat = beta / se
    df = max(g - 1, 1)
    p_vals = 2.0 * stats.t.sf(np.abs(t_stat), df=df)

    names = ("intercept", "cond", "cov_z", "cond_x_cov_z")
    return {
        "n": int(n),
        "n_clusters": int(g),
        "cov_std": round(sd, 5),
        "params": {
            nm: {
                "beta": round(float(beta[i]), 5),
                "se": round(float(se[i]), 5),
                "t": round(float(t_stat[i]), 3),
                "p": round(float(p_vals[i]), 5),
            }
            for i, nm in enumerate(names)
        },
    }


def _tercile_labels(vals: np.ndarray) -> tuple[np.ndarray, list[float]]:
    q1, q2 = np.quantile(vals, [1.0 / 3.0, 2.0 / 3.0])
    bins = np.zeros(len(vals), dtype=np.int32)
    bins[vals > q1] = 1
    bins[vals > q2] = 2
    return bins, [round(float(q1), 4), round(float(q2), 4)]


def run_m2_stratified_analysis(
    *,
    covariates_rows: list[dict[str, Any]],
    rollout_files: dict[str, list[Path]],
    covariates_list: list[str],
) -> dict[str, Any]:
    """Join covariates with all rollouts; compute tercile success/deltas, clustered regressions, and failure types."""
    cov_by_key = {(r["mesh"], int(r["pose_id"]), r["material"]): r for r in covariates_rows}

    # Load all rollouts per logical condition (pooling seeds for ACT C1..C5)
    cond_records: dict[str, list[dict[str, Any]]] = {}
    for cond, paths in rollout_files.items():
        recs: list[dict[str, Any]] = []
        for p in paths:
            for ln in Path(p).read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                key = (str(r["mesh"]), int(r["pose_id"]), str(r["material"]))
                if key in cov_by_key:
                    recs.append({**r, **cov_by_key[key], "cluster_id": f"{key[0]}:{key[1]}"})
        cond_records[cond] = recs

    pairs = [("C3", "C1"), ("C4", "C2"), ("V3a", "V1"), ("V3b", "V1")]
    strat_results: dict[str, Any] = {}
    reg_results: dict[str, Any] = {}
    failure_results: dict[str, Any] = {}

    # Compute tercile cutoffs on the 300 unique (mesh, pose_id, material) covariates
    cov_keys_sorted = sorted(cov_by_key.keys())
    for cov_name in covariates_list:
        vals_300 = np.array([float(cov_by_key[k][cov_name]) for k in cov_keys_sorted], dtype=np.float64)
        bins_300, cutoffs = _tercile_labels(vals_300)
        bin_map = {k: int(b) for k, b in zip(cov_keys_sorted, bins_300)}

        # Success per condition & tercile bin
        cond_bins: dict[str, list[dict[str, Any]]] = {}
        fail_bins: dict[str, list[dict[str, Any]]] = {}
        for cond, recs in cond_records.items():
            b_stats = []
            f_stats = []
            for b_id, b_lbl in enumerate(("low", "mid", "high")):
                sub = [r for r in recs if bin_map[(r["mesh"], int(r["pose_id"]), r["material"])] == b_id]
                n_s = len(sub)
                sr = sum(1 for r in sub if r["success"]) / max(n_s, 1)
                b_stats.append({"bin": b_lbl, "n": n_s, "success_rate": round(sr, 4)})
                f_counts = {ft: round(sum(1 for r in sub if r["failure_type"] == ft) / max(n_s, 1), 4) for ft in FAILURE_TYPES}
                f_stats.append({"bin": b_lbl, "n": n_s, **f_counts})
            cond_bins[cond] = b_stats
            fail_bins[cond] = f_stats

        # Paired differences per tercile bin
        pair_bins: dict[str, list[dict[str, Any]]] = {}
        for c_hi, c_lo in pairs:
            if c_hi not in cond_records or c_lo not in cond_records:
                continue
            p_list = []
            for b_id, b_lbl in enumerate(("low", "mid", "high")):
                r_hi = cond_bins[c_hi][b_id]["success_rate"]
                r_lo = cond_bins[c_lo][b_id]["success_rate"]
                p_list.append({"bin": b_lbl, "delta_pp": round((r_hi - r_lo) * 100.0, 2)})
            pair_bins[f"{c_hi}-{c_lo}"] = p_list

        strat_results[cov_name] = {
            "tercile_cutoffs": cutoffs,
            "by_condition": cond_bins,
            "paired_deltas_pp": pair_bins,
        }
        failure_results[cov_name] = fail_bins

        # Pose-clustered interaction regressions for each pair
        reg_results[cov_name] = {}
        for c_hi, c_lo in pairs:
            if c_hi not in cond_records or c_lo not in cond_records:
                continue
            comb = [(1.0, r) for r in cond_records[c_hi]] + [(0.0, r) for r in cond_records[c_lo]]
            y = np.array([1.0 if r["success"] else 0.0 for _, r in comb], dtype=np.float64)
            cb = np.array([fl for fl, _ in comb], dtype=np.float64)
            cv = np.array([float(r[cov_name]) for _, r in comb], dtype=np.float64)
            cl = np.array([r["cluster_id"] for _, r in comb])
            reg_results[cov_name][f"{c_hi}_vs_{c_lo}"] = cluster_ols_interaction(y, cb, cv, cl)

    # Material summary of covariates
    mat_cov_summary: dict[str, dict[str, float]] = {}
    for mat in MATERIALS:
        sub = [r for r in covariates_rows if r["material"] == mat]
        mat_cov_summary[mat] = {
            cn: round(float(np.mean([float(r[cn]) for r in sub])), 4) for cn in covariates_list
        }

    return {
        "n_covariate_frames": len(covariates_rows),
        "material_covariate_means": mat_cov_summary,
        "tercile_stratification": strat_results,
        "clustered_regressions": reg_results,
        "failure_types_by_tercile": failure_results,
    }
