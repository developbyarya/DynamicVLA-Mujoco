"""Plan E T2: Sidecar physics label bank (stride=5) & replay determinism verification.

Never modifies `prod_v2`. Aligns every per-frame target strictly by
`(episode_index, frame_index)` and stores compact compressed sidecar arrays
under `outputs/adapter/` / `drive:mujoco_pol/plane/label_bank/`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from pol_proxy import normals_from_depth

MATERIALS = ("matte", "metal", "glass")
MAT_TO_ID = {"matte": 0, "metal": 1, "glass": 2}
SPLIT_TO_ID = {"train": 0, "val": 1, "test": 2}


def build_pose_seed_shuffle_map(pose_seeds: list[int] | set[int], seed: int = 20261222) -> dict[int, int]:
    """Deterministic derangement over unique pose seeds (`donor_seed != target_seed`).

    Used identically across Stage A (A4), Stage B (A4), and closed-loop evaluation (A4 / I1).
    """
    uniq = sorted({int(s) for s in pose_seeds})
    n = len(uniq)
    if n < 2:
        raise ValueError(f"Need at least 2 unique pose seeds for a derangement, got {n}")
    rng = np.random.default_rng(int(seed))
    idx = np.arange(n, dtype=np.int64)
    for _ in range(200):
        perm = rng.permutation(n)
        if not np.any(perm == idx):
            return {uniq[i]: uniq[int(perm[i])] for i in range(n)}
    # Guaranteed fallback cyclic shift
    return {uniq[i]: uniq[(i + 1) % n] for i in range(n)}


def downsample_spatial_targets(
    polar_cam: dict[str, Any],
    *,
    out_h: int = 15,
    out_w: int = 20,
) -> dict[str, Any]:
    """Compute (out_h, out_w) spatial normal/depth/mask targets + M5-compatible object-mean targets."""
    mask_mat = np.asarray(polar_cam["mask_mat"], dtype=np.int32)
    depth_clean = np.asarray(polar_cam["depth_clean"], dtype=np.float64)
    intr = polar_cam["intrinsics"]
    h, w = depth_clean.shape

    n_full, _ = normals_from_depth(
        depth_clean,
        float(intr["fx"]),
        float(intr["fy"]),
        float(intr["cx"]),
        float(intr["cy"]),
    )
    obj_full = ((mask_mat >= 1) & (mask_mat <= 3)).astype(np.float32)

    # Full-resolution M5-compatible object-mean targets
    obj_bool = obj_full > 0.5
    if np.any(obj_bool):
        mn = np.mean(n_full[obj_bool], axis=0)
        mn = mn / (np.linalg.norm(mn) + 1e-9)
        md = float(np.mean(depth_clean[obj_bool]))
    else:
        mn = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        md = 0.0

    # Block-average onto (out_h, out_w) matching CNN stem stride=16 grid (240/16=15, 320/16=20)
    bh, bw = h // out_h, w // out_w
    h_crop, w_crop = bh * out_h, bw * out_w
    obj_blocks = obj_full[:h_crop, :w_crop].reshape(out_h, bh, out_w, bw)
    mask_cov = obj_blocks.mean(axis=(1, 3))  # float in [0, 1]
    mask_bin = (mask_cov >= 0.25).astype(np.uint8)

    # Object-weighted block mean for normal and depth so background never dilutes object edge patches
    w_blocks = obj_blocks  # (out_h, bh, out_w, bw)
    w_sum = w_blocks.sum(axis=(1, 3))  # (out_h, out_w)
    has_obj = w_sum > 1e-6

    n_blocks = n_full[:h_crop, :w_crop].reshape(out_h, bh, out_w, bw, 3)
    n_num = (n_blocks * w_blocks[..., None]).sum(axis=(1, 3))
    n_fallback = n_blocks.mean(axis=(1, 3))
    normal_map = np.where(has_obj[..., None], n_num / np.maximum(w_sum[..., None], 1e-6), n_fallback)
    normal_map = normal_map / (np.linalg.norm(normal_map, axis=-1, keepdims=True) + 1e-9)

    d_blocks = depth_clean[:h_crop, :w_crop].reshape(out_h, bh, out_w, bw)
    d_num = (d_blocks * w_blocks).sum(axis=(1, 3))
    d_fallback = d_blocks.mean(axis=(1, 3))
    depth_map = np.where(has_obj, d_num / np.maximum(w_sum, 1e-6), d_fallback)

    return {
        "normal_map": normal_map.astype(np.float16),       # (15, 20, 3)
        "depth_map": depth_map.astype(np.float16),         # (15, 20)
        "obj_mask": mask_bin,                              # (15, 20) uint8 {0, 1}
        "mean_normal": mn.astype(np.float32),              # (3,)
        "mean_depth": np.float32(md),                      # scalar
    }


class LabelBankIndex:
    """Fast O(1) in-memory lookup of Plan E sidecar physics targets by `(episode_index, frame_index)`."""

    def __init__(self, npz_path: Path) -> None:
        self.npz_path = Path(npz_path)
        data = np.load(self.npz_path)
        self.episode_index: np.ndarray = data["episode_index"].astype(np.int64)
        self.frame_index: np.ndarray = data["frame_index"].astype(np.int64)
        self.pose_seed: np.ndarray = data["pose_seed"].astype(np.int64)
        self.split_id: np.ndarray = data["split_id"].astype(np.uint8)
        self.material_id: np.ndarray = data["material_id"].astype(np.uint8)
        self.mesh_id: np.ndarray = data["mesh_id"].astype(np.uint8)
        self.normal_map: np.ndarray = data["normal_map"]          # (N, 15, 20, 3) float16
        self.depth_map: np.ndarray = data["depth_map"]            # (N, 15, 20) float16
        self.obj_mask: np.ndarray = data["obj_mask"]              # (N, 15, 20) uint8
        self.mean_normal: np.ndarray = data["mean_normal"]        # (N, 3) float32
        self.mean_depth: np.ndarray = data["mean_depth"]          # (N,) float32

        self._key_to_row: dict[tuple[int, int], int] = {
            (int(e), int(f)): i for i, (e, f) in enumerate(zip(self.episode_index, self.frame_index))
        }

    def __len__(self) -> int:
        return int(len(self.episode_index))

    def has(self, episode_index: int, frame_index: int) -> bool:
        return (int(episode_index), int(frame_index)) in self._key_to_row

    def row_of(self, episode_index: int, frame_index: int) -> int | None:
        return self._key_to_row.get((int(episode_index), int(frame_index)))

    def get(self, episode_index: int, frame_index: int) -> dict[str, Any] | None:
        idx = self.row_of(episode_index, frame_index)
        if idx is None:
            return None
        return {
            "normal_map": self.normal_map[idx].astype(np.float32),
            "depth_map": self.depth_map[idx].astype(np.float32),
            "obj_mask": self.obj_mask[idx].astype(np.float32),
            "mean_normal": self.mean_normal[idx].astype(np.float32),
            "mean_depth": float(self.mean_depth[idx]),
            "material_id": int(self.material_id[idx]),
            "pose_seed": int(self.pose_seed[idx]),
            "split_id": int(self.split_id[idx]),
        }

    def split_indices(self, split_name: str) -> np.ndarray:
        sid = SPLIT_TO_ID[str(split_name)]
        return np.flatnonzero(self.split_id == sid)


def load_recorded_episode_trajectories(lerobot_root: Path) -> dict[int, dict[str, np.ndarray]]:
    """Read `action`, `observation.state`, and `frame_index` per episode directly from LeRobot parquet files."""
    import pyarrow.parquet as pq

    data_dir = Path(lerobot_root) / "data"
    parquets = sorted(data_dir.rglob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No parquet files found under {data_dir}")

    buckets: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    for pq_path in parquets:
        tbl = pq.read_table(pq_path, columns=["episode_index", "frame_index", "observation.state", "action"])
        ep_col = tbl["episode_index"].to_pylist()
        fr_col = tbl["frame_index"].to_pylist()
        st_col = tbl["observation.state"].to_pylist()
        ac_col = tbl["action"].to_pylist()
        for e, f, s, a in zip(ep_col, fr_col, st_col, ac_col):
            buckets.setdefault(int(e), []).append((int(f), np.asarray(s, dtype=np.float32), np.asarray(a, dtype=np.float32)))

    out: dict[int, dict[str, np.ndarray]] = {}
    for ep_id, rows in buckets.items():
        rows.sort(key=lambda x: x[0])
        out[ep_id] = {
            "frame_index": np.array([r[0] for r in rows], dtype=np.int64),
            "state": np.stack([r[1] for r in rows], axis=0),
            "action": np.stack([r[2] for r in rows], axis=0),
        }
    return out


def _resolve_mesh_info(repo_root: Path, exp_cfg_path: Path) -> dict[str, dict[str, Any]]:
    import yaml

    exp_cfg = yaml.safe_load(Path(exp_cfg_path).read_text(encoding="utf-8")) or {}
    out: dict[str, dict[str, Any]] = {}
    for m in exp_cfg.get("meshes") or []:
        m_dir = Path(m["dir"])
        if not m_dir.is_absolute():
            m_dir = (Path(repo_root) / m_dir).resolve()
        out[str(m["name"])] = {"dir": m_dir, "scale": float(m.get("scale", 1.0))}
    return out


def verify_action_replay_determinism(
    *,
    lerobot_root: Path,
    episodes_jsonl: Path,
    repo_root: Path,
    max_state_err_thr: float = 1e-4,
    max_pixel_mae_thr: float = 2.0,
) -> dict[str, Any]:
    """Replay 6 episodes (2 meshes x 3 materials) in PolSimEnv and compare state + polar RGB pixels against prod_v2."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from pol_env import PolSimEnv

    ep_recs = [json.loads(ln) for ln in Path(episodes_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    trajs = load_recorded_episode_trajectories(lerobot_root)
    mesh_info = _resolve_mesh_info(repo_root, Path(repo_root) / "config/experiment.yaml")

    # Pick 1 episode per (mesh, material) = 6 episodes
    selected: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for rec in ep_recs:
        pair = (str(rec["mesh"]), str(rec["material"]))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            selected.append(rec)
        if len(selected) >= 6:
            break

    ds = LeRobotDataset(repo_id="local/polarimetric_grasp", root=lerobot_root)
    # Build (ep_id, frame_index) -> global ds index lookup from parquet lengths
    ep_offsets: dict[int, int] = {}
    cursor = 0
    for ep_id in sorted(trajs.keys()):
        ep_offsets[ep_id] = cursor
        cursor += len(trajs[ep_id]["frame_index"])

    results: list[dict[str, Any]] = []
    worst_state_err = 0.0
    worst_pixel_mae = 0.0
    worst_pol_mae = 0.0

    # Group by mesh to avoid rebuilding MuJoCo model unnecessarily
    by_mesh: dict[str, list[dict[str, Any]]] = {}
    for rec in selected:
        by_mesh.setdefault(str(rec["mesh"]), []).append(rec)

    for m_name, recs in by_mesh.items():
        minfo = mesh_info[m_name]
        env = PolSimEnv(mesh_dir=minfo["dir"], material="matte", object_scale=minfo["scale"])
        try:
            for rec in recs:
                ep_id = int(rec["episode_id"])
                p_seed = int(rec["seed"])
                mat = str(rec["material"])
                p_arr = np.asarray(rec["object_pose"], dtype=np.float64)
                traj = trajs[ep_id]

                env.reset_seed(p_seed, material=mat, object_pose=(p_arr[:3], p_arr[3:7]), settle=False)
                ep_state_errs = []
                ep_rgb_maes = []
                ep_pol_maes = []

                for step_i in range(len(traj["action"])):
                    base_st = env.get_observation(cameras=[], step_idx=step_i)["state"]
                    sim_st = np.concatenate([base_st["joint_pos"], [base_st["gripper_pos"]]]).astype(np.float32)
                    ep_state_errs.append(float(np.max(np.abs(sim_st - traj["state"][step_i]))))

                    if step_i % 15 == 0:
                        obs = env.get_pol_observation(sensor_seed=p_seed * 1000 + step_i, include_polar=True, step_idx=step_i)
                        ds_item = ds[ep_offsets[ep_id] + step_i]
                        rec_rgb = (ds_item["observation.images.polar_rgb"].permute(1, 2, 0).numpy() * 255.0)
                        rec_pol = (ds_item["observation.images.polar_pol"].permute(1, 2, 0).numpy() * 255.0)
                        sim_rgb = obs["cameras"]["polar"]["rgb"].astype(np.float32)
                        sim_pol = obs["cameras"]["polar"]["pol_img"].astype(np.float32)
                        ep_rgb_maes.append(float(np.mean(np.abs(sim_rgb - rec_rgb))))
                        ep_pol_maes.append(float(np.mean(np.abs(sim_pol - rec_pol))))

                    env.step_control(traj["action"][step_i])

                mx_st = float(max(ep_state_errs))
                mx_rgb = float(max(ep_rgb_maes))
                mx_pol = float(max(ep_pol_maes))
                worst_state_err = max(worst_state_err, mx_st)
                worst_pixel_mae = max(worst_pixel_mae, mx_rgb)
                worst_pol_mae = max(worst_pol_mae, mx_pol)
                results.append({
                    "episode_id": ep_id,
                    "seed": p_seed,
                    "mesh": m_name,
                    "material": mat,
                    "n_steps": len(traj["action"]),
                    "max_state_err": round(mx_st, 7),
                    "max_polar_rgb_mae_u8": round(mx_rgb, 4),
                    "max_polar_pol_mae_u8": round(mx_pol, 4),
                })
        finally:
            env.close()

    passed = (worst_state_err <= max_state_err_thr) and (worst_pixel_mae <= max_pixel_mae_thr)
    return {
        "passed": bool(passed),
        "thresholds": {"max_state_err": max_state_err_thr, "max_pixel_mae": max_pixel_mae_thr},
        "worst_state_err": round(worst_state_err, 7),
        "worst_polar_rgb_mae_u8": round(worst_pixel_mae, 4),
        "worst_polar_pol_mae_u8": round(worst_pol_mae, 4),
        "episodes": results,
    }


def build_sidecar_label_bank(
    *,
    lerobot_root: Path,
    episodes_jsonl: Path,
    splits_json: Path,
    repo_root: Path,
    out_dir: Path,
    stage_a_img_dir: Path,
    frame_stride: int = 5,
    map_size: tuple[int, int] = (15, 20),
    shuffle_mapping_seed: int = 20261222,
) -> dict[str, Any]:
    """Replay all 600 prod_v2 episodes, sampling every `frame_stride`-th frame to build the sidecar label bank."""
    from pol_env import PolSimEnv

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_a_img_dir = Path(stage_a_img_dir)
    stage_a_img_dir.mkdir(parents=True, exist_ok=True)

    ep_recs = [json.loads(ln) for ln in Path(episodes_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    splits = json.loads(Path(splits_json).read_text(encoding="utf-8"))
    seed_to_split: dict[int, int] = {}
    for sp_name, sp_id in SPLIT_TO_ID.items():
        for s in splits["all_seeds"][sp_name]:
            seed_to_split[int(s)] = sp_id

    trajs = load_recorded_episode_trajectories(lerobot_root)
    mesh_info = _resolve_mesh_info(repo_root, Path(repo_root) / "config/experiment.yaml")
    mesh_names = sorted(mesh_info.keys())
    mesh_to_id = {m: i for i, m in enumerate(mesh_names)}

    # Pre-count exact total frames for memmap Stage A images
    total_samples = sum(len(range(0, len(trajs[int(r["episode_id"])]["action"]), frame_stride)) for r in ep_recs)
    rgb_mm_path = stage_a_img_dir / "stage_a_polar_rgb.npy"
    pol_mm_path = stage_a_img_dir / "stage_a_polar_pol.npy"
    rgb_mm = np.lib.format.open_memmap(rgb_mm_path, mode="w+", dtype=np.uint8, shape=(total_samples, 240, 320, 3))
    pol_mm = np.lib.format.open_memmap(pol_mm_path, mode="w+", dtype=np.uint8, shape=(total_samples, 240, 320, 3))

    ep_idx_arr = np.empty(total_samples, dtype=np.int64)
    fr_idx_arr = np.empty(total_samples, dtype=np.int64)
    pseed_arr = np.empty(total_samples, dtype=np.int64)
    split_arr = np.empty(total_samples, dtype=np.uint8)
    mat_arr = np.empty(total_samples, dtype=np.uint8)
    mesh_arr = np.empty(total_samples, dtype=np.uint8)
    nrm_arr = np.empty((total_samples, map_size[0], map_size[1], 3), dtype=np.float16)
    dep_arr = np.empty((total_samples, map_size[0], map_size[1]), dtype=np.float16)
    msk_arr = np.empty((total_samples, map_size[0], map_size[1]), dtype=np.uint8)
    mn_arr = np.empty((total_samples, 3), dtype=np.float32)
    md_arr = np.empty(total_samples, dtype=np.float32)

    # Group by mesh to minimize PolSimEnv instantiation overhead
    by_mesh: dict[str, list[dict[str, Any]]] = {}
    for rec in ep_recs:
        by_mesh.setdefault(str(rec["mesh"]), []).append(rec)

    cursor = 0
    max_replay_state_err = 0.0
    for m_name in mesh_names:
        minfo = mesh_info[m_name]
        env = PolSimEnv(mesh_dir=minfo["dir"], material="matte", object_scale=minfo["scale"])
        try:
            for rec in sorted(by_mesh.get(m_name, []), key=lambda x: int(x["episode_id"])):
                ep_id = int(rec["episode_id"])
                p_seed = int(rec["seed"])
                mat = str(rec["material"])
                p_arr = np.asarray(rec["object_pose"], dtype=np.float64)
                traj = trajs[ep_id]

                env.reset_seed(p_seed, material=mat, object_pose=(p_arr[:3], p_arr[3:7]), settle=False)
                for step_i in range(len(traj["action"])):
                    if step_i % frame_stride == 0:
                        obs = env.get_pol_observation(
                            sensor_seed=p_seed * 1000 + step_i, include_polar=True, step_idx=step_i
                        )
                        st_err = float(np.max(np.abs(obs["observation.state"] - traj["state"][step_i])))
                        if st_err > max_replay_state_err:
                            max_replay_state_err = st_err

                        c_p = obs["cameras"]["polar"]
                        t_dict = downsample_spatial_targets(c_p, out_h=map_size[0], out_w=map_size[1])
                        rgb_mm[cursor] = c_p["rgb"]
                        pol_mm[cursor] = c_p["pol_img"]
                        ep_idx_arr[cursor] = ep_id
                        fr_idx_arr[cursor] = step_i
                        pseed_arr[cursor] = p_seed
                        split_arr[cursor] = seed_to_split[p_seed]
                        mat_arr[cursor] = MAT_TO_ID[mat]
                        mesh_arr[cursor] = mesh_to_id[m_name]
                        nrm_arr[cursor] = t_dict["normal_map"]
                        dep_arr[cursor] = t_dict["depth_map"]
                        msk_arr[cursor] = t_dict["obj_mask"]
                        mn_arr[cursor] = t_dict["mean_normal"]
                        md_arr[cursor] = t_dict["mean_depth"]
                        cursor += 1
                    env.step_control(traj["action"][step_i])
        finally:
            env.close()

    assert cursor == total_samples
    rgb_mm.flush()
    pol_mm.flush()

    # Compute exact training-split channel mean/std for polar_rgb and polar_pol (in [0, 1] float)
    tr_idx = np.flatnonzero(split_arr == SPLIT_TO_ID["train"])
    rgb_sum = np.zeros(3, dtype=np.float64)
    rgb_sq = np.zeros(3, dtype=np.float64)
    pol_sum = np.zeros(3, dtype=np.float64)
    pol_sq = np.zeros(3, dtype=np.float64)
    n_px_total = 0
    for i in tr_idx:
        r_f = rgb_mm[i].astype(np.float64) / 255.0
        p_f = pol_mm[i].astype(np.float64) / 255.0
        rgb_sum += r_f.sum(axis=(0, 1))
        rgb_sq += (r_f * r_f).sum(axis=(0, 1))
        pol_sum += p_f.sum(axis=(0, 1))
        pol_sq += (p_f * p_f).sum(axis=(0, 1))
        n_px_total += r_f.shape[0] * r_f.shape[1]

    rgb_mean = (rgb_sum / n_px_total).tolist()
    rgb_std = np.sqrt(np.maximum(rgb_sq / n_px_total - np.square(rgb_mean), 1e-8)).tolist()
    pol_mean = (pol_sum / n_px_total).tolist()
    pol_std = np.sqrt(np.maximum(pol_sq / n_px_total - np.square(pol_mean), 1e-8)).tolist()

    # Fixed pose-seed derangement per split (preventing cross-split leakage in A4!)
    shuffle_maps = {}
    for sp_name, sp_id in SPLIT_TO_ID.items():
        sp_seeds = sorted({int(s) for s in pseed_arr[split_arr == sp_id]})
        shuffle_maps[sp_name] = build_pose_seed_shuffle_map(sp_seeds, seed=shuffle_mapping_seed + sp_id)

    npz_path = out_dir / f"label_bank_stride{frame_stride}.npz"
    np.savez_compressed(
        npz_path,
        episode_index=ep_idx_arr,
        frame_index=fr_idx_arr,
        pose_seed=pseed_arr,
        split_id=split_arr,
        material_id=mat_arr,
        mesh_id=mesh_arr,
        normal_map=nrm_arr,
        depth_map=dep_arr,
        obj_mask=msk_arr,
        mean_normal=mn_arr,
        mean_depth=md_arr,
    )

    meta = {
        "frame_stride": int(frame_stride),
        "map_size": list(map_size),
        "total_samples": int(total_samples),
        "split_counts": {
            sp_name: int(np.sum(split_arr == sp_id)) for sp_name, sp_id in SPLIT_TO_ID.items()
        },
        "mesh_to_id": mesh_to_id,
        "max_replay_state_err": round(max_replay_state_err, 7),
        "sidecar_npz_bytes": int(npz_path.stat().st_size),
        "train_stats_01": {
            "polar_rgb": {"mean": [round(x, 6) for x in rgb_mean], "std": [round(x, 6) for x in rgb_std]},
            "polar_pol": {"mean": [round(x, 6) for x in pol_mean], "std": [round(x, 6) for x in pol_std]},
        },
        "shuffle_mapping_seed": int(shuffle_mapping_seed),
        "shuffle_maps_by_split": {sp: {str(k): int(v) for k, v in mp.items()} for sp, mp in shuffle_maps.items()},
    }
    meta_path = out_dir / "label_bank_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta
