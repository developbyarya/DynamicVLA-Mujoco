"""Dataset inventory, anti-leakage condition views, augmentation guards, and Drive archiver.

Reuses `train.condition_views` (`ConditionDatasetView`, `CONDITION_SPECS`,
`NO_COLOR_AUG_KEYS`, `FORBIDDEN_POLICY_KEYS`) so Plan B shares the exact same
data contract as Plan A without modifying `PolSimEnv` or `record.py`.
"""

from __future__ import annotations

import json
import os
import shutil
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from train.condition_views import (
    CONDITION_SPECS,
    FORBIDDEN_POLICY_KEYS,
    NO_COLOR_AUG_KEYS,
    ConditionDatasetView,
    load_episode_metadata,
)

__all__ = [
    "CONDITION_SPECS",
    "FORBIDDEN_POLICY_KEYS",
    "NO_COLOR_AUG_KEYS",
    "ConditionDatasetView",
    "load_episode_metadata",
    "assert_safe_augmentations",
    "split_episode_ids",
    "inspect_dataset_inventory",
    "pack_dataset_archive",
    "materialize_condition_dataset",
]


def assert_safe_augmentations(
    image_keys: tuple[str, ...] | list[str],
    color_jitter_keys: set[str] | list[str] | tuple[str, ...] = (),
) -> None:
    """Enforce Plan B Rule 5: NEVER apply color jitter / channel mixing to polarization or depth."""
    forbidden_hit = sorted(set(color_jitter_keys) & set(NO_COLOR_AUG_KEYS))
    if forbidden_hit:
        raise ValueError(
            f"Augmentation violation (Rule 5): color jitter / channel mixing forbidden on {forbidden_hit}"
        )
    bad_keys = sorted(set(image_keys) & set(FORBIDDEN_POLICY_KEYS))
    if bad_keys:
        raise ValueError(f"Anti-leakage violation: forbidden keys requested in condition view: {bad_keys}")


def split_episode_ids(
    labels_file: Path,
    splits_file: Path,
    split_name: str,
) -> list[int]:
    """Return sorted episode_ids belonging to `split_name` ('train' | 'val' | 'test') by pose seed."""
    splits = json.loads(Path(splits_file).read_text(encoding="utf-8"))
    allowed_seeds = set(int(s) for s in splits["all_seeds"][split_name])
    ep_meta = load_episode_metadata(Path(labels_file))
    ep_ids = [
        int(ep_id)
        for ep_id, rec in sorted(ep_meta.items())
        if int(rec["seed"]) in allowed_seeds
    ]
    return ep_ids


def inspect_dataset_inventory(
    lerobot_dir: Path,
    labels_file: Path,
    splits_file: Path,
    *,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Confirm LeRobotDataset loads cleanly and report keys, shapes, splits, and episode counts."""
    from record import _import_lerobot_dataset_cls

    lerobot_dir = Path(lerobot_dir)
    labels_file = Path(labels_file)
    splits_file = Path(splits_file)

    cls = _import_lerobot_dataset_cls()
    ds = cls(repo_id="local/polarimetric_grasp", root=lerobot_dir)

    sample0 = ds[0]
    keys_and_shapes = {
        k: list(v.shape) if hasattr(v, "shape") else type(v).__name__
        for k, v in sample0.items()
    }

    # Anti-leakage checks on raw LeRobot dataset
    for bad in ("depth_clean", "observation.depth_clean", "observation.object_pose"):
        if bad in keys_and_shapes:
            raise RuntimeError(f"Leakage detected in LeRobotDataset: key {bad!r} must NOT exist!")

    ep_meta = load_episode_metadata(labels_file)
    splits = json.loads(splits_file.read_text(encoding="utf-8"))

    by_split_eps = {
        sp: split_episode_ids(labels_file, splits_file, sp)
        for sp in ("train", "val", "test")
    }
    # Assert zero pose-seed overlap across train/val/test
    s_tr = set(splits["all_seeds"]["train"])
    s_va = set(splits["all_seeds"]["val"])
    s_te = set(splits["all_seeds"]["test"])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "Pose seed leakage across splits!"

    inventory = {
        "lerobot_dir": str(lerobot_dir),
        "total_episodes": int(ds.meta.total_episodes),
        "total_frames": int(ds.meta.total_frames),
        "fps": int(ds.meta.fps),
        "keys_and_shapes": keys_and_shapes,
        "labels_count": len(ep_meta),
        "splits_seed_counts": {sp: len(splits["all_seeds"][sp]) for sp in ("train", "val", "test")},
        "splits_episode_counts": {sp: len(v) for sp, v in by_split_eps.items()},
    }

    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            "# Plan B T1 — Dataset Inventory\n\n"
            f"- Total episodes: **{inventory['total_episodes']}** ({inventory['total_frames']} frames @ {inventory['fps']} fps)\n"
            f"- Split pose seeds (train/val/test): `{inventory['splits_seed_counts']}` (zero overlap verified)\n"
            f"- Split episodes (train/val/test): `{inventory['splits_episode_counts']}`\n\n"
            "## Keys & Shapes\n\n"
            f"```json\n{json.dumps(keys_and_shapes, indent=2)}\n```\n",
            encoding="utf-8",
        )
    return inventory


def pack_dataset_archive(
    data_root: Path,
    archive_out: Path,
    *,
    include_subdirs: tuple[str, ...] = ("lerobot_pol", "labels"),
    compress: bool = False,
) -> dict[str, Any]:
    """Pack `lerobot_pol/` + `labels/` into a single `.tar` (fast extract; videos are already H.264)."""
    data_root = Path(data_root)
    archive_out = Path(archive_out)
    archive_out.parent.mkdir(parents=True, exist_ok=True)

    missing = [sub for sub in include_subdirs if not (data_root / sub).exists()]
    if missing:
        raise FileNotFoundError(f"Cannot pack archive; missing subdirectories under {data_root}: {missing}")

    t0 = time.perf_counter()
    mode = "w:gz" if compress else "w"
    tmp_out = archive_out.with_suffix(archive_out.suffix + ".tmp")
    try:
        with tarfile.open(tmp_out, mode) as tf:
            for sub in include_subdirs:
                tf.add(data_root / sub, arcname=sub)
        os.replace(tmp_out, archive_out)
    except BaseException:
        tmp_out.unlink(missing_ok=True)
        raise

    size_bytes = archive_out.stat().st_size
    elapsed = time.perf_counter() - t0
    return {
        "archive": str(archive_out),
        "size_bytes": int(size_bytes),
        "size_gb": round(size_bytes / (1024**3), 3),
        "compressed": bool(compress),
        "elapsed_seconds": round(elapsed, 2),
        "included": list(include_subdirs),
    }


def _rewrite_info_and_stats_for_condition(
    src_lerobot_dir: Path,
    dst_lerobot_dir: Path,
    condition: str,
    *,
    keep_image_keys: tuple[str, ...],
    env_state_dim: int = 0,
) -> None:
    """Filter `meta/info.json` and `meta/stats.json` so `lerobot-train` sees ONLY condition keys."""
    src_meta = src_lerobot_dir / "meta"
    dst_meta = dst_lerobot_dir / "meta"
    dst_meta.mkdir(parents=True, exist_ok=True)

    info = json.loads((src_meta / "info.json").read_text(encoding="utf-8"))
    all_img_keys = [k for k in list(info["features"].keys()) if k.startswith("observation.images.")]
    keep_set = set(keep_image_keys)
    for k in all_img_keys:
        if k not in keep_set:
            info["features"].pop(k, None)
    # Remove observation.ee_pose so policies only receive the exact Plan A/B observation.state
    info["features"].pop("observation.ee_pose", None)
    if condition == "S" and env_state_dim > 0:
        # LeRobot ACT/Diffusion natively expects `observation.environment_state` when no images are provided
        env_names = ["obj_x", "obj_y", "obj_z", "obj_qw", "obj_qx", "obj_qy", "obj_qz", "mesh_bottle", "mesh_glass"]
        info["features"]["observation.environment_state"] = {
            "dtype": "float32",
            "shape": [int(env_state_dim)],
            "names": env_names[:env_state_dim],
        }

    (dst_meta / "info.json").write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")

    if (src_meta / "stats.json").is_file():
        stats = json.loads((src_meta / "stats.json").read_text(encoding="utf-8"))
        for k in all_img_keys:
            if k not in keep_set:
                stats.pop(k, None)
        stats.pop("observation.ee_pose", None)
        (dst_meta / "stats.json").write_text(json.dumps(stats, indent=4) + "\n", encoding="utf-8")

    for item in ("tasks.parquet", "episodes"):
        s_item = src_meta / item
        d_item = dst_meta / item
        if s_item.exists() and not d_item.exists():
            if s_item.is_dir():
                shutil.copytree(s_item, d_item)
            else:
                shutil.copy2(s_item, d_item)


def _copy_filtered_data_parquets(src_data_dir: Path, dst_data_dir: Path) -> None:
    """Copy data parquets dropping `observation.ee_pose` and stale HF schema metadata."""
    import pyarrow.parquet as pq

    for pq_file in sorted(src_data_dir.rglob("*.parquet")):
        rel = pq_file.relative_to(src_data_dir)
        out_pq = dst_data_dir / rel
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        table = pq.read_table(pq_file)
        if "observation.ee_pose" in table.column_names:
            table = table.drop(["observation.ee_pose"])
        table = table.replace_schema_metadata(None)
        pq.write_table(table, out_pq)


def materialize_condition_dataset(
    src_lerobot_dir: Path,
    labels_file: Path,
    out_view_dir: Path,
    condition: str,
    *,
    shuffle_seed: int = 12345,
) -> Path:
    """Build a lightweight local LeRobot v3 condition view for `lerobot-train` subprocess.

    - For C1, C2, C3, C4: symlinks video chunks (near-zero extra disk!), writes clean
      data parquets matching filtered `meta/info.json` + `meta/stats.json`.
    - For S (state-only oracle): writes 7-D `object_pose` from `labels_file` as
      `observation.environment_state` alongside 8-D `observation.state` with zero video keys.
    - For C5 (RGB + shuffled P): re-indexes `observation.images.polar_pol` video metadata
      by mapping every episode to a deterministic donor episode from a DIFFERENT pose seed
      (`donor_seed != sample_seed`).
    """
    cond = str(condition).strip().upper()
    if cond not in CONDITION_SPECS:
        raise ValueError(f"Unknown condition: {condition!r}")
    spec = CONDITION_SPECS[cond]
    assert_safe_augmentations(spec["image_keys"])

    src_lerobot_dir = Path(src_lerobot_dir).resolve()
    out_view_dir = Path(out_view_dir).resolve()
    marker = out_view_dir / ".condition_ready.json"
    if marker.is_file():
        meta_m = json.loads(marker.read_text(encoding="utf-8"))
        if (
            meta_m.get("condition") == cond
            and meta_m.get("src") == str(src_lerobot_dir)
            and meta_m.get("view_schema") == 3
        ):
            return out_view_dir

    if out_view_dir.exists():
        shutil.rmtree(out_view_dir)
    out_view_dir.mkdir(parents=True, exist_ok=True)

    # Link only the required video subdirectories for C1..C5
    if spec["image_keys"]:
        dst_videos = out_view_dir / "videos"
        dst_videos.mkdir(parents=True, exist_ok=True)
        for ik in spec["image_keys"]:
            src_v = src_lerobot_dir / "videos" / ik
            if src_v.exists():
                os.symlink(src_v, dst_videos / ik)

    if cond in ("C1", "C2", "C3", "C4"):
        _copy_filtered_data_parquets(src_lerobot_dir / "data", out_view_dir / "data")
        _rewrite_info_and_stats_for_condition(
            src_lerobot_dir,
            out_view_dir,
            cond,
            keep_image_keys=spec["image_keys"],
        )
    elif cond == "S":
        # Materialize parquet data with `observation.environment_state` = 7-D object_pose
        import pyarrow as pa
        import pyarrow.parquet as pq

        ep_meta = load_episode_metadata(Path(labels_file))
        src_data = src_lerobot_dir / "data"
        dst_data = out_view_dir / "data"
        all_env_states: list[np.ndarray] = []

        for pq_file in sorted(src_data.rglob("*.parquet")):
            rel = pq_file.relative_to(src_data)
            out_pq = dst_data / rel
            out_pq.parent.mkdir(parents=True, exist_ok=True)
            table = pq.read_table(pq_file)
            ep_ids = table.column("episode_index").to_pylist()
            env_poses = []
            for ep_raw in ep_ids:
                ep_i = int(ep_raw[0] if isinstance(ep_raw, list) else ep_raw)
                rec = ep_meta[ep_i]
                mesh_name = str(rec.get("mesh", ""))
                mesh_oh = [1.0, 0.0] if "bottle" in mesh_name else [0.0, 1.0]
                env_poses.append([float(x) for x in rec["object_pose"]] + mesh_oh)
            arr = np.asarray(env_poses, dtype=np.float32)
            all_env_states.append(arr)
            if "observation.ee_pose" in table.column_names:
                table = table.drop(["observation.ee_pose"])
            env_col = pa.array(env_poses, type=pa.list_(pa.float32(), arr.shape[1]))
            table = table.append_column("observation.environment_state", env_col)
            table = table.replace_schema_metadata(None)
            pq.write_table(table, out_pq)

        _rewrite_info_and_stats_for_condition(
            src_lerobot_dir,
            out_view_dir,
            cond,
            keep_image_keys=(),
            env_state_dim=9,
        )
        # Add observation.environment_state stats for normalization
        stats_path = out_view_dir / "meta" / "stats.json"
        if stats_path.is_file() and all_env_states:
            cat = np.concatenate(all_env_states, axis=0)
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            stats["observation.environment_state"] = {
                "min": cat.min(axis=0).tolist(),
                "max": cat.max(axis=0).tolist(),
                "mean": cat.mean(axis=0).tolist(),
                "std": np.maximum(cat.std(axis=0), 1e-6).tolist(),
                "count": [int(cat.shape[0])],
            }
            stats_path.write_text(json.dumps(stats, indent=4) + "\n", encoding="utf-8")
    elif cond == "C5":
        # Swap polar_pol video pointers in meta/episodes/*.parquet to a donor episode with a DIFFERENT pose seed
        import pyarrow as pa
        import pyarrow.parquet as pq

        _copy_filtered_data_parquets(src_lerobot_dir / "data", out_view_dir / "data")
        _rewrite_info_and_stats_for_condition(
            src_lerobot_dir,
            out_view_dir,
            cond,
            keep_image_keys=spec["image_keys"],
        )
        ep_meta = load_episode_metadata(Path(labels_file))
        rng = np.random.default_rng(int(shuffle_seed))

        ep_dir = out_view_dir / "meta" / "episodes"
        ep_parquets = sorted(ep_dir.rglob("*.parquet"))
        pol_cols = [
            "videos/observation.images.polar_pol/chunk_index",
            "videos/observation.images.polar_pol/file_index",
            "videos/observation.images.polar_pol/from_timestamp",
            "videos/observation.images.polar_pol/to_timestamp",
        ]
        all_rows: dict[int, dict[str, Any]] = {}
        for pf in ep_parquets:
            tbl = pq.read_table(pf)
            if not all(c in tbl.column_names for c in pol_cols):
                continue
            d = tbl.to_pydict()
            for i, ep_i in enumerate(d["episode_index"]):
                all_rows[int(ep_i)] = {c: d[c][i] for c in pol_cols}

        all_ep_ids = sorted(all_rows.keys())
        donor_by_ep: dict[int, int] = {}
        for ep_i in all_ep_ids:
            my_seed = int(ep_meta[ep_i]["seed"]) if ep_i in ep_meta else ep_i
            cands = [e for e in all_ep_ids if (int(ep_meta[e]["seed"]) if e in ep_meta else e) != my_seed]
            if not cands:
                raise ValueError("C5 requires at least 2 distinct pose seeds to shuffle polar_pol.")
            donor_by_ep[ep_i] = int(cands[int(rng.integers(0, len(cands)))])

        for pf in ep_parquets:
            tbl = pq.read_table(pf)
            if not all(c in tbl.column_names for c in pol_cols):
                continue
            d = tbl.to_pydict()
            for c in pol_cols:
                new_vals = [all_rows[donor_by_ep[int(ep_i)]][c] for ep_i in d["episode_index"]]
                idx_c = tbl.schema.get_field_index(c)
                tbl = tbl.set_column(idx_c, c, pa.array(new_vals, type=tbl.schema.field(idx_c).type))
            pq.write_table(tbl, pf)

        (out_view_dir / "c5_donor_map.json").write_text(
            json.dumps({str(k): v for k, v in donor_by_ep.items()}, indent=2) + "\n",
            encoding="utf-8",
        )

    marker.write_text(
        json.dumps(
            {
                "condition": cond,
                "src": str(src_lerobot_dir),
                "view_schema": 3,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return out_view_dir
