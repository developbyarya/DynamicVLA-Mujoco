"""Plan C (SmolVLA) condition views, polarization encodings, and anti-leakage guards.

Fixed camera mapping (Plan C Rule 2):
  - wrist  -> observation.images.camera1 (always RGB)
  - polar  -> observation.images.camera2 (swapped per condition: RGB / V3a raw / V3b HSV / V5 shuffled)
  - global -> observation.images.camera3 (always RGB)

Conditions:
  - V1  : RGB baseline                (wrist_rgb, polar_rgb, global_rgb)
  - V3a : Polarization raw channels   (wrist_rgb, polar_pol [DoLP, 0.5*sin2t+0.5, 0.5*cos2t+0.5], global_rgb)
  - V3b : Polarization pseudo-color   (wrist_rgb, HSV->RGB [H=2*AoLP, S=DoLP, V=norm_intensity], global_rgb)
  - V5  : Shuffled polarization       (wrist_rgb, V3a polar_pol from a DIFFERENT pose seed, global_rgb)

Rules enforced here:
  - Never modifies the stored LeRobot dataset in place; always writes a derived view.
  - Drops privileged / unused state (`observation.ee_pose`, never exposes `object_pose`).
  - Recomputes `meta/stats.json` strictly on the TRAINING split episodes only.
  - Hard guard rejects any color jitter, hue shift, or channel mixing on the polar slot (`camera2`).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from polgrasp.data import (
    _copy_filtered_data_parquets,
    _rewrite_info_and_stats_for_condition,
    load_episode_metadata,
    split_episode_ids,
)

VLA_INSTRUCTION_DEFAULT: str = "pick up the object"

VLA_CAMERA_SLOTS: dict[str, str] = {
    "wrist": "observation.images.camera1",
    "polar": "observation.images.camera2",
    "global": "observation.images.camera3",
}

VLA_CONDITION_SPECS: dict[str, dict[str, Any]] = {
    "V1": {
        "role": "rgb_baseline",
        "polar_source_key": "observation.images.polar_rgb",
        "image_keys": (
            "observation.images.wrist_rgb",
            "observation.images.polar_rgb",
            "observation.images.global_rgb",
        ),
        "shuffle_pol": False,
        "hsv_encode": False,
    },
    "V3a": {
        "role": "pol_raw_channels",
        "polar_source_key": "observation.images.polar_pol",
        "image_keys": (
            "observation.images.wrist_rgb",
            "observation.images.polar_pol",
            "observation.images.global_rgb",
        ),
        "shuffle_pol": False,
        "hsv_encode": False,
    },
    "V3b": {
        "role": "pol_hsv_pseudocolor",
        "polar_source_key": "observation.images.polar_pol_hsv",
        "image_keys": (
            "observation.images.wrist_rgb",
            "observation.images.polar_pol_hsv",
            "observation.images.global_rgb",
        ),
        "shuffle_pol": False,
        "hsv_encode": True,
    },
    "V5": {
        "role": "pol_shuffled_control",
        "polar_source_key": "observation.images.polar_pol",
        "image_keys": (
            "observation.images.wrist_rgb",
            "observation.images.polar_pol",
            "observation.images.global_rgb",
        ),
        "shuffle_pol": True,
        "hsv_encode": False,
    },
}

FORBIDDEN_POLAR_TRANSFORMS: frozenset[str] = frozenset(
    {
        "colorjitter",
        "color_jitter",
        "hue",
        "saturation",
        "brightness",
        "contrast",
        "channel_shuffle",
        "channel_mix",
        "random_channel_permutation",
    }
)


def build_vla_rename_map(condition: str) -> dict[str, str]:
    """Return the exact `lerobot-train --rename_map` dict for a Plan C condition."""
    cond = str(condition).strip()
    if cond not in VLA_CONDITION_SPECS:
        raise ValueError(f"Unknown Plan C VLA condition: {condition!r}")
    polar_key = VLA_CONDITION_SPECS[cond]["polar_source_key"]
    return {
        "observation.images.wrist_rgb": "observation.images.camera1",
        polar_key: "observation.images.camera2",
        "observation.images.global_rgb": "observation.images.camera3",
    }


def assert_safe_vla_augmentations(config_or_transforms: Any) -> None:
    """Enforce Plan C Rule 2: no color jitter, hue shift, or channel mixing on the polar slot."""
    if not config_or_transforms:
        return
    if isinstance(config_or_transforms, dict):
        aug = config_or_transforms.get("augmentation") or config_or_transforms.get("image_transforms") or config_or_transforms
        if isinstance(aug, dict):
            if aug.get("enable") is False:
                return
            if aug.get("enable_color_jitter_on_polar") is True:
                raise ValueError("Plan C violation: color jitter enabled on polar slot (camera2).")
            tfs = aug.get("tfs") or aug.get("transforms") or {}
            excluded = set(aug.get("exclude_keys") or aug.get("color_jitter_forbidden_keys") or [])
            polar_keys = {
                "observation.images.camera2",
                "observation.images.polar_pol",
                "observation.images.polar_pol_hsv",
            }
            if isinstance(tfs, dict):
                names = [k.lower() for k in tfs.keys()] + [
                    str(v.get("type", "")).lower() for v in tfs.values() if isinstance(v, dict)
                ]
            elif isinstance(tfs, (list, tuple)):
                names = [str(x).lower() for x in tfs]
            else:
                names = []
            has_color_tf = any(any(bad in n for bad in FORBIDDEN_POLAR_TRANSFORMS) for n in names)
            if has_color_tf and not (polar_keys & excluded):
                raise ValueError(
                    "Plan C violation: color/hue/channel transform enabled without excluding the polar slot."
                )
    elif isinstance(config_or_transforms, (list, tuple, set)):
        for item in config_or_transforms:
            low = str(item).lower()
            if any(bad in low for bad in FORBIDDEN_POLAR_TRANSFORMS):
                raise ValueError(f"Plan C violation: forbidden transform {item!r} on polar slot.")


def encode_pol_hsv_rgb(polar_pol_u8: np.ndarray, polar_rgb_u8: np.ndarray) -> np.ndarray:
    """Convert raw polarimetric encoding + intensity RGB into Plan C V3b HSV->RGB uint8.

    Mapping (Plan C):
      - Hue (H in [0, 1))        = (2 * AoLP) / (2 * pi) — wraps smoothly across 180 deg AoLP
      - Saturation (S in [0, 1]) = DoLP
      - Value (V in [0, 1])      = Rec.601 normalized luminance of `polar_rgb_u8`

    Used identically at dataset-view generation time and during closed-loop MuJoCo evaluation.
    """
    pol = np.asarray(polar_pol_u8, dtype=np.float32)
    rgb = np.asarray(polar_rgb_u8, dtype=np.float32)
    if pol.ndim != 3 or pol.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 polar_pol_u8, got {pol.shape}")
    if rgb.shape != pol.shape:
        raise ValueError(f"Shape mismatch: polar_pol={pol.shape} vs polar_rgb={rgb.shape}")

    dolp = np.clip(pol[..., 0] / 255.0, 0.0, 1.0)
    sin2t = np.clip((pol[..., 1] / 255.0 - 0.5) * 2.0, -1.0, 1.0)
    cos2t = np.clip((pol[..., 2] / 255.0 - 0.5) * 2.0, -1.0, 1.0)

    two_theta = np.mod(np.arctan2(sin2t, cos2t), 2.0 * np.pi)
    h = two_theta / (2.0 * np.pi)  # [0, 1)
    s = dolp
    v = np.clip((0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0, 0.0, 1.0)

    # Vectorized HSV -> RGB conversion (zero OpenCV/PIL dependency)
    h6 = h * 6.0
    sector = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    r = np.empty_like(v)
    g = np.empty_like(v)
    b = np.empty_like(v)

    m0 = sector == 0
    m1 = sector == 1
    m2 = sector == 2
    m3 = sector == 3
    m4 = sector == 4
    m5 = sector == 5

    r[m0], g[m0], b[m0] = v[m0], t[m0], p[m0]
    r[m1], g[m1], b[m1] = q[m1], v[m1], p[m1]
    r[m2], g[m2], b[m2] = p[m2], v[m2], t[m2]
    r[m3], g[m3], b[m3] = p[m3], q[m3], v[m3]
    r[m4], g[m4], b[m4] = t[m4], p[m4], v[m4]
    r[m5], g[m5], b[m5] = v[m5], p[m5], q[m5]

    out = np.stack([r, g, b], axis=-1)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def _generate_hsv_videos_for_v3b(src_lerobot_dir: Path, dst_video_dir: Path) -> None:
    """Decode `polar_pol` + `polar_rgb` MP4s and encode lossless-grade `polar_pol_hsv` MP4s.

    Note: In LeRobot v3, `polar_pol` (CRF 6 yuv444p) and `polar_rgb` can have different MP4
    shard counts (e.g. 40 vs 4 files) while containing the exact same sequential frames.
    We therefore stream `polar_rgb` continuously across its sorted shards and write output
    shards matching `polar_pol`'s exact chunk/file layout so `episodes/*.parquet` indices match.
    """
    import av

    src_pol_root = src_lerobot_dir / "videos" / "observation.images.polar_pol"
    src_rgb_root = src_lerobot_dir / "videos" / "observation.images.polar_rgb"
    if not src_pol_root.is_dir() or not src_rgb_root.is_dir():
        raise FileNotFoundError(f"Missing polar_pol or polar_rgb videos under {src_lerobot_dir / 'videos'}")

    pol_files = sorted(src_pol_root.rglob("*.mp4"))
    rgb_files = sorted(src_rgb_root.rglob("*.mp4"))
    if not pol_files or not rgb_files:
        raise FileNotFoundError("Empty polar_pol or polar_rgb video directories")

    if all((dst_video_dir / p.relative_to(src_pol_root)).is_file() for p in pol_files):
        return

    def _iter_rgb_frames():
        for rgb_mp4 in rgb_files:
            with av.open(str(rgb_mp4)) as c_rgb:
                for f_rgb in c_rgb.decode(video=0):
                    yield f_rgb.to_ndarray(format="rgb24")

    rgb_iter = _iter_rgb_frames()
    total_pol = 0
    for pol_mp4 in pol_files:
        rel = pol_mp4.relative_to(src_pol_root)
        out_mp4 = dst_video_dir / rel
        out_mp4.parent.mkdir(parents=True, exist_ok=True)

        with av.open(str(pol_mp4)) as c_pol:
            s_pol = c_pol.streams.video[0]
            fps = int(round(float(s_pol.average_rate or 20)))
            w, h = int(s_pol.width), int(s_pol.height)

            tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
            with av.open(str(tmp_mp4), mode="w") as c_out:
                out_stream = c_out.add_stream("libx264", rate=fps)
                out_stream.width = w
                out_stream.height = h
                out_stream.pix_fmt = "yuv444p"
                out_stream.options = {"crf": "8", "g": "2", "preset": "veryfast"}

                for f_pol in c_pol.decode(video=0):
                    try:
                        rgb_arr = next(rgb_iter)
                    except StopIteration as exc:
                        raise RuntimeError(
                            f"polar_rgb stream ended early at frame {total_pol} while processing {pol_mp4}"
                        ) from exc
                    hsv_rgb = encode_pol_hsv_rgb(f_pol.to_ndarray(format="rgb24"), rgb_arr)
                    vf = av.VideoFrame.from_ndarray(hsv_rgb, format="rgb24")
                    for pkt in out_stream.encode(vf):
                        c_out.mux(pkt)
                    total_pol += 1
                for pkt in out_stream.encode():
                    c_out.mux(pkt)
            os.replace(tmp_mp4, out_mp4)


def _compute_train_only_stats(
    view_dir: Path,
    train_episode_ids: Iterable[int],
    image_keys: tuple[str, ...],
    *,
    sample_stride: int = 10,
) -> dict[str, Any]:
    """Recompute normalization stats strictly on the TRAINING split (Plan C anti-leakage)."""
    import pyarrow.parquet as pq

    train_set = set(int(e) for e in train_episode_ids)
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []

    for pq_file in sorted((view_dir / "data").rglob("*.parquet")):
        tbl = pq.read_table(pq_file)
        ep_ids = tbl.column("episode_index").to_pylist()
        mask = [int(e[0] if isinstance(e, list) else e) in train_set for e in ep_ids]
        if not any(mask):
            continue
        idx = [i for i, keep in enumerate(mask) if keep]
        st_col = tbl.column("observation.state").to_pylist()
        ac_col = tbl.column("action").to_pylist()
        states.append(np.asarray([st_col[i] for i in idx], dtype=np.float32))
        actions.append(np.asarray([ac_col[i] for i in idx], dtype=np.float32))

    def _vec_stats(arr: np.ndarray) -> dict[str, Any]:
        return {
            "min": arr.min(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
            "mean": arr.mean(axis=0).tolist(),
            "std": np.maximum(arr.std(axis=0), 1e-6).tolist(),
            "count": [int(arr.shape[0])],
        }

    stats_path = view_dir / "meta" / "stats.json"
    stats: dict[str, Any] = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    if states:
        stats["observation.state"] = _vec_stats(np.concatenate(states, axis=0))
    if actions:
        stats["action"] = _vec_stats(np.concatenate(actions, axis=0))

    # For V3b polar_pol_hsv (or missing image key), compute per-channel [0, 1] RGB stats over train videos
    for ik in image_keys:
        if ik in stats and ik != "observation.images.polar_pol_hsv":
            continue
        vid_root = view_dir / "videos" / ik
        if not vid_root.is_dir():
            continue
        try:
            import av
        except ImportError:
            continue
        c_sum = np.zeros(3, dtype=np.float64)
        c_sq = np.zeros(3, dtype=np.float64)
        c_min = np.ones(3, dtype=np.float64)
        c_max = np.zeros(3, dtype=np.float64)
        n_frames = 0
        for mp4 in sorted(vid_root.rglob("*.mp4")):
            with av.open(str(mp4)) as cont:
                for fi, frame in enumerate(cont.decode(video=0)):
                    if fi % max(1, sample_stride) != 0:
                        continue
                    arr = frame.to_ndarray(format="rgb24").astype(np.float64) / 255.0
                    c_sum += arr.mean(axis=(0, 1))
                    c_sq += (arr ** 2).mean(axis=(0, 1))
                    c_min = np.minimum(c_min, arr.min(axis=(0, 1)))
                    c_max = np.maximum(c_max, arr.max(axis=(0, 1)))
                    n_frames += 1
        if n_frames > 0:
            mean = c_sum / n_frames
            var = np.maximum(c_sq / n_frames - mean ** 2, 1e-6)
            std = np.sqrt(var)
            stats[ik] = {
                "min": c_min.reshape(3, 1, 1).tolist(),
                "max": c_max.reshape(3, 1, 1).tolist(),
                "mean": mean.reshape(3, 1, 1).tolist(),
                "std": std.reshape(3, 1, 1).tolist(),
                "count": [int(n_frames)],
            }

    stats_path.write_text(json.dumps(stats, indent=4) + "\n", encoding="utf-8")
    return stats


def _build_v5_donor_map(ep_meta: dict[int, dict[str, Any]], shuffle_seed: int = 2026) -> dict[int, int]:
    """Deterministic donor map for V5 where donor_seed != sample_seed for every episode."""
    rng = np.random.default_rng(int(shuffle_seed))
    ep_ids = sorted(ep_meta.keys())
    by_mesh_mat: dict[tuple[str, str], list[int]] = {}
    for eid in ep_ids:
        rec = ep_meta[eid]
        key = (str(rec.get("mesh", "")), str(rec.get("material", "")))
        by_mesh_mat.setdefault(key, []).append(eid)

    donor_map: dict[int, int] = {}
    for _key, group in by_mesh_mat.items():
        if len(group) < 2:
            raise ValueError(f"V5 needs >= 2 distinct pose seeds per group, got {len(group)}")
        shuffled = list(group)
        for _attempt in range(64):
            rng.shuffle(shuffled)
            if all(ep_meta[a]["seed"] != ep_meta[b]["seed"] for a, b in zip(group, shuffled)):
                break
        else:
            # Guaranteed derangement by cyclic shift
            shuffled = group[1:] + group[:1]
        for a, b in zip(group, shuffled):
            if ep_meta[a]["seed"] == ep_meta[b]["seed"]:
                raise RuntimeError(f"V5 donor seed collision on episode {a} -> {b}")
            donor_map[a] = b
    return donor_map


def materialize_vla_condition_dataset(
    src_lerobot_dir: Path,
    labels_file: Path,
    splits_file: Path,
    out_view_dir: Path,
    condition: str,
    *,
    shuffle_seed: int = 2026,
) -> Path:
    """Build a derived LeRobot v3 condition view for Plan C SmolVLA (`V1`, `V3a`, `V3b`, `V5`).

    Never modifies `src_lerobot_dir`. Recomputes train-only stats in `meta/stats.json`.
    """
    cond = str(condition).strip()
    if cond not in VLA_CONDITION_SPECS:
        raise ValueError(f"Unknown Plan C VLA condition: {condition!r}")
    spec = VLA_CONDITION_SPECS[cond]

    src_lerobot_dir = Path(src_lerobot_dir).resolve()
    out_view_dir = Path(out_view_dir).resolve()
    marker = out_view_dir / ".vla_condition_ready.json"
    if marker.is_file():
        m = json.loads(marker.read_text(encoding="utf-8"))
        if m.get("condition") == cond and m.get("src") == str(src_lerobot_dir) and m.get("schema") == 1:
            return out_view_dir

    if out_view_dir.exists():
        shutil.rmtree(out_view_dir)
    out_view_dir.mkdir(parents=True, exist_ok=True)

    dst_videos = out_view_dir / "videos"
    dst_videos.mkdir(parents=True, exist_ok=True)
    for ik in spec["image_keys"]:
        if ik == "observation.images.polar_pol_hsv":
            _generate_hsv_videos_for_v3b(src_lerobot_dir, dst_videos / ik)
        else:
            src_v = src_lerobot_dir / "videos" / ik
            if src_v.exists():
                os.symlink(src_v, dst_videos / ik)

    _copy_filtered_data_parquets(src_lerobot_dir / "data", out_view_dir / "data")
    _rewrite_info_and_stats_for_condition(
        src_lerobot_dir,
        out_view_dir,
        cond,
        keep_image_keys=spec["image_keys"],
    )

    if cond == "V3b":
        # Register observation.images.polar_pol_hsv in info.json & episodes/*.parquet from polar_pol schema
        import pyarrow.parquet as pq

        info_p = out_view_dir / "meta" / "info.json"
        info = json.loads(info_p.read_text(encoding="utf-8"))
        src_info = json.loads((src_lerobot_dir / "meta" / "info.json").read_text(encoding="utf-8"))
        info["features"]["observation.images.polar_pol_hsv"] = dict(
            src_info["features"]["observation.images.polar_pol"]
        )
        info_p.write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")

        ep_dir = out_view_dir / "meta" / "episodes"
        for ep_pq in sorted(ep_dir.rglob("*.parquet")):
            tbl = pq.read_table(ep_pq)
            new_names = [
                c.replace("observation.images.polar_pol", "observation.images.polar_pol_hsv")
                for c in tbl.column_names
            ]
            tbl = tbl.rename_columns(new_names).replace_schema_metadata(None)
            pq.write_table(tbl, ep_pq)

    if cond == "V5":
        import pyarrow as pa
        import pyarrow.parquet as pq

        ep_meta = load_episode_metadata(Path(labels_file))
        donor_map = _build_v5_donor_map(ep_meta, shuffle_seed=shuffle_seed)
        ep_dir = out_view_dir / "meta" / "episodes"
        pol_prefix = "videos/observation.images.polar_pol/"
        # Read all episode rows across parquets so donors can cross chunk boundaries
        all_rows: dict[int, dict[str, Any]] = {}
        pq_files = sorted(ep_dir.rglob("*.parquet"))
        tables: list[tuple[Path, Any]] = []
        for ep_pq in pq_files:
            tbl = pq.read_table(ep_pq)
            tables.append((ep_pq, tbl))
            rows = tbl.to_pylist()
            for r in rows:
                all_rows[int(r["episode_index"])] = r
        pol_cols = [c for c in tables[0][1].column_names if c.startswith(pol_prefix)] if tables else []
        for ep_pq, tbl in tables:
            cols_dict = {c: tbl.column(c).to_pylist() for c in tbl.column_names}
            eids = cols_dict["episode_index"]
            for pc in pol_cols:
                cols_dict[pc] = [all_rows[donor_map[int(e)]][pc] for e in eids]
            new_tbl = pa.table(cols_dict).replace_schema_metadata(None)
            pq.write_table(new_tbl, ep_pq)
        (out_view_dir / "v5_donor_map.json").write_text(
            json.dumps({str(k): int(v) for k, v in donor_map.items()}, indent=2) + "\n",
            encoding="utf-8",
        )

    train_eps = split_episode_ids(Path(labels_file), Path(splits_file), "train")
    _compute_train_only_stats(out_view_dir, train_eps, spec["image_keys"])

    marker.write_text(
        json.dumps(
            {
                "condition": cond,
                "src": str(src_lerobot_dir),
                "schema": 1,
                "rename_map": build_vla_rename_map(cond),
                "train_episodes": len(train_eps),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return out_view_dir
