#!/usr/bin/env python3
"""Collect wrist-camera RGB-D videos from `sim.py`'s ConveyorEnv across object-count settings.

Key guarantees:
- Directly leverages `sim.ConveyorEnv` (no duplicated environment XML/physics).
- Runs across configurable maximum simultaneous object counts (`n_pool`).
- Strictly preserves `conveyor.length` and `conveyor.width` untouched from `configs/default.yaml`
  (or the specified `--sim-config`).
- Captures synchronized RGB (`rgb.mp4`) and metric Depth (`depth.mkv` lossless 16-bit FFV1,
  `depth.npz`, or 16-bit PNGs, plus playable `depth_vis.mp4`) from `wrist_cam`, along with
  camera intrinsics, telemetry, and episode/dataset manifests.

Examples:
  # Run with the default multi-object-count YAML configuration
  python data_collection/collect_rgbd.py

  # Run custom maximum object counts from CLI (conveyor length & width remain untouched)
  python data_collection/collect_rgbd.py --max-objects 1 3 5 10 --episodes 2 --duration 15

  # Sweep the arm while recording dense scanned objects at 480x360 @ 30 FPS
  python data_collection/collect_rgbd.py --max-objects 2 6 12 --motion sweep \\
      --objects Cup Bowl --object-scale 0.65 --width 480 --height 360 --fps 30
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_collection.drive_uploader import (
    DriveUploadConfig,
    add_drive_upload_args,
    extract_drive_cli_overrides,
    resolve_drive_upload_config,
    upload_to_drive,
    validate_drive_ready,
)
from data_collection.io_utils import (
    RGBDEpisodeWriter,
    SEG_BACKGROUND,
    SEG_CONVEYOR,
    SEG_LABEL_SPEC,
    SEG_OBJECT_OFFSET,
    SEG_ROBOT,
    SEG_STATIC,
    VALID_COLORMAPS,
    VALID_DEPTH_FORMATS,
)
from sim_config import DEFAULT_CONFIG_PATH, load_config, resolve_path

DEFAULT_COLLECTION_CONFIG_PATH = SCRIPT_DIR / "config.yaml"
VALID_MOTIONS = ("home", "demo", "sweep", "random_hover")
FORBIDDEN_CONVEYOR_KEYS = frozenset(
    {
        "belt_length",
        "belt_width",
        "conveyor_length",
        "conveyor_width",
        "length",
        "width",
    }
)


@dataclass(frozen=True)
class ObjectCountScenario:
    """Configuration for one maximum-object-count collection setting (`n_pool`)."""

    name: str
    max_objects: int
    episodes: int
    duration: float
    warmup_seconds: float
    batch_size: tuple[int, int] | None = None
    spawn_interval: float | None = None
    belt_speed: float | None = None
    objects: list[str] | None = None
    object_scale: float | None = None


@dataclass(frozen=True)
class CollectionPlan:
    """Fully resolved, validated data collection plan."""

    sim_config_path: Path
    locked_belt_length: float
    locked_belt_width: float
    output_dir: Path
    fps: float
    base_seed: int
    skip_existing: bool
    width: int
    height: int
    depth_format: str
    depth_scale: float
    save_depth_vis: bool
    depth_min_m: float
    depth_max_m: float
    depth_vis_colormap: str
    save_side_by_side: bool
    save_segmentation: bool
    save_seg_vis: bool
    strip_gripper_from_depth: bool
    motion: str
    scanned_root: Path | None
    n_distinct: int | None
    max_extent: float | None
    object_mass: float | None
    collision: str | None
    scenarios: list[ObjectCountScenario]
    drive_upload: DriveUploadConfig = DriveUploadConfig()


def parse_max_objects_args(values: list[str] | str) -> list[int]:
    """Parse `--max-objects` values such as `['1', '3', '5']` or `['1,3,5', '10']`."""
    if isinstance(values, str):
        values = [values]
    counts: list[int] = []
    for item in values:
        for part in str(item).split(","):
            part = part.strip()
            if not part:
                continue
            n = int(part)
            if n < 0:
                raise ValueError(f"max_objects must be >= 0, got {n}")
            counts.append(n)
    if not counts:
        raise ValueError("At least one max_objects count must be provided.")
    return counts


def parse_batch_size_opt(value: Any) -> tuple[int, int] | None:
    """Parse optional batch_size ('N', 'MIN,MAX', int, or [MIN, MAX]) -> (min, max) or None."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, np.integer)):
        n = int(value)
        if n < 1:
            raise ValueError(f"batch_size must be >= 1, got {value!r}")
        return (n, n)
    if isinstance(value, (tuple, list)):
        if len(value) == 1:
            n = int(value[0])
            if n < 1:
                raise ValueError(f"batch_size must be >= 1, got {value!r}")
            return (n, n)
        if len(value) == 2:
            lo, hi = int(value[0]), int(value[1])
            if 1 <= lo <= hi:
                return (lo, hi)
        raise ValueError(f"Invalid batch_size {value!r}; expected [N] or [MIN, MAX] with 1 <= MIN <= MAX.")
    parts = [int(p.strip()) for p in str(value).split(",") if p.strip()]
    if len(parts) == 1 and parts[0] >= 1:
        return (parts[0], parts[0])
    if len(parts) == 2 and 1 <= parts[0] <= parts[1]:
        return (parts[0], parts[1])
    raise ValueError(f"Invalid batch_size {value!r}; use 'N' or 'MIN,MAX'.")


def parse_objects_opt(values: Any) -> list[str] | None:
    """Parse optional object names list or comma-separated string."""
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    out: list[str] = []
    for item in values:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out or None


def _assert_no_conveyor_dim_overrides(mapping: dict[str, Any], context: str) -> None:
    """Reject any attempt to override conveyor length or width."""
    bad = sorted(k for k in mapping if str(k).strip().lower() in FORBIDDEN_CONVEYOR_KEYS)
    if bad:
        raise ValueError(
            f"Conveyor length and width must remain untouched and cannot be overridden "
            f"(found forbidden key(s) {bad} in {context})."
        )


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            f"PyYAML is required to load {path}. Install it with `pip install pyyaml`."
        ) from exc
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Collection config {path} must be a YAML mapping.")
    return data


def _resolve_config_relative(path_value: str | Path, base_dir: Path) -> Path:
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def build_collection_plan(
    config_path: str | Path | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> CollectionPlan:
    """Load YAML config (if provided) + CLI overrides into a validated `CollectionPlan`."""
    overrides = dict(cli_overrides or {})
    raw: dict[str, Any] = {}
    base_dir = SCRIPT_DIR

    if config_path is not None:
        cfg_file = Path(config_path).expanduser().resolve()
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Collection config file not found: {cfg_file}")
        raw = _read_yaml(cfg_file)
        base_dir = cfg_file.parent
    elif DEFAULT_COLLECTION_CONFIG_PATH.is_file():
        raw = _read_yaml(DEFAULT_COLLECTION_CONFIG_PATH)
        base_dir = DEFAULT_COLLECTION_CONFIG_PATH.parent

    if "conveyor" in raw:
        conv_block = raw["conveyor"]
        if isinstance(conv_block, dict):
            _assert_no_conveyor_dim_overrides(conv_block, "config.conveyor")
        elif conv_block is not None:
            raise ValueError("Conveyor length and width must remain untouched (`conveyor` block is disallowed).")

    env_overrides = dict(raw.get("env_overrides") or {})
    _assert_no_conveyor_dim_overrides(env_overrides, "config.env_overrides")

    # Resolve base sim.py configuration (conveyor.length and conveyor.width come strictly from here)
    sim_cfg_ref = overrides.get("sim_config") or raw.get("sim_config")
    if sim_cfg_ref:
        sim_cfg_path = resolve_path(sim_cfg_ref, base_dir)
        if sim_cfg_path is None or not sim_cfg_path.is_file():
            raise FileNotFoundError(f"Base sim config not found: {sim_cfg_ref!r}")
    else:
        sim_cfg_path = DEFAULT_CONFIG_PATH

    base_sim_cfg, sim_cfg_dir = load_config(str(sim_cfg_path))
    locked_belt_length = float(base_sim_cfg["conveyor"]["length"])
    locked_belt_width = float(base_sim_cfg["conveyor"]["width"])

    coll_cfg = dict(raw.get("collection") or {})
    cam_cfg = dict(raw.get("camera") or {})
    robot_cfg = dict(raw.get("robot") or {})

    # Output directory
    if overrides.get("output_dir") is not None:
        output_dir = Path(overrides["output_dir"]).expanduser().resolve()
    else:
        out_raw = raw.get("output_dir", "output")
        output_dir = _resolve_config_relative(out_raw, base_dir)

    # Collection timing & seed
    default_episodes = int(
        overrides["episodes"]
        if overrides.get("episodes") is not None
        else coll_cfg.get("episodes_per_setting", 2)
    )
    default_duration = float(
        overrides["duration"]
        if overrides.get("duration") is not None
        else coll_cfg.get("duration", 20.0)
    )
    default_warmup = float(
        overrides["warmup_seconds"]
        if overrides.get("warmup_seconds") is not None
        else coll_cfg.get("warmup_seconds", 0.0)
    )
    fps = float(overrides["fps"] if overrides.get("fps") is not None else coll_cfg.get("fps", 30.0))
    base_seed = int(
        overrides["seed"] if overrides.get("seed") is not None else coll_cfg.get("seed", 0)
    )
    skip_existing = bool(
        overrides["skip_existing"]
        if overrides.get("skip_existing") is not None
        else coll_cfg.get("skip_existing", False)
    )

    if default_episodes < 1:
        raise ValueError(f"episodes must be >= 1, got {default_episodes}")
    if default_duration <= 0.0:
        raise ValueError(f"duration must be > 0, got {default_duration}")
    if default_warmup < 0.0:
        raise ValueError(f"warmup_seconds must be >= 0, got {default_warmup}")
    if fps <= 0.0:
        raise ValueError(f"fps must be > 0, got {fps}")

    # Camera & depth settings (default resolution falls back to base sim config)
    sim_cam_cfg = base_sim_cfg["camera"]
    wrist_sub = sim_cam_cfg.get("wrist") or {}
    sim_wrist_w = int(wrist_sub.get("width") or sim_cam_cfg["width"])
    sim_wrist_h = int(wrist_sub.get("height") or sim_cam_cfg["height"])

    width = int(
        overrides["width"]
        if overrides.get("width") is not None
        else (cam_cfg.get("width") or sim_wrist_w)
    )
    height = int(
        overrides["height"]
        if overrides.get("height") is not None
        else (cam_cfg.get("height") or sim_wrist_h)
    )
    offw = int(base_sim_cfg["simulation"]["offwidth"])
    offh = int(base_sim_cfg["simulation"]["offheight"])
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid camera resolution: {width}x{height}")
    if width > offw or height > offh:
        raise ValueError(
            f"Requested wrist_cam resolution {width}x{height} exceeds MuJoCo offscreen "
            f"framebuffer {offw}x{offh} configured in {sim_cfg_path}."
        )

    depth_format = str(
        overrides["depth_format"]
        if overrides.get("depth_format") is not None
        else cam_cfg.get("depth_format", "mkv")
    ).strip().lower()
    if depth_format not in VALID_DEPTH_FORMATS:
        raise ValueError(f"Invalid depth_format {depth_format!r}. Choose from {VALID_DEPTH_FORMATS}.")

    depth_scale = float(
        overrides["depth_scale"]
        if overrides.get("depth_scale") is not None
        else cam_cfg.get("depth_scale", 0.001)
    )
    save_depth_vis = bool(
        overrides["save_depth_vis"]
        if overrides.get("save_depth_vis") is not None
        else cam_cfg.get("save_depth_vis", True)
    )
    depth_min_m = float(
        overrides["depth_min_m"]
        if overrides.get("depth_min_m") is not None
        else cam_cfg.get("depth_min_m", 0.05)
    )
    depth_max_m = float(
        overrides["depth_max_m"]
        if overrides.get("depth_max_m") is not None
        else cam_cfg.get("depth_max_m", 0.85)
    )
    depth_vis_colormap = str(
        overrides["depth_vis_colormap"]
        if overrides.get("depth_vis_colormap") is not None
        else cam_cfg.get("depth_vis_colormap", "gray")
    ).strip().lower()
    if depth_vis_colormap not in VALID_COLORMAPS:
        raise ValueError(
            f"Invalid depth_vis_colormap {depth_vis_colormap!r}. Choose from {VALID_COLORMAPS}."
        )
    save_side_by_side = bool(
        overrides["save_side_by_side"]
        if overrides.get("save_side_by_side") is not None
        else cam_cfg.get("save_side_by_side", False)
    )
    save_segmentation = bool(
        overrides["save_segmentation"]
        if overrides.get("save_segmentation") is not None
        else cam_cfg.get("save_segmentation", True)
    )
    save_seg_vis = bool(
        overrides["save_seg_vis"]
        if overrides.get("save_seg_vis") is not None
        else cam_cfg.get("save_seg_vis", True)
    )
    strip_gripper_from_depth = bool(
        overrides["strip_gripper_from_depth"]
        if overrides.get("strip_gripper_from_depth") is not None
        else cam_cfg.get("strip_gripper_from_depth", True)
    )

    # Robot motion
    motion = str(
        overrides["motion"]
        if overrides.get("motion") is not None
        else robot_cfg.get("motion", "home")
    ).strip().lower()
    if motion not in VALID_MOTIONS:
        raise ValueError(f"Invalid robot motion {motion!r}. Choose from {VALID_MOTIONS}.")

    # Global environment overrides (never conveyor length/width)
    global_belt_speed = (
        float(overrides["belt_speed"])
        if overrides.get("belt_speed") is not None
        else (
            float(env_overrides["belt_speed"])
            if env_overrides.get("belt_speed") is not None
            else None
        )
    )
    global_spawn_interval = (
        float(overrides["spawn_interval"])
        if overrides.get("spawn_interval") is not None
        else (
            float(env_overrides["spawn_interval"])
            if env_overrides.get("spawn_interval") is not None
            else None
        )
    )
    global_batch_size = parse_batch_size_opt(
        overrides["batch_size"]
        if overrides.get("batch_size") is not None
        else env_overrides.get("batch_size")
    )
    global_objects = parse_objects_opt(
        overrides["objects"]
        if overrides.get("objects") is not None
        else env_overrides.get("objects")
    )
    global_object_scale = (
        float(overrides["object_scale"])
        if overrides.get("object_scale") is not None
        else (
            float(env_overrides["object_scale"])
            if env_overrides.get("object_scale") is not None
            else None
        )
    )

    if overrides.get("scanned_root") is not None:
        scanned_root = resolve_path(overrides["scanned_root"], Path.cwd())
    elif env_overrides.get("scanned_root"):
        scanned_root = resolve_path(env_overrides["scanned_root"], base_dir)
    else:
        scanned_root = None

    n_distinct = (
        int(env_overrides["n_distinct"]) if env_overrides.get("n_distinct") is not None else None
    )
    max_extent = (
        float(env_overrides["max_extent"]) if env_overrides.get("max_extent") is not None else None
    )
    object_mass = (
        float(env_overrides["object_mass"])
        if env_overrides.get("object_mass") is not None
        else None
    )
    collision = (
        str(overrides["collision"])
        if overrides.get("collision") is not None
        else (str(env_overrides["collision"]) if env_overrides.get("collision") is not None else None)
    )

    # Resolve object_counts scenarios
    raw_entries: list[Any]
    if overrides.get("max_objects") is not None:
        raw_entries = [{"max_objects": n} for n in parse_max_objects_args(overrides["max_objects"])]
    else:
        raw_entries = list(raw.get("object_counts") or [1, 3, 5, 10])

    if not raw_entries:
        raise ValueError("object_counts cannot be empty.")

    scenarios: list[ObjectCountScenario] = []
    used_names: dict[str, int] = {}
    for idx, entry in enumerate(raw_entries):
        if isinstance(entry, (int, np.integer)):
            entry_dict: dict[str, Any] = {"max_objects": int(entry)}
        elif isinstance(entry, dict):
            _assert_no_conveyor_dim_overrides(entry, f"config.object_counts[{idx}]")
            entry_dict = dict(entry)
        else:
            raise ValueError(
                f"Invalid object_counts[{idx}] entry {entry!r}; expected int or mapping."
            )

        if "max_objects" not in entry_dict and "n_pool" not in entry_dict:
            raise ValueError(
                f"object_counts[{idx}] must define `max_objects` (or `n_pool`), got {entry_dict!r}"
            )
        max_obj = int(
            entry_dict["max_objects"] if "max_objects" in entry_dict else entry_dict["n_pool"]
        )
        if max_obj < 0:
            raise ValueError(f"max_objects must be >= 0, got {max_obj}")

        base_name = str(entry_dict.get("name") or f"max_obj_{max_obj:02d}")
        seen_count = used_names.get(base_name, 0) + 1
        used_names[base_name] = seen_count
        scenario_name = base_name if seen_count == 1 else f"{base_name}_{seen_count}"

        sc_episodes = int(
            entry_dict["episodes"]
            if (entry_dict.get("episodes") is not None and overrides.get("episodes") is None)
            else default_episodes
        )
        sc_duration = float(
            entry_dict["duration"]
            if (entry_dict.get("duration") is not None and overrides.get("duration") is None)
            else default_duration
        )
        sc_warmup = float(
            entry_dict["warmup_seconds"]
            if (
                entry_dict.get("warmup_seconds") is not None
                and overrides.get("warmup_seconds") is None
            )
            else default_warmup
        )
        sc_batch = (
            parse_batch_size_opt(entry_dict["batch_size"])
            if (entry_dict.get("batch_size") is not None and overrides.get("batch_size") is None)
            else global_batch_size
        )
        sc_interval = (
            float(entry_dict["spawn_interval"])
            if (
                entry_dict.get("spawn_interval") is not None
                and overrides.get("spawn_interval") is None
            )
            else global_spawn_interval
        )
        sc_speed = (
            float(entry_dict["belt_speed"])
            if (entry_dict.get("belt_speed") is not None and overrides.get("belt_speed") is None)
            else global_belt_speed
        )
        sc_objects = (
            parse_objects_opt(entry_dict["objects"])
            if (entry_dict.get("objects") is not None and overrides.get("objects") is None)
            else global_objects
        )
        sc_scale = (
            float(entry_dict["object_scale"])
            if (
                entry_dict.get("object_scale") is not None
                and overrides.get("object_scale") is None
            )
            else global_object_scale
        )

        if sc_episodes < 1:
            raise ValueError(f"Scenario {scenario_name!r}: episodes must be >= 1")
        if sc_duration <= 0.0:
            raise ValueError(f"Scenario {scenario_name!r}: duration must be > 0")
        if sc_warmup < 0.0:
            raise ValueError(f"Scenario {scenario_name!r}: warmup_seconds must be >= 0")

        scenarios.append(
            ObjectCountScenario(
                name=scenario_name,
                max_objects=max_obj,
                episodes=sc_episodes,
                duration=sc_duration,
                warmup_seconds=sc_warmup,
                batch_size=sc_batch,
                spawn_interval=sc_interval,
                belt_speed=sc_speed,
                objects=sc_objects,
                object_scale=sc_scale,
            )
        )

    drive_cfg = resolve_drive_upload_config(
        yaml_cfg=raw.get("drive_upload") if isinstance(raw.get("drive_upload"), dict) else None,
        cli_overrides=overrides.get("drive_upload") if isinstance(overrides.get("drive_upload"), dict) else None,
        base_dir=base_dir,
    )

    return CollectionPlan(
        sim_config_path=sim_cfg_path.resolve(),
        locked_belt_length=locked_belt_length,
        locked_belt_width=locked_belt_width,
        output_dir=output_dir,
        fps=fps,
        base_seed=base_seed,
        skip_existing=skip_existing,
        width=width,
        height=height,
        depth_format=depth_format,
        depth_scale=depth_scale,
        save_depth_vis=save_depth_vis,
        depth_min_m=depth_min_m,
        depth_max_m=depth_max_m,
        depth_vis_colormap=depth_vis_colormap,
        save_side_by_side=save_side_by_side,
        save_segmentation=save_segmentation,
        save_seg_vis=save_seg_vis,
        strip_gripper_from_depth=strip_gripper_from_depth,
        motion=motion,
        scanned_root=scanned_root,
        n_distinct=n_distinct,
        max_extent=max_extent,
        object_mass=object_mass,
        collision=collision,
        scenarios=scenarios,
        drive_upload=drive_cfg,
    )


def _make_motion_controller(motion: str, env: Any, ep_seed: int, demo_targets_fn: Any):
    """Build a callable `apply_control(sim_time)` for the configured robot motion mode."""
    home = np.asarray(env.arm_home, dtype=np.float64).copy()
    lo = np.asarray(env.arm_ctrl_lo, dtype=np.float64)
    hi = np.asarray(env.arm_ctrl_hi, dtype=np.float64)

    if motion == "home":
        def _home(_t: float) -> None:
            env.set_arm_targets(home)
            env.set_gripper(False)
        return _home

    if motion == "demo":
        def _demo(t: float) -> None:
            q, closed = demo_targets_fn(t, home)
            env.set_arm_targets(np.clip(q, lo, hi))
            env.set_gripper(closed)
        return _demo

    if motion == "sweep":
        def _sweep(t: float) -> None:
            q, _ = demo_targets_fn(t, home)
            env.set_arm_targets(np.clip(q, lo, hi))
            env.set_gripper(False)
        return _sweep

    if motion == "random_hover":
        rng = np.random.default_rng(ep_seed + 99991)
        # Joint amplitudes kept safely above the conveyor belt and rails
        amps = np.array([0.45, 0.10, 0.08, 0.12, 0.10, 0.08, 0.25], dtype=np.float64)
        amps *= rng.uniform(0.5, 1.0, size=7)
        freqs = rng.uniform(0.08, 0.25, size=7)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=7)

        def _random_hover(t: float) -> None:
            offset = amps * np.sin(2.0 * np.pi * freqs * t + phases)
            q = np.clip(home + offset, lo, hi)
            env.set_arm_targets(q)
            env.set_gripper(False)
        return _random_hover

    raise ValueError(f"Unsupported motion mode: {motion!r}")


def build_geom_label_table(env: Any) -> np.ndarray:
    """Build a `(model.ngeom,)` uint16 lookup mapping MuJoCo geom IDs to canonical seg labels.

    Labels:
      - 0 (`SEG_BACKGROUND`) : sky / no geom hit
      - 1 (`SEG_ROBOT`)      : robot arm & gripper (base body `link0` and all descendants)
      - 2 (`SEG_CONVEYOR`)   : conveyor belt & side rails (`belt`, `rail_l`, `rail_r`)
      - 3 (`SEG_STATIC`)     : other static environment geoms (`floor`, `pedestal`)
      - 10 + i               : conveyor object instance `obj{i}` (`env.obj_geoms[i]`)
    """
    import mujoco

    m = env.model
    table = np.full(m.ngeom, SEG_STATIC, dtype=np.uint16)

    for name in ("belt", "rail_l", "rail_r"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid >= 0:
            table[gid] = SEG_CONVEYOR

    # Mark robot arm + gripper: base body (`link0`) and every descendant body
    robot_bodies: set[int] = set()
    base_id = int(env.base_body_id)
    for b in range(m.nbody):
        cur = b
        while cur >= 0:
            if cur == base_id:
                robot_bodies.add(b)
                break
            parent = int(m.body_parentid[cur])
            if parent == cur:
                break
            cur = parent

    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) in robot_bodies:
            table[g] = SEG_ROBOT

    # Mark conveyor object pool geoms with unique per-instance IDs (10 + i)
    for obj_idx, geoms in enumerate(env.obj_geoms):
        table[np.asarray(geoms, dtype=np.intp)] = np.uint16(SEG_OBJECT_OFFSET + obj_idx)

    return table


def render_wrist_segmentation(
    env: Any,
    width: int,
    height: int,
    geom_to_label: np.ndarray,
) -> np.ndarray:
    """Render a `(height, width)` uint16 semantic/instance segmentation mask from `wrist_cam`."""
    import mujoco

    env._ensure_renderer(width, height)
    renderer = env._renderer
    renderer.disable_depth_rendering()
    try:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(env.data, camera=env.wrist_cam_name, scene_option=env._render_opt)
        seg_raw = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()

    obj_id = seg_raw[:, :, 0]
    obj_type = seg_raw[:, :, 1]
    is_geom = (
        (obj_type == int(mujoco.mjtObj.mjOBJ_GEOM))
        & (obj_id >= 0)
        & (obj_id < len(geom_to_label))
    )
    labels = np.full(obj_id.shape, SEG_BACKGROUND, dtype=np.uint16)
    labels[is_geom] = geom_to_label[obj_id[is_geom]]
    return labels


def collect_episode(
    plan: CollectionPlan,
    scenario: ObjectCountScenario,
    episode_idx: int,
    ep_seed: int,
) -> dict[str, Any]:
    """Run one simulation episode and save wrist_cam RGB-D video + telemetry + metadata."""
    from sim import ConveyorEnv, demo_targets

    episode_id = f"{scenario.name}/ep_{episode_idx:03d}"
    ep_dir = plan.output_dir / scenario.name / f"ep_{episode_idx:03d}"
    meta_path = ep_dir / "metadata.json"

    if plan.skip_existing and meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"[collect] Skipping existing episode: {episode_id}")
        return existing

    env = ConveyorEnv(
        belt_length=None,  # Strictly untouched from sim_config
        belt_width=None,   # Strictly untouched from sim_config
        belt_speed=scenario.belt_speed,
        n_pool=scenario.max_objects,
        spawn_interval=scenario.spawn_interval,
        batch_size=scenario.batch_size,
        seed=ep_seed,
        scanned_root=str(plan.scanned_root) if plan.scanned_root is not None else None,
        objects=scenario.objects,
        n_distinct=plan.n_distinct,
        max_extent=plan.max_extent,
        collision=plan.collision,
        object_mass=plan.object_mass,
        object_scale=scenario.object_scale,
        depth=True,
        config=str(plan.sim_config_path),
    )

    try:
        # Enforce invariant: conveyor length & width MUST stay untouched
        if not (
            np.isclose(env.belt_length, plan.locked_belt_length)
            and np.isclose(env.belt_width, plan.locked_belt_width)
        ):
            raise RuntimeError(
                f"Conveyor dimensions unexpectedly changed! Expected "
                f"({plan.locked_belt_length}, {plan.locked_belt_width}), got "
                f"({env.belt_length}, {env.belt_width})."
            )

        env.reset()
        apply_control = _make_motion_controller(plan.motion, env, ep_seed, demo_targets)

        # Warmup phase (or 1 initial step so t=0 spawn triggers before frame 0)
        last_info: dict[str, Any]
        if scenario.warmup_seconds > 0.0:
            last_info = {
                "time": float(env.data.time),
                "n_active": int(env.active.sum()),
                "n_spawned": int(env.n_spawned),
                "n_despawned": int(env.n_despawned),
                "ee_pos": env.ee_pos(),
            }
            while env.data.time < scenario.warmup_seconds - 1e-9:
                apply_control(float(env.data.time))
                last_info = env.step()
        else:
            apply_control(float(env.data.time))
            last_info = env.step()

        n_frames = max(1, int(round(scenario.duration * plan.fps)))
        t_start = float(env.data.time)
        intrinsics = env.get_camera_intrinsics(
            env.wrist_cam_name, width=plan.width, height=plan.height
        )
        need_seg = bool(plan.save_segmentation or plan.strip_gripper_from_depth)
        geom_to_label = build_geom_label_table(env) if need_seg else None

        # Pre-allocate per-frame telemetry arrays
        frame_indices = np.arange(n_frames, dtype=np.int32)
        sim_times = np.zeros(n_frames, dtype=np.float64)
        n_active_arr = np.zeros(n_frames, dtype=np.int32)
        n_spawned_arr = np.zeros(n_frames, dtype=np.int32)
        n_despawned_arr = np.zeros(n_frames, dtype=np.int32)
        joint_pos_arr = np.zeros((n_frames, len(env.arm_qadr)), dtype=np.float32)
        gripper_pos_arr = np.zeros(n_frames, dtype=np.float32)
        ee_pos_arr = np.zeros((n_frames, 3), dtype=np.float32)
        cam_xpos_arr = np.zeros((n_frames, 3), dtype=np.float32)
        cam_xmat_arr = np.zeros((n_frames, 3, 3), dtype=np.float32)

        wall_t0 = time.perf_counter()
        with RGBDEpisodeWriter(
            episode_dir=ep_dir,
            width=plan.width,
            height=plan.height,
            fps=plan.fps,
            depth_format=plan.depth_format,
            depth_scale=plan.depth_scale,
            save_depth_vis=plan.save_depth_vis,
            depth_min_m=plan.depth_min_m,
            depth_max_m=plan.depth_max_m,
            depth_vis_colormap=plan.depth_vis_colormap,
            save_side_by_side=plan.save_side_by_side,
            save_segmentation=plan.save_segmentation,
            save_seg_vis=plan.save_seg_vis,
            strip_gripper_from_depth=plan.strip_gripper_from_depth,
        ) as writer:
            for k in range(n_frames):
                t_target = t_start + (k / plan.fps)
                while env.data.time < t_target - 1e-9:
                    apply_control(float(env.data.time))
                    last_info = env.step()

                rgb, depth_m = env.get_wrist_rgbd(width=plan.width, height=plan.height)
                seg_map = (
                    render_wrist_segmentation(env, plan.width, plan.height, geom_to_label)
                    if geom_to_label is not None
                    else None
                )
                writer.write_frame(rgb, depth_m, seg=seg_map)

                sim_times[k] = float(env.data.time)
                n_active_arr[k] = int(env.active.sum())
                n_spawned_arr[k] = int(env.n_spawned)
                n_despawned_arr[k] = int(env.n_despawned)
                joint_pos_arr[k] = env.get_arm_qpos()
                gripper_pos_arr[k] = float(env.get_gripper_position())
                ee_pos_arr[k] = np.asarray(env.ee_pos(), dtype=np.float32)
                cam_xpos_arr[k] = np.asarray(env.data.cam_xpos[env.wrist_cam_id], dtype=np.float32)
                cam_xmat_arr[k] = np.asarray(
                    env.data.cam_xmat[env.wrist_cam_id], dtype=np.float32
                ).reshape(3, 3)

            files = dict(writer.files)
            depth_min_obs = writer.depth_min_observed_m
            depth_max_obs = writer.depth_max_observed_m
            effective_depth_format = writer.effective_depth_format
            mean_robot_px_frac = writer.mean_robot_pixel_fraction
            mean_object_px_frac = writer.mean_object_pixel_fraction

        wall_elapsed = time.perf_counter() - wall_t0

        telemetry_path = ep_dir / "telemetry.npz"
        np.savez_compressed(
            telemetry_path,
            frame_idx=frame_indices,
            sim_time=sim_times,
            n_active=n_active_arr,
            n_spawned=n_spawned_arr,
            n_despawned=n_despawned_arr,
            joint_pos=joint_pos_arr,
            gripper_pos=gripper_pos_arr,
            ee_pos=ee_pos_arr,
            cam_xpos=cam_xpos_arr,
            cam_xmat=cam_xmat_arr,
        )
        files["telemetry"] = "telemetry.npz"

        metadata: dict[str, Any] = {
            "episode_id": episode_id,
            "scenario_name": scenario.name,
            "episode_index": int(episode_idx),
            "seed": int(ep_seed),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "sim_config": str(plan.sim_config_path),
            "camera": {
                "name": env.wrist_cam_name,
                "width": int(plan.width),
                "height": int(plan.height),
                "fps": float(plan.fps),
                "intrinsics": intrinsics,
            },
            "depth": {
                "format": effective_depth_format,
                "unit": "meters",
                "scale_m_per_unit": float(plan.depth_scale),
                "gripper_stripped": bool(plan.strip_gripper_from_depth),
                "vis_enabled": bool(plan.save_depth_vis),
                "vis_min_m": float(plan.depth_min_m),
                "vis_max_m": float(plan.depth_max_m),
                "vis_colormap": plan.depth_vis_colormap,
                "min_observed_m": depth_min_obs,
                "max_observed_m": depth_max_obs,
            },
            "segmentation": {
                "enabled": bool(plan.save_segmentation),
                "format": effective_depth_format if plan.save_segmentation else None,
                "strip_gripper_from_depth": bool(plan.strip_gripper_from_depth),
                "vis_enabled": bool(plan.save_seg_vis and plan.save_segmentation),
                "labels": dict(SEG_LABEL_SPEC),
                "mean_robot_pixel_fraction": mean_robot_px_frac,
                "mean_object_pixel_fraction": mean_object_px_frac,
            },
            "conveyor": {
                "length": float(env.belt_length),
                "width": float(env.belt_width),
                "speed": float(env.belt_speed),
                "gain": float(env.belt_gain),
                "untouched_dimensions": True,
            },
            "objects": {
                "max_objects": int(scenario.max_objects),
                "n_pool": int(env.n_pool),
                "batch_size": [int(env.batch_size[0]), int(env.batch_size[1])],
                "spawn_interval": float(env.spawn_interval),
                "object_scale": float(env.object_scale),
                "collision": str(env.collision),
                "mode": "scanned" if env.scanned else "primitive",
                "kinds": (
                    [p.name for p in env.scanned]
                    if env.scanned
                    else list(env.primitive_kinds)
                ),
                "total_spawned": int(env.n_spawned),
                "total_despawned": int(env.n_despawned),
                "max_active_observed": int(n_active_arr.max()) if n_active_arr.size else 0,
                "mean_active_observed": float(n_active_arr.mean()) if n_active_arr.size else 0.0,
            },
            "robot": {
                "motion": plan.motion,
                "arm_joints": list(env.arm_joints),
                "gripper_type": str(env.gripper_type),
            },
            "recording": {
                "n_frames": int(n_frames),
                "duration_requested_s": float(scenario.duration),
                "warmup_seconds": float(scenario.warmup_seconds),
                "sim_time_start_s": float(sim_times[0]),
                "sim_time_end_s": float(sim_times[-1]),
                "timestep_s": float(env.timestep),
                "wall_time_s": round(float(wall_elapsed), 3),
            },
            "files": files,
        }
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        print(
            f"[collect] {episode_id} | max_obj={scenario.max_objects:2d} | "
            f"active(max/mean)={metadata['objects']['max_active_observed']:2d}/"
            f"{metadata['objects']['mean_active_observed']:.2f} | "
            f"frames={n_frames} ({plan.width}x{plan.height}@{plan.fps:g}fps) | "
            f"belt={env.belt_length:g}x{env.belt_width:g}m | "
            f"wall={wall_elapsed:.2f}s"
        )
        return metadata
    finally:
        env.close()


def _write_manifest(plan: CollectionPlan, episodes_meta: list[dict[str, Any]]) -> Path:
    manifest_path = plan.output_dir / "manifest.json"
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sim_config": str(plan.sim_config_path),
        "conveyor": {
            "length": plan.locked_belt_length,
            "width": plan.locked_belt_width,
            "untouched_dimensions": True,
        },
        "camera": {
            "name": "wrist_cam",
            "width": plan.width,
            "height": plan.height,
            "fps": plan.fps,
            "depth_format": plan.depth_format,
            "depth_scale": plan.depth_scale,
            "save_depth_vis": plan.save_depth_vis,
            "save_segmentation": plan.save_segmentation,
            "strip_gripper_from_depth": plan.strip_gripper_from_depth,
            "segmentation_labels": dict(SEG_LABEL_SPEC),
        },
        "robot": {
            "motion": plan.motion,
        },
        "scenarios": [asdict(sc) for sc in plan.scenarios],
        "total_episodes": len(episodes_meta),
        "total_frames": sum(int(m["recording"]["n_frames"]) for m in episodes_meta),
        "episodes": [
            {
                "episode_id": m["episode_id"],
                "path": m["episode_id"],
                "scenario_name": m["scenario_name"],
                "max_objects": m["objects"]["max_objects"],
                "seed": m["seed"],
                "n_frames": m["recording"]["n_frames"],
                "max_active_observed": m["objects"]["max_active_observed"],
                "mean_active_observed": round(float(m["objects"]["mean_active_observed"]), 3),
                "files": m["files"],
            }
            for m in episodes_meta
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def collect_dataset(plan: CollectionPlan) -> Path:
    """Execute the full collection plan across all configured object-count scenarios."""
    if plan.drive_upload.enabled:
        validate_drive_ready(plan.drive_upload)

    total_episodes = sum(sc.episodes for sc in plan.scenarios)
    print(
        f"[collect] Starting wrist_cam RGB-D collection -> {plan.output_dir}\n"
        f"[collect] Conveyor (untouched): length={plan.locked_belt_length:g}m, "
        f"width={plan.locked_belt_width:g}m | "
        f"camera={plan.width}x{plan.height}@{plan.fps:g}fps ({plan.depth_format}) | "
        f"seg={plan.save_segmentation} strip_gripper={plan.strip_gripper_from_depth} | "
        f"motion={plan.motion} | scenarios={len(plan.scenarios)} | total_episodes={total_episodes}"
    )

    episodes_meta: list[dict[str, Any]] = []
    global_idx = 0
    for sc in plan.scenarios:
        for ep_idx in range(sc.episodes):
            ep_seed = plan.base_seed + global_idx
            meta = collect_episode(plan, sc, ep_idx, ep_seed)
            episodes_meta.append(meta)
            _write_manifest(plan, episodes_meta)
            if plan.drive_upload.enabled and plan.drive_upload.per_episode:
                upload_to_drive(
                    plan.output_dir,
                    plan.drive_upload,
                    allow_delete_local=False,
                    use_archive=False,
                )
            global_idx += 1

    manifest_path = _write_manifest(plan, episodes_meta)
    print(
        f"[collect] Done! Collected {len(episodes_meta)} episode(s). Manifest saved to {manifest_path}"
    )
    if plan.drive_upload.enabled:
        upload_to_drive(plan.output_dir, plan.drive_upload)
    return manifest_path


def _configure_mujoco_gl(gl_backend: str | None) -> None:
    """Configure MUJOCO_GL before MuJoCo is imported."""
    if gl_backend:
        os.environ["MUJOCO_GL"] = gl_backend
    elif (
        sys.platform.startswith("linux")
        and not os.environ.get("MUJOCO_GL")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    ):
        os.environ["MUJOCO_GL"] = "egl"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Collect wrist_cam RGB-D videos from sim.py's ConveyorEnv across different "
            "configurable maximum object counts while keeping conveyor length & width untouched."
        )
    )
    ap.add_argument(
        "--config",
        "-c",
        default=None,
        help=f"Path to collection YAML config (default: {DEFAULT_COLLECTION_CONFIG_PATH})",
    )
    ap.add_argument(
        "--sim-config",
        default=None,
        help="Path to base sim.py YAML config (default: configs/default.yaml)",
    )
    ap.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="Directory to store collected RGB-D episodes and manifest.json",
    )
    ap.add_argument(
        "--max-objects",
        nargs="+",
        default=None,
        help="One or more maximum simultaneous object counts (n_pool), e.g. --max-objects 1 3 5 10",
    )
    ap.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of episodes per max-object setting",
    )
    ap.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Recorded simulation duration per episode (seconds)",
    )
    ap.add_argument(
        "--warmup",
        type=float,
        default=None,
        help="Simulation warmup before recording starts (seconds)",
    )
    ap.add_argument("--fps", type=float, default=None, help="Video capture frame rate (FPS)")
    ap.add_argument("--width", type=int, default=None, help="wrist_cam capture width (pixels)")
    ap.add_argument("--height", type=int, default=None, help="wrist_cam capture height (pixels)")
    ap.add_argument("--seed", type=int, default=None, help="Base RNG seed")
    ap.add_argument(
        "--motion",
        choices=list(VALID_MOTIONS),
        default=None,
        help="Robot arm motion mode during recording",
    )
    ap.add_argument(
        "--batch-size",
        default=None,
        help="Optional spawn batch size override ('N' or 'MIN,MAX')",
    )
    ap.add_argument(
        "--spawn-interval",
        type=float,
        default=None,
        help="Optional spawn interval override (seconds)",
    )
    ap.add_argument(
        "--belt-speed",
        type=float,
        default=None,
        help="Optional belt speed override (m/s); conveyor length and width remain untouched",
    )
    ap.add_argument(
        "--objects",
        nargs="+",
        default=None,
        help="Optional object filter (primitives: box/sphere/cylinder/capsule or scanned model names)",
    )
    ap.add_argument(
        "--scanned",
        dest="scanned_root",
        default=None,
        help="Optional path to mujoco_scanned_objects root directory",
    )
    ap.add_argument("--object-scale", type=float, default=None, help="Optional object scale factor")
    ap.add_argument(
        "--collision",
        choices=["hull", "submeshes"],
        default=None,
        help="Optional collision mode for scanned objects",
    )
    ap.add_argument(
        "--depth-format",
        choices=list(VALID_DEPTH_FORMATS),
        default=None,
        help="Metric depth storage format: mkv (lossless 16-bit FFV1), npz, png, or both",
    )
    ap.add_argument(
        "--depth-scale",
        type=float,
        default=None,
        help="Meters per uint16 unit for 16-bit depth encoding (default: 0.001 = 1 mm)",
    )
    ap.add_argument(
        "--depth-vis",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable playable 8-bit depth_vis.mp4 video",
    )
    ap.add_argument("--depth-min", type=float, default=None, help="Near clip for depth_vis.mp4 (m)")
    ap.add_argument("--depth-max", type=float, default=None, help="Far clip for depth_vis.mp4 (m)")
    ap.add_argument(
        "--depth-colormap",
        choices=list(VALID_COLORMAPS),
        default=None,
        help="Colormap for depth_vis.mp4",
    )
    ap.add_argument(
        "--side-by-side",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Also save horizontal [RGB | Depth Vis (| Seg Vis)] rgbd_preview.mp4",
    )
    ap.add_argument(
        "--segmentation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable saving lossless per-pixel segmentation masks (seg.mkv / seg.npz / seg_png)",
    )
    ap.add_argument(
        "--seg-vis",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable colorized seg_vis.mp4 visualization video",
    )
    ap.add_argument(
        "--strip-gripper",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Zero out robot/gripper pixels (label=1) in saved depth maps using the segmentation mask",
    )
    ap.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip episode folders that already contain metadata.json",
    )
    ap.add_argument(
        "--gl-backend",
        choices=["egl", "glfw", "osmesa"],
        default=None,
        help="Optional MUJOCO_GL backend to set before importing MuJoCo",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved collection plan and exit without running MuJoCo",
    )
    add_drive_upload_args(ap)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    _configure_mujoco_gl(args.gl_backend)

    cli_overrides = {
        "sim_config": args.sim_config,
        "output_dir": args.output_dir,
        "max_objects": args.max_objects,
        "episodes": args.episodes,
        "duration": args.duration,
        "warmup_seconds": args.warmup,
        "fps": args.fps,
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "motion": args.motion,
        "batch_size": args.batch_size,
        "spawn_interval": args.spawn_interval,
        "belt_speed": args.belt_speed,
        "objects": args.objects,
        "scanned_root": args.scanned_root,
        "object_scale": args.object_scale,
        "collision": args.collision,
        "depth_format": args.depth_format,
        "depth_scale": args.depth_scale,
        "save_depth_vis": args.depth_vis,
        "depth_min_m": args.depth_min,
        "depth_max_m": args.depth_max,
        "depth_vis_colormap": args.depth_colormap,
        "save_side_by_side": args.side_by_side,
        "save_segmentation": args.segmentation,
        "save_seg_vis": args.seg_vis,
        "strip_gripper_from_depth": args.strip_gripper,
        "skip_existing": args.skip_existing,
        "drive_upload": extract_drive_cli_overrides(args),
    }
    plan = build_collection_plan(config_path=args.config, cli_overrides=cli_overrides)

    if args.dry_run:
        summary = {
            "sim_config": str(plan.sim_config_path),
            "conveyor_untouched": {
                "length": plan.locked_belt_length,
                "width": plan.locked_belt_width,
            },
            "output_dir": str(plan.output_dir),
            "camera": {
                "name": "wrist_cam",
                "width": plan.width,
                "height": plan.height,
                "fps": plan.fps,
                "depth_format": plan.depth_format,
                "depth_scale": plan.depth_scale,
                "save_depth_vis": plan.save_depth_vis,
                "save_side_by_side": plan.save_side_by_side,
                "save_segmentation": plan.save_segmentation,
                "save_seg_vis": plan.save_seg_vis,
                "strip_gripper_from_depth": plan.strip_gripper_from_depth,
            },
            "robot_motion": plan.motion,
            "scenarios": [asdict(sc) for sc in plan.scenarios],
            "drive_upload": plan.drive_upload.to_dict(),
        }
        print(json.dumps(summary, indent=2))
        return 0

    collect_dataset(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
