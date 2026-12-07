#!/usr/bin/env python3
"""LeRobot v2.1 Data Collection Pipeline on `sim.py`'s `ConveyorEnv`.

Pipeline:
  1. Unified Offline Antipodal Sampling (directly on the raw object mesh)
  2. Sim-in-the-Loop Verification (Floating Robotiq 2F-85 Gripper in MuJoCo)
  3. Privileged Conveyor Rollout on `sim.ConveyorEnv` with Visual Domain Randomization

Target-object grasping:
  - Use `--objects <name_or_substring> [...]` so the data collection ONLY picks /
    grasps + lifts those specific target object(s) (each episode strictly targets
    one designated object, ignoring any distractor objects on the conveyor belt).
  - By default (when `--objects` is omitted), targets ALL available objects in
    `scanned_root` (balanced round-robin across episodes; every episode still
    strictly picks only its assigned target object).
  - Pass `--no-distractors` if you want only the target object(s) spawned on the belt.

Lock-step execution:
  All processing (planning, IK, camera rendering, visual randomization, state
  logging) completes synchronously before advancing MuJoCo physics timesteps.
  Output videos, states, actions, and environment states are exported in exact
  synchronization at `fps` (default 30 fps, controllable via `--fps` or YAML).

Usage:
  # Run a single preview episode targeting a specific object (substring or full name)
  python data_collection/collect_lerobot.py --preview --objects Ecoforms_Cup_B4_SAN
  python data_collection/collect_lerobot.py --preview --objects Triceratops

  # Collect 10 episodes picking ONLY the cup (with other objects as distractors on belt)
  python data_collection/collect_lerobot.py --episodes 10 --fps 30 --objects Cup

  # Default (all available objects, balanced across episodes, 30 FPS)
  python data_collection/collect_lerobot.py --episodes 10 --fps 30
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_LEROBOT_CONFIG_PATH = SCRIPT_DIR / "lerobot_config.yaml"
DEFAULT_FPS = 30.0
PRIMITIVE_KINDS = ("box", "sphere", "cylinder", "capsule")


def _configure_gl_backend(gl_backend: str) -> None:
    backend = str(gl_backend).strip().lower()
    if backend == "auto":
        if not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            os.environ["MUJOCO_GL"] = "egl"
    elif backend in ("egl", "osmesa", "glfw"):
        os.environ["MUJOCO_GL"] = backend


def _load_yaml_config(path: Path | None) -> tuple[dict[str, Any], Path]:
    import yaml

    cfg_path = path if path is not None else DEFAULT_LEROBOT_CONFIG_PATH
    if not cfg_path.is_file():
        return {}, SCRIPT_DIR
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")
    return data, cfg_path.parent


def _parse_str_list(val: Any) -> list[str] | None:
    if val is None:
        return None
    if isinstance(val, str):
        val = [val]
    out: list[str] = []
    for item in val:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out or None


def _parse_batch_size(val: Any) -> tuple[int, int] | None:
    if val is None:
        return None
    if isinstance(val, (int, np.integer)):
        n = int(val)
        return (n, n)
    if isinstance(val, (list, tuple)):
        if len(val) == 1:
            return (int(val[0]), int(val[0]))
        return (int(val[0]), int(val[1]))
    parts = [int(p.strip()) for p in str(val).split(",") if p.strip()]
    if len(parts) == 1:
        return (parts[0], parts[0])
    return (parts[0], parts[1])


def resolve_target_objects(
    requested_objects: list[str] | str | None,
    scanned_root: Path | None,
) -> tuple[list[str], list[str], bool]:
    """Resolve requested `--objects` into `(target_objects, all_available_objects, is_scanned)`.

    Rules:
      - If `requested_objects` is None/empty (or `['all']`): returns ALL available scanned
        objects in `scanned_root` (or all primitives `box/sphere/cylinder/capsule` if
        `scanned_root` has no scanned models).
      - If all requested items are primitive kinds (`box`, `sphere`, `cylinder`, `capsule`):
        returns those primitive target kinds + all 4 primitives as the scene pool.
      - Otherwise resolves each query against `scanned_root/models/*` via exact match or
        case-insensitive substring match (same semantics as `sim.py`).
    """
    from sim import list_scanned_objects

    queries = _parse_str_list(requested_objects)
    available_scanned = list_scanned_objects(scanned_root) if scanned_root is not None else []

    if not queries or (len(queries) == 1 and queries[0].lower() == "all"):
        if available_scanned:
            return list(available_scanned), list(available_scanned), True
        return list(PRIMITIVE_KINDS), list(PRIMITIVE_KINDS), False

    lowered = [q.lower() for q in queries]
    if all(q in PRIMITIVE_KINDS for q in lowered):
        dedup_prims: list[str] = []
        for q in lowered:
            if q not in dedup_prims:
                dedup_prims.append(q)
        return dedup_prims, list(PRIMITIVE_KINDS), False

    if not available_scanned:
        raise ValueError(
            f"Requested objects {queries!r} require scanned meshes, but no models were found in "
            f"{scanned_root}. Valid primitives: {list(PRIMITIVE_KINDS)}."
        )

    resolved: list[str] = []
    for query in queries:
        if query in available_scanned:
            matches = [query]
        else:
            q_low = query.lower()
            matches = [name for name in available_scanned if q_low in name.lower()]
        if not matches:
            raise ValueError(
                f"Object {query!r} not found in {scanned_root}. "
                f"Available scanned objects: {available_scanned} (primitives: {list(PRIMITIVE_KINDS)})"
            )
        for m in matches:
            if m not in resolved:
                resolved.append(m)

    return resolved, list(available_scanned), True


def _slot_object_label(env: Any, meshes: dict[int, Any], slot: int) -> str:
    """Canonical object identity string for pool slot `slot` (scanned folder name or primitive kind)."""
    mesh = meshes[slot]
    if env.scanned:
        return mesh.name
    return mesh.primitive_kind or mesh.name


def collect_lerobot_dataset(
    *,
    config_path: str | Path | None = None,
    sim_config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    episodes: int | None = None,
    fps: float | None = None,
    cameras: list[str] | None = None,
    objects: list[str] | None = None,
    scanned_root: str | Path | None = None,
    include_distractors: bool | None = None,
    place: bool | None = None,
    episode_duration: float | None = None,
    object_count: int | None = None,
    object_scale: float | None = None,
    collision: str | None = None,
    n_pool: int | None = None,
    belt_speed: float | None = None,
    enable_vdr: bool | None = None,
    force_reverify: bool | None = None,
    video_codec: str | None = None,
    max_attempts_per_episode: int | None = None,
    seed: int | None = None,
    overwrite: bool | None = None,
    preview: bool = False,
    gl_backend: str = "auto",
    drive_upload: dict[str, Any] | Any | None = None,
    hf_upload: dict[str, Any] | Any | None = None,
) -> dict[str, Any]:
    """Run the complete 3-stage grasping + LeRobot v2.1 data collection pipeline."""
    _configure_gl_backend(gl_backend)

    from data_collection.antipodal_sampler import AntipodalSamplerConfig
    from data_collection.conveyor_rollout import PrivilegedConveyorController, RolloutConfig
    from data_collection.domain_randomization import (
        VisualDomainRandomizationConfig,
        VisualDomainRandomizer,
    )
    from data_collection.drive_uploader import (
        DriveUploadConfig,
        resolve_drive_upload_config,
        upload_to_drive,
        validate_drive_ready,
    )
    from data_collection.hf_uploader import (
        HFUploadConfig,
        resolve_hf_upload_config,
        upload_to_hf,
        validate_hf_ready,
    )
    from data_collection.floating_gripper_verifier import VerifierConfig, build_or_load_grasp_bank
    from data_collection.lerobot_writer import LeRobotDatasetWriter, write_preview_inspection
    from data_collection.mesh_utils import extract_env_object_meshes
    from sim import ConveyorEnv, DEFAULT_SCANNED_ROOT
    from sim_config import DEFAULT_CONFIG_PATH, load_config, resolve_path

    raw_cfg, cfg_dir = _load_yaml_config(Path(config_path).expanduser().resolve() if config_path else None)
    coll_cfg = dict(raw_cfg.get("collection") or {})
    env_cfg = dict(raw_cfg.get("environment") or {})
    samp_cfg_raw = dict(raw_cfg.get("antipodal_sampling") or {})
    ver_cfg_raw = dict(raw_cfg.get("floating_gripper_verification") or {})
    vdr_cfg_raw = dict(raw_cfg.get("domain_randomization") or {})
    roll_cfg_raw = dict(raw_cfg.get("rollout") or {})
    drive_cfg_raw = dict(raw_cfg.get("drive_upload") or {})
    hf_cfg_raw = dict(raw_cfg.get("hf_upload") or {})

    if isinstance(drive_upload, DriveUploadConfig):
        resolved_drive_cfg = drive_upload
    else:
        resolved_drive_cfg = resolve_drive_upload_config(
            yaml_cfg=drive_cfg_raw,
            cli_overrides=dict(drive_upload) if isinstance(drive_upload, dict) else None,
            base_dir=cfg_dir,
        )
    if resolved_drive_cfg.enabled:
        validate_drive_ready(resolved_drive_cfg)

    if isinstance(hf_upload, HFUploadConfig):
        resolved_hf_cfg = hf_upload
    else:
        resolved_hf_cfg = resolve_hf_upload_config(
            yaml_cfg=hf_cfg_raw,
            cli_overrides=dict(hf_upload) if isinstance(hf_upload, dict) else None,
        )
    if resolved_hf_cfg.enabled:
        validate_hf_ready(resolved_hf_cfg)

    # Resolve base sim.py configuration (conveyor dimensions strictly preserved)
    sim_cfg_ref = sim_config_path or raw_cfg.get("sim_config")
    resolved_sim_cfg = (
        resolve_path(sim_cfg_ref, cfg_dir) if sim_cfg_ref else DEFAULT_CONFIG_PATH
    )
    if resolved_sim_cfg is None or not resolved_sim_cfg.is_file():
        raise FileNotFoundError(f"Base sim config not found: {sim_cfg_ref!r}")
    base_sim_cfg, _ = load_config(str(resolved_sim_cfg))
    locked_belt_length = float(base_sim_cfg["conveyor"]["length"])
    locked_belt_width = float(base_sim_cfg["conveyor"]["width"])

    # Resolve key controllable variables (`fps`, `episodes`, `output_dir`, etc.)
    target_fps = float(fps if fps is not None else coll_cfg.get("fps", DEFAULT_FPS))
    if target_fps <= 0.0:
        raise ValueError(f"fps must be > 0, got {target_fps}")

    n_episodes = 1 if preview else int(episodes if episodes is not None else coll_cfg.get("episodes", 10))
    if n_episodes < 1:
        raise ValueError(f"episodes must be >= 1, got {n_episodes}")

    base_seed = int(seed if seed is not None else coll_cfg.get("seed", 0))
    codec = str(video_codec if video_codec is not None else coll_cfg.get("video_codec", "h264"))
    max_attempts = int(
        max_attempts_per_episode
        if max_attempts_per_episode is not None
        else coll_cfg.get("max_attempts_per_episode", 5)
    )
    do_overwrite = bool(
        overwrite if overwrite is not None else (True if preview else coll_cfg.get("overwrite", False))
    )

    if output_dir is not None:
        resolved_out_dir = Path(output_dir).expanduser().resolve()
    elif preview:
        resolved_out_dir = (SCRIPT_DIR / "lerobot_preview").resolve()
    else:
        out_raw = raw_cfg.get("output_dir", "lerobot_output")
        p = Path(out_raw).expanduser()
        resolved_out_dir = p if p.is_absolute() else (cfg_dir / p).resolve()

    cache_raw = raw_cfg.get("grasp_cache_dir", "grasp_cache")
    cache_p = Path(cache_raw).expanduser()
    grasp_cache_dir = cache_p if cache_p.is_absolute() else (cfg_dir / cache_p).resolve()

    cam_list = _parse_str_list(cameras) or _parse_str_list(coll_cfg.get("cameras")) or [
        "wrist_cam",
        "corner_cam",
    ]

    # Resolve scanned_root and target objects (`--objects` or default ALL available objects)
    if scanned_root is not None:
        resolved_scanned_root = resolve_path(scanned_root, Path.cwd())
    elif env_cfg.get("scanned_root"):
        resolved_scanned_root = resolve_path(env_cfg.get("scanned_root"), cfg_dir)
    else:
        resolved_scanned_root = DEFAULT_SCANNED_ROOT if (DEFAULT_SCANNED_ROOT / "models").is_dir() else None

    requested_objs = _parse_str_list(objects)
    if requested_objs is None:
        requested_objs = _parse_str_list(env_cfg.get("objects"))

    target_objects, all_available, is_scanned = resolve_target_objects(
        requested_objs, resolved_scanned_root
    )
    use_scanned_root = resolved_scanned_root if is_scanned else None

    use_distractors = bool(
        include_distractors
        if include_distractors is not None
        else env_cfg.get("include_distractors", True)
    )

    place_mode = bool(place if place is not None else roll_cfg_raw.get("place_mode", False))
    eff_episode_duration = (
        float(episode_duration)
        if episode_duration is not None
        else (
            float(roll_cfg_raw["episode_duration"])
            if roll_cfg_raw.get("episode_duration") is not None
            else None
        )
    )
    eff_object_count = (
        int(object_count)
        if object_count is not None
        else (
            int(roll_cfg_raw["object_count"])
            if roll_cfg_raw.get("object_count") is not None
            else None
        )
    )
    if eff_episode_duration is not None and eff_episode_duration <= 0.0:
        raise ValueError(f"episode_duration must be > 0, got {eff_episode_duration}")
    if eff_object_count is not None and eff_object_count < 1:
        raise ValueError(f"object_count must be >= 1, got {eff_object_count}")
    multi_object_mode = (eff_episode_duration is not None) or (eff_object_count is not None)

    # Construct scene object pool:
    # - Always place `target_objects` first so every requested target has a dedicated pool slot
    # - Append non-target distractors when `use_distractors` is enabled
    distractor_objects = [o for o in all_available if o not in target_objects] if use_distractors else []
    scene_objects = list(target_objects) + distractor_objects

    # Determine pool size: guarantee every target object fits, and leave ample slots for
    # multi-object pick-and-place where placed objects remain visible inside the blue box
    if n_pool is not None:
        eff_n_pool = max(int(n_pool), len(target_objects))
        if len(scene_objects) > eff_n_pool:
            scene_objects = scene_objects[:eff_n_pool]
    elif multi_object_mode:
        cfg_n_pool = int(env_cfg.get("n_pool", 3))
        desired_pool = max(cfg_n_pool, len(scene_objects))
        if place_mode:
            target_slots_needed = (eff_object_count + 2) if eff_object_count is not None else 8
            desired_pool = max(desired_pool, min(12, target_slots_needed))
        else:
            desired_pool = max(desired_pool, 5)
        eff_n_pool = desired_pool
    elif preview:
        # In single-object preview: spawn target + 1 distractor (if distractors enabled)
        eff_n_pool = min(len(scene_objects), max(len(target_objects), 2 if distractor_objects else 1))
        scene_objects = scene_objects[:eff_n_pool]
    else:
        cfg_n_pool = int(env_cfg.get("n_pool", 3))
        eff_n_pool = max(cfg_n_pool, len(scene_objects))

    eff_belt_speed = belt_speed if belt_speed is not None else env_cfg.get("belt_speed")
    eff_spawn_interval = env_cfg.get("spawn_interval", 3.0)
    if preview and not multi_object_mode:
        eff_batch_size = (eff_n_pool, eff_n_pool) if eff_n_pool <= 2 else (1, 2)
    else:
        eff_batch_size = _parse_batch_size(env_cfg.get("batch_size")) or (1, 2)
    eff_scale = float(object_scale if object_scale is not None else env_cfg.get("object_scale", 0.85))
    eff_mass = env_cfg.get("object_mass", 0.1)
    eff_collision = str(collision if collision is not None else env_cfg.get("collision", "submeshes"))

    vdr_enabled = bool(enable_vdr if enable_vdr is not None else vdr_cfg_raw.get("enabled", True))
    do_reverify = bool(
        force_reverify if force_reverify is not None else ver_cfg_raw.get("force_reverify", False)
    )

    sampler_cfg = AntipodalSamplerConfig(
        n_surface_seeds=int(samp_cfg_raw.get("n_surface_seeds", 360)),
        rays_per_seed=int(samp_cfg_raw.get("rays_per_seed", 3)),
        friction_coeff=float(samp_cfg_raw.get("friction_coeff", 0.45)),
        min_width=float(samp_cfg_raw.get("min_width", 0.0015)),
        max_width=float(samp_cfg_raw.get("max_width", 0.078)),
        n_approach_angles=int(samp_cfg_raw.get("n_approach_angles", 8)),
        max_candidates=int(samp_cfg_raw.get("max_candidates", 36)),
    )
    verifier_cfg = VerifierConfig(
        pregrasp_offset=float(ver_cfg_raw.get("pregrasp_offset", 0.055)),
        approach_steps=int(ver_cfg_raw.get("approach_steps", 75)),
        close_steps=int(ver_cfg_raw.get("close_steps", 190)),
        shake_steps=int(ver_cfg_raw.get("shake_steps", 240)),
        lift_height=float(ver_cfg_raw.get("lift_height", 0.08)),
        shake_amplitude=float(ver_cfg_raw.get("shake_amplitude", 0.022)),
        cache_dir=grasp_cache_dir,
    )
    vdr_cfg = VisualDomainRandomizationConfig(
        enabled=vdr_enabled,
        randomize_lighting=bool(vdr_cfg_raw.get("randomize_lighting", True)),
        randomize_surfaces=bool(vdr_cfg_raw.get("randomize_surfaces", True)),
        randomize_materials=bool(vdr_cfg_raw.get("randomize_materials", True)),
        randomize_cameras=bool(vdr_cfg_raw.get("randomize_cameras", True)),
        photometric_aug=bool(vdr_cfg_raw.get("photometric_aug", True)),
        sensor_noise_std=float(vdr_cfg_raw.get("sensor_noise_std", 1.5)),
    )
    rollout_cfg = RolloutConfig(
        fps=target_fps,
        cameras=tuple(cam_list),
        place_mode=place_mode,
        episode_duration=eff_episode_duration,
        object_count=eff_object_count,
        max_episode_seconds=float(roll_cfg_raw.get("max_episode_seconds", 18.0)),
        max_wait_seconds=float(roll_cfg_raw.get("max_wait_seconds", 7.0)),
        lead_in_seconds=float(roll_cfg_raw.get("lead_in_seconds", 0.35)),
        pregrasp_offset=float(roll_cfg_raw.get("pregrasp_offset", 0.095)),
        lift_height=float(roll_cfg_raw.get("lift_height", 0.23)),
        close_duration=float(roll_cfg_raw.get("close_duration", 0.45)),
        hold_duration=float(roll_cfg_raw.get("hold_duration", 0.40)),
        place_hover_clearance=float(roll_cfg_raw.get("place_hover_clearance", 0.14)),
        place_drop_height_above_floor=float(roll_cfg_raw.get("place_drop_height_above_floor", 0.085)),
        place_release_duration=float(roll_cfg_raw.get("place_release_duration", 0.30)),
    )

    mode_str = "PREVIEW (1 example)" if preview else f"DATASET ({n_episodes} episodes)"
    task_mode_str = "pick-and-place" if place_mode else "pick-and-lift"
    stop_str = []
    if eff_episode_duration is not None:
        stop_str.append(f"duration={eff_episode_duration:g}s")
    if eff_object_count is not None:
        stop_str.append(f"object_count={eff_object_count}")
    stop_desc = f"multi-object({', '.join(stop_str)})" if stop_str else "single-object"
    print(
        f"[lerobot] Starting {mode_str} | mode={task_mode_str} | {stop_desc} | "
        f"fps={target_fps:g} | cameras={cam_list} | vdr={vdr_enabled}"
    )
    print(
        f"[lerobot] Target objects ({len(target_objects)}): {target_objects} | "
        f"scene_pool={scene_objects} (n_pool={eff_n_pool}, distractors={bool(distractor_objects)})"
    )
    print(f"[lerobot] Output dir: {resolved_out_dir}")

    t_wall_start = time.perf_counter()

    # Build `sim.py`'s ConveyorEnv directly (preserving belt_length and belt_width)
    env = ConveyorEnv(
        belt_length=None,
        belt_width=None,
        belt_speed=eff_belt_speed,
        n_pool=eff_n_pool,
        spawn_interval=eff_spawn_interval,
        batch_size=eff_batch_size,
        seed=base_seed,
        scanned_root=str(use_scanned_root) if use_scanned_root is not None else None,
        objects=scene_objects,
        collision=eff_collision,
        object_mass=eff_mass,
        object_scale=eff_scale,
        depth=False,
        place_box=True if place_mode else None,
        config=str(resolved_sim_cfg),
    )

    if not (
        np.isclose(env.belt_length, locked_belt_length)
        and np.isclose(env.belt_width, locked_belt_width)
    ):
        env.close()
        raise RuntimeError(
            f"Conveyor dimensions changed unexpectedly: expected ({locked_belt_length}, {locked_belt_width}), "
            f"got ({env.belt_length}, {env.belt_width})."
        )

    writer = LeRobotDatasetWriter(
        resolved_out_dir,
        fps=target_fps,
        video_codec=codec,
        overwrite=do_overwrite,
    )
    controller = PrivilegedConveyorController(env, rollout_cfg)
    vdr = VisualDomainRandomizer(env, vdr_cfg)

    try:
        # ------------------------------------------------------------------
        # Stage 1 + Stage 2: Raw Mesh Antipodal Sampling + Floating Gripper Verification
        # (computed for target objects only; distractors need no grasp bank)
        # ------------------------------------------------------------------
        meshes = extract_env_object_meshes(env)
        slots_by_label: dict[str, set[int]] = {}
        for slot in range(env.n_pool):
            lbl = _slot_object_label(env, meshes, slot)
            slots_by_label.setdefault(lbl, set()).add(slot)

        target_label_set = set(target_objects)
        grasp_banks: dict[int, list[Any]] = {}
        bank_stats_by_name: dict[str, dict[str, Any]] = {}
        seen_by_cache_key: dict[str, tuple[list[Any], dict[str, Any]]] = {}

        obj_mass_actual = float(env.object_mass if env.scanned else env.primitive_mass)
        obj_fric_actual = tuple(float(v) for v in env.object_friction)

        for slot, mesh in meshes.items():
            lbl = _slot_object_label(env, meshes, slot)
            if lbl not in target_label_set:
                grasp_banks[slot] = []
                continue
            ckey = mesh.cache_key(mass=obj_mass_actual, friction=obj_fric_actual)
            if ckey not in seen_by_cache_key:
                grasps, stats = build_or_load_grasp_bank(
                    mesh,
                    mass=obj_mass_actual,
                    friction=obj_fric_actual,
                    sampler_cfg=sampler_cfg,
                    verifier_cfg=verifier_cfg,
                    seed=base_seed,
                    force_recompute=do_reverify,
                    verbose=True,
                )
                seen_by_cache_key[ckey] = (grasps, stats)
            grasps, stats = seen_by_cache_key[ckey]
            grasp_banks[slot] = grasps
            bank_stats_by_name[mesh.name] = stats

        # Verify every requested target object has at least one verified grasp
        missing_targets = [
            lbl
            for lbl in target_objects
            if sum(len(grasp_banks.get(s, [])) for s in slots_by_label.get(lbl, set())) == 0
        ]
        if missing_targets:
            raise RuntimeError(
                f"Zero verified grasps found for target object(s) {missing_targets} in Stage 1+2. "
                "Try adjusting --object-scale (e.g. 0.75) or checking mesh dimensions."
            )

        # ------------------------------------------------------------------
        # Stage 3: Privileged Conveyor Rollout + Visual Domain Randomization
        # Each episode strictly targets ONE specific object from `target_objects`
        # ------------------------------------------------------------------
        collected_records: list[dict[str, Any]] = []
        preview_artifacts: dict[str, str] | None = None
        attempt_counter = 0

        for ep_target in range(n_episodes):
            if multi_object_mode:
                # Allow grasping any slot belonging to any of the resolved target_objects
                allowed_slots = set()
                for lbl in target_objects:
                    allowed_slots.update(slots_by_label.get(lbl, set()))
                ep_target_obj = target_objects[0] if len(target_objects) == 1 else "all_targets"
                ep_target_names = list(target_objects)
            else:
                ep_target_obj = target_objects[ep_target % len(target_objects)]
                allowed_slots = slots_by_label[ep_target_obj]
                ep_target_names = [ep_target_obj]
            ep_saved = False
            last_result = None

            for attempt in range(max_attempts):
                ep_seed = base_seed + ep_target * 1000 + attempt * 17 + 1
                env.rng = np.random.default_rng(ep_seed)
                ep_rng = np.random.default_rng(ep_seed + 55555)
                attempt_counter += 1

                res = controller.run_episode(
                    grasp_banks=grasp_banks,
                    meshes=meshes,
                    allowed_target_slots=allowed_slots,
                    target_object_name=ep_target_obj,
                    target_object_names=ep_target_names,
                    vdr=vdr,
                    rng=ep_rng,
                )
                last_result = res
                extra_stats = (
                    f"picks={res.metrics.get('n_picks_succeeded', 0)} "
                    f"placed={res.metrics.get('n_placements_succeeded', 0)} "
                    f"passed={res.metrics.get('n_objects_passed', 0)}"
                )
                print(
                    f"[lerobot] ep={ep_target} attempt={attempt + 1}/{max_attempts} | "
                    f"target={ep_target_obj} | {extra_stats} | "
                    f"distractors={res.metrics.get('distractor_objects', [])} | "
                    f"success={res.success} ({res.reason}) | "
                    f"frames={len(res.frames)} ({len(res.frames) / target_fps:.2f}s @ {target_fps:g} fps)"
                )

                if res.success:
                    rec = writer.add_episode(res)
                    collected_records.append(rec)
                    ep_saved = True
                    if preview:
                        preview_artifacts = write_preview_inspection(
                            resolved_out_dir / "preview_inspection",
                            result=res,
                            episode_record=rec,
                            grasp_bank_stats=bank_stats_by_name.get(res.target_object_name, {}),
                            video_codec=codec,
                        )
                    if resolved_drive_cfg.enabled and resolved_drive_cfg.per_episode:
                        upload_to_drive(
                            resolved_out_dir,
                            resolved_drive_cfg,
                            allow_delete_local=False,
                            use_archive=False,
                        )
                    break

            if not ep_saved:
                if preview and last_result is not None and len(last_result.frames) > 0:
                    print(
                        "[lerobot] Warning: preview episode did not pass lift threshold; "
                        "saving last attempt for visual inspection."
                    )
                    rec = writer.add_episode(last_result)
                    collected_records.append(rec)
                    preview_artifacts = write_preview_inspection(
                        resolved_out_dir / "preview_inspection",
                        result=last_result,
                        episode_record=rec,
                        grasp_bank_stats=bank_stats_by_name.get(last_result.target_object_name, {}),
                        video_codec=codec,
                    )
                else:
                    print(
                        f"[lerobot] Skipping episode slot {ep_target} (target={ep_target_obj}): "
                        f"failed after {max_attempts} attempts."
                    )

        info = writer.finalize()
        drive_upload_result: dict[str, Any] | None = None
        if resolved_drive_cfg.enabled:
            drive_upload_result = upload_to_drive(resolved_out_dir, resolved_drive_cfg)
        hf_upload_result: dict[str, Any] | None = None
        if resolved_hf_cfg.enabled:
            hf_upload_result = upload_to_hf(resolved_out_dir, resolved_hf_cfg)
        elapsed = time.perf_counter() - t_wall_start
        print(
            f"[lerobot] Finished in {elapsed:.1f}s | saved {info['total_episodes']} episode(s), "
            f"{info['total_frames']} frames @ {info['fps']} fps -> {resolved_out_dir}"
        )
        if preview_artifacts is not None:
            print(f"[lerobot] Preview video    : {preview_artifacts['preview_video']}")
            print(f"[lerobot] Preview keyframes: {preview_artifacts['preview_keyframes']}")
            print(f"[lerobot] Preview summary  : {preview_artifacts['preview_summary']}")

        return {
            "output_dir": str(resolved_out_dir),
            "preview": bool(preview),
            "target_objects": list(target_objects),
            "scene_objects": list(scene_objects),
            "attempts": int(attempt_counter),
            "info": info,
            "episodes": collected_records,
            "grasp_banks": bank_stats_by_name,
            "preview_artifacts": preview_artifacts,
            "drive_upload": drive_upload_result,
            "hf_upload": hf_upload_result,
            "elapsed_seconds": float(elapsed),
        }
    finally:
        vdr.restore()
        controller.close()
        env.close()


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Collect LeRobot v2.1 conveyor grasping demonstrations from sim.py using "
            "Raw-Mesh Antipodal Sampling + Floating-Gripper Verification + "
            "Privileged Conveyor Rollout with Visual Domain Randomization."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", type=str, default=None, help="Path to lerobot_config.yaml")
    p.add_argument("--sim-config", type=str, default=None, help="Path to sim.py base config (configs/default.yaml)")
    p.add_argument("--output-dir", type=str, default=None, help="Output directory for LeRobot dataset")
    p.add_argument("--episodes", type=int, default=None, help="Number of episodes to collect")
    p.add_argument("--fps", type=float, default=None, help="Recording & video FPS (default: 30)")
    p.add_argument("--cameras", nargs="+", default=None, help="Cameras to record (e.g. wrist_cam corner_cam)")
    p.add_argument(
        "--objects",
        nargs="+",
        default=None,
        help=(
            "Target object(s) to pick/grasp+lift (exact name, substring like 'Cup' or 'Bowl', "
            "or primitive kind). Omit (or pass 'all') to target all available objects."
        ),
    )
    p.add_argument("--scanned-root", type=str, default=None, help="Root folder containing models/<name>/model.obj")
    distr_group = p.add_mutually_exclusive_group()
    distr_group.add_argument(
        "--distractors",
        dest="include_distractors",
        action="store_true",
        default=None,
        help="Include non-target objects on the conveyor belt as distractors (ignored by gripper)",
    )
    distr_group.add_argument(
        "--no-distractors",
        dest="include_distractors",
        action="store_false",
        default=None,
        help="Spawn only the requested --objects on the conveyor belt (no distractor objects)",
    )
    p.add_argument(
        "--place",
        action="store_true",
        default=None,
        help="Perform pick-and-place into the blue box in sim.py using direct IK after grasping",
    )
    p.add_argument(
        "--episode-duration",
        "--duration",
        dest="episode_duration",
        type=float,
        default=None,
        help="Multi-object mode: run each episode for this simulation duration (seconds), continuously picking/placing",
    )
    p.add_argument(
        "--object-count",
        "--max-passed-objects",
        dest="object_count",
        type=int,
        default=None,
        help="Multi-object mode: run each episode until this many objects pass the conveyor (picked/placed + despawned)",
    )
    p.add_argument("--object-scale", type=float, default=None, help="Scale factor applied to raw object meshes")
    p.add_argument("--collision", type=str, choices=("submeshes", "hull"), default=None, help="Collision mesh mode")
    p.add_argument("--n-pool", type=int, default=None, help="Pool size on conveyor (auto-expanded to fit targets)")
    p.add_argument("--belt-speed", type=float, default=None, help="Conveyor speed in m/s")
    p.add_argument("--no-vdr", action="store_true", help="Disable visual domain randomization")
    p.add_argument("--force-reverify", action="store_true", help="Ignore grasp cache and re-run Stage 1 + Stage 2")
    p.add_argument("--video-codec", type=str, choices=("h264", "av1"), default=None, help="MP4 video codec")
    p.add_argument("--max-attempts", type=int, default=None, help="Max rollout attempts per episode")
    p.add_argument("--seed", type=int, default=None, help="Base deterministic RNG seed")
    p.add_argument("--overwrite", action="store_true", help="Overwrite output directory if it exists")
    p.add_argument(
        "--preview",
        action="store_true",
        help="Run only once and produce a single LeRobot episode + visual inspection artifacts",
    )
    p.add_argument(
        "--gl-backend",
        type=str,
        choices=("auto", "egl", "osmesa", "glfw"),
        default="auto",
        help="MuJoCo OpenGL backend for offscreen rendering",
    )
    from data_collection.drive_uploader import add_drive_upload_args
    from data_collection.hf_uploader import add_hf_upload_args

    add_drive_upload_args(p)
    add_hf_upload_args(p)
    return p


def main(argv: list[str] | None = None) -> int:
    from data_collection.drive_uploader import extract_drive_cli_overrides
    from data_collection.hf_uploader import extract_hf_cli_overrides

    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    collect_lerobot_dataset(
        config_path=args.config,
        sim_config_path=args.sim_config,
        output_dir=args.output_dir,
        episodes=args.episodes,
        fps=args.fps,
        cameras=args.cameras,
        objects=args.objects,
        scanned_root=args.scanned_root,
        include_distractors=args.include_distractors,
        place=True if args.place else None,
        episode_duration=args.episode_duration,
        object_count=args.object_count,
        object_scale=args.object_scale,
        collision=args.collision,
        n_pool=args.n_pool,
        belt_speed=args.belt_speed,
        enable_vdr=False if args.no_vdr else None,
        force_reverify=True if args.force_reverify else None,
        video_codec=args.video_codec,
        max_attempts_per_episode=args.max_attempts,
        seed=args.seed,
        overwrite=True if args.overwrite else None,
        preview=bool(args.preview),
        gl_backend=args.gl_backend,
        drive_upload=extract_drive_cli_overrides(args),
        hf_upload=extract_hf_cli_overrides(args),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
