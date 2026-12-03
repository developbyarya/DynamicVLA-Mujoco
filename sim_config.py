"""Unified YAML configuration loader and defaults for MuJoCo simulation & VLA policies."""

import copy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
DEFAULT_POLICY_CONFIG_PATH = DEFAULT_CONFIG_PATH

DEFAULT_CONFIG = {
    "simulation": {
        "timestep": 0.002,
        "gravity": [0.0, 0.0, -9.81],
        "integrator": "implicitfast",
        "cone": "elliptic",
        "impratio": 10.0,
        "seed": 0,
        "duration": 30.0,
        "offwidth": 1280,
        "offheight": 720,
    },
    "conveyor": {
        "length": 1.0,
        "width": 0.5,
        "speed": 0.05,
        "gain": 0.2,
        "spawn_x_offset": 0.15,
    },
    "place_box": {
        "enabled": True,
        "pos": [0.38, -0.40, 0.0],
        "size": [0.11, 0.10, 0.08],
        "wall_thickness": 0.01,
        "rgba": [0.16, 0.36, 0.68, 1.0],
    },
    "objects": {
        "n_pool": 3,
        "spawn_interval": 3.0,
        "batch_size": [1, 3],
        "scanned_root": "",
        "default_scanned_root": "scanned_objects_mini",
        "objects": [],
        "n_distinct": 15,
        "max_extent": 0.12,
        "collision": "hull",
        "mass": 0.1,
        "primitive_mass": 0.05,
        "scale": 1.0,
        "friction": [0.8, 0.01, 0.001],
    },
    "robot": {
        "base_x": 0.0,
        "base_y_offset": -0.2,
        "base_z": 0.0,
        "base_quat": [0.7071067811865476, 0.0, 0.0, 0.7071067811865476],
        "gravcomp": True,
        "arm": {
            "type": "franka_emika_panda",
            "model_xml": "franka_emika_panda/panda_nohand.xml",
            "base_body": "link0",
            "attach_body": "link7",
            "joints": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"],
            "actuators": [
                "actuator1",
                "actuator2",
                "actuator3",
                "actuator4",
                "actuator5",
                "actuator6",
                "actuator7",
            ],
            "home_qpos": [0.0, -0.05, 0.0, -2.25, 0.0, 2.20, 0.7853981633974483],
        },
        "gripper": {
            "type": "robotiq_2f85",
            "model_xml": "robotiq_2f85/2f85.xml",
            "prefix": "gripper/",
            "mount_pos": [0.0, 0.0, 0.107],
            "mount_quat": [0.9238795, 0.0, 0.0, 0.3826834],
            "exclude_contact_bodies": ["gripper/base_mount"],
            "actuator": "gripper/fingers_actuator",
            "open_ctrl": 0.0,
            "close_ctrl": 255.0,
            "sensor_body": "gripper/base",
            "ee_pos": [0.0, 0.0, 0.145],
            "tcp_pos": [0.0, 0.0, 0.1486],
        },
    },
    "camera": {
        "fovy": 73.74,
        "depth": False,
        "width": 320,
        "height": 240,
        "wrist": {
            "name": "wrist_cam",
            "pos": [0.065, 0.0, 0.0],
            "quat": [0.0, 0.7071068, 0.7071068, 0.0],
        },
        "opst": {
            "name": "opst_cam",
            "pos": [1.0, 0.0, 0.6],
            "quat": [0.612372, 0.353553, 0.353553, 0.612372],
        },
        "side": {
            "name": "side_cam",
            "pos": [0.5, 1.0, 0.35],
            "quat": [0.0, 0.0, 0.707107, 0.707107],
        },
        "corner": {
            "name": "corner_cam",
            "side": "left",
            "x_offset": -0.05,
            "y_margin": 0.10,
            "z": 0.55,
            "target_x_offset": 0.05,
            "target_y": 0.0,
            "target_z": 0.08,
            "fovy": 68.0,
            "width": 640,
            "height": 360,
            "pos": None,
            "quat": None,
        },
    },
    "stream": {
        "enabled": False,
        "addr": "tcp://*:5555",
        "topic": "wrist_cam",
        "fps": 30.0,
        "width": 320,
        "height": 240,
    },
    "viewer": {
        "wrist_cam": False,
        "lookat": [0.0, -0.15, 0.1],
        "distance": 2.8,
        "azimuth": 90.0,
        "elevation": -35.0,
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into a deep copy of base."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_config_file(path: Path) -> dict:
    suffix = path.suffix.lower()
    if suffix not in (".yaml", ".yml"):
        raise ValueError(
            f"Unsupported config format {suffix!r} for {path}. Use a YAML file (.yaml or .yml)."
        )
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            f"Cannot load YAML config {path}: PyYAML is not installed. "
            "Install it via `pip install pyyaml`."
        ) from exc
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a top-level mapping/object.")
    return data


def _load_with_extends(path: Path, _seen: set[Path] | None = None) -> dict:
    """Read a YAML config file and recursively resolve optional ``extends`` inheritance."""
    resolved = path.expanduser().resolve()
    seen = set() if _seen is None else set(_seen)
    if resolved in seen:
        raise ValueError(f"Cyclic config inheritance detected at {resolved}")
    seen.add(resolved)

    raw = _read_config_file(resolved)
    parent_ref = raw.pop("extends", None)
    if not parent_ref:
        return raw

    parent_path = resolve_path(parent_ref, resolved.parent)
    if parent_path is None or not parent_path.is_file():
        raise FileNotFoundError(
            f"Parent config {parent_ref!r} referenced by {resolved} was not found."
        )
    parent_data = _load_with_extends(parent_path, seen)
    return deep_merge(parent_data, raw)


def load_runtime_config(config=None) -> tuple[dict, Path]:
    """Load raw YAML runtime/policy configuration with ``extends`` support.

    Returns:
        (raw_cfg_dict, base_dir)
    """
    if isinstance(config, dict):
        return copy.deepcopy(config), PROJECT_ROOT

    path = Path(config).expanduser().resolve() if config is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    return _load_with_extends(path), path.parent


def load_config(config=None) -> tuple[dict, Path]:
    """Load simulation configuration from a YAML path, dict, or default configs/default.yaml.

    Returns:
        (cfg_dict, base_dir) where base_dir is used to resolve relative paths.
    """
    if isinstance(config, dict):
        return deep_merge(DEFAULT_CONFIG, config), PROJECT_ROOT

    path = Path(config).expanduser().resolve() if config is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Simulation config file not found: {path}")

    raw = _load_with_extends(path)
    return deep_merge(DEFAULT_CONFIG, raw), path.parent


def resolve_path(path_value, base_dir: Path = PROJECT_ROOT) -> Path | None:
    """Resolve a path relative to base_dir (falling back to PROJECT_ROOT if not found)."""
    if not path_value:
        return None
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return p
    candidate = (base_dir / p).resolve()
    if candidate.exists():
        return candidate
    fallback = (PROJECT_ROOT / p).resolve()
    if fallback.exists():
        return fallback
    return candidate
