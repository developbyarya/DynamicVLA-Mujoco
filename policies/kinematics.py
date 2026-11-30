"""Pure-NumPy kinematics, image preprocessing, and safety helpers for VLA policies."""

from __future__ import annotations

from typing import Any

import numpy as np

# Default Franka Emika Panda joint actuator limits from franka_emika_panda/panda.xml.
PANDA_JOINT_LIMITS_LOW = np.array(
    [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
    dtype=np.float32,
)
PANDA_JOINT_LIMITS_HIGH = np.array(
    [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
    dtype=np.float32,
)


# ------------------------------------------------------------------ quaternions
def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions."""
    w1, x1, y1, z1 = np.asarray(q1, dtype=np.float64).reshape(4)
    w2, x2, y2, z2 = np.asarray(q2, dtype=np.float64).reshape(4)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-D vector ``v`` by unit wxyz quaternion ``q``."""
    q = quat_normalize(q)
    v = np.asarray(v, dtype=np.float64).reshape(3)
    qv = q[1:]
    t = 2.0 * np.cross(qv, v)
    return v + q[0] * t + np.cross(qv, t)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Convert unit wxyz quaternion to 3-D axis-angle rotation vector (shortest arc)."""
    q = quat_normalize(q)
    if q[0] < 0.0:
        q = -q
    sin_half = float(np.linalg.norm(q[1:]))
    if sin_half < 1e-8:
        return 2.0 * q[1:]
    angle = 2.0 * float(np.arctan2(sin_half, q[0]))
    return (angle / sin_half) * q[1:]


def pose_base_to_world(
    pos_b: np.ndarray,
    quat_b: np.ndarray,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a pose ``(pos, quat_wxyz)`` from robot-base frame to world frame."""
    pos_w = quat_rotate_vec(base_quat, pos_b) + np.asarray(base_pos, dtype=np.float64).reshape(3)
    quat_w = quat_mul(base_quat, quat_normalize(quat_b))
    return pos_w, quat_normalize(quat_w)


# ------------------------------------------------------------------ DLS Diff-IK
def solve_dls_ik(
    error_6d: np.ndarray,
    jacobian: np.ndarray,
    damping: float = 0.05,
    max_dq: float | None = 0.2,
) -> np.ndarray:
    """Single-step Damped Least Squares differential IK (matches ``PandaController.apply``)."""
    e = np.asarray(error_6d, dtype=np.float64).reshape(6)
    J = np.asarray(jacobian, dtype=np.float64)
    if J.shape != (6, 7):
        raise ValueError(f"Expected 6x7 site Jacobian for DLS IK, got shape {J.shape}")
    jjt = J @ J.T + (float(damping) ** 2) * np.eye(6, dtype=np.float64)
    dq = J.T @ np.linalg.solve(jjt, e)
    if max_dq is not None:
        limit = abs(float(max_dq))
        dq = np.clip(dq, -limit, limit)
    return dq.astype(np.float32)


def absolute_eef_pose_to_joint_targets(
    target_pos_b: np.ndarray,
    target_quat_b: np.ndarray,
    obs: dict[str, Any],
    damping: float = 0.05,
    max_dq: float | None = 0.2,
) -> np.ndarray:
    """Convert an absolute base-frame EEF pose ``(pos, quat_wxyz)`` to 7 joint targets."""
    state = obs.get("state", {})
    q_cur = np.asarray(state["joint_pos"], dtype=np.float64).reshape(7)
    J = state.get("jacobian")
    if J is None:
        raise ValueError(
            "obs['state']['jacobian'] (6x7) is required to convert EEF pose actions to joint targets."
        )

    base_pos = np.asarray(state.get("base_pos", [0.0, 0.0, 0.0]), dtype=np.float64)
    base_quat = np.asarray(state.get("base_quat", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)

    pos_t_w, quat_t_w = pose_base_to_world(target_pos_b, target_quat_b, base_pos, base_quat)

    if "tcp_pos_world" in state and "tcp_quat_world" in state:
        pos_c_w = np.asarray(state["tcp_pos_world"], dtype=np.float64).reshape(3)
        quat_c_w = quat_normalize(state["tcp_quat_world"])
    else:
        pos_c_w, quat_c_w = pose_base_to_world(
            state["ee_pos"], state["ee_quat"], base_pos, base_quat
        )

    err = np.zeros(6, dtype=np.float64)
    err[:3] = pos_t_w - pos_c_w
    dq_rot = quat_mul(quat_t_w, quat_conjugate(quat_c_w))
    err[3:] = quat_to_rotvec(dq_rot)

    dq_j = solve_dls_ik(err, J, damping=damping, max_dq=max_dq)
    return (q_cur + dq_j.astype(np.float64)).astype(np.float32)


def delta_eef_to_joint_targets(
    delta_pos: np.ndarray,
    delta_rot: np.ndarray,
    obs: dict[str, Any],
    frame: str = "base",
    damping: float = 0.05,
    max_dq: float | None = 0.2,
) -> np.ndarray:
    """Convert a 6-D EEF delta ``(delta_pos, delta_rot)`` to 7 joint targets via DLS IK."""
    state = obs.get("state", {})
    q_cur = np.asarray(state["joint_pos"], dtype=np.float64).reshape(7)
    J = state.get("jacobian")
    if J is None:
        raise ValueError(
            "obs['state']['jacobian'] (6x7) is required to convert delta_eef actions to joint targets."
        )

    dp = np.asarray(delta_pos, dtype=np.float64).reshape(3)
    dr = np.asarray(delta_rot, dtype=np.float64).reshape(3)

    if frame == "base" and "base_quat" in state:
        base_quat = np.asarray(state["base_quat"], dtype=np.float64)
        dp = quat_rotate_vec(base_quat, dp)
        dr = quat_rotate_vec(base_quat, dr)

    err = np.concatenate([dp, dr])
    dq_j = solve_dls_ik(err, J, damping=damping, max_dq=max_dq)
    return (q_cur + dq_j.astype(np.float64)).astype(np.float32)


# ------------------------------------------------------------------ safety helpers
def resolve_joint_limits(
    config_limits: Any,
    obs: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve ``(low, high)`` 7-D joint limits from config, obs, or Panda defaults."""
    if config_limits is not None:
        if isinstance(config_limits, dict):
            lo = np.asarray(config_limits["low"], dtype=np.float32).reshape(7)
            hi = np.asarray(config_limits["high"], dtype=np.float32).reshape(7)
            return lo, hi
        arr = np.asarray(config_limits, dtype=np.float32)
        if arr.shape == (7, 2):
            return arr[:, 0].copy(), arr[:, 1].copy()
        if arr.shape == (2, 7):
            return arr[0].copy(), arr[1].copy()
        raise ValueError(
            f"Unsupported joint_limits shape {arr.shape}; expected (7, 2), (2, 7), or {{low, high}}."
        )

    if obs is not None and obs.get("joint_limits") is not None:
        lo, hi = obs["joint_limits"]
        return (
            np.asarray(lo, dtype=np.float32).reshape(7),
            np.asarray(hi, dtype=np.float32).reshape(7),
        )

    return PANDA_JOINT_LIMITS_LOW.copy(), PANDA_JOINT_LIMITS_HIGH.copy()


def clamp_joint_targets(
    q_target: np.ndarray,
    q_current: np.ndarray | None = None,
    max_step_delta: float | None = None,
    joint_limits: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Apply finite check, max per-step delta clamping, and joint-limit clamping."""
    q = np.asarray(q_target, dtype=np.float32).reshape(7).copy()
    if q_current is not None:
        q_cur = np.asarray(q_current, dtype=np.float32).reshape(7)
        if not np.all(np.isfinite(q)):
            q = np.where(np.isfinite(q), q, q_cur)
        if max_step_delta is not None:
            limit = abs(float(max_step_delta))
            dq = np.clip(q - q_cur, -limit, limit)
            q = q_cur + dq
    elif not np.all(np.isfinite(q)):
        q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)

    if joint_limits is not None:
        lo, hi = joint_limits
        q = np.clip(q, lo, hi)

    return q.astype(np.float32)


# ------------------------------------------------------------------ image helpers
def ensure_rgb_uint8(img: np.ndarray, flip_vertical: bool = False) -> np.ndarray:
    """Ensure image is contiguous ``(H, W, 3)`` ``uint8`` RGB with optional vertical flip."""
    arr = np.asarray(img)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {arr.shape}")
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(np.max(arr)) <= 1.0:
            arr = np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    if flip_vertical:
        arr = arr[::-1, :, :]
    return np.ascontiguousarray(arr)


def resize_image(
    img: np.ndarray,
    width: int,
    height: int,
    pad: bool = True,
) -> np.ndarray:
    """Resize RGB ``uint8`` image to ``(height, width, 3)`` (optionally letterbox-padded)."""
    arr = ensure_rgb_uint8(img)
    h, w = arr.shape[:2]
    if h == height and w == width:
        return arr

    try:
        from PIL import Image
    except ImportError:
        # Pure-NumPy nearest-neighbor fallback when Pillow is unavailable.
        y_idx = np.linspace(0, h - 1, height).astype(np.int64)
        x_idx = np.linspace(0, w - 1, width).astype(np.int64)
        return np.ascontiguousarray(arr[np.ix_(y_idx, x_idx)])

    pil_img = Image.fromarray(arr)
    resample = getattr(Image, "Resampling", Image).BILINEAR
    if not pad:
        return np.ascontiguousarray(np.asarray(pil_img.resize((width, height), resample=resample), dtype=np.uint8))

    ratio = min(width / w, height / h)
    new_w = max(1, int(round(w * ratio)))
    new_h = max(1, int(round(h * ratio)))
    resized = pil_img.resize((new_w, new_h), resample=resample)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    offset_x = (width - new_w) // 2
    offset_y = (height - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8))
