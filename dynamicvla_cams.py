"""Sensors/sites that make a MuJoCo Panda + gripper look like the DynamicVLA / DROID setup.

Call add_dynamicvla_sensors(panda_spec, cfg) inside ConveyorEnv._build_model.
"""

import numpy as np

# Isaac cameras: focal 2.3 mm, aperture 4.6 mm -> 90 deg horizontal FOV. At 4:3 (480x360)
# MuJoCo's *vertical* fov is 2*atan(0.75) = 73.74 deg.
FOVY = 73.74
CORNER_FOVY = 68.0  # ZED 2i wide-angle vertical FOV (~68 deg -> ~100.4 deg HFOV at 16:9)


def _find_body(spec, name):
    try:
        return spec.body(name)
    except Exception:
        return None


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 proper rotation matrix to a unit wxyz quaternion."""
    R = np.asarray(R, dtype=np.float64)
    trace = float(R[0, 0] + R[1, 1] + R[2, 2])
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    return q


def lookat_camera_quat_wxyz(cam_pos, target_pos, up=(0.0, 0.0, 1.0)) -> list[float]:
    """Compute a zero-roll MuJoCo camera quaternion (wxyz) looking from ``cam_pos`` to ``target_pos``.

    MuJoCo/OpenGL camera convention:
      - ``-Z`` points forward toward ``target_pos``
      - ``+Y`` points upward in the image
      - ``+X`` points right in the image (kept horizontal when ``up=(0, 0, 1)`` -> 0 deg roll)
    """
    cam = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    tgt = np.asarray(target_pos, dtype=np.float64).reshape(3)
    up_vec = np.asarray(up, dtype=np.float64).reshape(3)

    forward = tgt - cam
    f_norm = float(np.linalg.norm(forward))
    if f_norm < 1e-9:
        raise ValueError("Camera position and target position cannot be identical.")
    forward /= f_norm

    right = np.cross(forward, up_vec)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-9:
        # Fallback if camera looks straight along +/-Z
        right = np.cross(forward, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        r_norm = float(np.linalg.norm(right))
    right /= r_norm

    z_axis = -forward
    y_axis = np.cross(z_axis, right)
    y_axis /= np.linalg.norm(y_axis)

    R = np.column_stack([right, y_axis, z_axis])
    return [float(v) for v in _rotmat_to_quat_wxyz(R)]


def compute_corner_camera_pose(cfg=None) -> tuple[list[float], list[float], float]:
    """Compute ``(pos, quat_wxyz, fovy)`` for ``corner_cam`` in the Franka base (``link0``) frame.

    Automatically places the camera at the chosen conveyor corner (``side: "left" | "right"``)
    using ``conveyor.length``, ``conveyor.width``, and ``robot.base_y_offset`` so that with
    the default conveyor (1.0m x 0.5m, base_y_offset=-0.2m):
      - pos    = [+0.15, ±0.60, +0.55] m
      - target = [+0.50,  0.00, +0.08] m
      - pitch ~= 34.1 deg downward, yaw ~= 59.7 deg from +X, roll = 0.0 deg
      - fovy   = 68.0 deg (~100.4 deg HFOV at 16:9, matching ZED 2i)
    """
    if cfg is not None:
        conv_cfg = cfg.get("conveyor", {})
        robot_cfg = cfg.get("robot", {})
        corner_cfg = cfg.get("camera", {}).get("corner", {}) or {}
    else:
        conv_cfg, robot_cfg, corner_cfg = {}, {}, {}

    belt_length = float(conv_cfg.get("length", 1.0))
    belt_width = float(conv_cfg.get("width", 0.5))
    base_y_offset = float(robot_cfg.get("base_y_offset", -0.2))

    side = str(corner_cfg.get("side", "left")).strip().lower()
    if side == "left":
        y_sign = 1.0   # +Y_base = kiri robot (ujung upstream sabuk, x_world = -L/2)
    elif side == "right":
        y_sign = -1.0  # -Y_base = kanan robot (ujung downstream sabuk, x_world = +L/2)
    else:
        raise ValueError(f"camera.corner.side harus 'left' atau 'right', didapat {side!r}")

    # Dalam frame base Franka (link0):
    #   tepi dekat sabuk : x_near   = -base_y_offset               (default: +0.20 m)
    #   garis tengah     : x_center = belt_width/2 - base_y_offset (default: +0.45 m)
    #   ujung kiri/kanan : y_end    = ±belt_length/2               (default: ±0.50 m)
    x_near = -base_y_offset
    x_center = 0.5 * belt_width - base_y_offset

    if corner_cfg.get("pos") is not None:
        pos = [float(v) for v in corner_cfg["pos"]]
    else:
        x_offset = float(corner_cfg.get("x_offset", -0.05))
        y_margin = float(corner_cfg.get("y_margin", 0.10))
        cam_z = float(corner_cfg.get("z", 0.55))
        pos = [
            x_near + x_offset,
            y_sign * (0.5 * belt_length + y_margin),
            cam_z,
        ]

    if corner_cfg.get("quat") is not None:
        quat = [float(v) for v in corner_cfg["quat"]]
    else:
        target = [
            x_center + float(corner_cfg.get("target_x_offset", 0.05)),
            float(corner_cfg.get("target_y", 0.0)),
            float(corner_cfg.get("target_z", 0.08)),
        ]
        quat = lookat_camera_quat_wxyz(pos, target)

    fovy = float(corner_cfg.get("fovy", CORNER_FOVY))
    return pos, quat, fovy


def add_dynamicvla_sensors(panda_spec, cfg=None):
    """Attach ee/tcp sites and wrist/fixed cameras (including corner_cam) to robot MjSpec."""
    if cfg is not None:
        arm_cfg = cfg["robot"]["arm"]
        grip_cfg = cfg["robot"]["gripper"]
        cam_cfg = cfg["camera"]

        sensor_body_name = grip_cfg["sensor_body"]
        ee_pos = list(grip_cfg["ee_pos"])
        tcp_pos = list(grip_cfg["tcp_pos"])
        base_body_name = arm_cfg["base_body"]
        default_fovy = float(cam_cfg["fovy"])
        wrist_cfg = cam_cfg["wrist"]
        opst_cfg = cam_cfg["opst"]
        side_cfg = cam_cfg["side"]
        corner_cfg = cam_cfg.get("corner") or {}
        corner_name = str(corner_cfg.get("name", "corner_cam"))
    else:
        base_body_name = "link0"
        default_fovy = FOVY
        wrist_cfg = {
            "name": "wrist_cam",
            "pos": [0.065, 0.0, 0.0],
            "quat": [0.0, 0.7071068, 0.7071068, 0.0],
        }
        opst_cfg = {
            "name": "opst_cam",
            "pos": [1.0, 0.0, 0.6],
            "quat": [0.612372, 0.353553, 0.353553, 0.612372],
        }
        side_cfg = {
            "name": "side_cam",
            "pos": [0.5, 1.0, 0.35],
            "quat": [0.0, 0.0, 0.707107, 0.707107],
        }
        corner_name = "corner_cam"
        if _find_body(panda_spec, "gripper/base") is not None:
            sensor_body_name = "gripper/base"
            ee_pos = [0.0, 0.0, 0.145]
            tcp_pos = [0.0, 0.0, 0.1486]
        else:
            sensor_body_name = "hand"
            ee_pos = [0.0, 0.0, 0.1034]
            tcp_pos = [0.0, 0.0, 0.107]

    sensor_body = _find_body(panda_spec, sensor_body_name)
    if sensor_body is None:
        raise ValueError(f"Gripper sensor body {sensor_body_name!r} not found in robot MjSpec.")

    # State point (ee) and IK control point (tcp)
    sensor_body.add_site(name="ee", pos=ee_pos, size=[0.008] * 3, rgba=[1, 0, 0, 1])
    sensor_body.add_site(name="tcp", pos=tcp_pos, size=[0.006] * 3, rgba=[0, 1, 0, 1])

    # Wrist camera (OpenGL convention = MuJoCo camera convention: looks along -Z, +Y up)
    sensor_body.add_camera(
        name=wrist_cfg["name"],
        pos=list(wrist_cfg["pos"]),
        quat=list(wrist_cfg["quat"]),
        fovy=float(wrist_cfg.get("fovy", default_fovy)),
    )

    # Fixed cameras expressed in the robot-base frame
    base = _find_body(panda_spec, base_body_name)
    if base is None:
        raise ValueError(f"Arm base body {base_body_name!r} not found in robot MjSpec.")
    for fixed_cam in (opst_cfg, side_cfg):
        base.add_camera(
            name=fixed_cam["name"],
            pos=list(fixed_cam["pos"]),
            quat=list(fixed_cam["quat"]),
            fovy=float(fixed_cam.get("fovy", default_fovy)),
        )

    # Corner camera positioned dynamically from conveyor length/width & robot base offset
    corner_pos, corner_quat, corner_fovy = compute_corner_camera_pose(cfg)
    base.add_camera(
        name=corner_name,
        pos=corner_pos,
        quat=corner_quat,
        fovy=corner_fovy,
    )
