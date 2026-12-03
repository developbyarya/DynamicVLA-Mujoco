"""Visual Domain Randomization (VDR) for `sim.ConveyorEnv`.

Randomizes lighting, environment surface colors/materials (belt, rails, floor,
pedestal), camera extrinsics/FOV jitter, and optional photometric post-render
sensor effects on a live `sim.ConveyorEnv` instance while keeping all physics
dimensions, collision geometry, and robot kinematics strictly untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _axis_angle_to_quat_wxyz(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle_rad) < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u = axis / norm
    half = 0.5 * float(angle_rad)
    return np.array([np.cos(half), *(np.sin(half) * u)], dtype=np.float64)


@dataclass(frozen=True)
class VisualDomainRandomizationConfig:
    """Configuration for per-episode visual domain randomization."""

    enabled: bool = True
    randomize_lighting: bool = True
    randomize_surfaces: bool = True
    randomize_materials: bool = True
    randomize_cameras: bool = True
    photometric_aug: bool = True
    exterior_cam_pos_jitter_m: float = 0.015
    exterior_cam_rot_jitter_deg: float = 2.5
    wrist_cam_pos_jitter_m: float = 0.003
    wrist_cam_rot_jitter_deg: float = 1.0
    cam_fovy_jitter_deg: float = 2.0
    sensor_noise_std: float = 1.5  # uint8 pixel units (0..255)


class VisualDomainRandomizer:
    """Applies reproducible per-episode visual domain randomization to `sim.ConveyorEnv`."""

    def __init__(
        self,
        env: Any,
        cfg: VisualDomainRandomizationConfig | None = None,
    ) -> None:
        self.env = env
        self.cfg = cfg or VisualDomainRandomizationConfig()
        m = env.model

        # Snapshot original visual parameters so `restore()` is exact
        self._light_pos0 = m.light_pos.copy() if m.nlight > 0 else None
        self._light_dir0 = m.light_dir.copy() if m.nlight > 0 else None
        self._light_diffuse0 = m.light_diffuse.copy() if m.nlight > 0 else None
        self._light_specular0 = m.light_specular.copy() if m.nlight > 0 else None
        self._light_ambient0 = m.light_ambient.copy() if m.nlight > 0 else None
        self._headlight_ambient0 = m.vis.headlight.ambient.copy()
        self._headlight_diffuse0 = m.vis.headlight.diffuse.copy()
        self._headlight_specular0 = m.vis.headlight.specular.copy()

        self._geom_rgba0 = m.geom_rgba.copy()
        self._mat_specular0 = m.mat_specular.copy() if m.nmat > 0 else None
        self._mat_shininess0 = m.mat_shininess.copy() if m.nmat > 0 else None
        self._cam_pos0 = m.cam_pos.copy() if m.ncam > 0 else None
        self._cam_quat0 = m.cam_quat.copy() if m.ncam > 0 else None
        self._cam_fovy0 = m.cam_fovy.copy() if m.ncam > 0 else None

        self._env_geom_ids = {
            name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in (
                "belt",
                "rail_l",
                "rail_r",
                "floor",
                "pedestal",
                "place_box_stand",
                "place_box_bottom",
                "place_box_wall_px",
                "place_box_wall_nx",
                "place_box_wall_py",
                "place_box_wall_ny",
            )
        }

        # Per-episode photometric parameters
        self._photo_gain = np.ones(3, dtype=np.float32)
        self._photo_bias = 0.0
        self._photo_gamma = 1.0
        self._frame_rng = np.random.default_rng(0)

    def restore(self) -> None:
        """Restore `env.model` visual parameters to their initial snapshot."""
        m = self.env.model
        if self._light_pos0 is not None:
            m.light_pos[:] = self._light_pos0
            m.light_dir[:] = self._light_dir0
            m.light_diffuse[:] = self._light_diffuse0
            m.light_specular[:] = self._light_specular0
            m.light_ambient[:] = self._light_ambient0
        m.vis.headlight.ambient[:] = self._headlight_ambient0
        m.vis.headlight.diffuse[:] = self._headlight_diffuse0
        m.vis.headlight.specular[:] = self._headlight_specular0

        for gid in self._env_geom_ids.values():
            if gid >= 0:
                m.geom_rgba[gid] = self._geom_rgba0[gid]
        if self._mat_specular0 is not None:
            m.mat_specular[:] = self._mat_specular0
            m.mat_shininess[:] = self._mat_shininess0
        if self._cam_pos0 is not None:
            m.cam_pos[:] = self._cam_pos0
            m.cam_quat[:] = self._cam_quat0
            m.cam_fovy[:] = self._cam_fovy0

        self._photo_gain = np.ones(3, dtype=np.float32)
        self._photo_bias = 0.0
        self._photo_gamma = 1.0

    def randomize(self, rng: np.random.Generator) -> dict[str, Any]:
        """Apply a fresh visual domain randomization draw and return metadata."""
        self.restore()
        if not self.cfg.enabled:
            return {"enabled": False}

        m = self.env.model
        meta: dict[str, Any] = {"enabled": True}

        # 1. Lighting position, direction, color temperature, and intensity
        if self.cfg.randomize_lighting and m.nlight > 0:
            temp_palette = np.array(
                [
                    [1.00, 0.94, 0.86],  # warm tungsten
                    [1.00, 1.00, 1.00],  # neutral daylight
                    [0.90, 0.96, 1.00],  # cool fluorescent
                    [0.98, 0.97, 0.92],  # soft studio
                ],
                dtype=np.float64,
            )
            base_tint = temp_palette[int(rng.integers(0, len(temp_palette)))]
            tint = np.clip(base_tint * rng.uniform(0.92, 1.08, size=3), 0.75, 1.05)
            intensity = float(rng.uniform(0.68, 1.22))

            for lid in range(m.nlight):
                pos = self._light_pos0[lid] + rng.uniform([-0.7, -0.6, -0.4], [0.7, 0.6, 0.6])
                pos[2] = max(1.2, float(pos[2]))
                target = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.15, 0.15), 0.0])
                direction = target - pos
                direction /= max(float(np.linalg.norm(direction)), 1e-8)

                m.light_pos[lid] = pos
                m.light_dir[lid] = direction
                m.light_diffuse[lid] = np.clip(self._light_diffuse0[lid] * tint * intensity, 0.15, 1.0)
                m.light_specular[lid] = np.clip(rng.uniform(0.15, 0.65) * tint, 0.05, 0.9)
                m.light_ambient[lid] = np.clip(rng.uniform(0.05, 0.25) * tint, 0.0, 0.4)

            hl_scale = float(rng.uniform(0.75, 1.20))
            m.vis.headlight.ambient[:] = np.clip(self._headlight_ambient0 * hl_scale, 0.05, 0.5)
            m.vis.headlight.diffuse[:] = np.clip(self._headlight_diffuse0 * hl_scale * tint, 0.1, 0.9)
            meta["lighting"] = {
                "tint": [float(v) for v in tint],
                "intensity": intensity,
                "light0_pos": [float(v) for v in m.light_pos[0]],
            }

        # 2. Environment surface colors (conveyor belt, rails, floor, pedestal)
        if self.cfg.randomize_surfaces:
            belt_palette = [
                [0.18, 0.19, 0.22],  # charcoal rubber
                [0.25, 0.25, 0.28],  # default dark slate
                [0.14, 0.22, 0.28],  # industrial navy-gray
                [0.16, 0.27, 0.22],  # dark green PVC belt
                [0.30, 0.31, 0.33],  # medium gray belt
                [0.24, 0.21, 0.19],  # warm dark rubber
            ]
            belt_rgb = np.clip(
                np.array(belt_palette[int(rng.integers(0, len(belt_palette)))])
                + rng.uniform(-0.04, 0.04, size=3),
                0.08,
                0.55,
            )
            if self._env_geom_ids["belt"] >= 0:
                m.geom_rgba[self._env_geom_ids["belt"], :3] = belt_rgb

            rail_rgb = np.clip(
                rng.uniform(0.35, 0.78) + rng.uniform(-0.05, 0.05, size=3), 0.20, 0.88
            )
            for rk in ("rail_l", "rail_r"):
                if self._env_geom_ids[rk] >= 0:
                    m.geom_rgba[self._env_geom_ids[rk], :3] = rail_rgb

            floor_base = rng.uniform(0.55, 0.92)
            floor_rgb = np.clip(floor_base + rng.uniform(-0.06, 0.06, size=3), 0.35, 0.96)
            if self._env_geom_ids["floor"] >= 0:
                m.geom_rgba[self._env_geom_ids["floor"], :3] = floor_rgb

            ped_rgb = np.clip(rng.uniform(0.20, 0.50, size=3), 0.12, 0.65)
            if self._env_geom_ids["pedestal"] >= 0:
                m.geom_rgba[self._env_geom_ids["pedestal"], :3] = ped_rgb
            if self._env_geom_ids["place_box_stand"] >= 0:
                m.geom_rgba[self._env_geom_ids["place_box_stand"], :3] = ped_rgb

            # Keep the placement box unmistakably blue while varying brightness/hue slightly
            box_rgb = np.clip(
                np.array([0.16, 0.36, 0.68]) + rng.uniform([-0.06, -0.08, -0.10], [0.08, 0.10, 0.12]),
                0.05,
                0.90,
            )
            for bk in (
                "place_box_bottom",
                "place_box_wall_px",
                "place_box_wall_nx",
                "place_box_wall_py",
                "place_box_wall_ny",
            ):
                if self._env_geom_ids[bk] >= 0:
                    m.geom_rgba[self._env_geom_ids[bk], :3] = box_rgb

            meta["surfaces"] = {
                "belt_rgb": [float(v) for v in belt_rgb],
                "rail_rgb": [float(v) for v in rail_rgb],
                "floor_rgb": [float(v) for v in floor_rgb],
                "place_box_rgb": [float(v) for v in box_rgb],
            }

        # 3. Material specular & shininess jitter
        if self.cfg.randomize_materials and m.nmat > 0:
            m.mat_specular[:] = np.clip(
                self._mat_specular0 * rng.uniform(0.65, 1.35, size=m.nmat), 0.05, 1.0
            )
            m.mat_shininess[:] = np.clip(
                self._mat_shininess0 * rng.uniform(0.65, 1.35, size=m.nmat), 0.05, 1.0
            )

        # 4. Small realistic camera extrinsics & FOV jitter
        if self.cfg.randomize_cameras and m.ncam > 0:
            cam_meta: dict[str, Any] = {}
            for cid in range(m.ncam):
                cname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, cid) or f"cam_{cid}"
                is_wrist = cname == self.env.wrist_cam_name
                pos_jit = self.cfg.wrist_cam_pos_jitter_m if is_wrist else self.cfg.exterior_cam_pos_jitter_m
                rot_jit = self.cfg.wrist_cam_rot_jitter_deg if is_wrist else self.cfg.exterior_cam_rot_jitter_deg

                dp = rng.uniform(-pos_jit, pos_jit, size=3)
                axis = rng.normal(size=3)
                ang = np.deg2rad(float(rng.uniform(-rot_jit, rot_jit)))
                dq = _axis_angle_to_quat_wxyz(axis, ang)
                new_q = _quat_mul_wxyz(self._cam_quat0[cid], dq)
                new_q /= max(float(np.linalg.norm(new_q)), 1e-12)

                dfov = float(rng.uniform(-self.cfg.cam_fovy_jitter_deg, self.cfg.cam_fovy_jitter_deg))
                m.cam_pos[cid] = self._cam_pos0[cid] + dp
                m.cam_quat[cid] = new_q
                m.cam_fovy[cid] = float(np.clip(self._cam_fovy0[cid] + dfov, 35.0, 100.0))
                cam_meta[cname] = {
                    "pos_delta_m": [float(v) for v in dp],
                    "rot_delta_deg": float(np.rad2deg(ang)),
                    "fovy": float(m.cam_fovy[cid]),
                }
            meta["cameras"] = cam_meta

        # 5. Photometric per-episode gain / gamma / white balance
        if self.cfg.photometric_aug:
            exposure = float(rng.uniform(0.90, 1.10))
            wb = rng.uniform(0.95, 1.05, size=3)
            self._photo_gain = (exposure * wb).astype(np.float32)
            self._photo_bias = float(rng.uniform(-6.0, 6.0))
            self._photo_gamma = float(rng.uniform(0.92, 1.08))
            self._frame_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
            meta["photometric"] = {
                "gain": [float(v) for v in self._photo_gain],
                "bias": float(self._photo_bias),
                "gamma": float(self._photo_gamma),
                "noise_std": float(self.cfg.sensor_noise_std),
            }

        return meta

    def augment_image(self, rgb: np.ndarray) -> np.ndarray:
        """Apply episode-consistent photometric augmentation + subtle sensor noise to an RGB frame."""
        if not (self.cfg.enabled and self.cfg.photometric_aug):
            return rgb
        img = rgb.astype(np.float32)
        if abs(self._photo_gamma - 1.0) > 1e-3:
            img = np.power(np.clip(img / 255.0, 0.0, 1.0), self._photo_gamma) * 255.0
        img = img * self._photo_gain[None, None, :] + self._photo_bias
        if self.cfg.sensor_noise_std > 0.0:
            noise = self._frame_rng.normal(0.0, self.cfg.sensor_noise_std, size=img.shape).astype(np.float32)
            img += noise
        return np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)
