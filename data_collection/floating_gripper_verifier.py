"""Stage 2: Sim-in-the-Loop Grasp Verification using a Floating Robotiq 2F-85 Gripper.

Takes Stage 1 raw-mesh antipodal `GraspCandidate`s and verifies each one in a
standalone, physics-accurate MuJoCo floating-gripper environment using the exact
`robotiq_2f85/2f85.xml` gripper model and the target object's exact collision
geometry (`submeshes` or `hull`, or primitive geom), mass, scale, and friction.

Verified grasp banks are cached to disk keyed by object mesh + physics parameters
so offline sampling + verification runs once per unique object and is reused
across all Privileged Conveyor Rollout episodes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from data_collection.antipodal_sampler import (
    AntipodalSamplerConfig,
    GraspCandidate,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
    sample_antipodal_grasps,
)
from data_collection.mesh_utils import RawMesh

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROBOTIQ_XML = PROJECT_ROOT / "robotiq_2f85" / "2f85.xml"
DEFAULT_GRASP_CACHE_DIR = Path(__file__).resolve().parent / "grasp_cache"


@dataclass(frozen=True)
class VerifierConfig:
    """Physics verification parameters for the floating Robotiq 2F-85 gripper."""

    timestep: float = 0.002
    pregrasp_offset: float = 0.055      # Retraction along -Z_approach before approaching (m)
    approach_steps: int = 75            # Steps to translate from pre-grasp to grasp (~0.15 s)
    close_steps: int = 190              # Steps to close fingers and settle (~0.38 s)
    shake_steps: int = 240              # Steps under gravity + lift + multi-axis shake (~0.48 s)
    lift_height: float = 0.08           # Upward lift displacement during verification (m)
    shake_amplitude: float = 0.022      # Lateral shake amplitude during verification (m)
    max_pregrasp_penetration: float = 0.0025
    max_approach_displacement: float = 0.038
    max_rel_pos_drift: float = 0.035    # Max object drift relative to TCP after shake (m)
    max_rel_rot_deg: float = 38.0       # Max object rotation relative to TCP after shake (deg)
    max_empty_gripper_pos: float = 0.96 # Above this, fingers closed on empty air
    tcp_pos_in_base: tuple[float, float, float] = (0.0, 0.0, 0.1486)
    open_ctrl: float = 0.0
    close_ctrl: float = 255.0
    robotiq_xml: Path = DEFAULT_ROBOTIQ_XML
    cache_dir: Path = DEFAULT_GRASP_CACHE_DIR


def _build_floating_verifier_model(
    mesh: RawMesh,
    mass: float,
    friction: tuple[float, float, float],
    cfg: VerifierConfig,
) -> mujoco.MjModel:
    """Build a lightweight MuJoCo model with a mocap-welded floating Robotiq 2F-85 + target object."""
    fric_str = " ".join(f"{float(v):g}" for v in friction)
    assets: list[str] = []
    obj_geoms_xml = ""

    if mesh.source_path is not None:
        model_dir = mesh.source_path.parent
        scale_attr = (
            f' scale="{mesh.scale:.6f} {mesh.scale:.6f} {mesh.scale:.6f}"'
            if mesh.scale != 1.0
            else ""
        )
        assets.append(f'<mesh name="obj_vis" file="{mesh.source_path.as_posix()}"{scale_attr}/>')
        if mesh.collision_mode == "submeshes":
            coll_files = sorted(model_dir.glob("model_collision_*.obj"))
            if coll_files:
                for k, cf in enumerate(coll_files):
                    assets.append(f'<mesh name="obj_c{k}" file="{cf.as_posix()}"{scale_attr}/>')
                cols = [f"obj_c{k}" for k in range(len(coll_files))]
            else:
                cols = ["obj_vis"]
        else:
            cols = ["obj_vis"]

        obj_geoms_xml = (
            '<geom name="obj_vis_g" type="mesh" mesh="obj_vis" '
            'contype="0" conaffinity="0" group="2" mass="0"/>'
        )
        per_mass = max(1e-4, float(mass) / len(cols))
        obj_geoms_xml += "".join(
            f'<geom name="obj_col_{k}" type="mesh" mesh="{c}" group="3" '
            f'mass="{per_mass:.6f}" friction="{fric_str}"/>'
            for k, c in enumerate(cols)
        )
    elif mesh.primitive_kind is not None and mesh.primitive_size is not None:
        kind = mesh.primitive_kind
        sz = mesh.primitive_size
        if kind == "box":
            size_str = f"{sz[0]:.6f} {sz[1]:.6f} {sz[2]:.6f}"
        elif kind == "sphere":
            size_str = f"{sz[0]:.6f}"
        else:
            size_str = f"{sz[0]:.6f} {sz[1]:.6f}"
        obj_geoms_xml = (
            f'<geom name="obj_col_0" type="{kind}" size="{size_str}" '
            f'mass="{float(mass):.6f}" friction="{fric_str}"/>'
        )
    else:
        raise ValueError(f"Cannot build verifier model for mesh {mesh.name!r}: no source_path or primitive info.")

    world_xml = f"""
<mujoco model="floating_gripper_verifier">
  <compiler angle="radian"/>
  <option timestep="{cfg.timestep:g}" gravity="0 0 0" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <asset>{''.join(assets)}</asset>
  <worldbody>
    <body name="gripper_target" mocap="true" pos="0 0 0.5" quat="1 0 0 0"/>
    <body name="floating_mount" pos="0 0 0.5" quat="1 0 0 0">
      <freejoint name="floating_mount_j"/>
      <inertial pos="0 0 0" mass="0.25" diaginertia="0.002 0.002 0.002"/>
      <site name="gripper_attach" pos="0 0 0" quat="1 0 0 0"/>
    </body>
    <body name="target_obj" pos="0 0 0.35" quat="1 0 0 0">
      <freejoint name="target_obj_j"/>
      {obj_geoms_xml}
    </body>
  </worldbody>
  <equality>
    <weld name="mocap_weld" body1="gripper_target" body2="floating_mount"
          solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </equality>
</mujoco>
"""
    spec = mujoco.MjSpec.from_string(world_xml)
    grip_spec = mujoco.MjSpec.from_file(str(cfg.robotiq_xml))
    grip_spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    grip_spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    grip_spec.option.impratio = 10.0

    # Gravity compensation on floating gripper links so weld only fights object weight + inertia
    for body in grip_spec.bodies:
        body.gravcomp = 1

    # Add TCP site on gripper/base matching sim.py exactly
    grip_base = grip_spec.body("base")
    grip_base.add_site(name="tcp", pos=list(cfg.tcp_pos_in_base), size=[0.005] * 3)

    attach_site = spec.body("floating_mount").sites[0]
    spec.attach(grip_spec, prefix="gripper/", suffix="", site=attach_site)
    return spec.compile()


class FloatingGripperVerifier:
    """Reusable MuJoCo floating Robotiq 2F-85 verifier for a single target object mesh."""

    def __init__(
        self,
        mesh: RawMesh,
        mass: float = 0.1,
        friction: tuple[float, float, float] = (0.8, 0.01, 0.001),
        cfg: VerifierConfig | None = None,
    ) -> None:
        self.mesh = mesh
        self.mass = float(mass)
        self.friction = tuple(float(v) for v in friction)
        self.cfg = cfg or VerifierConfig()
        self.model = _build_floating_verifier_model(mesh, self.mass, self.friction, self.cfg)
        self.data = mujoco.MjData(self.model)

        m = self.model
        self.mocap_id = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper_target")])
        self.mount_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "floating_mount")
        self.mount_jnt_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "floating_mount_j")
        self.mount_qadr = int(m.jnt_qposadr[self.mount_jnt_id])
        self.mount_vadr = int(m.jnt_dofadr[self.mount_jnt_id])

        self.obj_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
        self.obj_jnt_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_obj_j")
        self.obj_qadr = int(m.jnt_qposadr[self.obj_jnt_id])
        self.obj_vadr = int(m.jnt_dofadr[self.obj_jnt_id])

        self.tcp_site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper/tcp")
        self.grip_act_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper/fingers_actuator")
        self.driver_qadr = [
            int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"gripper/{n}")])
            for n in ("right_driver_joint", "left_driver_joint")
        ]

        # Collect geom IDs for target object vs gripper vs finger pads
        self.obj_geoms = set(
            range(
                int(m.body_geomadr[self.obj_body_id]),
                int(m.body_geomadr[self.obj_body_id] + m.body_geomnum[self.obj_body_id]),
            )
        )
        self.gripper_geoms: set[int] = set()
        self.pad_geoms: set[int] = set()
        for g in range(m.ngeom):
            if g in self.obj_geoms:
                continue
            b = int(m.geom_bodyid[g])
            if b > 0:
                self.gripper_geoms.add(g)
                gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if "pad" in gname:
                    self.pad_geoms.add(g)

        # Measure exact rigid transform T_mount_tcp with mount at identity
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.mount_qadr:self.mount_qadr + 7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        self.data.ctrl[self.grip_act_id] = self.cfg.open_ctrl
        mujoco.mj_forward(self.model, self.data)
        self.p_mount_tcp = self.data.site_xpos[self.tcp_site_id].copy()
        self.R_mount_tcp = self.data.site_xmat[self.tcp_site_id].reshape(3, 3).copy()

    def _tcp_to_mount_pose(
        self, p_tcp: np.ndarray, R_tcp: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        R_mount = R_tcp @ self.R_mount_tcp.T
        p_mount = p_tcp - R_mount @ self.p_mount_tcp
        q_mount = rotmat_to_quat_wxyz(R_mount)
        return p_mount, q_mount

    def _get_gripper_pos(self) -> float:
        val = float(np.mean([self.data.qpos[a] for a in self.driver_qadr])) / 0.8
        return float(np.clip(val, 0.0, 1.0))

    def _gripper_object_contacts(self) -> tuple[int, int, float]:
        """Return (n_total_contacts, n_pad_contacts, max_penetration_m) between gripper and object."""
        n_total = 0
        n_pad = 0
        max_pen = 0.0
        for c_idx in range(self.data.ncon):
            con = self.data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in self.obj_geoms and g2 in self.gripper_geoms) or (
                g2 in self.obj_geoms and g1 in self.gripper_geoms
            ):
                n_total += 1
                other = g2 if g1 in self.obj_geoms else g1
                if other in self.pad_geoms:
                    n_pad += 1
                pen = max(0.0, -float(con.dist))
                if pen > max_pen:
                    max_pen = pen
        return n_total, n_pad, max_pen

    def verify_candidate(self, cand: GraspCandidate) -> tuple[bool, float]:
        """Run full physics verification (approach -> close -> gravity + lift + shake)."""
        cfg = self.cfg
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        m.opt.gravity[:] = [0.0, 0.0, 0.0]

        # 1. Place target object at neutral world origin
        obj_pos_0 = np.array([0.0, 0.0, 0.35], dtype=np.float64)
        obj_quat_0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        d.qpos[self.obj_qadr:self.obj_qadr + 7] = np.concatenate([obj_pos_0, obj_quat_0])
        d.qvel[self.obj_vadr:self.obj_vadr + 6] = 0.0

        # Compute world TCP grasp & pre-grasp poses
        R_tcp_grasp = quat_wxyz_to_rotmat(cand.quaternion)
        p_tcp_grasp = obj_pos_0 + cand.position
        z_approach = R_tcp_grasp[:, 2]
        p_tcp_pre = p_tcp_grasp - cfg.pregrasp_offset * z_approach

        # Place floating mount + mocap target at pre-grasp pose with open fingers
        p_mount_pre, q_mount_pre = self._tcp_to_mount_pose(p_tcp_pre, R_tcp_grasp)
        d.qpos[self.mount_qadr:self.mount_qadr + 7] = np.concatenate([p_mount_pre, q_mount_pre])
        d.qvel[self.mount_vadr:self.mount_vadr + 6] = 0.0
        d.mocap_pos[self.mocap_id] = p_mount_pre
        d.mocap_quat[self.mocap_id] = q_mount_pre
        d.ctrl[self.grip_act_id] = cfg.open_ctrl
        mujoco.mj_forward(m, d)

        # Reject immediately if gripper already penetrates object at pre-grasp
        n_con, _, max_pen = self._gripper_object_contacts()
        if n_con > 0 and max_pen > cfg.max_pregrasp_penetration:
            return False, 0.0

        # 2. Smooth approach from pre-grasp to grasp pose (fingers open, zero gravity)
        p_mount_grasp, q_mount_grasp = self._tcp_to_mount_pose(p_tcp_grasp, R_tcp_grasp)
        for s in range(1, cfg.approach_steps + 1):
            alpha = s / float(cfg.approach_steps)
            d.mocap_pos[self.mocap_id] = (1.0 - alpha) * p_mount_pre + alpha * p_mount_grasp
            d.mocap_quat[self.mocap_id] = q_mount_grasp
            d.ctrl[self.grip_act_id] = cfg.open_ctrl
            mujoco.mj_step(m, d)

        # Check object wasn't pushed away during open approach
        obj_pos_after_app = d.qpos[self.obj_qadr:self.obj_qadr + 3].copy()
        if float(np.linalg.norm(obj_pos_after_app - obj_pos_0)) > cfg.max_approach_displacement:
            return False, 0.0

        # 3. Close Robotiq 2F-85 fingers onto object
        d.mocap_pos[self.mocap_id] = p_mount_grasp
        d.mocap_quat[self.mocap_id] = q_mount_grasp
        d.ctrl[self.grip_act_id] = cfg.close_ctrl
        for _ in range(cfg.close_steps):
            mujoco.mj_step(m, d)

        grip_after_close = self._get_gripper_pos()
        n_con_close, n_pad_close, _ = self._gripper_object_contacts()
        if grip_after_close > cfg.max_empty_gripper_pos or n_con_close == 0:
            return False, 0.0

        # Record object pose relative to TCP right after grasp closure
        tcp_p0 = d.site_xpos[self.tcp_site_id].copy()
        tcp_R0 = d.site_xmat[self.tcp_site_id].reshape(3, 3).copy()
        obj_p0 = d.xpos[self.obj_body_id].copy()
        obj_R0 = d.xmat[self.obj_body_id].reshape(3, 3).copy()
        rel_p0 = tcp_R0.T @ (obj_p0 - tcp_p0)
        rel_R0 = tcp_R0.T @ obj_R0

        # 4. Enable gravity + perform upward lift & multi-axis shake perturbation
        m.opt.gravity[:] = [0.0, 0.0, -9.81]
        for s in range(1, cfg.shake_steps + 1):
            frac = s / float(cfg.shake_steps)
            dz = cfg.lift_height * min(1.0, frac / 0.5)
            shake_phase = 2.0 * np.pi * 1.5 * frac
            dx = cfg.shake_amplitude * np.sin(shake_phase) * np.sin(np.pi * frac)
            dy = cfg.shake_amplitude * np.cos(shake_phase) * np.sin(np.pi * frac)
            d.mocap_pos[self.mocap_id] = p_mount_grasp + np.array([dx, dy, dz], dtype=np.float64)
            d.mocap_quat[self.mocap_id] = q_mount_grasp
            d.ctrl[self.grip_act_id] = cfg.close_ctrl
            mujoco.mj_step(m, d)

        # 5. Evaluate post-perturbation hold stability
        grip_end = self._get_gripper_pos()
        n_con_end, n_pad_end, _ = self._gripper_object_contacts()
        if grip_end > cfg.max_empty_gripper_pos or n_con_end == 0:
            return False, 0.0

        tcp_p1 = d.site_xpos[self.tcp_site_id].copy()
        tcp_R1 = d.site_xmat[self.tcp_site_id].reshape(3, 3).copy()
        obj_p1 = d.xpos[self.obj_body_id].copy()
        obj_R1 = d.xmat[self.obj_body_id].reshape(3, 3).copy()
        rel_p1 = tcp_R1.T @ (obj_p1 - tcp_p1)
        rel_R1 = tcp_R1.T @ obj_R1

        pos_drift = float(np.linalg.norm(rel_p1 - rel_p0))
        R_diff = rel_R0.T @ rel_R1
        cos_ang = float(np.clip(0.5 * (np.trace(R_diff) - 1.0), -1.0, 1.0))
        rot_drift_rad = float(np.arccos(cos_ang))
        rot_drift_deg = float(np.rad2deg(rot_drift_rad))

        if pos_drift > cfg.max_rel_pos_drift or rot_drift_deg > cfg.max_rel_rot_deg:
            return False, 0.0

        pad_bonus = 0.05 if (n_pad_close > 0 and n_pad_end > 0) else 0.0
        pos_score = float(np.exp(-pos_drift / 0.015))
        rot_score = float(np.exp(-rot_drift_rad / 0.45))
        sim_score = float(
            np.clip(
                0.40 * cand.antipodal_score + 0.35 * pos_score + 0.20 * rot_score + pad_bonus,
                0.0,
                1.0,
            )
        )
        return True, sim_score


def build_or_load_grasp_bank(
    mesh: RawMesh,
    *,
    mass: float = 0.1,
    friction: tuple[float, float, float] = (0.8, 0.01, 0.001),
    sampler_cfg: AntipodalSamplerConfig | None = None,
    verifier_cfg: VerifierConfig | None = None,
    seed: int = 0,
    force_recompute: bool = False,
    verbose: bool = True,
) -> tuple[list[GraspCandidate], dict[str, Any]]:
    """Run Stage 1 (Antipodal Sampling) + Stage 2 (Floating-Gripper Verification) with disk cache.

    Returns:
        verified_grasps: sorted list of verified `GraspCandidate`s (best `sim_score` first)
        stats: summary dict with mesh metadata, sampled count, verified count, cache hit flag
    """
    s_cfg = sampler_cfg or AntipodalSamplerConfig()
    v_cfg = verifier_cfg or VerifierConfig()
    cache_dir = Path(v_cfg.cache_dir)
    cache_key = mesh.cache_key(mass=mass, friction=friction)
    cache_file = cache_dir / f"{cache_key}.json"

    if not force_recompute and cache_file.is_file():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        grasps = [GraspCandidate.from_dict(g) for g in payload.get("verified_grasps", [])]
        stats = dict(payload.get("stats", {}))
        stats["cache_hit"] = True
        stats["cache_file"] = str(cache_file)
        if verbose:
            print(
                f"[grasp_bank] Cache hit for {mesh.name}: "
                f"{len(grasps)} verified grasps ({cache_file.name})"
            )
        return grasps, stats

    # Stage 1: Unified Offline Antipodal Sampling on Raw Mesh
    candidates = sample_antipodal_grasps(mesh, cfg=s_cfg, seed=seed)

    # Stage 2: Sim-in-the-Loop Verification (Floating Gripper)
    verified: list[GraspCandidate] = []
    if candidates:
        verifier = FloatingGripperVerifier(mesh, mass=mass, friction=friction, cfg=v_cfg)
        for cand in candidates:
            ok, sim_score = verifier.verify_candidate(cand)
            if ok:
                cand.verified = True
                cand.sim_score = sim_score
                verified.append(cand)
        verified.sort(key=lambda c: c.sim_score, reverse=True)

    stats = {
        "object_name": mesh.name,
        "source_path": str(mesh.source_path) if mesh.source_path is not None else None,
        "primitive_kind": mesh.primitive_kind,
        "scale": float(mesh.scale),
        "collision_mode": mesh.collision_mode,
        "n_vertices": int(len(mesh.vertices)),
        "n_faces": int(len(mesh.faces)),
        "extents_m": [float(v) for v in mesh.extents],
        "n_antipodal_candidates": int(len(candidates)),
        "n_verified_grasps": int(len(verified)),
        "pass_rate": float(len(verified) / len(candidates)) if candidates else 0.0,
        "best_sim_score": float(verified[0].sim_score) if verified else 0.0,
        "cache_hit": False,
        "cache_file": str(cache_file),
    }

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {
                "stats": stats,
                "verified_grasps": [g.to_dict() for g in verified],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if verbose:
        print(
            f"[grasp_bank] {mesh.name}: sampled {len(candidates)} antipodal -> "
            f"verified {len(verified)} floating-gripper grasps "
            f"(pass={100.0 * stats['pass_rate']:.1f}%, best={stats['best_sim_score']:.3f})"
        )
    return verified, stats
