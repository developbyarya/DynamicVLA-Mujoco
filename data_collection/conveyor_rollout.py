"""Stage 3: Privileged Conveyor Rollout on `sim.ConveyorEnv` with Visual Domain Randomization.

Executes synchronous lock-step pick-and-lift or pick-and-place episodes on
`sim.ConveyorEnv`:
  - Uses verified object-frame grasps from Stage 1 (raw mesh antipodal sampling)
    + Stage 2 (floating Robotiq 2F-85 verification).
  - Supports `--place` (`place_mode=True`): after a verified grasp & lift, uses
    direct multi-iteration nullspace DLS IK to transport the object above the
    placement box in `sim.py`, lower it inside, release, and retract cleanly.
  - Supports continuous multi-object episodes bounded by simulation duration
    (`episode_duration`) and/or total objects passing the conveyor workstation
    (`object_count`), cleanly returning home after each pick/place to intercept
    subsequent target objects.
  - Applies per-episode Visual Domain Randomization via `VisualDomainRandomizer`.
  - Runs ALL computation (grasp selection, IK, camera rendering, photometric
    augmentation, telemetry capture) synchronously BEFORE advancing simulation
    time via `env.step()`, exporting exact `fps`-aligned trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from data_collection.antipodal_sampler import (
    GraspCandidate,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
)
from data_collection.domain_randomization import VisualDomainRandomizer
from data_collection.mesh_utils import RawMesh


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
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


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    if q[0] < 0.0:
        q = -q
    s = float(np.linalg.norm(q[1:]))
    if s < 1e-8:
        return 2.0 * q[1:]
    ang = 2.0 * float(np.arctan2(s, q[0]))
    return (ang / s) * q[1:]


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = q0 / max(float(np.linalg.norm(q0)), 1e-12)
    q1 = q1 / max(float(np.linalg.norm(q1)), 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = (1.0 - t) * q0 + t * q1
        return out / max(float(np.linalg.norm(out)), 1e-12)
    theta_0 = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    sin_0 = float(np.sin(theta_0))
    theta = theta_0 * float(t)
    s0 = np.sin(theta_0 - theta) / sin_0
    s1 = np.sin(theta) / sin_0
    out = s0 * q0 + s1 * q1
    return out / max(float(np.linalg.norm(out)), 1e-12)


def _flip_z180_rotmat(R: np.ndarray) -> np.ndarray:
    """Rotate TCP 180 deg about its +Z approach axis (Robotiq 2F-85 symmetry)."""
    out = R.copy()
    out[:, 0] = -out[:, 0]
    out[:, 1] = -out[:, 1]
    return out


def _nearest_topdown_quat(current_quat_w: np.ndarray) -> np.ndarray:
    """Compute a clean top-down (`+Z = [0, 0, -1]`) orientation minimizing wrist yaw twist."""
    R_cur = quat_wxyz_to_rotmat(current_quat_w)
    x_proj = np.array([R_cur[0, 0], R_cur[1, 0], 0.0], dtype=np.float64)
    n = float(np.linalg.norm(x_proj))
    if n < 1e-4:
        x_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        x_axis = x_proj / n
    z_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(float(np.linalg.norm(y_axis)), 1e-12)
    R_down = np.column_stack([x_axis, y_axis, z_axis])
    return rotmat_to_quat_wxyz(R_down)


@dataclass(frozen=True)
class RolloutConfig:
    """Timing, tracking, IK, pick-and-place, and multi-object parameters for Stage 3 rollout."""

    fps: float = 30.0                       # Recording & control frequency (controllable variable)
    cameras: tuple[str, ...] = ("wrist_cam", "corner_cam")
    camera_sizes: dict[str, tuple[int, int]] = field(default_factory=dict)
    place_mode: bool = False                # True (`--place`): direct-IK transport & place into blue box
    episode_duration: float | None = None   # Multi-object stop condition: sim duration in seconds
    object_count: int | None = None         # Multi-object stop condition: total objects passed (picked/placed + despawned)
    max_episode_seconds: float = 18.0       # Safety timeout for single-object mode (or hard cap)
    max_wait_seconds: float = 7.0           # Max wait in single-object mode before aborting
    lead_in_seconds: float = 0.35           # Lead-in seconds kept before first arm motion
    pregrasp_offset: float = 0.095          # Pre-grasp stand-off along -Z_approach (m)
    min_approach_down_z: float = -0.45      # Require world approach z_w[2] <= this (top-down safe)
    min_tcp_z: float = 0.012                # Minimum TCP height above conveyor belt surface (m)
    reach_x_min: float = -0.26              # Upstream X bound for selecting target object (m)
    reach_x_max: float = 0.14               # Downstream X bound for selecting target object (m)
    max_lin_speed: float = 0.42             # Max Cartesian tracking speed (m/s)
    descend_speed: float = 0.24             # Descent speed along approach axis (m/s)
    max_ang_speed: float = 2.4              # Max orientation slewing speed (rad/s)
    max_dq_per_sec: float = 2.2             # Max joint velocity clamp (rad/s)
    velocity_lead_sec: float = 0.04         # Feed-forward conveyor velocity lead (s)
    close_duration: float = 0.45            # Gripper closure dwell time (s)
    lift_height: float = 0.23               # Target world Z height during lift (m)
    lift_speed: float = 0.28                # Vertical lift speed (m/s)
    hold_duration: float = 0.40             # Post-lift stability verification hold (s, pick-only mode)
    # Direct-IK placement parameters (used when `place_mode=True`)
    place_transport_speed: float = 0.46     # Cartesian speed carrying object to blue box (m/s)
    place_descend_speed: float = 0.26       # Lowering speed into box (m/s)
    place_hover_clearance: float = 0.14     # Hover height above box top walls (m)
    place_drop_height_above_floor: float = 0.085  # TCP release height above box floor (m)
    place_release_duration: float = 0.30    # Dwell with gripper open to let object drop cleanly (s)
    return_home_speed: float = 2.0          # Joint return speed between picks in multi-object mode (rad/s)
    # Pick & lift verification thresholds
    min_lift_gain: float = 0.09             # Required object Z gain for pick success (m)
    min_final_obj_z: float = 0.11           # Required lifted object Z for pick success (m)
    max_obj_tcp_dist: float = 0.14          # Max distance between object & TCP after lift (m)
    max_empty_gripper_pos: float = 0.965
    ik_iters: int = 24
    ik_damping: float = 0.045
    ik_nullspace_gain: float = 0.12
    home_jitter_std: float = 0.03           # Slight randomized initial arm posture jitter (rad)


@dataclass
class EpisodeRolloutResult:
    """Complete synchronized trajectory returned by one Stage 3 conveyor rollout."""

    success: bool
    reason: str
    fps: float
    task_prompt: str
    target_slot: int
    target_object_name: str
    frames: list[dict[str, Any]]            # Per-frame states, actions, env_states, timestamps, phases
    images: dict[str, list[np.ndarray]]     # cam_name -> list of (H, W, 3) uint8 RGB frames
    chosen_grasp: dict[str, Any] | None
    vdr_metadata: dict[str, Any]
    camera_metadata: dict[str, Any]
    metrics: dict[str, Any]


class PrivilegedConveyorController:
    """Multi-iteration IK + dynamic moving-belt privileged pick / pick-and-place controller."""

    def __init__(self, env: Any, cfg: RolloutConfig | None = None) -> None:
        self.env = env
        self.cfg = cfg or RolloutConfig()
        # Scratch MjData used exclusively for IK solves (never mutates env.data)
        self._ik_data = mujoco.MjData(env.model)
        self._arm_qadr = np.asarray(env.arm_qadr, dtype=np.intp)
        self._arm_dadr = np.asarray(env.arm_dadr, dtype=np.intp)
        self._lo = np.asarray(env.arm_ctrl_lo, dtype=np.float64)
        self._hi = np.asarray(env.arm_ctrl_hi, dtype=np.float64)
        self._home = np.asarray(env.arm_home, dtype=np.float64)
        # Per-resolution MuJoCo Renderer cache (avoids EGL context destroy/recreate churn)
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}

    def _render_camera(self, cam_name: str, width: int, height: int) -> np.ndarray:
        key = (int(width), int(height))
        renderer = self._renderers.get(key)
        if renderer is None:
            renderer = mujoco.Renderer(self.env.model, height=int(height), width=int(width))
            self._renderers[key] = renderer
        renderer.disable_depth_rendering()
        renderer.update_scene(self.env.data, camera=cam_name, scene_option=self.env._render_opt)
        return renderer.render()

    def close(self) -> None:
        """Release cached MuJoCo offscreen renderers."""
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()

    def solve_ik_world(
        self,
        target_pos_w: np.ndarray,
        target_quat_w: np.ndarray,
        q_seed: np.ndarray,
        *,
        iters: int | None = None,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Solve 7-DOF Panda IK for a world-frame TCP pose using nullspace-regularized DLS."""
        m = self.env.model
        d = self._ik_data
        d.qpos[:] = self.env.data.qpos
        q = np.clip(np.asarray(q_seed, dtype=np.float64).copy(), self._lo, self._hi)

        p_t = np.asarray(target_pos_w, dtype=np.float64).reshape(3)
        q_t = np.asarray(target_quat_w, dtype=np.float64).reshape(4)
        q_t = q_t / max(float(np.linalg.norm(q_t)), 1e-12)

        n_iters = self.cfg.ik_iters if iters is None else int(iters)
        lam2 = float(self.cfg.ik_damping) ** 2
        k_null = float(self.cfg.ik_nullspace_gain)

        jp = np.zeros((3, m.nv), dtype=np.float64)
        jr = np.zeros((3, m.nv), dtype=np.float64)
        q_cur_quat = np.zeros(4, dtype=np.float64)
        pos_err = 1e9
        rot_err = 1e9

        for _ in range(n_iters):
            d.qpos[self._arm_qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)

            p_c = d.site_xpos[self.env.tcp_site]
            mujoco.mju_mat2Quat(q_cur_quat, d.site_xmat[self.env.tcp_site])

            e_pos = p_t - p_c
            dq_rot = _quat_mul(q_t, _quat_conj(q_cur_quat))
            e_rot = _quat_to_rotvec(dq_rot)
            pos_err = float(np.linalg.norm(e_pos))
            rot_err = float(np.linalg.norm(e_rot))
            if pos_err < 1.5e-3 and rot_err < 1.5e-2:
                break

            e = np.concatenate([e_pos, e_rot])
            mujoco.mj_jacSite(m, d, jp, jr, self.env.tcp_site)
            J = np.vstack([jp[:, self._arm_dadr], jr[:, self._arm_dadr]])  # (6, 7)

            A = J @ J.T + lam2 * np.eye(6, dtype=np.float64)
            J_pinv = J.T @ np.linalg.inv(A)
            dq_task = J_pinv @ e
            null_proj = np.eye(7, dtype=np.float64) - J_pinv @ J
            dq_null = null_proj @ (k_null * (self._home - q))

            dq = np.clip(dq_task + dq_null, -0.25, 0.25)
            q = np.clip(q + dq, self._lo, self._hi)

        converged = (pos_err < 0.020) and (rot_err < 0.20)
        return q, pos_err, rot_err, converged

    def _solve_ik_robust(
        self,
        target_pos_w: np.ndarray,
        target_quat_w: np.ndarray,
        q_seed: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """Solve IK from `q_seed`, falling back to `arm_home` seed if local joint limits trap it."""
        q1, pe1, re1, ok1 = self.solve_ik_world(target_pos_w, target_quat_w, q_seed)
        if ok1:
            return q1, True
        q2, pe2, re2, ok2 = self.solve_ik_world(target_pos_w, target_quat_w, self._home, iters=32)
        if ok2:
            return q2, True
        if (pe2 + 0.1 * re2) < (pe1 + 0.1 * re1):
            return q2, (pe2 < 0.035)
        return q1, (pe1 < 0.035)

    def _get_object_pose_vel(self, slot: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(pos_w (3,), quat_w (4,), R_w (3,3), vel_w (3,))` for pool slot `slot`."""
        q_adr = self.env.qadr[slot]
        v_adr = self.env.vadr[slot]
        pos = self.env.data.qpos[q_adr:q_adr + 3].copy()
        quat = self.env.data.qpos[q_adr + 3:q_adr + 7].copy()
        quat /= max(float(np.linalg.norm(quat)), 1e-12)
        R = quat_wxyz_to_rotmat(quat)
        vel = self.env.data.qvel[v_adr:v_adr + 3].copy()
        return pos, quat, R, vel

    def _reselect_grasp_for_slot(
        self,
        slot: int,
        grasps: list[GraspCandidate],
        q_cur: np.ndarray,
        cur_tcp_quat: np.ndarray,
    ) -> tuple[GraspCandidate, np.ndarray, np.ndarray] | None:
        """Pick the best currently top-down verified grasp on `slot` (handles rolling objects)."""
        cfg = self.cfg
        obj_p, _, obj_R, _ = self._get_object_pose_vel(slot)
        best: tuple[float, GraspCandidate, np.ndarray, np.ndarray] | None = None

        for cand in grasps[:36]:
            R_raw = quat_wxyz_to_rotmat(cand.quaternion)
            p_w = obj_p + obj_R @ cand.position
            R_w = obj_R @ R_raw
            z_app = R_w[:, 2]
            if z_app[2] > cfg.min_approach_down_z or p_w[2] < cfg.min_tcp_z:
                continue
            for flip_180 in (False, True):
                R_local = _flip_z180_rotmat(R_raw) if flip_180 else R_raw
                R_try = obj_R @ R_local
                q_try = rotmat_to_quat_wxyz(R_try)
                rot_align = abs(float(np.dot(q_try, cur_tcp_quat)))
                down_score = float(np.clip(-z_app[2], 0.0, 1.0))
                score = 0.45 * cand.sim_score + 0.35 * down_score + 0.20 * rot_align
                if best is None or score > best[0]:
                    _, _, _, ok = self.solve_ik_world(p_w, q_try, q_cur, iters=16)
                    if ok:
                        best = (score, cand, cand.position.copy(), R_local)

        if best is None:
            return None
        return best[1], best[2], best[3]

    def select_target_and_grasp(
        self,
        grasp_banks: dict[int, list[GraspCandidate]],
        q_cur: np.ndarray,
        allowed_slots: set[int] | None = None,
        exclude_spawn_ids: set[int] | None = None,
    ) -> tuple[int, GraspCandidate, bool] | None:
        """Select the best reachable, collision-safe verified grasp on an active conveyor object.

        - When `allowed_slots` is provided, ONLY objects whose pool slot is in `allowed_slots`
          may be grasped; all other active objects on the belt are treated as clutter obstacles.
        - Skips any object already inside the placement box or whose `slot_spawn_id` is in
          `exclude_spawn_ids`.
        """
        cfg = self.cfg
        env = self.env
        active_slots = np.flatnonzero(env.active)
        if len(active_slots) == 0:
            return None

        best_choice: tuple[float, int, GraspCandidate, bool] | None = None
        belt_half_w = 0.5 * float(env.belt_width)

        for slot in active_slots:
            slot = int(slot)
            if allowed_slots is not None and slot not in allowed_slots:
                continue
            uid = int(env.slot_spawn_id[slot]) if hasattr(env, "slot_spawn_id") else slot
            if exclude_spawn_ids is not None and uid in exclude_spawn_ids:
                continue
            grasps = grasp_banks.get(slot, [])
            if not grasps:
                continue

            obj_p, _, obj_R, obj_v = self._get_object_pose_vel(slot)
            # Never pick objects already placed in the placement box
            if hasattr(env, "is_in_place_box") and env.is_in_place_box(*obj_p):
                continue
            # Wait until object has landed on belt and is inside the reachable interception zone
            if not (cfg.reach_x_min <= obj_p[0] <= cfg.reach_x_max):
                continue
            if abs(obj_p[1]) > belt_half_w - 0.025:
                continue
            if obj_p[2] < -0.02 or abs(obj_v[2]) > 0.12:
                continue

            # Collect neighboring objects on the belt for clutter clearance check
            other_positions = []
            for other in active_slots:
                other = int(other)
                if other == slot:
                    continue
                op, _, _, _ = self._get_object_pose_vel(other)
                if abs(op[1]) <= belt_half_w + 0.05:
                    other_positions.append((op, float(env.obj_radius[other])))

            pred_shift = np.array([max(0.0, float(env.belt_speed)) * 0.50, 0.0, 0.0])

            for cand in grasps[:32]:
                R_obj_tcp = quat_wxyz_to_rotmat(cand.quaternion)
                p_w = obj_p + obj_R @ cand.position
                R_w = obj_R @ R_obj_tcp
                z_app = R_w[:, 2]

                if z_app[2] > cfg.min_approach_down_z:
                    continue
                if p_w[2] < cfg.min_tcp_z:
                    continue

                p_pre = p_w - cfg.pregrasp_offset * z_app
                if p_pre[2] < 0.075:
                    continue
                if abs(p_w[1]) > belt_half_w - 0.02:
                    continue

                cluttered = False
                for op, orad in other_positions:
                    if float(np.linalg.norm(p_w[:2] - op[:2])) < (orad + 0.012):
                        if abs(p_w[2] - op[2]) < (orad + 0.020):
                            cluttered = True
                            break
                if cluttered:
                    continue

                for flip_180 in (False, True):
                    R_try = _flip_z180_rotmat(R_w) if flip_180 else R_w
                    q_try = rotmat_to_quat_wxyz(R_try)

                    q_pre, _, _, ok_pre = self.solve_ik_world(p_pre + pred_shift, q_try, q_cur, iters=18)
                    if not ok_pre:
                        continue
                    q_grp, _, _, ok_grp = self.solve_ik_world(p_w + pred_shift, q_try, q_pre, iters=18)
                    if not ok_grp:
                        continue

                    down_score = float(np.clip(-z_app[2], 0.0, 1.0))
                    joint_cost = float(np.linalg.norm(q_grp - self._home))
                    center_bonus = float(np.exp(-((obj_p[0] + 0.04) / 0.22) ** 2))
                    total_score = (
                        0.50 * cand.sim_score
                        + 0.25 * down_score
                        + 0.15 * center_bonus
                        + 0.10 * float(np.exp(-0.25 * joint_cost))
                    )
                    if best_choice is None or total_score > best_choice[0]:
                        best_choice = (total_score, slot, cand, flip_180)

        if best_choice is None:
            return None
        _, slot, cand, flip_180 = best_choice
        return slot, cand, flip_180

    def _make_task_prompt(
        self,
        obj_name: str,
        *,
        place_mode: bool = False,
        multi_object: bool = False,
        target_names: list[str] | None = None,
    ) -> str:
        if multi_object:
            if target_names and len(target_names) == 1:
                clean = target_names[0].replace("_", " ").strip()
                subject = f"the {clean} objects"
            elif target_names and len(target_names) <= 3:
                cleaned = ", ".join(n.replace("_", " ").strip() for n in target_names)
                subject = f"the {cleaned} objects"
            else:
                subject = "objects"
            if place_mode:
                return f"pick up {subject} from the moving conveyor belt and place them in the blue box"
            return f"pick up {subject} from the moving conveyor belt"

        clean = obj_name.replace("_", " ").strip()
        if place_mode:
            return f"pick up the {clean} from the moving conveyor belt and place it in the blue box"
        return f"pick up the {clean} from the moving conveyor belt"

    def _ensure_target_slot_spawned(
        self,
        allowed_target_slots: set[int],
        rng: np.random.Generator,
    ) -> int:
        """Ensure at least one slot from `allowed_target_slots` is active on the belt at episode start."""
        env = self.env
        active_targets = [s for s in sorted(allowed_target_slots) if env.active[s]]
        if active_targets:
            return int(active_targets[0])

        sorted_allowed = sorted(allowed_target_slots)
        chosen = int(sorted_allowed[int(rng.integers(0, len(sorted_allowed)))])

        active_others = [int(i) for i in np.flatnonzero(env.active) if int(i) != chosen]
        y_candidates = [float(rng.uniform(-0.11, 0.11)) for _ in range(12)]
        best_y = y_candidates[0]
        best_min_dist = -1.0
        for yc in y_candidates:
            if not active_others:
                best_y = yc
                break
            min_d = min(
                abs(yc - float(env.data.qpos[env.qadr[o] + 1])) for o in active_others
            )
            if min_d > best_min_dist:
                best_min_dist = min_d
                best_y = yc

        pos = np.array(
            [
                float(env.start_x) + float(rng.uniform(-0.04, 0.04)),
                best_y,
                0.01 + float(env.obj_radius[chosen]),
            ],
            dtype=np.float64,
        )
        env._activate(chosen, pos)
        env.n_spawned += 1
        mujoco.mj_forward(env.model, env.data)
        return chosen

    def _check_grasp_lifted(
        self,
        slot: int,
        obj_z_at_grasp: float,
    ) -> tuple[bool, float, float, float, float]:
        """Check whether `slot` is genuinely lifted and held by the gripper.

        Returns `(ok, lift_gain, cur_obj_z, obj_tcp_dist, gripper_pos)`.
        """
        cfg = self.cfg
        env = self.env
        if slot < 0 or not env.active[slot]:
            return False, 0.0, 0.0, 999.0, float(env.get_gripper_position())
        cur_p, _, _, _ = self._get_object_pose_vel(slot)
        cur_tcp = env.data.site_xpos[env.tcp_site].copy()
        cur_grip = float(env.get_gripper_position())
        gain = float(cur_p[2] - obj_z_at_grasp)
        dist = float(np.linalg.norm(cur_p - cur_tcp))
        ok = (
            gain >= cfg.min_lift_gain
            and float(cur_p[2]) >= cfg.min_final_obj_z
            and dist <= cfg.max_obj_tcp_dist
            and cur_grip < cfg.max_empty_gripper_pos
        )
        return ok, gain, float(cur_p[2]), dist, cur_grip

    def run_episode(
        self,
        grasp_banks: dict[int, list[GraspCandidate]],
        meshes: dict[int, RawMesh],
        *,
        allowed_target_slots: set[int] | None = None,
        target_object_name: str | None = None,
        target_object_names: list[str] | None = None,
        vdr: VisualDomainRandomizer | None = None,
        rng: np.random.Generator | None = None,
    ) -> EpisodeRolloutResult:
        """Execute one complete synchronous lock-step rollout episode on `sim.ConveyorEnv`.

        Supports:
          - Single-object pick-and-lift (default)
          - Single-object pick-and-place into the blue box via direct IK (`place_mode=True`)
          - Multi-object pick or pick-and-place bounded by `episode_duration` and/or `object_count`
        """
        cfg = self.cfg
        env = self.env
        rng = rng or np.random.default_rng(0)
        allowed_set = set(int(s) for s in allowed_target_slots) if allowed_target_slots is not None else None
        multi_object = (cfg.episode_duration is not None) or (cfg.object_count is not None)

        if cfg.place_mode:
            box_pose = env.get_place_box_pose()
            if not box_pose.get("enabled", False):
                raise RuntimeError(
                    "place_mode (--place) requires the placement box to be enabled in sim.ConveyorEnv."
                )
        else:
            box_pose = env.get_place_box_pose() if hasattr(env, "get_place_box_pose") else None

        env.reset()

        # Apply Visual Domain Randomization for this episode
        vdr_meta = vdr.randomize(rng) if vdr is not None else {"enabled": False}
        mujoco.mj_forward(env.model, env.data)

        # Slight randomized initial arm posture near arm_home for visual/kinematic diversity
        q_start = self._home.copy()
        if cfg.home_jitter_std > 0.0:
            q_start = np.clip(
                q_start + rng.normal(0.0, cfg.home_jitter_std, size=7),
                self._lo,
                self._hi,
            )
            for adr, qv in zip(env.arm_qadr, q_start):
                env.data.qpos[adr] = float(qv)
            env.set_arm_targets(q_start)
            env.set_gripper(False)
            mujoco.mj_forward(env.model, env.data)

        # Resolve camera resolutions and record exact per-episode camera metadata
        cam_names = [c for c in cfg.cameras if c in env.camera_names]
        if not cam_names:
            raise ValueError(f"None of requested cameras {cfg.cameras} exist in env ({env.camera_names})")

        cam_sizes: dict[str, tuple[int, int]] = {}
        cam_meta: dict[str, Any] = {}
        for cname in cam_names:
            if cname in cfg.camera_sizes:
                w, h = cfg.camera_sizes[cname]
            else:
                w, h = env._resolve_cam_size(cname, None, None)
            cam_sizes[cname] = (int(w), int(h))
            intr = env.get_camera_intrinsics(cname, width=w, height=h)
            cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, cname)
            cam_meta[cname] = {
                "width": int(w),
                "height": int(h),
                "intrinsics": intr,
                "fovy": float(env.model.cam_fovy[cid]),
            }

        # Step once at t=0 so the initial batch spawns on the belt cleanly
        env.set_arm_targets(q_start)
        env.set_gripper(False)
        env.step()

        # Guarantee at least one target object from `allowed_target_slots` is spawned on the belt
        if allowed_set:
            self._ensure_target_slot_spawned(allowed_set, rng)

        active_distractors = sorted(
            {
                meshes[int(i)].name
                for i in np.flatnonzero(env.active)
                if (allowed_set is not None and int(i) not in allowed_set and int(i) in meshes)
            }
        )

        dt_frame = 1.0 / float(cfg.fps)
        # Compute safe maximum frame cap
        if cfg.episode_duration is not None:
            hard_max_s = max(float(cfg.episode_duration) + 0.5, float(cfg.max_episode_seconds))
            # If strictly bounded by episode_duration, cap right at episode_duration
            if cfg.object_count is None:
                hard_max_s = float(cfg.episode_duration)
        elif cfg.object_count is not None:
            # Generous time budget for N objects flowing down the belt + pick/place cycles
            est_belt_period = max(2.5, float(env.spawn_interval))
            hard_max_s = max(
                float(cfg.max_episode_seconds),
                float(cfg.object_count) * (est_belt_period + (6.0 if cfg.place_mode else 4.0)) + 12.0,
            )
        else:
            hard_max_s = float(cfg.max_episode_seconds) + (8.0 if cfg.place_mode else 0.0)

        max_frames = max(1, int(round(hard_max_s * cfg.fps)))
        max_wait_frames = max(1, int(round(cfg.max_wait_seconds * cfg.fps)))
        close_frames = max(1, int(round(cfg.close_duration * cfg.fps)))
        hold_frames = max(1, int(round(cfg.hold_duration * cfg.fps)))
        release_frames = max(1, int(round(cfg.place_release_duration * cfg.fps)))
        lead_in_frames = max(0, int(round(cfg.lead_in_seconds * cfg.fps)))

        # State machine variables
        phase = "WAIT_OBJECT"
        target_slot = -1
        target_uid = -1
        chosen_cand: GraspCandidate | None = None
        first_chosen_cand: GraspCandidate | None = None
        R_obj_tcp = np.eye(3, dtype=np.float64)
        p_obj_tcp = np.zeros(3, dtype=np.float64)

        q_cmd = q_start.copy()
        grip_cmd = 0.0
        tcp_pos_ref = env.data.site_xpos[env.tcp_site].copy()
        tcp_quat_ref = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(tcp_quat_ref, env.data.site_xmat[env.tcp_site])

        descend_offset = cfg.pregrasp_offset
        phase_frame = 0
        motion_start_frame: int | None = None
        obj_z_at_grasp = 0.0
        close_anchor_pos = np.zeros(3, dtype=np.float64)
        close_anchor_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        lift_start_pos = np.zeros(3, dtype=np.float64)
        lift_target_pos = np.zeros(3, dtype=np.float64)
        place_hover_pos = np.zeros(3, dtype=np.float64)
        place_drop_pos = np.zeros(3, dtype=np.float64)
        place_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # Multi-object instance accounting (exact, zero double-counting)
        handled_spawn_ids: set[int] = set()
        placed_spawn_ids: set[int] = set()
        passed_unpicked_ids: set[int] = set()
        picked_events: list[dict[str, Any]] = []
        n_pick_attempts = 0
        n_picks_succeeded = 0
        n_placements_succeeded = 0
        last_successful_slot = -1
        last_lift_metrics: dict[str, Any] = {}

        # Snapshot currently active (slot -> spawn_id) to detect belt despawns accurately
        def _active_uid_map() -> dict[int, int]:
            if not hasattr(env, "slot_spawn_id"):
                return {int(i): int(i) for i in np.flatnonzero(env.active)}
            return {int(i): int(env.slot_spawn_id[int(i)]) for i in np.flatnonzero(env.active)}

        prev_active_uids = _active_uid_map()

        raw_frames: list[dict[str, Any]] = []
        raw_images: dict[str, list[np.ndarray]] = {c: [] for c in cam_names}

        t_start = float(env.data.time)
        success = False
        reason = "timeout"
        max_dq_step = cfg.max_dq_per_sec * dt_frame
        done_episode = False

        for k in range(max_frames):
            # Update passed-unpicked counter from any slot that despawned on the previous step
            cur_active_uids = _active_uid_map()
            for s_idx, prev_uid in prev_active_uids.items():
                if cur_active_uids.get(s_idx) != prev_uid:
                    if prev_uid not in handled_spawn_ids and prev_uid not in placed_spawn_ids:
                        passed_unpicked_ids.add(prev_uid)
            prev_active_uids = cur_active_uids

            elapsed_sim_s = float(env.data.time) - t_start
            n_objects_passed = len(handled_spawn_ids | passed_unpicked_ids)

            # Check multi-object stop conditions BEFORE starting a new pick
            duration_reached = (cfg.episode_duration is not None) and (elapsed_sim_s >= cfg.episode_duration - 1e-6)
            count_reached = (cfg.object_count is not None) and (n_objects_passed >= cfg.object_count)
            if multi_object and duration_reached:
                reason = "episode_duration_reached"
                break
            if multi_object and count_reached and phase in ("WAIT_OBJECT", "RETURN_HOME"):
                reason = "object_count_reached"
                break

            # ================================================================
            # SYNCHRONOUS PROCESSING PHASE (sim time is FROZEN here)
            # 1. Read observations & privileged state
            # ================================================================
            q_cur = env.get_arm_qpos().astype(np.float64)
            qvel_cur = env.get_arm_qvel().astype(np.float64)
            grip_cur = float(env.get_gripper_position())
            ee_pos_b, ee_quat_b = env.get_ee_pose_base()
            tcp_pos_w = env.data.site_xpos[env.tcp_site].copy()
            tcp_quat_w = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(tcp_quat_w, env.data.site_xmat[env.tcp_site])

            # Privileged target object state
            if target_slot >= 0 and env.active[target_slot]:
                obj_p, obj_q, obj_R, obj_v = self._get_object_pose_vel(target_slot)
            else:
                active_ids = [
                    int(i) for i in np.flatnonzero(env.active)
                    if not (hasattr(env, "is_in_place_box") and env.is_in_place_box(*env.data.qpos[env.qadr[int(i)]:env.qadr[int(i)] + 3]))
                ]
                if allowed_set is not None:
                    allowed_active = [i for i in active_ids if i in allowed_set]
                else:
                    allowed_active = active_ids
                probe_ids = allowed_active if allowed_active else active_ids
                if probe_ids:
                    xs = [abs(float(env.data.qpos[env.qadr[i]])) for i in probe_ids]
                    nearest = int(probe_ids[int(np.argmin(xs))])
                    obj_p, obj_q, obj_R, obj_v = self._get_object_pose_vel(nearest)
                else:
                    obj_p = np.zeros(3, dtype=np.float64)
                    obj_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    obj_R = np.eye(3, dtype=np.float64)
                    obj_v = np.zeros(3, dtype=np.float64)

            # 2. Render ALL cameras synchronously while sim time is paused
            rendered_now: dict[str, np.ndarray] = {}
            for cname in cam_names:
                w, h = cam_sizes[cname]
                rgb = self._render_camera(cname, width=w, height=h)
                if vdr is not None:
                    rgb = vdr.augment_image(rgb)
                rendered_now[cname] = rgb

            # 3. Finite-State Machine planning & direct IK (still at frozen sim time!)
            q_target = q_cmd.copy()
            grip_target = grip_cmd

            if phase == "WAIT_OBJECT":
                q_target = q_start.copy()
                grip_target = 0.0
                selection = self.select_target_and_grasp(
                    grasp_banks,
                    q_cur,
                    allowed_slots=allowed_set,
                    exclude_spawn_ids=handled_spawn_ids,
                )
                if selection is not None:
                    target_slot, chosen_cand, use_flip_180 = selection
                    target_uid = (
                        int(env.slot_spawn_id[target_slot])
                        if hasattr(env, "slot_spawn_id")
                        else target_slot
                    )
                    if first_chosen_cand is None:
                        first_chosen_cand = chosen_cand
                    p_obj_tcp = chosen_cand.position.copy()
                    R_raw = quat_wxyz_to_rotmat(chosen_cand.quaternion)
                    R_obj_tcp = _flip_z180_rotmat(R_raw) if use_flip_180 else R_raw
                    tcp_pos_ref = tcp_pos_w.copy()
                    tcp_quat_ref = tcp_quat_w.copy()
                    descend_offset = cfg.pregrasp_offset
                    phase = "APPROACH_PREGRASP"
                    phase_frame = 0
                    n_pick_attempts += 1
                    if motion_start_frame is None:
                        motion_start_frame = k
                elif (not multi_object) and k >= max_wait_frames:
                    reason = "no_reachable_object_in_wait_window"
                    break

            if phase in ("APPROACH_PREGRASP", "DESCEND"):
                still_same_obj = (
                    target_slot >= 0
                    and env.active[target_slot]
                    and (not hasattr(env, "slot_spawn_id") or int(env.slot_spawn_id[target_slot]) == target_uid)
                )
                if not still_same_obj:
                    if multi_object:
                        target_slot = -1
                        phase = "RETURN_HOME"
                        phase_frame = 0
                    else:
                        reason = "target_object_despawned"
                        break
                else:
                    obj_p, _, obj_R, obj_v = self._get_object_pose_vel(target_slot)
                    R_grasp_w = obj_R @ R_obj_tcp
                    z_app_w = R_grasp_w[:, 2]

                    if z_app_w[2] > -0.45:
                        reselected = self._reselect_grasp_for_slot(
                            target_slot, grasp_banks.get(target_slot, []), q_cur, tcp_quat_w
                        )
                        if reselected is not None:
                            chosen_cand, p_obj_tcp, R_obj_tcp = reselected
                            R_grasp_w = obj_R @ R_obj_tcp
                            z_app_w = R_grasp_w[:, 2]

                    q_grasp_w = rotmat_to_quat_wxyz(R_grasp_w)
                    p_grasp_w = obj_p + obj_R @ p_obj_tcp + obj_v * cfg.velocity_lead_sec
                    p_grasp_w[2] = max(p_grasp_w[2], cfg.min_tcp_z)

                    if phase == "APPROACH_PREGRASP":
                        p_des = p_grasp_w - cfg.pregrasp_offset * z_app_w
                        p_des[2] = max(p_des[2], 0.075)
                        dp = p_des - tcp_pos_ref
                        dist = float(np.linalg.norm(dp))
                        max_step = cfg.max_lin_speed * dt_frame
                        if dist > max_step:
                            tcp_pos_ref = tcp_pos_ref + dp * (max_step / dist)
                        else:
                            tcp_pos_ref = p_des.copy()

                        ang_err = float(
                            np.linalg.norm(_quat_to_rotvec(_quat_mul(q_grasp_w, _quat_conj(tcp_quat_ref))))
                        )
                        max_ang = cfg.max_ang_speed * dt_frame
                        slerp_t = 1.0 if ang_err <= max_ang else (max_ang / max(ang_err, 1e-8))
                        tcp_quat_ref = _quat_slerp(tcp_quat_ref, q_grasp_w, slerp_t)

                        q_sol, ok = self._solve_ik_robust(tcp_pos_ref, tcp_quat_ref, q_cmd)
                        q_target = q_sol if ok else q_cmd
                        grip_target = 0.0
                        phase_frame += 1

                        live_pos_err = float(np.linalg.norm(p_des - tcp_pos_w))
                        live_rot_err = float(
                            np.linalg.norm(_quat_to_rotvec(_quat_mul(q_grasp_w, _quat_conj(tcp_quat_w))))
                        )
                        if live_pos_err < 0.022 and live_rot_err < 0.20:
                            phase = "DESCEND"
                            phase_frame = 0
                            descend_offset = cfg.pregrasp_offset
                            tcp_pos_ref = tcp_pos_w.copy()
                            tcp_quat_ref = tcp_quat_w.copy()
                        elif phase_frame > int(4.0 * cfg.fps):
                            if multi_object:
                                target_slot = -1
                                phase = "RETURN_HOME"
                                phase_frame = 0
                            else:
                                reason = "approach_timeout"
                                break

                    elif phase == "DESCEND":
                        descend_offset = max(0.0, descend_offset - cfg.descend_speed * dt_frame)
                        p_des = p_grasp_w - descend_offset * z_app_w
                        p_des[2] = max(p_des[2], cfg.min_tcp_z)

                        dp = p_des - tcp_pos_ref
                        dist = float(np.linalg.norm(dp))
                        max_step = cfg.max_lin_speed * dt_frame
                        if dist > max_step:
                            tcp_pos_ref = tcp_pos_ref + dp * (max_step / dist)
                        else:
                            tcp_pos_ref = p_des.copy()
                        tcp_quat_ref = _quat_slerp(tcp_quat_ref, q_grasp_w, 0.50)

                        q_sol, ok = self._solve_ik_robust(tcp_pos_ref, tcp_quat_ref, q_cmd)
                        q_target = q_sol if ok else q_cmd
                        grip_target = 0.0
                        phase_frame += 1

                        live_err = float(np.linalg.norm(p_grasp_w - tcp_pos_w))
                        if descend_offset <= 1e-4 and (live_err < 0.020 or phase_frame > int(1.6 * cfg.fps)):
                            phase = "CLOSE"
                            phase_frame = 0
                            obj_z_at_grasp = float(obj_p[2])
                            close_anchor_pos = p_grasp_w.copy()
                            close_anchor_quat = q_grasp_w.copy()

            elif phase == "CLOSE":
                if target_slot < 0 or not env.active[target_slot]:
                    if multi_object:
                        target_slot = -1
                        phase = "RETURN_HOME"
                        phase_frame = 0
                    else:
                        reason = "target_object_despawned_during_close"
                        break
                else:
                    frac = phase_frame / float(max(1, close_frames))
                    belt_follow_weight = max(0.0, 1.0 - 2.0 * frac)
                    close_anchor_pos[0] += float(env.belt_speed) * dt_frame * belt_follow_weight
                    q_sol, ok = self._solve_ik_robust(close_anchor_pos, close_anchor_quat, q_cmd)
                    q_target = q_sol if ok else q_cmd
                    grip_target = 1.0
                    phase_frame += 1

                    if phase_frame >= close_frames:
                        phase = "LIFT"
                        phase_frame = 0
                        lift_start_pos = tcp_pos_w.copy()
                        lift_target_pos = lift_start_pos.copy()
                        lift_target_pos[2] = max(cfg.lift_height, lift_start_pos[2] + 0.17)
                        close_anchor_quat = tcp_quat_w.copy()
                        tcp_pos_ref = lift_start_pos.copy()

            elif phase == "LIFT":
                dp = lift_target_pos - tcp_pos_ref
                dist = float(np.linalg.norm(dp))
                max_step = cfg.lift_speed * dt_frame
                if dist > max_step:
                    tcp_pos_ref = tcp_pos_ref + dp * (max_step / dist)
                else:
                    tcp_pos_ref = lift_target_pos.copy()
                q_sol, ok = self._solve_ik_robust(tcp_pos_ref, close_anchor_quat, q_cmd)
                q_target = q_sol if ok else q_cmd
                grip_target = 1.0
                phase_frame += 1

                if float(np.linalg.norm(lift_target_pos - tcp_pos_ref)) < 1e-3 and (
                    abs(tcp_pos_w[2] - lift_target_pos[2]) < 0.025 or phase_frame > int(2.0 * cfg.fps)
                ):
                    if cfg.place_mode:
                        # Verify object was actually lifted before carrying it to the blue box
                        lifted_ok, gain, cur_z, obj_dist, cur_grip = self._check_grasp_lifted(
                            target_slot, obj_z_at_grasp
                        )
                        if lifted_ok:
                            assert box_pose is not None
                            inner_xy = box_pose["inner_half_xy"]
                            jx = float(rng.uniform(-0.35 * inner_xy[0], 0.35 * inner_xy[0]))
                            jy = float(rng.uniform(-0.35 * inner_xy[1], 0.35 * inner_xy[1]))
                            bx = float(box_pose["center"][0]) + jx
                            by = float(box_pose["center"][1]) + jy
                            hover_z = max(float(box_pose["top_z"]) + cfg.place_hover_clearance, lift_target_pos[2])
                            drop_z = float(box_pose["floor_z"]) + cfg.place_drop_height_above_floor

                            place_hover_pos = np.array([bx, by, hover_z], dtype=np.float64)
                            place_drop_pos = np.array([bx, by, drop_z], dtype=np.float64)
                            place_quat = _nearest_topdown_quat(tcp_quat_w)
                            tcp_pos_ref = tcp_pos_w.copy()
                            tcp_quat_ref = tcp_quat_w.copy()
                            phase = "TRANSPORT_TO_BOX"
                            phase_frame = 0
                        else:
                            if multi_object:
                                target_slot = -1
                                grip_target = 0.0
                                phase = "RETURN_HOME"
                                phase_frame = 0
                            else:
                                reason = (
                                    f"lift_check_failed(gain={gain:.3f}m,"
                                    f"z={cur_z:.3f}m,dist={obj_dist:.3f}m,grip={cur_grip:.3f})"
                                )
                                done_episode = True
                    else:
                        phase = "HOLD"
                        phase_frame = 0

            elif phase == "HOLD":
                q_sol, ok = self._solve_ik_robust(lift_target_pos, close_anchor_quat, q_cmd)
                q_target = q_sol if ok else q_cmd
                grip_target = 1.0
                phase_frame += 1

            elif phase == "TRANSPORT_TO_BOX":
                # Smooth direct-IK transport over the conveyor rail to above the placement box
                dp = place_hover_pos - tcp_pos_ref
                dist = float(np.linalg.norm(dp))
                max_step = cfg.place_transport_speed * dt_frame
                if dist > max_step:
                    tcp_pos_ref = tcp_pos_ref + dp * (max_step / dist)
                else:
                    tcp_pos_ref = place_hover_pos.copy()
                # Keep Z safely high during horizontal transport
                assert box_pose is not None
                tcp_pos_ref[2] = max(tcp_pos_ref[2], float(box_pose["top_z"]) + 0.12)

                ang_err = float(
                    np.linalg.norm(_quat_to_rotvec(_quat_mul(place_quat, _quat_conj(tcp_quat_ref))))
                )
                max_ang = cfg.max_ang_speed * dt_frame
                slerp_t = 1.0 if ang_err <= max_ang else (max_ang / max(ang_err, 1e-8))
                tcp_quat_ref = _quat_slerp(tcp_quat_ref, place_quat, slerp_t)

                q_sol, ok = self._solve_ik_robust(tcp_pos_ref, tcp_quat_ref, q_cmd)
                q_target = q_sol if ok else q_cmd
                grip_target = 1.0
                phase_frame += 1

                live_err = float(np.linalg.norm(place_hover_pos - tcp_pos_w))
                if float(np.linalg.norm(place_hover_pos - tcp_pos_ref)) < 1e-3 and (
                    live_err < 0.025 or phase_frame > int(3.0 * cfg.fps)
                ):
                    tcp_pos_ref = tcp_pos_w.copy()
                    tcp_quat_ref = tcp_quat_w.copy()
                    phase = "DESCEND_INTO_BOX"
                    phase_frame = 0

            elif phase == "DESCEND_INTO_BOX":
                # Direct-IK vertical lowering inside the blue box walls
                dp = place_drop_pos - tcp_pos_ref
                dist = float(np.linalg.norm(dp))
                max_step = cfg.place_descend_speed * dt_frame
                if dist > max_step:
                    tcp_pos_ref = tcp_pos_ref + dp * (max_step / dist)
                else:
                    tcp_pos_ref = place_drop_pos.copy()
                tcp_quat_ref = _quat_slerp(tcp_quat_ref, place_quat, 0.5)

                q_sol, ok = self._solve_ik_robust(tcp_pos_ref, tcp_quat_ref, q_cmd)
                q_target = q_sol if ok else q_cmd
                grip_target = 1.0
                phase_frame += 1

                live_err = float(np.linalg.norm(place_drop_pos - tcp_pos_w))
                if float(np.linalg.norm(place_drop_pos - tcp_pos_ref)) < 1e-3 and (
                    live_err < 0.022 or phase_frame > int(1.8 * cfg.fps)
                ):
                    phase = "RELEASE"
                    phase_frame = 0

            elif phase == "RELEASE":
                q_sol, ok = self._solve_ik_robust(place_drop_pos, place_quat, q_cmd)
                q_target = q_sol if ok else q_cmd
                grip_target = 0.0
                phase_frame += 1

                if phase_frame >= release_frames:
                    tcp_pos_ref = tcp_pos_w.copy()
                    phase = "RETRACT_FROM_BOX"
                    phase_frame = 0

            elif phase == "RETRACT_FROM_BOX":
                # Direct-IK vertical retraction clear of the box walls
                dp = place_hover_pos - tcp_pos_ref
                dist = float(np.linalg.norm(dp))
                max_step = cfg.lift_speed * dt_frame
                if dist > max_step:
                    tcp_pos_ref = tcp_pos_ref + dp * (max_step / dist)
                else:
                    tcp_pos_ref = place_hover_pos.copy()
                q_sol, ok = self._solve_ik_robust(tcp_pos_ref, place_quat, q_cmd)
                q_target = q_sol if ok else q_cmd
                grip_target = 0.0
                phase_frame += 1

            elif phase == "RELEASE_PICK":
                # Brief release in multi-object pick-only mode before returning for the next object
                q_sol, ok = self._solve_ik_robust(lift_target_pos, close_anchor_quat, q_cmd)
                q_target = q_sol if ok else q_cmd
                grip_target = 0.0
                phase_frame += 1
                if phase_frame >= max(1, int(round(0.25 * cfg.fps))):
                    target_slot = -1
                    phase = "RETURN_HOME"
                    phase_frame = 0

            elif phase == "RETURN_HOME":
                # Smooth joint return to ready posture above the conveyor belt
                dq_home = q_start - q_cmd
                max_ret = cfg.return_home_speed * dt_frame
                step_home = np.clip(dq_home, -max_ret, max_ret)
                q_target = q_cmd + step_home
                grip_target = 0.0
                phase_frame += 1

                if float(np.max(np.abs(q_start - q_cur))) < 0.08 or phase_frame > int(2.2 * cfg.fps):
                    phase = "WAIT_OBJECT"
                    phase_frame = 0

            # Smooth joint-step clamp to produce clean, physically executable actions
            dq_delta = np.clip(q_target - q_cmd, -max_dq_step, max_dq_step)
            q_cmd = np.clip(q_cmd + dq_delta, self._lo, self._hi)
            grip_cmd = float(grip_target)
            action_8d = np.concatenate([q_cmd, [grip_cmd]]).astype(np.float32)

            # 4. Record synchronized frame k (state + action + env_state + images)
            state_8d = np.concatenate([q_cur, [grip_cur]]).astype(np.float32)
            ee_pose_7d = np.concatenate([ee_pos_b, ee_quat_b]).astype(np.float32)
            env_state_10d = np.concatenate([obj_p, obj_q, obj_v]).astype(np.float32)

            raw_frames.append(
                {
                    "observation.state": state_8d,
                    "observation.state.ee_pose": ee_pose_7d,
                    "observation.state.joint_vel": qvel_cur.astype(np.float32),
                    "observation.environment_state": env_state_10d,
                    "action": action_8d,
                    "sim_time": float(env.data.time),
                    "phase": phase,
                }
            )
            for cname in cam_names:
                raw_images[cname].append(rendered_now[cname])

            # 5. Evaluate terminal/cycle transitions AFTER recording frame k
            if done_episode:
                break

            if phase == "HOLD" and phase_frame >= hold_frames:
                lifted_ok, gain, cur_z, obj_dist, cur_grip = self._check_grasp_lifted(
                    target_slot, obj_z_at_grasp
                )
                last_lift_metrics = {
                    "final_obj_z": cur_z,
                    "lift_gain_m": gain,
                    "final_obj_tcp_dist_m": obj_dist,
                    "final_gripper_pos": cur_grip,
                }
                if lifted_ok:
                    n_picks_succeeded += 1
                    last_successful_slot = target_slot
                    handled_spawn_ids.add(target_uid)
                    picked_events.append(
                        {
                            "object_name": meshes[target_slot].name if target_slot in meshes else "unknown",
                            "slot": int(target_slot),
                            "spawn_uid": int(target_uid),
                            "placed": False,
                            "lift_gain_m": float(gain),
                            "sim_time": float(env.data.time),
                        }
                    )
                    if not multi_object:
                        success = True
                        reason = "grasp_and_lift_verified"
                        break
                    phase = "RELEASE_PICK"
                    phase_frame = 0
                else:
                    if not multi_object:
                        reason = (
                            f"lift_check_failed(gain={gain:.3f}m,"
                            f"z={cur_z:.3f}m,dist={obj_dist:.3f}m,grip={cur_grip:.3f})"
                        )
                        break
                    target_slot = -1
                    phase = "RETURN_HOME"
                    phase_frame = 0

            elif phase == "RETRACT_FROM_BOX" and (
                float(np.linalg.norm(place_hover_pos - tcp_pos_ref)) < 1e-3
                and (abs(tcp_pos_w[2] - place_hover_pos[2]) < 0.025 or phase_frame > int(1.8 * cfg.fps))
            ):
                placed_ok = False
                end_obj_p = np.zeros(3, dtype=np.float64)
                if target_slot >= 0 and env.active[target_slot]:
                    end_obj_p, _, _, _ = self._get_object_pose_vel(target_slot)
                    placed_ok = bool(env.is_in_place_box(*end_obj_p, margin=0.02))
                last_lift_metrics = {
                    "placed_in_box": placed_ok,
                    "placed_obj_pos": [float(v) for v in end_obj_p],
                    "final_obj_z": float(end_obj_p[2]),
                    "lift_gain_m": float(max(0.0, cfg.lift_height - obj_z_at_grasp)),
                    "final_gripper_pos": float(env.get_gripper_position()),
                }
                if placed_ok:
                    n_picks_succeeded += 1
                    n_placements_succeeded += 1
                    last_successful_slot = target_slot
                    handled_spawn_ids.add(target_uid)
                    placed_spawn_ids.add(target_uid)
                    picked_events.append(
                        {
                            "object_name": meshes[target_slot].name if target_slot in meshes else "unknown",
                            "slot": int(target_slot),
                            "spawn_uid": int(target_uid),
                            "placed": True,
                            "placed_pos": [float(v) for v in end_obj_p],
                            "sim_time": float(env.data.time),
                        }
                    )
                    if not multi_object:
                        success = True
                        reason = "pick_and_place_verified"
                        break
                else:
                    if not multi_object:
                        reason = f"place_check_failed(obj_pos={np.round(end_obj_p, 3).tolist()})"
                        break
                target_slot = -1
                phase = "RETURN_HOME"
                phase_frame = 0

            # ================================================================
            # SYNCHRONOUS PHYSICS ADVANCE (ONLY AFTER ALL PROCESSING FINISHES)
            # Step deterministic MuJoCo physics until next exact 1/fps boundary
            # ================================================================
            env.apply_action(action_8d)
            target_sim_time = t_start + (k + 1) * dt_frame
            while env.data.time < target_sim_time - 0.5 * env.timestep:
                env.step()

        # Final multi-object success evaluation
        n_objects_passed = len(handled_spawn_ids | passed_unpicked_ids)
        if multi_object:
            if cfg.place_mode:
                success = n_placements_succeeded >= 1
                if success and reason == "timeout":
                    reason = "multi_object_pick_and_place_completed"
                elif not success:
                    reason = f"multi_object_no_successful_placements(passed={n_objects_passed})"
            else:
                success = n_picks_succeeded >= 1
                if success and reason == "timeout":
                    reason = "multi_object_pick_completed"
                elif not success:
                    reason = f"multi_object_no_successful_picks(passed={n_objects_passed})"

        # Trim excess idle wait frames at the start (single-object mode only; keep exact duration in multi-object)
        trim_start = 0
        if (not multi_object) and motion_start_frame is not None and motion_start_frame > lead_in_frames:
            trim_start = motion_start_frame - lead_in_frames

        frames = raw_frames[trim_start:]
        images = {c: raw_images[c][trim_start:] for c in cam_names}

        for idx, fr in enumerate(frames):
            fr["frame_index"] = int(idx)
            fr["timestamp"] = float(idx / cfg.fps)

        rep_slot = last_successful_slot if last_successful_slot >= 0 else target_slot
        target_name = (
            meshes[rep_slot].name
            if rep_slot in meshes
            else (target_object_name or (target_object_names[0] if target_object_names else "unknown_object"))
        )
        task_prompt = self._make_task_prompt(
            target_name,
            place_mode=cfg.place_mode,
            multi_object=multi_object,
            target_names=target_object_names,
        )

        end_metrics: dict[str, Any] = {
            "place_mode": bool(cfg.place_mode),
            "multi_object_mode": bool(multi_object),
            "episode_duration_target_s": float(cfg.episode_duration) if cfg.episode_duration is not None else None,
            "object_count_target": int(cfg.object_count) if cfg.object_count is not None else None,
            "n_frames_raw": int(len(raw_frames)),
            "n_frames_trimmed": int(len(frames)),
            "trimmed_lead_frames": int(trim_start),
            "duration_s": float(len(frames) / cfg.fps),
            "obj_z_at_grasp": float(obj_z_at_grasp),
            "target_object_requested": target_object_name or (",".join(target_object_names) if target_object_names else target_name),
            "distractor_objects": active_distractors,
            "n_pick_attempts": int(n_pick_attempts),
            "n_picks_succeeded": int(n_picks_succeeded),
            "n_placements_succeeded": int(n_placements_succeeded),
            "n_objects_passed": int(n_objects_passed),
            "n_objects_despawned_unpicked": int(len(passed_unpicked_ids)),
            "picked_events": picked_events,
        }
        end_metrics.update(last_lift_metrics)

        return EpisodeRolloutResult(
            success=success,
            reason=reason,
            fps=float(cfg.fps),
            task_prompt=task_prompt,
            target_slot=int(rep_slot),
            target_object_name=target_name,
            frames=frames,
            images=images,
            chosen_grasp=first_chosen_cand.to_dict() if first_chosen_cand is not None else None,
            vdr_metadata=vdr_meta,
            camera_metadata=cam_meta,
            metrics=end_metrics,
        )
