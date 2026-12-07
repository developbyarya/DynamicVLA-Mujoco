"""Non-destructive Damped-Least-Squares (DLS) IK solver & min-jerk trajectory utilities.

Dipakai oleh `expert.py` (penyaringan IK statis dan eksekusi trajektori dengan kontinuitas
sendi). Menggunakan salinan `MjData` internal sehingga tidak pernah mengubah `env.data`.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation antara dua quaternion unit wxyz."""
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return quat_normalize((1.0 - t) * q0 + t * q1)
    theta0 = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    sin0 = float(np.sin(theta0))
    theta = theta0 * float(t)
    s0 = np.sin(theta0 - theta) / sin0
    s1 = np.sin(theta) / sin0
    return quat_normalize(s0 * q0 + s1 * q1)


def min_jerk_scalar(s: np.ndarray | float) -> np.ndarray | float:
    """Profil minimum-jerk orde-5: 10*s^3 - 15*s^4 + 6*s^5 untuk s dalam [0, 1]."""
    sc = np.clip(s, 0.0, 1.0)
    return sc**3 * (10.0 + sc * (-15.0 + 6.0 * sc))


def interpolate_pose_min_jerk(
    pos0: np.ndarray,
    quat0: np.ndarray,
    pos1: np.ndarray,
    quat1: np.ndarray,
    n_steps: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Interpolasi pose 6-DoF dengan profil kecepatan minimum-jerk + SLERP."""
    p0 = np.asarray(pos0, dtype=np.float64).reshape(3)
    p1 = np.asarray(pos1, dtype=np.float64).reshape(3)
    q0 = quat_normalize(quat0)
    q1 = quat_normalize(quat1)
    n_steps = max(1, int(n_steps))
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(1, n_steps + 1):
        alpha = float(min_jerk_scalar(i / float(n_steps)))
        p = (1.0 - alpha) * p0 + alpha * p1
        q = quat_slerp(q0, q1, alpha)
        out.append((p, q))
    return out


def interpolate_joints_min_jerk(
    q0: np.ndarray,
    q1: np.ndarray,
    n_steps: int,
) -> np.ndarray:
    """Interpolasi ruang sendi (n_steps, 7) dengan profil minimum-jerk."""
    a = np.asarray(q0, dtype=np.float64).reshape(-1)
    b = np.asarray(q1, dtype=np.float64).reshape(-1)
    n_steps = max(1, int(n_steps))
    alphas = np.asarray([min_jerk_scalar(i / float(n_steps)) for i in range(1, n_steps + 1)], dtype=np.float64)
    return a[None, :] + alphas[:, None] * (b - a)[None, :]


@dataclass(frozen=True)
class IKResult:
    success: bool
    q: np.ndarray
    pos_err_m: float
    rot_err_rad: float
    iters: int


class DampedLeastSquaresIK:
    """Solver IK DLS multi-iterasi non-destruktif untuk Franka Panda 7-DOF."""

    def __init__(
        self,
        model: mujoco.MjModel,
        arm_qadr: list[int] | np.ndarray,
        arm_dadr: list[int] | np.ndarray,
        ctrl_lo: np.ndarray,
        ctrl_hi: np.ndarray,
        tcp_site_id: int,
        q_home: np.ndarray,
    ) -> None:
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.arm_qadr = np.asarray(arm_qadr, dtype=np.int32)
        self.arm_dadr = np.asarray(arm_dadr, dtype=np.int32)
        self.lo = np.asarray(ctrl_lo, dtype=np.float64).copy()
        self.hi = np.asarray(ctrl_hi, dtype=np.float64).copy()
        self.tcp_site_id = int(tcp_site_id)
        self.q_home = np.asarray(q_home, dtype=np.float64).copy()
        self._jp = np.zeros((3, model.nv), dtype=np.float64)
        self._jr = np.zeros((3, model.nv), dtype=np.float64)

    def forward_kinematics(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Hitung pose world `(pos (3,), quat_wxyz (4,))` site TCP untuk konfigurasi `q`."""
        self.scratch.qpos[self.arm_qadr] = np.asarray(q, dtype=np.float64)
        mujoco.mj_fwdPosition(self.model, self.scratch)
        pos = self.scratch.site_xpos[self.tcp_site_id].copy()
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, self.scratch.site_xmat[self.tcp_site_id])
        return pos, quat

    def solve(
        self,
        target_pos_world: np.ndarray,
        target_quat_world: np.ndarray,
        *,
        q_init: np.ndarray | None = None,
        q_nominal: np.ndarray | None = None,
        max_iters: int = 80,
        pos_tol: float = 0.002,
        rot_tol: float = 0.02,
        damping: float = 0.05,
        step_limit: float = 0.25,
        nullspace_gain: float = 0.08,
        margin: float = 0.02,
    ) -> IKResult:
        """Selesaikan IK untuk pose TCP target dalam frame dunia dengan menjaga batas sendi."""
        p_t = np.asarray(target_pos_world, dtype=np.float64).reshape(3)
        q_t = quat_normalize(target_quat_world)
        q_nom = self.q_home if q_nominal is None else np.asarray(q_nominal, dtype=np.float64).reshape(7)
        q_cur = (self.q_home if q_init is None else np.asarray(q_init, dtype=np.float64).reshape(7)).copy()

        lo = self.lo + float(margin)
        hi = self.hi - float(margin)
        q_cur = np.clip(q_cur, lo, hi)

        eye6 = np.eye(6, dtype=np.float64)
        eye7 = np.eye(7, dtype=np.float64)
        lam2 = float(damping) ** 2

        pos_err = float("inf")
        rot_err = float("inf")
        it_used = 0

        for it in range(1, int(max_iters) + 1):
            it_used = it
            self.scratch.qpos[self.arm_qadr] = q_cur
            mujoco.mj_fwdPosition(self.model, self.scratch)

            p_c = self.scratch.site_xpos[self.tcp_site_id]
            q_c = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(q_c, self.scratch.site_xmat[self.tcp_site_id])

            e_pos = p_t - p_c
            q_c_inv = np.zeros(4, dtype=np.float64)
            mujoco.mju_negQuat(q_c_inv, q_c)
            dq_quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(dq_quat, q_t, q_c_inv)
            if dq_quat[0] < 0.0:
                dq_quat = -dq_quat
            e_rot = np.zeros(3, dtype=np.float64)
            mujoco.mju_quat2Vel(e_rot, dq_quat, 1.0)

            pos_err = float(np.linalg.norm(e_pos))
            rot_err = float(np.linalg.norm(e_rot))
            if pos_err <= pos_tol and rot_err <= rot_tol:
                return IKResult(True, q_cur.copy(), pos_err, rot_err, it)

            mujoco.mj_jacSite(self.model, self.scratch, self._jp, self._jr, self.tcp_site_id)
            J = np.vstack([self._jp[:, self.arm_dadr], self._jr[:, self.arm_dadr]])
            err = np.concatenate([e_pos, e_rot])

            JJt = J @ J.T + lam2 * eye6
            J_pinv = J.T @ np.linalg.solve(JJt, eye6)
            dq = J_pinv @ err
            if nullspace_gain > 0.0:
                N = eye7 - J_pinv @ J
                dq = dq + nullspace_gain * (N @ (q_nom - q_cur))

            norm_dq = float(np.linalg.norm(dq))
            if norm_dq > step_limit:
                dq *= step_limit / norm_dq
            q_cur = np.clip(q_cur + dq, lo, hi)

        # Evaluasi error akhir setelah iterasi terakhir
        p_c, q_c = self.forward_kinematics(q_cur)
        pos_err = float(np.linalg.norm(p_t - p_c))
        q_c_inv = np.zeros(4, dtype=np.float64)
        mujoco.mju_negQuat(q_c_inv, q_c)
        dq_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(dq_quat, q_t, q_c_inv)
        if dq_quat[0] < 0.0:
            dq_quat = -dq_quat
        e_rot = np.zeros(3, dtype=np.float64)
        mujoco.mju_quat2Vel(e_rot, dq_quat, 1.0)
        rot_err = float(np.linalg.norm(e_rot))
        ok = (pos_err <= pos_tol * 2.5) and (rot_err <= rot_tol * 2.5)
        return IKResult(ok, q_cur.copy(), pos_err, rot_err, it_used)

    def solve_with_restarts(
        self,
        target_pos_world: np.ndarray,
        target_quat_world: np.ndarray,
        *,
        q_init: np.ndarray | None = None,
        n_restarts: int = 3,
        rng: np.random.Generator | None = None,
        **kwargs,
    ) -> IKResult:
        """Coba dari `q_init` (untuk kontinuitas sendi) lalu beberapa restart acak bila gagal."""
        best = self.solve(target_pos_world, target_quat_world, q_init=q_init, **kwargs)
        if best.success:
            return best
        rng = rng if rng is not None else np.random.default_rng(0)
        for _ in range(int(n_restarts)):
            q_seed = np.clip(self.q_home + rng.uniform(-0.6, 0.6, size=7), self.lo + 0.05, self.hi - 0.05)
            cand = self.solve(target_pos_world, target_quat_world, q_init=q_seed, **kwargs)
            if cand.success:
                return cand
            if (cand.pos_err_m + 0.1 * cand.rot_err_rad) < (best.pos_err_m + 0.1 * best.rot_err_rad):
                best = cand
        return best
