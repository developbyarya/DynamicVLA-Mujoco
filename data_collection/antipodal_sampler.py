"""Stage 1: Unified Offline Antipodal Grasp Sampling on raw object meshes.

Operates directly on `RawMesh` (Wavefront `.obj` for scanned objects or exact
analytical triangle meshes for primitives):
  1. Area-weighted surface sampling + exact AABB-pruned Möller–Trumbore raycasting
     against the raw triangle mesh to discover antipodal contact pairs `(p1, p2)`.
  2. Coulomb friction-cone force-closure filtering (`-n1·c >= cos(theta_f)` and
     `n2·c >= cos(theta_f)`) and Robotiq 2F-85 width bounds.
  3. 6-DoF grasp pose generation around the closing axis with Robotiq 2F-85
     pinch-depth compensation and open-gripper geometric collision filtering
     against the raw mesh.
  4. Spatial + angular diversity selection (non-maximum suppression) to produce
     a compact, high-quality candidate set for Stage 2 Floating-Gripper
     Sim-in-the-Loop Verification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from data_collection.mesh_utils import (
    RawMesh,
    ray_mesh_intersections,
    sample_mesh_surface,
)


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to a unit wxyz quaternion."""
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
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert a unit wxyz quaternion to a 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass
class GraspCandidate:
    """A 6-DoF grasp pose expressed in the object's local coordinate frame.

    TCP convention (matches `robotiq_2f85/2f85.xml` + `sim.py` `tcp` site):
      - `+Z` = gripper approach direction (palm -> fingertips)
      - `±Y` = gripper finger closing axis (right_pad at +Y, left_pad at -Y)
      - `±X` = perpendicular finger-width axis
    """

    position: np.ndarray          # (3,) float64 TCP position in object frame
    quaternion: np.ndarray        # (4,) float64 TCP wxyz quaternion in object frame
    contact1: np.ndarray          # (3,) float64 contact point 1 on raw mesh
    contact2: np.ndarray          # (3,) float64 contact point 2 on raw mesh
    normal1: np.ndarray           # (3,) float64 outward normal at contact 1
    normal2: np.ndarray           # (3,) float64 outward normal at contact 2
    width: float                  # distance between contacts (m)
    antipodal_score: float        # Stage 1 geometric quality score [0, 1]
    sim_score: float = 0.0        # Stage 2 floating-gripper verification score
    verified: bool = False        # Stage 2 pass/fail flag

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": [float(v) for v in self.position],
            "quaternion": [float(v) for v in self.quaternion],
            "contact1": [float(v) for v in self.contact1],
            "contact2": [float(v) for v in self.contact2],
            "normal1": [float(v) for v in self.normal1],
            "normal2": [float(v) for v in self.normal2],
            "width": float(self.width),
            "antipodal_score": float(self.antipodal_score),
            "sim_score": float(self.sim_score),
            "verified": bool(self.verified),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GraspCandidate:
        return cls(
            position=np.asarray(d["position"], dtype=np.float64),
            quaternion=np.asarray(d["quaternion"], dtype=np.float64),
            contact1=np.asarray(d["contact1"], dtype=np.float64),
            contact2=np.asarray(d["contact2"], dtype=np.float64),
            normal1=np.asarray(d["normal1"], dtype=np.float64),
            normal2=np.asarray(d["normal2"], dtype=np.float64),
            width=float(d["width"]),
            antipodal_score=float(d["antipodal_score"]),
            sim_score=float(d.get("sim_score", 0.0)),
            verified=bool(d.get("verified", False)),
        )


@dataclass(frozen=True)
class AntipodalSamplerConfig:
    """Hyperparameters for Stage 1 offline antipodal sampling on raw meshes."""

    n_surface_seeds: int = 360          # Number of initial contact points sampled on raw mesh
    rays_per_seed: int = 3              # Inward rays per seed (1 exact -n1 + jittered cone rays)
    friction_coeff: float = 0.45        # Effective Coulomb friction coefficient mu
    min_width: float = 0.0015           # Minimum grasp width (m; supports thin cup/bowl rims)
    max_width: float = 0.078            # Maximum grasp width (m; Robotiq 2F-85 max is ~0.085 m)
    n_approach_angles: int = 8          # Approach orientations sampled around each closing axis
    max_candidates: int = 48            # Max diverse candidates passed to Stage 2 verification
    min_pos_separation: float = 0.012   # Diversity NMS positional threshold (m)
    min_rot_separation_deg: float = 22.0  # Diversity NMS angular threshold (deg)
    collision_sample_points: int = 2500 # Surface points used for open-gripper collision pre-filter
    # Robotiq 2F-85 simplified open-gripper collision geometry in TCP frame (m)
    # Measured directly from robotiq_2f85/2f85.xml (open inner gap = 0.0852 m)
    finger_inner_half_gap: float = 0.0415
    finger_outer_half_gap: float = 0.064
    finger_half_thickness_x: float = 0.013
    finger_z_min: float = -0.040
    finger_z_max: float = 0.003
    palm_z_min: float = -0.145
    palm_z_max: float = -0.040
    palm_half_x: float = 0.036
    palm_half_y: float = 0.056


def _orthonormal_basis_from_y(y_axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a right-handed orthonormal basis `(x, y, z)` with `y` aligned to `y_axis`."""
    y = y_axis / np.linalg.norm(y_axis)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(y, ref))) > 0.92:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x = np.cross(y, ref)
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    return x, y, z


def _is_open_gripper_collision_free(
    pts_obj: np.ndarray,
    tcp_pos: np.ndarray,
    R_tcp: np.ndarray,
    cfg: AntipodalSamplerConfig,
) -> bool:
    """Fast vectorized check that open Robotiq 2F-85 envelopes do not collide with raw mesh points."""
    # Transform object points into TCP local frame: p_tcp = R_tcp^T (p_obj - tcp_pos)
    rel = (pts_obj - tcp_pos) @ R_tcp  # (N, 3)
    px = np.abs(rel[:, 0])
    py = np.abs(rel[:, 1])
    pz = rel[:, 2]

    # 1. Palm / 4-bar linkage body behind the fingers
    palm_hit = (
        (pz >= cfg.palm_z_min)
        & (pz <= cfg.palm_z_max)
        & (px <= cfg.palm_half_x)
        & (py <= cfg.palm_half_y)
    )
    if np.any(palm_hit):
        return False

    # 2. Left and right open finger pads
    finger_hit = (
        (pz >= cfg.finger_z_min)
        & (pz <= cfg.finger_z_max)
        & (px <= cfg.finger_half_thickness_x)
        & (py >= cfg.finger_inner_half_gap)
        & (py <= cfg.finger_outer_half_gap)
    )
    if np.any(finger_hit):
        return False

    # 3. Ensure at least some mesh points actually lie between the finger pads
    between_pads = (
        (pz >= cfg.finger_z_min + 0.004)
        & (pz <= cfg.finger_z_max + 0.005)
        & (px <= cfg.finger_half_thickness_x + 0.006)
        & (py < cfg.finger_inner_half_gap)
    )
    return bool(np.count_nonzero(between_pads) >= 3)


def _select_diverse_candidates(
    candidates: list[GraspCandidate],
    max_candidates: int,
    min_pos_sep: float,
    min_rot_sep_deg: float,
) -> list[GraspCandidate]:
    """Greedy score-ordered NMS keeping spatially & angularly diverse grasps."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: c.antipodal_score, reverse=True)
    cos_rot_thresh = float(np.cos(0.5 * np.deg2rad(min_rot_sep_deg)))

    selected: list[GraspCandidate] = []
    # Pass 1: strict diversity filter
    for cand in ordered:
        if len(selected) >= max_candidates:
            break
        too_close = False
        for kept in selected:
            pos_dist = float(np.linalg.norm(cand.position - kept.position))
            if pos_dist < min_pos_sep:
                # Account for 180-deg gripper symmetry around approach (+Z) axis
                q_dot = abs(float(np.dot(cand.quaternion, kept.quaternion)))
                if q_dot > cos_rot_thresh:
                    too_close = True
                    break
        if not too_close:
            selected.append(cand)

    # Pass 2: if fewer than half requested, relax threshold to top up
    if len(selected) < max(8, max_candidates // 2):
        selected_ids = {id(c) for c in selected}
        for cand in ordered:
            if len(selected) >= max_candidates:
                break
            if id(cand) in selected_ids:
                continue
            too_close = False
            for kept in selected:
                if float(np.linalg.norm(cand.position - kept.position)) < 0.5 * min_pos_sep:
                    if abs(float(np.dot(cand.quaternion, kept.quaternion))) > float(
                        np.cos(0.5 * np.deg2rad(0.5 * min_rot_sep_deg))
                    ):
                        too_close = True
                        break
            if not too_close:
                selected.append(cand)
                selected_ids.add(id(cand))

    return selected


def sample_antipodal_grasps(
    mesh: RawMesh,
    cfg: AntipodalSamplerConfig | None = None,
    seed: int = 0,
) -> list[GraspCandidate]:
    """Run Stage 1 unified offline antipodal sampling directly on `mesh`.

    Returns a diverse list of collision-pre-filtered `GraspCandidate` poses in
    `mesh`'s local coordinate frame, ready for Stage 2 floating-gripper verification.
    """
    cfg = cfg or AntipodalSamplerConfig()
    rng = np.random.default_rng(seed)

    # Friction cone half-angle: cos(theta_f) = 1 / sqrt(1 + mu^2)
    mu = max(1e-3, float(cfg.friction_coeff))
    cos_fric = 1.0 / np.sqrt(1.0 + mu * mu)
    max_cone_angle = float(np.arctan(mu))

    # Dense points on raw mesh for open-gripper collision pre-filtering
    surf_pts, _, _ = sample_mesh_surface(mesh, cfg.collision_sample_points, rng)
    # Include raw vertices (subsampled if huge) so sharp rims/corners are never missed
    if len(mesh.vertices) <= 2000:
        coll_pts = np.vstack([surf_pts, mesh.vertices])
    else:
        v_idx = rng.choice(len(mesh.vertices), size=2000, replace=False)
        coll_pts = np.vstack([surf_pts, mesh.vertices[v_idx]])

    # Sample seed contact points on raw mesh surface
    p1_arr, n1_arr, f1_arr = sample_mesh_surface(mesh, cfg.n_surface_seeds, rng)
    bbox_diag = max(float(np.linalg.norm(mesh.extents)), 1e-4)

    # Discover antipodal contact pairs via exact ray-mesh intersection
    pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    for i in range(cfg.n_surface_seeds):
        p1 = p1_arr[i]
        n1 = n1_arr[i]
        f1 = int(f1_arr[i])
        base_dir = -n1

        # Build tangent basis for friction-cone ray jitter
        t1, _, t2 = _orthonormal_basis_from_y(base_dir)
        ray_dirs = [base_dir]
        for _ in range(max(0, cfg.rays_per_seed - 1)):
            alpha = rng.uniform(0.05, 0.75) * max_cone_angle
            beta = rng.uniform(0.0, 2.0 * np.pi)
            d = (
                np.cos(alpha) * base_dir
                + np.sin(alpha) * (np.cos(beta) * t1 + np.sin(beta) * t2)
            )
            d /= np.linalg.norm(d)
            ray_dirs.append(d)

        for ray_d in ray_dirs:
            # Offset ray origin slightly inward to avoid self-intersection on f1
            orig = p1 + 2e-4 * ray_d
            t_hits, f_hits = ray_mesh_intersections(
                mesh, orig, ray_d, t_min=max(1e-4, cfg.min_width - 2e-4), t_max=cfg.max_width
            )
            if len(t_hits) == 0:
                continue

            found_for_ray = 0
            for t_hit, f2 in zip(t_hits, f_hits):
                if int(f2) == f1:
                    continue
                p2 = orig + float(t_hit) * ray_d
                diff = p2 - p1
                width = float(np.linalg.norm(diff))
                if width < cfg.min_width or width > cfg.max_width:
                    continue
                c = diff / width  # unit closing axis from p1 -> p2
                n2 = mesh.face_normals[int(f2)]

                # Antipodal Coulomb friction cone test:
                # Outward normal n1 must oppose +c, and outward normal n2 must align with +c
                align1 = float(np.dot(-n1, c))
                align2 = float(np.dot(n2, c))
                if align1 < cos_fric or align2 < cos_fric:
                    continue

                # Geometric quality score:
                # - force closure alignment min(align1, align2)
                # - CoM torque minimization (closer midpoint to mesh centroid -> less rotational torque)
                # - gentle preference for moderate widths (avoid razor-thin or max-stretch edges)
                mid = 0.5 * (p1 + p2)
                com_dist = float(np.linalg.norm(mid - mesh.centroid))
                com_score = float(np.exp(-2.0 * (com_dist / bbox_diag) ** 2))
                align_score = 0.5 * (min(align1, align2) + 0.5 * (align1 + align2))
                width_margin = 1.0 - max(0.0, (width - 0.068) / 0.015)
                score = float(
                    np.clip(
                        0.55 * align_score + 0.35 * com_score + 0.10 * width_margin,
                        0.0,
                        1.0,
                    )
                )
                pairs.append((p1, p2, n1, n2, width, score))
                found_for_ray += 1
                # Allow up to 2 exiting hits per ray: thin rim walls AND opposite outer wall
                if found_for_ray >= 2:
                    break

    if not pairs:
        return []

    # Sort pairs by geometric quality and expand until we have plenty of collision-free candidates
    # (avoids cutting off valid rim grasps on hollow cups/bowls whose floor sits closer to CoM)
    pairs.sort(key=lambda item: item[5], reverse=True)
    target_raw_cands = max(160, cfg.max_candidates * 10)

    candidates: list[GraspCandidate] = []
    angles = np.linspace(0.0, 2.0 * np.pi, cfg.n_approach_angles, endpoint=False)

    for p1, p2, n1, n2, width, pair_score in pairs:
        if len(candidates) >= target_raw_cands:
            break
        mid = 0.5 * (p1 + p2)
        c = (p2 - p1) / width
        bx, by, bz = _orthonormal_basis_from_y(c)  # by == c (closing axis)

        # Robotiq 2F-85 pad-center depth compensation along +Z_approach:
        # Pads sweep slightly forward as they close; offset TCP slightly past midpoint
        # so the rubber pads center squarely on (p1, p2).
        pad_z_offset = float(np.clip(0.0046 + 0.15 * width, 0.005, 0.017))

        for phi in angles:
            cp, sp = float(np.cos(phi)), float(np.sin(phi))
            z_approach = cp * bz + sp * bx
            x_axis = np.cross(by, z_approach)
            x_norm = float(np.linalg.norm(x_axis))
            if x_norm < 1e-8:
                continue
            x_axis /= x_norm
            R_tcp = np.column_stack([x_axis, by, z_approach])
            tcp_pos = mid + pad_z_offset * z_approach

            if not _is_open_gripper_collision_free(coll_pts, tcp_pos, R_tcp, cfg):
                continue

            quat = rotmat_to_quat_wxyz(R_tcp)
            candidates.append(
                GraspCandidate(
                    position=tcp_pos,
                    quaternion=quat,
                    contact1=p1.copy(),
                    contact2=p2.copy(),
                    normal1=n1.copy(),
                    normal2=n2.copy(),
                    width=width,
                    antipodal_score=pair_score,
                )
            )

    return _select_diverse_candidates(
        candidates,
        max_candidates=cfg.max_candidates,
        min_pos_sep=cfg.min_pos_separation,
        min_rot_sep_deg=cfg.min_rot_separation_deg,
    )
