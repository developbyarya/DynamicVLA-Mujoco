"""Expert grasp berbasis mesh (informasi istimewa: mesh & pose objek, tidak pernah melihat gambar).

Alur per seed pose sesuai rencana:
  1. Persiapan mesh (muat PLY/OBJ, skala, pastikan watertight & solid shell).
  2. Sampling antipodal (20.000 titik permukaan + normal, sinar ke -n1, kerucut gesek mu=0.5,
     lebar < bukaan gripper - 5 mm).
  3. Orientasi gripper (sumbu tutup = p1->p2, 16 sudut putar, pendekatan dari belahan atas <= 60 deg).
  4. Penyaringan statis (tabrakan jari/telapak dengan objek & meja di pre-grasp 10 cm & grasp,
     serta solusi IK valid dalam batas sendi).
  5. Peringkat awal (jarak ke pusat massa, keselarasan normal, jarak bebas) -> ambil 30 teratas.
  6. Verifikasi fisika di MuJoCo via `snapshot()`/`restore()` (5 percobaan terganggu:
     posisi +-3 mm, yaw +-3 deg, gesekan x[0.8, 1.2], massa x[0.8, 1.2]; trajektori penuh
     pre-grasp -> pendekatan -> tutup -> angkat 15 cm -> goyang +-5 cm x 2 -> tahan 1 detik;
     sukses bila terangkat >= 10 cm dan menyentuh kedua jari).
  7. Seleksi kandidat 5/5 dengan skor ketahanan tertinggi; tolak seed jika tidak ada 5/5.
  8. Eksekusi nominal (min-jerk + IK DLS kontinu + gaya tutup konstan) untuk perekaman berpasangan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from ik import interpolate_joints_min_jerk, interpolate_pose_min_jerk, quat_normalize
from pol_env import PolSimEnv

# Konvensi frame TCP Robotiq 2F-85 (`robotiq_2f85/2f85.xml` + `sim.py` site `tcp`):
#   +Z = arah pendekatan (telapak -> ujung jari)
#   ±Y = sumbu tutup jari (right_pad di +Y, left_pad di -Y)
#   ±X = sumbu lebar jari
GRIPPER_FINGER_HALF_X = 0.014
GRIPPER_FINGER_THICK_Y = 0.012
GRIPPER_PALM_Z_MIN = -0.145
GRIPPER_PALM_Z_MAX = -0.055
GRIPPER_PALM_HALF_X = 0.038
GRIPPER_PALM_HALF_Y = 0.052
GRIPPER_OPEN_HALF_Y = 0.044


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    return quat_normalize(q)


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, quat_normalize(q))
    return mat.reshape(3, 3)


@dataclass
class ExpertConfig:
    n_surface_points: int = 20000
    friction_mu: float = 0.5
    gripper_max_opening_m: float = 0.085
    gripper_width_margin_m: float = 0.005
    min_grasp_width_m: float = 0.008
    n_roll_angles: int = 16
    max_approach_tilt_deg: float = 60.0
    pregrasp_backoff_m: float = 0.10
    top_k_verify: int = 30
    n_perturb_trials: int = 5
    required_successes: int = 5
    perturb_pos_m: float = 0.003
    perturb_yaw_deg: float = 3.0
    perturb_friction_scale: tuple[float, float] = (0.8, 1.2)
    perturb_mass_scale: tuple[float, float] = (0.8, 1.2)
    lift_target_m: float = 0.15
    shake_amplitude_m: float = 0.05
    shake_cycles: int = 2
    close_dwell_s: float = 0.5
    hold_duration_s: float = 1.0
    min_success_lift_m: float = 0.10
    require_both_fingers_contact: bool = True
    require_watertight: bool = True
    canonical_grasp: bool = True

    @classmethod
    def from_experiment_yaml(cls, exp_cfg: dict[str, Any]) -> ExpertConfig:
        e = exp_cfg.get("expert") or {}
        return cls(
            n_surface_points=int(e.get("n_surface_points", 20000)),
            friction_mu=float(e.get("friction_mu", 0.5)),
            gripper_max_opening_m=float(e.get("gripper_max_opening_m", 0.085)),
            gripper_width_margin_m=float(e.get("gripper_width_margin_m", 0.005)),
            min_grasp_width_m=float(e.get("min_grasp_width_m", 0.008)),
            n_roll_angles=int(e.get("n_roll_angles", 16)),
            max_approach_tilt_deg=float(e.get("max_approach_tilt_deg", 60.0)),
            pregrasp_backoff_m=float(e.get("pregrasp_backoff_m", 0.10)),
            top_k_verify=int(e.get("top_k_verify", 30)),
            n_perturb_trials=int(e.get("n_perturb_trials", 5)),
            required_successes=int(e.get("required_successes", 5)),
            perturb_pos_m=float(e.get("perturb_pos_m", 0.003)),
            perturb_yaw_deg=float(e.get("perturb_yaw_deg", 3.0)),
            perturb_friction_scale=tuple(float(v) for v in e.get("perturb_friction_scale", [0.8, 1.2])),
            perturb_mass_scale=tuple(float(v) for v in e.get("perturb_mass_scale", [0.8, 1.2])),
            lift_target_m=float(e.get("lift_target_m", 0.15)),
            shake_amplitude_m=float(e.get("shake_amplitude_m", 0.05)),
            shake_cycles=int(e.get("shake_cycles", 2)),
            close_dwell_s=float(e.get("close_dwell_s", 0.5)),
            hold_duration_s=float(e.get("hold_duration_s", 1.0)),
            min_success_lift_m=float(e.get("min_success_lift_m", 0.10)),
            require_both_fingers_contact=bool(e.get("require_both_fingers_contact", True)),
            canonical_grasp=bool(e.get("canonical_grasp", True)),
        )


@dataclass
class GraspProposal:
    """Kandidat grasp 6-DoF pada frame dunia (dan lokal objek) beserta skornya."""

    pos_world: np.ndarray
    quat_world: np.ndarray
    pregrasp_pos_world: np.ndarray
    pos_obj: np.ndarray
    quat_obj: np.ndarray
    width_m: float
    init_score: float
    clearance_m: float
    q_pregrasp: np.ndarray | None = None
    q_grasp: np.ndarray | None = None
    verification_successes: int = 0
    verification_trials: int = 0
    robustness_score: float = 0.0


@dataclass
class ExpertPlanResult:
    success: bool
    reason: str
    grasp: GraspProposal | None = None
    actions: np.ndarray | None = None          # (T, 8) float32
    stats: dict[str, Any] = field(default_factory=dict)


def load_validated_mesh(
    mesh_path: str | Path,
    *,
    scale: float = 1.0,
    require_watertight: bool = True,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    """Muat mesh PLY/OBJ, terapkan skala, validasi watertight, dan sampel 20k titik permukaan."""
    import trimesh

    p = Path(mesh_path)
    if p.is_dir():
        p = p / "model.ply" if (p / "model.ply").is_file() else p / "model.obj"
    mesh = trimesh.load(p, force="mesh")
    if abs(scale - 1.0) > 1e-9:
        mesh.apply_scale(float(scale))
    trimesh.repair.fix_normals(mesh)

    if require_watertight and not mesh.is_watertight:
        raise ValueError(
            f"Mesh {p} tidak watertight (status={mesh.is_watertight}). "
            "Perbaiki atau reduksi ulang lewat tools/reduce_transcg.py sebelum menjalankan expert."
        )
    if mesh.is_watertight and abs(float(mesh.volume)) < 1e-8:
        raise ValueError(f"Mesh {p} memiliki volume ~0 (kemungkinan dinding tipis tanpa ketebalan).")

    com = np.asarray(mesh.center_mass if mesh.is_watertight else mesh.centroid, dtype=np.float64)
    return mesh, com, np.asarray(mesh.bounds[0], dtype=np.float64), np.asarray(mesh.bounds[1], dtype=np.float64)


def sample_antipodal_pairs(
    mesh: Any,
    cfg: ExpertConfig,
    rng: np.random.Generator,
    *,
    max_pairs: int = 400,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], np.ndarray]:
    """Ambil 20 ribu titik permukaan + normal lalu tembakkan sinar ke -n1 untuk pasangan antipodal."""
    import trimesh

    sample_rng = np.random.default_rng(42) if cfg.canonical_grasp else rng
    pts, face_idx = trimesh.sample.sample_surface(mesh, int(cfg.n_surface_points), seed=int(sample_rng.integers(0, 2**31)))
    pts = np.asarray(pts, dtype=np.float64)
    normals = np.asarray(mesh.face_normals[face_idx], dtype=np.float64)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-12

    max_w = float(cfg.gripper_max_opening_m - cfg.gripper_width_margin_m)
    min_w = float(cfg.min_grasp_width_m)
    cos_cone = float(np.cos(np.arctan(cfg.friction_mu)))

    # Uji apakah ray intersector cepat (embree/rtree) tersedia; jika tidak, pakai cKDTree + uji sinar tepat
    n_rays = min(len(pts), 4000)
    ray_indices = sample_rng.choice(len(pts), size=n_rays, replace=False)
    origins = pts[ray_indices] - 1e-4 * normals[ray_indices]
    dirs = -normals[ray_indices]

    pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    used_fast_ray = False
    try:
        # Gunakan intersects_location jika tersedia dengan rtree/embree
        if hasattr(mesh.ray, "intersects_location") and "embree" in type(mesh.ray).__module__.lower():
            locs, idx_ray, idx_tri = mesh.ray.intersects_location(origins, dirs, multiple_hits=True)
            used_fast_ray = True
            # Kelompokkan per ray -> ambil hit terjauh dalam batas lebar gripper
            by_ray: dict[int, list[tuple[float, np.ndarray, np.ndarray]]] = {}
            for loc, r_i, t_i in zip(locs, idx_ray, idx_tri):
                orig_idx = int(ray_indices[int(r_i)])
                p1 = pts[orig_idx]
                dist = float(np.linalg.norm(loc - p1))
                if min_w <= dist <= max_w:
                    by_ray.setdefault(orig_idx, []).append((dist, loc, mesh.face_normals[int(t_i)]))
            for orig_idx, hits in by_ray.items():
                # Ambil hit terjauh (dinding luar berlawanan) atau terdekat yang memenuhi kerucut gesek
                p1, n1 = pts[orig_idx], normals[orig_idx]
                for dist, p2, n2 in sorted(hits, key=lambda x: x[0]):
                    axis = (p2 - p1) / max(dist, 1e-9)
                    if float(np.dot(-n1, axis)) >= cos_cone and float(np.dot(n2, axis)) >= cos_cone:
                        pairs.append((p1, p2, n1, n2))
                        break
    except Exception:
        used_fast_ray = False

    if not used_fast_ray:
        # Pencarian antipodal terakselerasi cKDTree pada 20.000 titik permukaan + validasi kerucut gesek
        tree = cKDTree(pts)
        # Langkah kecil sepanjang sinar -n1 untuk menemukan titik permukaan berlawanan
        step_dists = np.linspace(min_w, max_w, 12)
        for orig_idx in ray_indices:
            p1 = pts[orig_idx]
            n1 = normals[orig_idx]
            query_pts = p1[None, :] - step_dists[:, None] * n1[None, :]
            dists_nn, idxs_nn = tree.query(query_pts, k=1, distance_upper_bound=0.008)
            found = False
            for d_nn, j_nn in zip(dists_nn, idxs_nn):
                if not np.isfinite(d_nn) or j_nn >= len(pts) or j_nn == orig_idx:
                    continue
                p2 = pts[j_nn]
                n2 = normals[j_nn]
                vec = p2 - p1
                w = float(np.linalg.norm(vec))
                if not (min_w <= w <= max_w):
                    continue
                axis = vec / w
                if float(np.dot(-n1, axis)) >= cos_cone and float(np.dot(n2, axis)) >= cos_cone:
                    pairs.append((p1, p2, n1, n2))
                    found = True
                    break
            if found and len(pairs) >= max_pairs * 2:
                break

    if len(pairs) > max_pairs:
        sel = sample_rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[int(i)] for i in sel]
    return pairs, pts


def _gripper_static_clearance(
    pts_obj: np.ndarray,
    pos_obj: np.ndarray,
    R_obj: np.ndarray,
    pos_world: np.ndarray,
    R_world: np.ndarray,
    pregrasp_pos_world: np.ndarray,
    table_z: float,
) -> tuple[bool, float]:
    """Uji tabrakan statis jari/telapak terhadap objek (awan titik 20k) & meja di grasp & pre-grasp."""
    # Cek jarak terhadap meja di pose grasp & pre-grasp (titik ujung jari & telapak)
    key_local = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, GRIPPER_OPEN_HALF_Y, 0.0],
            [0.0, -GRIPPER_OPEN_HALF_Y, 0.0],
            [0.0, GRIPPER_PALM_HALF_Y, GRIPPER_PALM_Z_MAX],
            [0.0, -GRIPPER_PALM_HALF_Y, GRIPPER_PALM_Z_MAX],
            [0.0, 0.0, GRIPPER_PALM_Z_MIN],
        ],
        dtype=np.float64,
    )
    min_table_clear = float("inf")
    for p_w in (pos_world, pregrasp_pos_world):
        world_pts = p_w[None, :] + key_local @ R_world.T
        clear_z = float(world_pts[:, 2].min() - table_z)
        if clear_z < 0.004:
            return False, -1.0
        min_table_clear = min(min_table_clear, clear_z)

    # Transformasi awan titik objek (subsampel 4000 titik untuk kecepatan) ke frame lokal TCP
    sub = pts_obj[:: max(1, len(pts_obj) // 4000)]
    local_pts = (sub - pos_obj[None, :]) @ R_obj  # (N, 3)

    # 1. Telapak gripper tidak boleh menabrak objek (z dalam [PALM_Z_MIN, PALM_Z_MAX])
    in_palm = (
        (local_pts[:, 2] >= GRIPPER_PALM_Z_MIN)
        & (local_pts[:, 2] <= GRIPPER_PALM_Z_MAX)
        & (np.abs(local_pts[:, 0]) <= GRIPPER_PALM_HALF_X)
        & (np.abs(local_pts[:, 1]) <= GRIPPER_PALM_HALF_Y)
    )
    if np.any(in_palm):
        return False, -1.0

    # 2. Dua jari terbuka (±Y = OPEN_HALF_Y) tidak boleh menembus objek di sekitar z in [-0.055, +0.015]
    in_finger_z = (local_pts[:, 2] >= -0.055) & (local_pts[:, 2] <= 0.015) & (np.abs(local_pts[:, 0]) <= GRIPPER_FINGER_HALF_X)
    hit_right = in_finger_z & (local_pts[:, 1] >= GRIPPER_OPEN_HALF_Y - 0.002) & (local_pts[:, 1] <= GRIPPER_OPEN_HALF_Y + GRIPPER_FINGER_THICK_Y)
    hit_left = in_finger_z & (local_pts[:, 1] <= -GRIPPER_OPEN_HALF_Y + 0.002) & (local_pts[:, 1] >= -GRIPPER_OPEN_HALF_Y - GRIPPER_FINGER_THICK_Y)
    if np.any(hit_right) or np.any(hit_left):
        return False, -1.0

    # 3. Pastikan ada cukup titik objek di antara jari pada pose grasp
    between = (
        (np.abs(local_pts[:, 2]) <= 0.025)
        & (np.abs(local_pts[:, 0]) <= 0.020)
        & (np.abs(local_pts[:, 1]) <= GRIPPER_OPEN_HALF_Y - 0.003)
    )
    if int(between.sum()) < 5:
        return False, -1.0

    return True, min_table_clear


def generate_ranked_candidates(
    env: PolSimEnv,
    mesh: Any,
    com_obj: np.ndarray,
    cfg: ExpertConfig,
    rng: np.random.Generator,
) -> tuple[list[GraspProposal], dict[str, int]]:
    """Tahap 2-5 expert: antipodal -> 16 roll -> filter tabrakan statis & IK -> top 30."""
    obj_pos_w, obj_quat_w = env.get_object_pose()
    R_obj_w = _quat_wxyz_to_rotmat(obj_quat_w)
    table_z = float((env.exp_cfg_raw.get("workspace") or {}).get("table_z", 0.0))

    pairs, pts_obj = sample_antipodal_pairs(mesh, cfg, rng)
    stats = {
        "antipodal_pairs": len(pairs),
        "orientations_tested": 0,
        "passed_approach_hemisphere": 0,
        "passed_static_collision": 0,
        "passed_ik": 0,
    }
    if not pairs:
        return [], stats

    max_approach_z = -float(np.cos(np.deg2rad(cfg.max_approach_tilt_deg)))  # <= -0.5 untuk <= 60 deg
    roll_angles = np.linspace(0.0, 2.0 * np.pi, int(cfg.n_roll_angles), endpoint=False)
    proposals: list[GraspProposal] = []

    for p1, p2, n1, n2 in pairs:
        mid_obj = 0.5 * (p1 + p2)
        closing_obj = p2 - p1
        width = float(np.linalg.norm(closing_obj))
        y_axis_obj = closing_obj / max(width, 1e-9)

        # Pilih vektor ortogonal dasar untuk membentuk 16 sudut putar di sekitar sumbu tutup
        ref = np.array([0.0, 0.0, 1.0]) if abs(y_axis_obj[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u0 = np.cross(y_axis_obj, ref)
        u0 /= max(float(np.linalg.norm(u0)), 1e-9)
        v0 = np.cross(y_axis_obj, u0)

        align_score = 0.5 * (float(np.dot(-n1, y_axis_obj)) + float(np.dot(n2, y_axis_obj)))
        com_dist = float(np.linalg.norm(mid_obj - com_obj))

        for ang in roll_angles:
            stats["orientations_tested"] += 1
            z_axis_obj = np.cos(ang) * u0 + np.sin(ang) * v0  # arah pendekatan (+Z TCP)
            x_axis_obj = np.cross(y_axis_obj, z_axis_obj)
            x_axis_obj /= max(float(np.linalg.norm(x_axis_obj)), 1e-9)
            R_grasp_obj = np.column_stack([x_axis_obj, y_axis_obj, z_axis_obj])
            R_grasp_w = R_obj_w @ R_grasp_obj

            if cfg.canonical_grasp:
                # Hapus ambiguitas simetri 180 deg gripper paralel Robotiq 2F-85:
                # pastikan sumbu tutup jari (+Y TCP di dunia) mengarah konsisten ke belahan +Y (+X bila sejajar X)
                yw = R_grasp_w[:, 1]
                if yw[1] < -1e-6 or (abs(yw[1]) <= 1e-6 and yw[0] < 0.0):
                    R_grasp_obj = np.column_stack([-x_axis_obj, -y_axis_obj, z_axis_obj])
                    R_grasp_w = R_obj_w @ R_grasp_obj

            approach_w = R_grasp_w[:, 2]
            if approach_w[2] > max_approach_z:
                continue
            stats["passed_approach_hemisphere"] += 1

            pos_w = obj_pos_w + R_obj_w @ mid_obj
            pregrasp_w = pos_w - float(cfg.pregrasp_backoff_m) * approach_w

            ok_col, clear_m = _gripper_static_clearance(
                pts_obj, mid_obj, R_grasp_obj, pos_w, R_grasp_w, pregrasp_w, table_z
            )
            if not ok_col:
                continue
            stats["passed_static_collision"] += 1

            quat_w = _rotmat_to_quat_wxyz(R_grasp_w)
            quat_o = _rotmat_to_quat_wxyz(R_grasp_obj)
            if cfg.canonical_grasp:
                # Preferensi keluarga grasp kanonik unimodal (tetap diseleksi lewat verifikasi fisika 5/5):
                # dekat CoM + pendekatan vertikal top-down + sumbu jari konsisten sejajar Y dunia
                canonical_yaw_align = float(R_grasp_w[1, 1])  # >= 0 setelah kanonikalisasi 180 deg
                score = (
                    -12.0 * com_dist
                    - 4.0 * (approach_w[2] + 1.0)
                    + 3.0 * canonical_yaw_align
                    + 1.0 * align_score
                    + 0.5 * min(clear_m, 0.10)
                )
            else:
                score = -2.5 * com_dist + 1.0 * align_score + 0.5 * min(clear_m, 0.10) - 0.3 * (approach_w[2] + 1.0)
            proposals.append(
                GraspProposal(
                    pos_world=pos_w,
                    quat_world=quat_w,
                    pregrasp_pos_world=pregrasp_w,
                    pos_obj=mid_obj.copy(),
                    quat_obj=quat_o,
                    width_m=width,
                    init_score=float(score),
                    clearance_m=float(clear_m),
                )
            )

    # Urutkan kandidat lolos kolisi sebelum cek IK agar efisien, lalu filter IK hingga mendapat cukup kandidat
    proposals.sort(key=lambda g: g.init_score, reverse=True)
    ik_passed: list[GraspProposal] = []
    # Diversifikasi spasial ringan agar 30 kandidat tidak identik semua
    for cand in proposals[: max(200, cfg.top_k_verify * 6)]:
        ik_pre = env.ik.solve(cand.pregrasp_pos_world, cand.quat_world, q_init=env.arm_home, max_iters=60)
        if not ik_pre.success:
            continue
        ik_gr = env.ik.solve(cand.pos_world, cand.quat_world, q_init=ik_pre.q, max_iters=60)
        if not ik_gr.success:
            continue
        stats["passed_ik"] += 1
        cand.q_pregrasp = ik_pre.q
        cand.q_grasp = ik_gr.q
        if cfg.canonical_grasp:
            # Ringan utamakan konfigurasi sendi yang dekat dengan arm_home agar trajektori halus & konsisten
            q_dist = float(np.linalg.norm(ik_gr.q - env.arm_home))
            cand.init_score = float(cand.init_score - 0.4 * q_dist)
        ik_passed.append(cand)
        if len(ik_passed) >= cfg.top_k_verify:
            break

    if cfg.canonical_grasp:
        ik_passed.sort(key=lambda g: g.init_score, reverse=True)
    return ik_passed, stats


def build_waypoint_actions(
    env: PolSimEnv,
    grasp: GraspProposal,
    cfg: ExpertConfig,
    *,
    include_shake: bool = False,
) -> np.ndarray | None:
    """Bangun urutan aksi 8-D `[q1..q7, grip_norm]` min-jerk dengan IK DLS kontinu."""
    fps = float(env.pol_fps)
    q_home = env.get_arm_qpos().astype(np.float64)
    p_home, quat_home = env.ik.forward_kinematics(q_home)

    actions: list[np.ndarray] = []
    q_cur = q_home.copy()

    def _move_cartesian(p0, q0_w, p1, q1_w, duration_s: float, grip_val: float) -> bool:
        nonlocal q_cur
        n_steps = max(2, int(round(duration_s * fps)))
        for p_i, quat_i in interpolate_pose_min_jerk(p0, q0_w, p1, q1_w, n_steps):
            ik_res = env.ik.solve(p_i, quat_i, q_init=q_cur, max_iters=45, pos_tol=0.003, rot_tol=0.03)
            if not ik_res.success:
                return False
            q_cur = ik_res.q
            actions.append(np.concatenate([q_cur, [grip_val]]).astype(np.float32))
        return True

    def _dwell(duration_s: float, grip_val: float) -> None:
        n_steps = max(1, int(round(duration_s * fps)))
        act = np.concatenate([q_cur, [grip_val]]).astype(np.float32)
        for _ in range(n_steps):
            actions.append(act.copy())

    # 1. Home -> Pre-grasp (ruang sendi min-jerk agar halus & bebas singularitas)
    if grasp.q_pregrasp is None:
        ik_pre = env.ik.solve(grasp.pregrasp_pos_world, grasp.quat_world, q_init=q_cur)
        if not ik_pre.success:
            return None
        q_pre = ik_pre.q
    else:
        q_pre = grasp.q_pregrasp

    n_to_pre = max(10, int(round(1.2 * fps)))
    for q_step in interpolate_joints_min_jerk(q_cur, q_pre, n_to_pre):
        q_cur = q_step
        actions.append(np.concatenate([q_cur, [0.0]]).astype(np.float32))

    # 2. Pre-grasp -> Grasp (Cartesian min-jerk, gripper terbuka)
    p_pre, quat_pre = env.ik.forward_kinematics(q_cur)
    if not _move_cartesian(p_pre, quat_pre, grasp.pos_world, grasp.quat_world, 0.8, 0.0):
        return None

    # 3. Tutup gripper (gaya konstan, tunggu close_dwell_s = 0.5 detik)
    _dwell(cfg.close_dwell_s, 1.0)

    # 4. Angkat 15 cm vertikal
    p_lift = grasp.pos_world + np.array([0.0, 0.0, cfg.lift_target_m], dtype=np.float64)
    if not _move_cartesian(grasp.pos_world, grasp.quat_world, p_lift, grasp.quat_world, 1.0, 1.0):
        return None

    # 5. (Hanya saat verifikasi fisika) Goyang +-5 cm sebanyak 2 kali
    if include_shake:
        amp = float(cfg.shake_amplitude_m)
        p_prev = p_lift.copy()
        for _ in range(int(cfg.shake_cycles)):
            for dx in (amp, -amp, 0.0):
                p_next = p_lift + np.array([dx, 0.0, 0.0], dtype=np.float64)
                if not _move_cartesian(p_prev, grasp.quat_world, p_next, grasp.quat_world, 0.35, 1.0):
                    return None
                p_prev = p_next

    # 6. Tahan 1 detik dengan gaya tutup konstan
    _dwell(cfg.hold_duration_s, 1.0)

    return np.stack(actions, axis=0)


def verify_candidate_physics(
    env: PolSimEnv,
    grasp: GraspProposal,
    base_snapshot: Any,
    cfg: ExpertConfig,
    rng: np.random.Generator,
) -> tuple[int, float]:
    """Jalankan 5 percobaan terganggu di MuJoCo; kembalikan `(n_sukses, robustness_score)`."""
    actions_verify = build_waypoint_actions(env, grasp, cfg, include_shake=True)
    if actions_verify is None:
        return 0, -1e9

    env.restore(base_snapshot)
    nom_pos, nom_quat = env.get_object_pose()
    init_z = float(nom_pos[2])

    successes = 0
    forces: list[float] = []
    lift_margins: list[float] = []

    for trial in range(int(cfg.n_perturb_trials)):
        env.restore(base_snapshot)

        # Gangguan pose & fisika sesuai rencana
        dxy = rng.uniform(-cfg.perturb_pos_m, cfg.perturb_pos_m, size=2)
        dyaw = np.deg2rad(float(rng.uniform(-cfg.perturb_yaw_deg, cfg.perturb_yaw_deg)))
        q_dyaw = np.array([np.cos(0.5 * dyaw), 0.0, 0.0, np.sin(0.5 * dyaw)], dtype=np.float64)
        p_pert = nom_pos + np.array([dxy[0], dxy[1], 0.0], dtype=np.float64)
        q_pert = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_pert, q_dyaw, nom_quat)

        f_scale = float(rng.uniform(cfg.perturb_friction_scale[0], cfg.perturb_friction_scale[1]))
        m_scale = float(rng.uniform(cfg.perturb_mass_scale[0], cfg.perturb_mass_scale[1]))
        env.set_object_physics(mass_scale=m_scale, friction_scale=f_scale)
        env.set_object_pose(p_pert, q_pert)

        # Jalankan trajektori penuh (termasuk angkat + goyang 2x + tahan 1 detik)
        for act in actions_verify:
            env.step_control(act)

        end_pos, _ = env.get_object_pose()
        lifted_m = float(end_pos[2] - init_z)
        contacts = env.get_object_contacts()
        ok = lifted_m >= cfg.min_success_lift_m and (
            contacts["both_fingers"] if cfg.require_both_fingers_contact else True
        )
        if ok:
            successes += 1
            forces.append(contacts["finger_contact_force_n"])
            lift_margins.append(lifted_m - cfg.min_success_lift_m)
        else:
            # Berhenti awal jika sudah mustahil mencapai 5/5 (hemat waktu komputasi!)
            remaining = int(cfg.n_perturb_trials) - 1 - trial
            if successes + remaining < cfg.required_successes:
                break

    env.restore_nominal_physics()
    env.restore(base_snapshot)

    if successes < cfg.required_successes:
        return successes, -1.0
    mean_force = float(np.mean(forces)) if forces else 100.0
    min_lift_margin = float(np.min(lift_margins)) if lift_margins else 0.0
    robust_score = 2.0 * grasp.clearance_m + 3.0 * min_lift_margin - 0.01 * mean_force
    return successes, float(robust_score)


def plan_verified_grasp(
    env: PolSimEnv,
    mesh: Any,
    com_obj: np.ndarray,
    seed: int,
    cfg: ExpertConfig | None = None,
) -> ExpertPlanResult:
    """Cari grasp 5/5 terverifikasi fisika untuk pose saat ini di `env`, lalu siapkan aksi nominal."""
    cfg = cfg or ExpertConfig.from_experiment_yaml(env.exp_cfg_raw)
    rng = np.random.default_rng(int(seed) + 12345)
    base_snap = env.snapshot()

    candidates, c_stats = generate_ranked_candidates(env, mesh, com_obj, cfg, rng)
    if not candidates:
        if c_stats["antipodal_pairs"] == 0:
            reason = "no_antipodal_pairs"
        elif c_stats["passed_static_collision"] == 0:
            reason = "all_failed_static_collision"
        else:
            reason = "all_failed_ik"
        return ExpertPlanResult(False, reason, stats=c_stats)

    best_grasp: GraspProposal | None = None
    best_k = 0

    for cand in candidates:
        k_ok, r_score = verify_candidate_physics(env, cand, base_snap, cfg, rng)
        cand.verification_successes = k_ok
        cand.verification_trials = int(cfg.n_perturb_trials)
        cand.robustness_score = r_score
        best_k = max(best_k, k_ok)
        if k_ok >= cfg.required_successes:
            if cfg.canonical_grasp:
                # Pilih kandidat dengan skor kanonik tertinggi yang lulus verifikasi fisika keras 5/5
                best_grasp = cand
                break
            if best_grasp is None or r_score > best_grasp.robustness_score:
                best_grasp = cand
                # Sudah menemukan grasp 5/5 yang sangat kokoh; cek beberapa teratas lagi (maks 5) untuk memilih terbaik
                if sum(1 for c in candidates if c.verification_successes >= cfg.required_successes) >= 5:
                    break

    c_stats["candidates_verified"] = sum(1 for c in candidates if c.verification_trials > 0)
    c_stats["best_trial_score"] = best_k

    if best_grasp is None:
        return ExpertPlanResult(False, f"physics_verification_failed_best_{best_k}_of_{cfg.n_perturb_trials}", stats=c_stats)

    # Bangun aksi eksekusi nominal (tanpa goyang) dan verifikasi sekali lagi di fisika nominal
    env.restore_nominal_physics()
    env.restore(base_snap)
    nom_actions = build_waypoint_actions(env, best_grasp, cfg, include_shake=False)
    if nom_actions is None:
        return ExpertPlanResult(False, "nominal_trajectory_ik_failed", stats=c_stats)

    init_z = float(env.get_object_pose()[0][2])
    for act in nom_actions:
        env.step_control(act)
    end_z = float(env.get_object_pose()[0][2])
    lifted = end_z - init_z
    env.restore(base_snap)

    if lifted < cfg.min_success_lift_m:
        return ExpertPlanResult(
            False,
            f"nominal_rollout_lift_too_low_{lifted:.3f}m",
            grasp=best_grasp,
            stats=c_stats,
        )

    c_stats["nominal_lift_m"] = float(lifted)
    c_stats["n_action_steps"] = int(len(nom_actions))
    return ExpertPlanResult(True, "ok", grasp=best_grasp, actions=nom_actions, stats=c_stats)
