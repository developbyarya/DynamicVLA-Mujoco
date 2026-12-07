"""Environment polarimetrik `PolSimEnv` yang membungkus `sim.py` tanpa memodifikasinya.

Tambahan sesuai audit Tahap T0 (`reports/sim_audit.md`):
  - Meja datar bertekstur (sabuk statis tanpa dorongan/rel/blue bin, tanpa auto-spawn batch).
  - Pemasangan 1 objek mesh TransCG (atau GSO) + collision CoACD dengan fisika identik di 3 material.
  - Ganti material visual & optik instan (`matte`, `metal`, `glass`) tanpa membangun ulang fisika.
  - Dua kamera tetap baru: `polar_cam` (~55 deg dari normal meja @ 0.6 m) & `global_cam` (~90 deg azimuth).
  - Kamera `wrist_cam`, kontrol lengan/gripper, intrinsics, dan state dipakai ulang langsung dari `sim.py`.
  - Segmentasi exact `geom_id -> material_id`, proxy polarisasi + sensor DoFP, dan korupsi depth.
  - `snapshot()` dan `restore()` untuk `MjData` (verifikasi fisika 5x & replay berpasangan 3 material).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from depth_corruption import (
    DepthCorruptionConfig,
    corrupt_depth,
    load_depth_corruption_config,
)
from dynamicvla_cams import lookat_camera_quat_wxyz
from ik import DampedLeastSquaresIK
from pol_proxy import (
    load_optical_materials_config,
    render_polarimetric_frame,
)
from sim import ConveyorEnv, compute_substeps

PROJECT_ROOT = Path(__file__).resolve().parent

MAT_BG = 0
MAT_MATTE = 1
MAT_METAL = 2
MAT_GLASS = 3
MAT_ROBOT = 4

MATERIAL_NAME_TO_ID = {
    "matte": MAT_MATTE,
    "metal": MAT_METAL,
    "glass": MAT_GLASS,
}


@dataclass
class MjStateSnapshot:
    """Snapshot penuh keadaan simulasi `MjData` + status aktif slot objek."""

    time: float
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ctrl: np.ndarray
    qacc_warmstart: np.ndarray
    mocap_pos: np.ndarray
    mocap_quat: np.ndarray
    active: np.ndarray
    slot_spawn_id: np.ndarray


def _camera_pose_from_angles(
    center: np.ndarray,
    tilt_from_vertical_deg: float,
    azimuth_deg: float,
    distance_m: float,
) -> tuple[list[float], list[float]]:
    """Hitung `(pos_world, quat_wxyz)` kamera miring `tilt` dari +Z pada `azimuth` dan jarak `distance_m`."""
    tilt = np.deg2rad(float(tilt_from_vertical_deg))
    az = np.deg2rad(float(azimuth_deg))
    offset = float(distance_m) * np.array(
        [
            np.sin(tilt) * np.cos(az),
            np.sin(tilt) * np.sin(az),
            np.cos(tilt),
        ],
        dtype=np.float64,
    )
    cam_pos = np.asarray(center, dtype=np.float64).reshape(3) + offset
    quat = lookat_camera_quat_wxyz(cam_pos, center)
    return [float(v) for v in cam_pos], quat


class PolSimEnv(ConveyorEnv):
    """Wrapper polarimetrik di atas `sim.ConveyorEnv` tanpa mengubah `sim.py`."""

    def __init__(
        self,
        mesh_dir: str | Path,
        *,
        material: str = "matte",
        materials_config: str | Path = PROJECT_ROOT / "config" / "materials.yaml",
        depth_config: str | Path = PROJECT_ROOT / "config" / "depth_corruption.yaml",
        camera_config: str | Path = PROJECT_ROOT / "config" / "camera.yaml",
        experiment_config: str | Path = PROJECT_ROOT / "config" / "experiment.yaml",
        sim_config: str | Path | None = None,
        object_scale: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.mesh_dir = Path(mesh_dir).expanduser().resolve()
        if not (self.mesh_dir / "model.obj").is_file():
            raise FileNotFoundError(f"model.obj tidak ditemukan di {self.mesh_dir}")

        self.materials_cfg_raw = yaml.safe_load(Path(materials_config).read_text(encoding="utf-8")) or {}
        self.camera_cfg_raw = yaml.safe_load(Path(camera_config).read_text(encoding="utf-8")) or {}
        self.exp_cfg_raw = yaml.safe_load(Path(experiment_config).read_text(encoding="utf-8")) or {}
        self.depth_cfg: DepthCorruptionConfig = load_depth_corruption_config(depth_config)
        self.optical_mats, self.dofp_params = load_optical_materials_config(materials_config)

        shared_phys = self.materials_cfg_raw.get("shared_object_physics") or {}
        shared_mass = float(shared_phys.get("mass_kg", 0.12))
        self._shared_friction = [float(v) for v in shared_phys.get("friction", [0.6, 0.01, 0.001])]
        self._pol_object_scale = float(object_scale)

        self.pol_height = int(self.camera_cfg_raw.get("height", 240))
        self.pol_width = int(self.camera_cfg_raw.get("width", 320))
        self.pol_fps = float(self.camera_cfg_raw.get("fps", 20.0))

        # Panggil ConveyorEnv dengan sabuk statis, tanpa kotak biru, 1 slot objek, tanpa auto-spawn
        super().__init__(
            belt_speed=0.0,
            belt_gain=0.0,
            n_pool=1,
            spawn_interval=1e9,
            batch_size=(1, 1),
            seed=seed,
            object_mass=shared_mass,
            object_scale=self._pol_object_scale,
            depth=True,
            place_box=False,
            config=sim_config,
        )

        # Override resolusi default kamera agar semua kamera memakai config/camera.yaml
        self.cam_width = self.pol_width
        self.cam_height = self.pol_height
        self.control_substeps = compute_substeps(self.pol_fps, self.timestep)

        # ID material MuJoCo untuk swap cepat
        m = self.model
        self._mj_mat_ids = {
            name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, f"obj_mat_{name}")
            for name in ("matte", "metal", "glass")
        }
        self._obj_body_id = self.body_ids[0]
        self._obj_vis_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj0_g")
        self._obj_col_gids = [int(g) for g in self.obj_geoms[0] if int(g) != self._obj_vis_gid]

        # Simpan parameter fisika & lampu nominal untuk restore/perturbasi
        self._nominal_body_mass = m.body_mass.copy()
        self._nominal_body_inertia = m.body_inertia.copy()
        self._nominal_geom_friction = m.geom_friction.copy()
        self._nominal_light_pos = m.light_pos.copy() if m.nlight > 0 else None
        self._nominal_light_dir = m.light_dir.copy() if m.nlight > 0 else None
        self._nominal_light_diffuse = m.light_diffuse.copy() if m.nlight > 0 else None
        self._nominal_light_specular = m.light_specular.copy() if m.nlight > 0 else None
        self._nominal_light_ambient = m.light_ambient.copy() if m.nlight > 0 else None

        # Identifikasi geom robot (link0 + semua descendant) dan jari kiri/kanan untuk cek kontak
        self._robot_body_ids = self._collect_descendant_bodies(self.base_body_id)
        self._left_finger_gids, self._right_finger_gids = self._find_finger_pad_geoms()
        self._table_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "belt")

        # Peta geom_id -> optical material_id
        self._geom_to_mat_id = np.full(m.ngeom, MAT_BG, dtype=np.int32)
        for gid in range(m.ngeom):
            bid = int(m.geom_bodyid[gid])
            if bid in self._robot_body_ids:
                self._geom_to_mat_id[gid] = MAT_ROBOT

        # Renderer terpisah untuk segmentasi dan scratch MjData untuk background depth kaca
        self._seg_renderer: mujoco.Renderer | None = None
        self._bg_data = mujoco.MjData(m)
        self._ik = DampedLeastSquaresIK(
            model=m,
            arm_qadr=self.arm_qadr,
            arm_dadr=self.arm_dadr,
            ctrl_lo=self.arm_ctrl_lo,
            ctrl_hi=self.arm_ctrl_hi,
            tcp_site_id=self.tcp_site,
            q_home=self.arm_home,
        )

        # Nama kamera standar untuk pipeline polarimetrik
        cams_cfg = self.camera_cfg_raw.get("cameras") or {}
        self.pol_cam_names = {
            "wrist": str((cams_cfg.get("wrist") or {}).get("mujoco_name", self.wrist_cam_name)),
            "polar": str((cams_cfg.get("polar") or {}).get("mujoco_name", "polar_cam")),
            "global": str((cams_cfg.get("global") or {}).get("mujoco_name", "global_cam")),
        }

        self.current_material = "matte"
        self.current_lighting: dict[str, Any] = {}
        self.set_material(material)

    # ------------------------------------------------------------ model build
    def _build_xml(self) -> str:
        """Bangun scene meja datar bertekstur + 1 mesh objek + 3 material + kamera polar & global."""
        grav_str = " ".join(f"{v:g}" for v in self.gravity)
        fric_str = " ".join(f"{v:g}" for v in self._shared_friction)
        scale_attr = (
            f' scale="{self._pol_object_scale:.6f} {self._pol_object_scale:.6f} {self._pol_object_scale:.6f}"'
            if abs(self._pol_object_scale - 1.0) > 1e-9
            else ""
        )

        vis_path = (self.mesh_dir / "model.obj").as_posix()
        col_files = sorted(self.mesh_dir.glob("model_collision_*.obj"))
        assets = [
            # Tekstur meja berpola lembut agar tidak polos & memberi kontras di balik kaca
            '<texture type="2d" name="table_tex" builtin="checker" width="512" height="512" '
            'rgb1="0.72 0.69 0.64" rgb2="0.64 0.61 0.56" mark="edge" markrgb="0.58 0.55 0.50"/>',
            '<material name="table_mat" texture="table_tex" texrepeat="10 10" specular="0.08" shininess="0.1"/>',
            f'<mesh name="pol_obj_vis" file="{vis_path}"{scale_attr}/>',
        ]

        # Tiga material visual untuk objek (matte, metal, glass)
        mats_yaml = self.materials_cfg_raw.get("materials") or {}
        for mname in ("matte", "metal", "glass"):
            mj = (mats_yaml.get(mname) or {}).get("mujoco") or {}
            rgba = " ".join(f"{float(v):.3f}" for v in mj.get("rgba", [0.7, 0.7, 0.7, 1.0]))
            spec = float(mj.get("specular", 0.2))
            shin = float(mj.get("shininess", 0.2))
            refl = float(mj.get("reflectance", 0.0))
            assets.append(
                f'<material name="obj_mat_{mname}" rgba="{rgba}" '
                f'specular="{spec:.3f}" shininess="{shin:.3f}" reflectance="{refl:.3f}"/>'
            )

        if col_files:
            col_names = []
            for k, f in enumerate(col_files):
                cname = f"pol_obj_c{k}"
                assets.append(f'<mesh name="{cname}" file="{f.as_posix()}"{scale_attr}/>')
                col_names.append(cname)
        else:
            col_names = ["pol_obj_vis"]

        per_col_mass = float(self.object_mass) / float(len(col_names))
        obj_geoms = (
            '<geom name="obj0_g" type="mesh" mesh="pol_obj_vis" material="obj_mat_matte" '
            'contype="0" conaffinity="0" group="2" mass="0"/>'
        )
        obj_geoms += "".join(
            f'<geom name="obj0_c{k}" type="mesh" mesh="{cname}" group="3" '
            f'mass="{per_col_mass:.6f}" friction="{fric_str}" '
            f'solimp="0.95 0.99 0.001" solref="0.004 1"/>'
            for k, cname in enumerate(col_names)
        )

        # Kamera tetap polar & global dari config/camera.yaml
        ws_center = np.asarray(self.camera_cfg_raw.get("workspace_center_world", [0.0, 0.0, 0.04]), dtype=np.float64)
        cams_yaml = self.camera_cfg_raw.get("cameras") or {}
        cam_xml_parts = []
        for cam_key in ("polar", "global"):
            cc = cams_yaml.get(cam_key) or {}
            if not cc.get("add_to_model", True):
                continue
            cname = str(cc.get("mujoco_name", f"{cam_key}_cam"))
            pos, quat = _camera_pose_from_angles(
                ws_center,
                tilt_from_vertical_deg=float(cc.get("tilt_from_vertical_deg", 55.0)),
                azimuth_deg=float(cc.get("azimuth_deg", 35.0 if cam_key == "polar" else 125.0)),
                distance_m=float(cc.get("distance_m", 0.60 if cam_key == "polar" else 0.72)),
            )
            fovy = float(cc.get("fovy", 50.0))
            pos_s = " ".join(f"{v:.5f}" for v in pos)
            quat_s = " ".join(f"{v:.6f}" for v in quat)
            cam_xml_parts.append(f'<camera name="{cname}" pos="{pos_s}" quat="{quat_s}" fovy="{fovy:g}"/>')

        return f"""
<mujoco model="polarimetric_table">
  <compiler angle="radian"/>
  <option timestep="{self.timestep:g}" gravity="{grav_str}" integrator="{self.integrator}" cone="{self.cone}" impratio="{self.impratio:g}"/>
  <visual>
    <global offwidth="{self.offwidth}" offheight="{self.offheight}"/>
    <headlight ambient="0.18 0.18 0.18" diffuse="0.35 0.35 0.35" specular="0.15 0.15 0.15"/>
  </visual>
  <asset>{''.join(assets)}</asset>
  <worldbody>
    <light name="main_light" pos="0 0 2.2" dir="0 0 -1" diffuse="0.85 0.85 0.85" specular="0.45 0.45 0.45" ambient="0.12 0.12 0.12" directional="false"/>
    <light name="fill_light" pos="-0.8 0.8 1.6" dir="0.4 -0.4 -0.8" diffuse="0.28 0.28 0.30" specular="0.15 0.15 0.15" ambient="0.05 0.05 0.05"/>
    <geom name="floor" type="plane" pos="0 0 -0.3" size="3 3 0.1" rgba="0.85 0.85 0.85 1"/>
    <geom name="belt" type="box" pos="0 0 -0.02" size="0.55 0.40 0.02" material="table_mat" friction="0.9 0.01 0.001"/>
    <geom name="pedestal" type="cylinder" pos="{self.arm_base_x} {self.arm_base_y} -0.15" size="0.07 0.15" rgba="0.3 0.3 0.35 1"/>
    {''.join(cam_xml_parts)}
    <body name="obj0" pos="0 0 0.05">
      <freejoint name="obj0_j"/>
      {obj_geoms}
    </body>
  </worldbody>
</mujoco>"""

    # ------------------------------------------------------------ introspection
    def _collect_descendant_bodies(self, root_body_id: int) -> set[int]:
        out = {int(root_body_id)}
        changed = True
        while changed:
            changed = False
            for bid in range(self.model.nbody):
                if bid not in out and int(self.model.body_parentid[bid]) in out:
                    out.add(bid)
                    changed = True
        return out

    def _find_finger_pad_geoms(self) -> tuple[set[int], set[int]]:
        left_gids, right_gids = set(), set()
        for gid in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gid])) or ""
            low = f"{name} {bname}".lower()
            if "left_pad" in low or "left_finger" in low:
                left_gids.add(gid)
            elif "right_pad" in low or "right_finger" in low:
                right_gids.add(gid)
        return left_gids, right_gids

    @property
    def ik(self) -> DampedLeastSquaresIK:
        return self._ik

    # -------------------------------------------------------- state & physics
    def snapshot(self) -> MjStateSnapshot:
        """Simpan salinan penuh state `MjData` agar bisa di-restore secara deterministik."""
        d = self.data
        return MjStateSnapshot(
            time=float(d.time),
            qpos=d.qpos.copy(),
            qvel=d.qvel.copy(),
            act=d.act.copy(),
            ctrl=d.ctrl.copy(),
            qacc_warmstart=d.qacc_warmstart.copy(),
            mocap_pos=d.mocap_pos.copy(),
            mocap_quat=d.mocap_quat.copy(),
            active=self.active.copy(),
            slot_spawn_id=self.slot_spawn_id.copy(),
        )

    def restore(self, snap: MjStateSnapshot) -> None:
        """Kembalikan state `MjData` ke snapshot sebelumnya."""
        d = self.data
        d.time = float(snap.time)
        d.qpos[:] = snap.qpos
        d.qvel[:] = snap.qvel
        d.act[:] = snap.act
        d.ctrl[:] = snap.ctrl
        d.qacc_warmstart[:] = snap.qacc_warmstart
        if snap.mocap_pos.size > 0:
            d.mocap_pos[:] = snap.mocap_pos
            d.mocap_quat[:] = snap.mocap_quat
        self.active[:] = snap.active
        self.slot_spawn_id[:] = snap.slot_spawn_id
        self.next_spawn = float("inf")
        mujoco.mj_forward(self.model, d)

    def set_material(self, material: str) -> None:
        """Ganti tampilan visual MuJoCo & ID optik objek (`matte`, `metal`, `glass`) tanpa ubah fisika."""
        mat = str(material).strip().lower()
        if mat not in MATERIAL_NAME_TO_ID:
            raise ValueError(f"Material tidak dikenal: {material!r}. Pilih dari {list(MATERIAL_NAME_TO_ID)}.")
        mj_mid = self._mj_mat_ids[mat]
        if mj_mid < 0:
            raise RuntimeError(f"Material MuJoCo obj_mat_{mat} tidak ditemukan.")
        self.model.geom_matid[self._obj_vis_gid] = mj_mid
        self.model.geom_rgba[self._obj_vis_gid] = self.model.mat_rgba[mj_mid]
        self._geom_to_mat_id[self._obj_vis_gid] = MATERIAL_NAME_TO_ID[mat]
        for cg in self._obj_col_gids:
            self._geom_to_mat_id[cg] = MATERIAL_NAME_TO_ID[mat]
        self.current_material = mat

    def set_object_physics(self, *, mass_scale: float = 1.0, friction_scale: float = 1.0) -> None:
        """Skalakan massa & gesekan objek (untuk 5 uji perturbasi verifikasi fisika expert)."""
        m = self.model
        b = self._obj_body_id
        m.body_mass[b] = self._nominal_body_mass[b] * float(mass_scale)
        m.body_inertia[b] = self._nominal_body_inertia[b] * float(mass_scale)
        for gid in self._obj_col_gids:
            m.geom_friction[gid] = self._nominal_geom_friction[gid] * float(friction_scale)

    def restore_nominal_physics(self) -> None:
        self.set_object_physics(mass_scale=1.0, friction_scale=1.0)

    def set_lighting_from_seed(self, seed: int) -> dict[str, Any]:
        """Acak arah & intensitas lampu sedang secara deterministik dari satu seed."""
        m = self.model
        if m.nlight == 0 or self._nominal_light_pos is None:
            self.current_lighting = {}
            return {}
        rng = np.random.default_rng(int(seed) + 777777)
        lcfg = self.exp_cfg_raw.get("lighting") or {}
        center = np.asarray(lcfg.get("light_pos_center", [0.0, 0.0, 2.2]), dtype=np.float64)
        jitter = np.asarray(lcfg.get("light_pos_jitter", [0.6, 0.6, 0.4]), dtype=np.float64)
        diff_lo, diff_hi = [float(v) for v in lcfg.get("diffuse_intensity_range", [0.65, 1.15])]
        spec_lo, spec_hi = [float(v) for v in lcfg.get("specular_intensity_range", [0.25, 0.70])]
        amb_lo, amb_hi = [float(v) for v in lcfg.get("ambient_range", [0.08, 0.22])]

        pos0 = center + rng.uniform(-jitter, jitter)
        pos0[2] = max(1.2, float(pos0[2]))
        target = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), 0.0], dtype=np.float64)
        direction = target - pos0
        direction /= max(float(np.linalg.norm(direction)), 1e-8)

        diff_i = float(rng.uniform(diff_lo, diff_hi))
        spec_i = float(rng.uniform(spec_lo, spec_hi))
        amb_i = float(rng.uniform(amb_lo, amb_hi))
        tint = np.clip(rng.uniform(0.94, 1.04, size=3), 0.85, 1.05)

        m.light_pos[0] = pos0
        m.light_dir[0] = direction
        m.light_diffuse[0] = np.clip(diff_i * tint, 0.2, 1.0)
        m.light_specular[0] = np.clip(spec_i * tint, 0.1, 0.95)
        m.light_ambient[0] = np.clip(amb_i * tint, 0.02, 0.35)

        meta = {
            "light0_pos": [float(v) for v in pos0],
            "light0_dir": [float(v) for v in direction],
            "diffuse_intensity": diff_i,
            "specular_intensity": spec_i,
            "ambient_intensity": amb_i,
            "tint": [float(v) for v in tint],
        }
        self.current_lighting = meta
        return meta

    def get_object_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Kembalikan `(pos (3,), quat_wxyz (4,))` objek di koordinat dunia."""
        q = self.qadr[0]
        return (
            self.data.qpos[q : q + 3].astype(np.float64).copy(),
            self.data.qpos[q + 3 : q + 7].astype(np.float64).copy(),
        )

    def set_object_pose(self, pos: np.ndarray, quat_wxyz: np.ndarray) -> None:
        """Tempatkan objek `obj0` pada pose world tertentu dengan kecepatan nol."""
        gs = self.obj_geoms[0]
        self.model.geom_contype[gs] = self.ct0[gs]
        self.model.geom_conaffinity[gs] = self.ca0[gs]
        q, v = self.qadr[0], self.vadr[0]
        quat = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
        quat /= max(float(np.linalg.norm(quat)), 1e-12)
        self.data.qpos[q : q + 3] = np.asarray(pos, dtype=np.float64).reshape(3)
        self.data.qpos[q + 3 : q + 7] = quat
        self.data.qvel[v : v + 6] = 0.0
        self.active[0] = True
        self.set_material(self.current_material)
        mujoco.mj_forward(self.model, self.data)

    def sample_object_pose_from_seed(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Sampel pose awal objek di kotak 20x20 cm, yaw 0-360 deg (tegak atau rebah)."""
        rng = np.random.default_rng(int(seed))
        ws = self.exp_cfg_raw.get("workspace") or {}
        x_lo, x_hi = [float(v) for v in ws.get("box_x_range", [-0.10, 0.10])]
        y_lo, y_hi = [float(v) for v in ws.get("box_y_range", [-0.10, 0.10])]
        yaw_lo, yaw_hi = [float(v) for v in ws.get("yaw_deg_range", [0.0, 360.0])]
        table_z = float(ws.get("table_z", 0.0))
        allow_lying = bool(ws.get("allow_lying_pose", True))

        x = float(rng.uniform(x_lo, x_hi))
        y = float(rng.uniform(y_lo, y_hi))
        yaw = np.deg2rad(float(rng.uniform(yaw_lo, yaw_hi)))

        # Quaternion yaw terhadap +Z
        q_yaw = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)
        if allow_lying and rng.random() < 0.25:
            # Rebah (putar 90 deg terhadap X sebelum yaw)
            q_tilt = np.array([np.cos(np.pi / 4.0), np.sin(np.pi / 4.0), 0.0, 0.0], dtype=np.float64)
            quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(quat, q_yaw, q_tilt)
            z = table_z + max(0.04, self.obj_radius[0] * 0.65)
        else:
            quat = q_yaw
            z = table_z + 0.005
        return np.array([x, y, z], dtype=np.float64), quat

    def reset_seed(
        self,
        seed: int,
        *,
        material: str = "matte",
        object_pose: tuple[np.ndarray, np.ndarray] | None = None,
        settle: bool = True,
    ) -> dict[str, Any]:
        """Reset penuh environment secara deterministik untuk 1 seed & material."""
        self.restore_nominal_physics()
        super().reset()
        self.next_spawn = float("inf")

        lighting = self.set_lighting_from_seed(seed)
        self.set_material(material)

        if object_pose is None:
            pos0, quat0 = self.sample_object_pose_from_seed(seed)
        else:
            pos0, quat0 = object_pose
        self.set_object_pose(pos0, quat0)

        if settle:
            ws = self.exp_cfg_raw.get("workspace") or {}
            min_settle_s = float(ws.get("settle_seconds", 0.50))
            max_settle_s = float(ws.get("max_settle_seconds", 2.50))
            n_min = max(1, int(round(min_settle_s / self.timestep)))
            n_max = max(n_min, int(round(max_settle_s / self.timestep)))
            v = self.vadr[0]
            calm_steps = 0
            for step_k in range(n_max):
                self.step_physics_only()
                if step_k >= n_min:
                    lin_v = float(np.linalg.norm(self.data.qvel[v : v + 3]))
                    ang_v = float(np.linalg.norm(self.data.qvel[v + 3 : v + 6]))
                    if lin_v < 0.005 and ang_v < 0.05:
                        calm_steps += 1
                        if calm_steps >= 50:
                            break
                    else:
                        calm_steps = 0
            # Pastikan kecepatan sisa kecil benar-benar nol saat t=0 episode
            self.data.qvel[v : v + 6] = 0.0
            mujoco.mj_forward(self.model, self.data)

        final_pos, final_quat = self.get_object_pose()
        return {
            "seed": int(seed),
            "material": self.current_material,
            "object_pose": [float(v) for v in np.concatenate([final_pos, final_quat])],
            "lighting_params": lighting,
        }

    def step_physics_only(self) -> None:
        """Majukan 1 timestep MuJoCo tanpa logika spawn/dorongan konveyor."""
        mujoco.mj_step(self.model, self.data)

    def step_control(self, action: np.ndarray) -> None:
        """Terapkan aksi 8-D `[q1..q7, grip_norm]` dan jalankan 1 control step (`substeps` mj_step)."""
        self.apply_action(action)
        for _ in range(self.control_substeps):
            self.step_physics_only()

    # ---------------------------------------------------- rendering & cameras
    def _ensure_seg_renderer(self, width: int, height: int) -> mujoco.Renderer:
        if self._seg_renderer is None or (self._seg_renderer.width, self._seg_renderer.height) != (width, height):
            if self._seg_renderer is not None:
                self._seg_renderer.close()
            self._seg_renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._seg_renderer.enable_segmentation_rendering()
        return self._seg_renderer

    def render_material_mask(self, camera: str, width: int | None = None, height: int | None = None) -> np.ndarray:
        """Render peta segmentasi `mask_mat` (H, W) int32 (0=bg, 1=matte, 2=metal, 3=glass, 4=robot)."""
        w = self.pol_width if width is None else int(width)
        h = self.pol_height if height is None else int(height)
        r = self._ensure_seg_renderer(w, h)
        r.update_scene(self.data, camera=camera, scene_option=self._render_opt)
        seg = r.render()
        geom_ids = seg[:, :, 0]
        mask = np.full((h, w), MAT_BG, dtype=np.int32)
        valid = (geom_ids >= 0) & (geom_ids < self.model.ngeom)
        mask[valid] = self._geom_to_mat_id[geom_ids[valid]]
        return mask

    def _render_bg_depth_without_object(self, camera: str, width: int, height: int) -> np.ndarray:
        """Render depth latar tanpa objek (pada scratch MjData) untuk korupsi kaca tipe I yang akurat."""
        mujoco.mj_copyData(self._bg_data, self.model, self.data)
        q = self.qadr[0]
        self._bg_data.qpos[q : q + 3] = [0.0, 5.0, -5.0]
        mujoco.mj_fwdPosition(self.model, self._bg_data)
        self._ensure_renderer(width, height)
        self._renderer.update_scene(self._bg_data, camera=camera, scene_option=self._render_opt)
        try:
            self._renderer.enable_depth_rendering()
            return self._renderer.render().copy()
        finally:
            self._renderer.disable_depth_rendering()

    def get_pol_observation(
        self,
        *,
        sensor_seed: int | None = None,
        include_polar: bool = True,
        step_idx: int = 0,
    ) -> dict[str, Any]:
        """Ambil observasi lengkap dari ketiga kamera (`wrist`, `polar`, `global`) + state robot."""
        rng = np.random.default_rng(sensor_seed) if sensor_seed is not None else np.random.default_rng()
        w, h = self.pol_width, self.pol_height

        # Pakai ulang state dari sim.py (tanpa mengganti nama kunci yang sudah ada)
        base_obs = super().get_observation(cameras=[], step_idx=step_idx)
        st = base_obs["state"]
        state_vec = np.concatenate([st["joint_pos"], np.array([st["gripper_pos"]], dtype=np.float32)]).astype(np.float32)
        ee_pose_vec = np.concatenate([st["ee_pos"], st["ee_quat"]]).astype(np.float32)
        obj_pos, obj_quat = self.get_object_pose()
        obj_pose_vec = np.concatenate([obj_pos, obj_quat]).astype(np.float32)

        cam_out: dict[str, dict[str, Any]] = {}
        for logical_name, mj_cam in self.pol_cam_names.items():
            rgb, depth_clean = self.render_rgbd(camera=mj_cam, width=w, height=h)
            mask_mat = self.render_material_mask(camera=mj_cam, width=w, height=h)
            intr = self.get_camera_intrinsics(camera=mj_cam, width=w, height=h)
            bg_depth = (
                self._render_bg_depth_without_object(mj_cam, w, h)
                if self.current_material == "glass"
                else None
            )
            depth_sensor = corrupt_depth(
                depth_clean,
                mask_mat,
                bg_depth=bg_depth,
                intrinsics=intr,
                cfg=self.depth_cfg,
                rng=rng,
                mat_id_matte=MAT_MATTE,
                mat_id_metal=MAT_METAL,
                mat_id_glass=MAT_GLASS,
            )
            entry: dict[str, Any] = {
                "rgb": rgb,
                "depth_sensor": depth_sensor,
                "depth_clean": depth_clean,
                "mask_mat": mask_mat,
                "intrinsics": intr,
            }
            if logical_name == "polar" and include_polar:
                pol = render_polarimetric_frame(
                    rgb=rgb,
                    depth_clean=depth_clean,
                    mask_mat=mask_mat,
                    intrinsics=intr,
                    mats=self.optical_mats,
                    dofp_params=self.dofp_params,
                    rng=rng,
                )
                entry.update(pol)
            cam_out[logical_name] = entry

        return {
            **base_obs,
            "cameras": cam_out,
            "observation.state": state_vec,
            "observation.ee_pose": ee_pose_vec,
            "object_pose": obj_pose_vec,
            "material": self.current_material,
        }

    # ---------------------------------------------------- contact & success
    def get_object_contacts(self) -> dict[str, Any]:
        """Periksa kontak antara objek dengan jari kiri, jari kanan, meja, dan gaya kontak normal."""
        obj_gids = set(self._obj_col_gids)
        left_hit = False
        right_hit = False
        table_hit = False
        total_finger_force = 0.0
        eforce = np.zeros(6, dtype=np.float64)

        for ci in range(int(self.data.ncon)):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            other = None
            if g1 in obj_gids:
                other = g2
            elif g2 in obj_gids:
                other = g1
            if other is None:
                continue
            if other == self._table_gid:
                table_hit = True
            if other in self._left_finger_gids:
                left_hit = True
                mujoco.mj_contactForce(self.model, self.data, ci, eforce)
                total_finger_force += float(np.linalg.norm(eforce[:3]))
            if other in self._right_finger_gids:
                right_hit = True
                mujoco.mj_contactForce(self.model, self.data, ci, eforce)
                total_finger_force += float(np.linalg.norm(eforce[:3]))

        return {
            "left_finger": left_hit,
            "right_finger": right_hit,
            "both_fingers": bool(left_hit and right_hit),
            "table": table_hit,
            "finger_contact_force_n": float(total_finger_force),
        }

    def check_arm_table_collision(self) -> bool:
        """True jika lengan/gripper menabrak meja (`belt`) secara signifikan."""
        robot_gids = {
            gid for gid in range(self.model.ngeom)
            if int(self.model.geom_bodyid[gid]) in self._robot_body_ids
            and self.model.geom_contype[gid] > 0
        }
        for ci in range(int(self.data.ncon)):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 == self._table_gid and g2 in robot_gids) or (g2 == self._table_gid and g1 in robot_gids):
                if float(con.dist) < -0.002:
                    return True
        return False

    def close(self) -> None:
        if self._seg_renderer is not None:
            self._seg_renderer.close()
            self._seg_renderer = None
        super().close()
