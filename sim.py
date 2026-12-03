"""
Environment konveyor + lengan robot di MuJoCo (konfigurasi terpusat via configs/default.yaml).

Konsep:
  - Sabuk konveyor lurus (sumbu +X). Objek bergerak dari ujung kiri ke ujung kanan.
  - Objek muncul (spawn) per "batch" yang menumpuk/berdempetan -> cluttered.
  - Objek yang mencapai ujung sabuk dihilangkan (despawn) lalu dipakai ulang dari pool.
  - Pergerakan sabuk disimulasikan secara kinematik: kecepatan sumbu-X objek ditarik
    menuju belt_speed (MuJoCo tidak punya permukaan bergerak). Tumbukan antar objek,
    gesekan, dan gravitasi tetap dihitung fisika, jadi tumpukan tetap saling bertabrakan.
  - Lengan robot Franka Emika Panda (7-DOF) + gripper Robotiq 2F-85 dipasang di sisi
    sabuk, tepat di tengah panjang sabuk (x = 0). Semua parameter simulasi, robot, gripper,
    kamera, streaming, dan VLA policy dibaca dari konfigurasi YAML (default: configs/default.yaml).

Pemakaian:
  pip install mujoco numpy pyyaml
  python sim.py                                     # viewer interaktif (env dari configs/default.yaml)
  python sim.py --config configs/default.yaml       # jalankan policy VLA (pi05 / dynamic_vla)
  python sim.py --config configs/default.yaml --policy pi05 --prompt "pick up the bottle"
  python sim.py --config configs/default.yaml --policy dynamic_vla
  python sim.py --demo                              # lengan bergerak mengikuti sabuk
  python sim.py --headless --duration 30            # tanpa tampilan, cetak statistik
  python sim.py --stream --depth                    # stream RGB-D (RGB + depth meter) lewat ZeroMQ
  python sim.py --demo --scanned path/to/mujoco_scanned_objects   # objek scan Google
  (tambahkan --collision submeshes untuk collision 32 bagian, --names A,B,C untuk memilih objek)

Untuk riset lanjutan, pakai kelas ConveyorEnv langsung:
  env = ConveyorEnv(config="configs/default.yaml", depth=True); env.reset()
  while True:
      env.set_arm_targets(q7)      # 7 sudut sendi (rad): joint1..joint7
      env.set_gripper(closed=True) # buka/tutup gripper Robotiq 2F-85
      info = env.step()            # info["positions"] = posisi objek aktif (N, 3), info["ee_pos"] = ujung gripper
      rgb, depth = env.get_wrist_image()  # atau env.render_rgbd("wrist_cam")
"""
import argparse
import copy
import json
import struct
import time
from pathlib import Path

import mujoco
import numpy as np

from dynamicvla_cams import add_dynamicvla_sensors
from sim_config import (
    DEFAULT_CONFIG,
    DEFAULT_CONFIG_PATH,
    DEFAULT_POLICY_CONFIG_PATH,
    load_config,
    load_runtime_config,
    resolve_path,
)

PANDA_XML = Path(__file__).resolve().parent / "franka_emika_panda" / "panda_nohand.xml"
ROBOTIQ_XML = Path(__file__).resolve().parent / "robotiq_2f85" / "2f85.xml"
DEFAULT_SCANNED_ROOT = Path(__file__).resolve().parent / "scanned_objects_mini"
PRIMITIVE_KINDS = ("box", "sphere", "cylinder", "capsule")
ARM_JOINTS = list(DEFAULT_CONFIG["robot"]["arm"]["joints"])
# joint1..joint7 -> gripper menghadap ke bawah di atas tengah sabuk
ARM_HOME = np.array(DEFAULT_CONFIG["robot"]["arm"]["home_qpos"], dtype=float)

_CONE_MAP = {
    "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
    "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
}
_INTEGRATOR_MAP = {
    "euler": mujoco.mjtIntegrator.mjINT_EULER,
    "rk4": mujoco.mjtIntegrator.mjINT_RK4,
    "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
}


def parse_object_args(values):
    """Parse daftar nama objek dari string dipisah koma atau list CLI args."""
    if not values:
        return None
    if isinstance(values, str):
        values = [values]
    out = []
    for item in values:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out or None


def parse_batch_size(value):
    """Parse --batch-size seperti '1' -> (1, 1) atau '3,6' -> (3, 6)."""
    if isinstance(value, (tuple, list)):
        if len(value) == 1:
            n = int(value[0])
            return (n, n)
        return (int(value[0]), int(value[1]))
    parts = [int(p.strip()) for p in str(value).split(",") if p.strip()]
    if len(parts) == 1:
        return (parts[0], parts[0])
    if len(parts) == 2 and 1 <= parts[0] <= parts[1]:
        return (parts[0], parts[1])
    raise ValueError(f"Format batch_size tidak valid: {value!r} (gunakan 'N' atau 'MIN,MAX')")


def list_scanned_objects(scanned_root=None):
    """Daftar nama folder model yang tersedia di direktori scanned objects."""
    root = Path(scanned_root) if scanned_root else DEFAULT_SCANNED_ROOT
    models = root / "models"
    if not models.is_dir():
        return []
    return sorted(p.name for p in models.iterdir() if p.is_dir() and (p / "model.obj").exists())


class ConveyorEnv:
    def __init__(
        self,
        belt_length=None,
        belt_width=None,
        belt_speed=None,        # m/s
        belt_gain=None,         # seberapa kuat objek ditarik ke kecepatan sabuk per step
        n_pool=None,            # jumlah maksimum objek yang ada sekaligus
        spawn_interval=None,    # detik antar batch
        batch_size=None,        # jumlah objek per batch (min, maks)
        seed=None,
        scanned_root=None,      # path ke clone mujoco_scanned_objects -> pakai objek scan, bukan primitif
        scanned_names=None,     # daftar nama folder objek; None = ambil acak dari yang ada
        objects=None,           # pilih objek spawn: primitif (box/sphere/cylinder/capsule) atau nama/substring folder scan
        n_distinct=None,        # jumlah jenis objek scan berbeda di pool
        max_extent=None,        # buang objek yang sisi terpanjangnya > ini (meter), agar muat di gripper
        collision=None,         # "hull" = 1 convex hull per objek (cepat); "submeshes" = 32 bagian V-HACD (akurat)
        object_mass=None,       # massa tiap objek scan (kg)
        object_scale=None,      # faktor skala ukuran objek (mis. 0.65 agar cangkir 10 cm muat di gripper 85 mm)
        depth=None,             # aktifkan data depth / RGB-D pada kamera
        place_box=None,         # aktifkan kotak penampung (blue bin) untuk pick-and-place; None = ikut config
        config=None,            # path ke file config YAML (.yaml/.yml) atau dict; None = configs/default.yaml
    ):
        cfg, config_dir = load_config(config)
        self.cfg = cfg
        self.config_dir = config_dir

        sim_cfg = cfg["simulation"]
        conv_cfg = cfg["conveyor"]
        box_cfg = cfg.get("place_box") or {}
        obj_cfg = cfg["objects"]
        robot_cfg = cfg["robot"]
        arm_cfg = robot_cfg["arm"]
        grip_cfg = robot_cfg["gripper"]
        cam_cfg = cfg["camera"]

        # Simulation physics options
        self.timestep = float(sim_cfg["timestep"])
        self.gravity = [float(v) for v in sim_cfg["gravity"]]
        self.integrator = str(sim_cfg["integrator"]).lower()
        self.cone = str(sim_cfg["cone"]).lower()
        self.impratio = float(sim_cfg["impratio"])
        self.offwidth = int(sim_cfg["offwidth"])
        self.offheight = int(sim_cfg["offheight"])
        seed = int(sim_cfg["seed"] if seed is None else seed)

        # Conveyor parameters
        self.belt_length = float(conv_cfg["length"] if belt_length is None else belt_length)
        self.belt_width = float(conv_cfg["width"] if belt_width is None else belt_width)
        self.belt_speed = float(conv_cfg["speed"] if belt_speed is None else belt_speed)
        self.belt_gain = float(conv_cfg["gain"] if belt_gain is None else belt_gain)
        conv_cfg["length"] = self.belt_length
        conv_cfg["width"] = self.belt_width
        spawn_x_offset = float(conv_cfg["spawn_x_offset"])
        self.start_x = -self.belt_length / 2 + spawn_x_offset
        self.end_x = self.belt_length / 2       # objek dihapus saat pusatnya melewati ini

        # Placement box (open-top blue bin beside the robot for pick-and-place)
        self.place_box_enabled = bool(box_cfg.get("enabled", True) if place_box is None else place_box)
        self.place_box_pos = np.array(box_cfg.get("pos", [0.38, -0.40, 0.0]), dtype=np.float64)
        self.place_box_size = np.array(box_cfg.get("size", [0.11, 0.10, 0.08]), dtype=np.float64)
        self.place_box_wall_thickness = float(box_cfg.get("wall_thickness", 0.01))
        self.place_box_rgba = [float(v) for v in box_cfg.get("rgba", [0.16, 0.36, 0.68, 1.0])]

        # Object spawning parameters
        self.n_pool = int(obj_cfg["n_pool"] if n_pool is None else n_pool)
        self.spawn_interval = float(obj_cfg["spawn_interval"] if spawn_interval is None else spawn_interval)
        self.batch_size = parse_batch_size(obj_cfg["batch_size"] if batch_size is None else batch_size)
        self.collision = str(obj_cfg["collision"] if collision is None else collision)
        self.object_mass = float(obj_cfg["mass"] if object_mass is None else object_mass)
        self.primitive_mass = float(obj_cfg["primitive_mass"])
        self.object_scale = float(obj_cfg["scale"] if object_scale is None else object_scale)
        self.object_friction = [float(v) for v in obj_cfg["friction"]]
        n_distinct = int(obj_cfg["n_distinct"] if n_distinct is None else n_distinct)
        max_extent = float(obj_cfg["max_extent"] if max_extent is None else max_extent)
        self.default_scanned_root = resolve_path(obj_cfg["default_scanned_root"], config_dir) or DEFAULT_SCANNED_ROOT

        if scanned_root is None and obj_cfg.get("scanned_root"):
            scanned_root = resolve_path(obj_cfg["scanned_root"], config_dir)
        elif scanned_root is not None:
            scanned_root = resolve_path(scanned_root, config_dir)

        # Camera defaults & per-camera native resolutions (e.g. 16:9 640x360 for corner_cam)
        self.depth = bool(cam_cfg["depth"] if depth is None else depth)
        self.cam_width = int(cam_cfg["width"])
        self.cam_height = int(cam_cfg["height"])
        self.wrist_cam_name = str(cam_cfg["wrist"]["name"])
        self.camera_resolutions = {}
        for cam_section in ("wrist", "opst", "side", "corner"):
            sub = cam_cfg.get(cam_section)
            if isinstance(sub, dict) and sub.get("name"):
                sub_w = sub.get("width")
                sub_h = sub.get("height")
                if sub_w is not None and sub_h is not None:
                    self.camera_resolutions[str(sub["name"])] = (int(sub_w), int(sub_h))

        # Robot arm & gripper parameters
        self.arm_base_x = float(robot_cfg["base_x"])
        self.arm_base_y = -self.belt_width / 2 + float(robot_cfg["base_y_offset"])
        self.arm_base_z = float(robot_cfg["base_z"])
        self.arm_base_quat = [float(v) for v in robot_cfg["base_quat"]]
        self.gravcomp = bool(robot_cfg["gravcomp"])

        self.arm_xml = resolve_path(arm_cfg["model_xml"], config_dir)
        if self.arm_xml is None or not self.arm_xml.is_file():
            raise FileNotFoundError(f"Arm MJCF file tidak ditemukan: {arm_cfg['model_xml']!r}")
        self.arm_base_body = str(arm_cfg["base_body"])
        self.arm_attach_body = str(arm_cfg["attach_body"])
        self.arm_joints = list(arm_cfg["joints"])
        self.arm_act_names = list(arm_cfg["actuators"])
        self.arm_home = np.array(arm_cfg["home_qpos"], dtype=float)

        self.gripper_type = str(grip_cfg.get("type", "robotiq_2f85"))
        self.gripper_xml = resolve_path(grip_cfg.get("model_xml"), config_dir) if grip_cfg.get("model_xml") else None
        if grip_cfg.get("model_xml") and (self.gripper_xml is None or not self.gripper_xml.is_file()):
            raise FileNotFoundError(f"Gripper MJCF file tidak ditemukan: {grip_cfg['model_xml']!r}")
        self.gripper_prefix = str(grip_cfg.get("prefix", "gripper/"))
        self.gripper_mount_pos = [float(v) for v in grip_cfg["mount_pos"]]
        self.gripper_mount_quat = [float(v) for v in grip_cfg["mount_quat"]]
        self.gripper_exclude_bodies = list(grip_cfg.get("exclude_contact_bodies", []))
        self.grip_act_name = str(grip_cfg["actuator"])
        self.grip_open_ctrl = float(grip_cfg["open_ctrl"])
        self.grip_close_ctrl = float(grip_cfg["close_ctrl"])

        self.rng = np.random.default_rng(seed)
        self.primitive_kinds = list(PRIMITIVE_KINDS)

        cfg_objects = obj_cfg.get("objects") or None
        selected = parse_object_args(objects) or parse_object_args(scanned_names) or parse_object_args(cfg_objects)
        if scanned_root is not None:
            self.scanned = self._find_scanned(scanned_root, selected, n_distinct, max_extent)
        elif selected is not None:
            lowered = [s.lower() for s in selected]
            if all(s in PRIMITIVE_KINDS for s in lowered):
                self.primitive_kinds = lowered
                self.scanned = None
            else:
                if (self.default_scanned_root / "models").is_dir():
                    self.scanned = self._find_scanned(self.default_scanned_root, selected, n_distinct, max_extent)
                else:
                    raise ValueError(
                        f"Objek tidak dikenal: {selected}. Primitif valid: {list(PRIMITIVE_KINDS)}, "
                        f"atau berikan --scanned_root / --scanned."
                    )
        else:
            self.scanned = None

        self.model = self._build_model()
        self.data = mujoco.MjData(self.model)

        m = self.model
        self.body_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obj{i}") for i in range(self.n_pool)]
        # semua geom milik tiap objek (1 untuk primitif; 1 visual + collision untuk objek scan)
        self.obj_geoms = [np.arange(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]) for b in self.body_ids]
        jnt_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"obj{i}_j") for i in range(self.n_pool)]
        self.qadr = [int(m.jnt_qposadr[j]) for j in jnt_ids]
        self.vadr = [int(m.jnt_dofadr[j]) for j in jnt_ids]
        self.ct0 = m.geom_contype.copy()
        self.ca0 = m.geom_conaffinity.copy()
        self.rgba0 = m.geom_rgba.copy()
        self.obj_radius = [float(m.geom_rbound[g].max()) for g in self.obj_geoms]   # untuk tinggi spawn

        # lengan robot (Franka Emika Panda) + gripper (default: Robotiq 2F-85)
        arm_jnt = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.arm_joints]
        if any(j < 0 for j in arm_jnt):
            raise ValueError(f"Sendi lengan tidak ditemukan di model: {self.arm_joints}")
        self.arm_qadr = [int(m.jnt_qposadr[j]) for j in arm_jnt]
        self.arm_dadr = [int(m.jnt_dofadr[j]) for j in arm_jnt]
        self.arm_act = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.arm_act_names]
        if any(a < 0 for a in self.arm_act):
            raise ValueError(f"Aktuator lengan tidak ditemukan di model: {self.arm_act_names}")
        self.arm_ctrl_lo = m.actuator_ctrlrange[self.arm_act, 0].astype(np.float32).copy()
        self.arm_ctrl_hi = m.actuator_ctrlrange[self.arm_act, 1].astype(np.float32).copy()
        self.grip_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, self.grip_act_name)
        if self.grip_act < 0:
            raise ValueError(f"Aktuator gripper {self.grip_act_name!r} tidak ditemukan di model.")
        self.base_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.arm_base_body)
        self.ee_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee")
        tcp_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.tcp_site = tcp_id if tcp_id >= 0 else self.ee_site
        self.wrist_cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, self.wrist_cam_name)
        self.camera_names = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i)
            for i in range(m.ncam)
            if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i)
        ]

        # Sensor sendi gripper untuk pembacaan posisi gripper ternormalisasi [0=open, 1=closed]
        robotiq_jnts = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{self.gripper_prefix}{n}")
            for n in ("right_driver_joint", "left_driver_joint")
        ]
        panda_jnts = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in ("finger_joint1", "finger_joint2")
        ]
        if all(j >= 0 for j in robotiq_jnts):
            self._grip_qadr = [int(m.jnt_qposadr[j]) for j in robotiq_jnts]
            self._grip_joint_mode = "robotiq"
        elif all(j >= 0 for j in panda_jnts):
            self._grip_qadr = [int(m.jnt_qposadr[j]) for j in panda_jnts]
            self._grip_joint_mode = "panda"
        else:
            self._grip_qadr = []
            self._grip_joint_mode = "ctrl"
        self._renderer = None
        self._renderer_size = None
        self._render_opt = mujoco.MjvOption()
        self._render_opt.sitegroup[:] = 0

        self.active = np.zeros(self.n_pool, dtype=bool)
        self.slot_spawn_id = np.zeros(self.n_pool, dtype=np.int64)
        self._next_spawn_uid = 0
        self.n_spawned = 0
        self.n_despawned = 0
        self.next_spawn = 0.0

    # ------------------------------------------------------------------ model
    def _find_scanned(self, root, names, n_distinct, max_extent):
        """Pilih folder objek dari mujoco_scanned_objects yang cukup kecil untuk gripper."""
        models = Path(root) / "models"
        available = sorted(p.name for p in models.iterdir() if p.is_dir() and (p / "model.obj").exists())
        explicit = names is not None
        if not explicit:
            names = [available[k] for k in self.rng.permutation(len(available))]
        else:
            resolved = []
            for query in names:
                if query in available:
                    matches = [query]
                else:
                    q_low = query.lower()
                    matches = [a for a in available if q_low in a.lower()]
                if not matches:
                    raise ValueError(
                        f"Objek {query!r} tidak ditemukan di {models}. "
                        f"Tersedia: {available} (primitif: {list(PRIMITIVE_KINDS)})"
                    )
                for m in matches:
                    if m not in resolved:
                        resolved.append(m)
            names = resolved

        found = []
        for n in names:
            obj = models / n / "model.obj"
            if not obj.exists():
                continue
            if not explicit:
                verts = np.array([[float(x) for x in ln.split()[1:4]]
                                  for ln in obj.read_text().splitlines() if ln.startswith("v ")])
                if np.ptp(verts, axis=0).max() * self.object_scale > max_extent:
                    continue
            found.append(models / n)
            if not explicit and len(found) >= n_distinct:
                break
        if not found:
            raise ValueError(f"Tidak ada objek <= {max_extent} m di {models}")
        return found

    def _sync_spec_options(self, child_spec):
        """Samakan opsi solver pada sub-spec agar MjSpec.attach tidak memunculkan konflik opsi."""
        if self.cone in _CONE_MAP:
            child_spec.option.cone = _CONE_MAP[self.cone]
        if self.integrator in _INTEGRATOR_MAP:
            child_spec.option.integrator = _INTEGRATOR_MAP[self.integrator]
        child_spec.option.impratio = self.impratio

    def _build_model(self):
        spec = mujoco.MjSpec.from_string(self._build_xml())
        panda_spec = mujoco.MjSpec.from_file(str(self.arm_xml))
        self._sync_spec_options(panda_spec)

        # Kompensasi gravitasi untuk semua body lengan agar kontrol posisi tidak melorot
        if self.gravcomp:
            for body in panda_spec.bodies:
                body.gravcomp = 1

        # Pasang gripper eksternal (default: Robotiq 2F-85) pada flange lengan Panda
        if self.gripper_xml is not None:
            gripper_spec = mujoco.MjSpec.from_file(str(self.gripper_xml))
            self._sync_spec_options(gripper_spec)
            if self.gravcomp:
                for body in gripper_spec.bodies:
                    body.gravcomp = 1

            attach_body = panda_spec.body(self.arm_attach_body)
            g_mount = attach_body.add_site(
                name="gripper_mount",
                pos=self.gripper_mount_pos,
                quat=self.gripper_mount_quat,
            )
            panda_spec.attach(gripper_spec, prefix=self.gripper_prefix, suffix="", site=g_mount)
            for excl_body in self.gripper_exclude_bodies:
                panda_spec.add_exclude(bodyname1=self.arm_attach_body, bodyname2=excl_body)

        # Tambahkan site end-effector (ee, tcp) dan kamera (wrist_cam, opst_cam, side_cam)
        add_dynamicvla_sensors(panda_spec, self.cfg)

        mount = spec.worldbody.add_site(
            name="arm_mount",
            pos=[self.arm_base_x, self.arm_base_y, self.arm_base_z],
            quat=self.arm_base_quat,
        )
        spec.attach(panda_spec, prefix="", suffix="", site=mount)
        return spec.compile()

    def _build_xml(self):
        L, W = self.belt_length, self.belt_width
        grav_str = " ".join(f"{v:g}" for v in self.gravity)
        fric_str = " ".join(f"{v:g}" for v in self.object_friction)
        objs, assets, ncoll = [], [], {}
        scale_attr = (
            f' scale="{self.object_scale:.6f} {self.object_scale:.6f} {self.object_scale:.6f}"'
            if self.object_scale != 1.0
            else ""
        )
        if self.scanned:
            for j, d in enumerate(self.scanned):
                p = d.as_posix()
                assets.append(f'<texture type="2d" name="o{j}_tex" file="{p}/texture.png"/>'
                              f'<material name="o{j}_mat" texture="o{j}_tex" specular="0.5" shininess="0.5"/>'
                              f'<mesh name="o{j}_vis" file="{p}/model.obj"{scale_attr}/>')
                if self.collision == "submeshes":
                    files = sorted(d.glob("model_collision_*.obj"))
                    ncoll[j] = len(files)
                    for k, f in enumerate(files):
                        assets.append(f'<mesh name="o{j}_c{k}" file="{f.as_posix()}"{scale_attr}/>')
        for i in range(self.n_pool):
            if self.scanned:
                j = i % len(self.scanned)
                cols = [f"o{j}_vis"] if self.collision == "hull" else [f"o{j}_c{k}" for k in range(ncoll[j])]
                geoms = (f'<geom name="obj{i}_g" type="mesh" mesh="o{j}_vis" material="o{j}_mat" '
                         f'contype="0" conaffinity="0" group="2" mass="0"/>')   # visual saja, tanpa massa
                geoms += "".join(
                    f'<geom type="mesh" mesh="{c}" group="3" mass="{self.object_mass / len(cols):.6f}" '
                    f'friction="{fric_str}"/>' for c in cols)
                objs.append(f'<body name="obj{i}" pos="0 3 -1"><freejoint name="obj{i}_j"/>{geoms}</body>')
                continue
            s = self.rng.uniform(0.02, 0.035) * self.object_scale
            kind = self.primitive_kinds[i % len(self.primitive_kinds)]
            if kind == "box":
                size = " ".join(f"{v:.4f}" for v in s * self.rng.uniform(0.7, 1.3, 3))
            elif kind == "sphere":
                size = f"{s:.4f}"
            else:  # cylinder / capsule: radius, half-height
                size = f"{s:.4f} {s * self.rng.uniform(0.8, 1.5):.4f}"
            rgb = " ".join(f"{v:.2f}" for v in self.rng.uniform(0.2, 1.0, 3))
            objs.append(
                f'<body name="obj{i}" pos="0 3 -1">'
                f'<freejoint name="obj{i}_j"/>'
                f'<geom name="obj{i}_g" type="{kind}" size="{size}" rgba="{rgb} 1" '
                f'friction="{fric_str}" mass="{self.primitive_mass:g}"/>'
                f"</body>"
            )
        place_box_xml = ""
        if self.place_box_enabled:
            bx, by, bz = [float(v) for v in self.place_box_pos]
            hx, hy, wh = [float(v) for v in self.place_box_size]
            wt = max(0.004, float(self.place_box_wall_thickness))
            box_rgba = " ".join(f"{v:.3f}" for v in self.place_box_rgba)
            stand_rgba = "0.28 0.30 0.34 1"
            stand_h = max(0.01, (bz - wt) - (-0.30))
            stand_cz = -0.30 + 0.5 * stand_h
            wall_cz = bz + 0.5 * wh
            inner_hx = max(0.01, hx - wt)
            place_box_xml = (
                f'\n    <geom name="place_box_stand" type="box" pos="{bx:.4f} {by:.4f} {stand_cz:.4f}" '
                f'size="{hx * 0.85:.4f} {hy * 0.85:.4f} {0.5 * stand_h:.4f}" rgba="{stand_rgba}"/>'
                f'\n    <geom name="place_box_bottom" type="box" pos="{bx:.4f} {by:.4f} {bz - 0.5 * wt:.4f}" '
                f'size="{hx:.4f} {hy:.4f} {0.5 * wt:.4f}" rgba="{box_rgba}" friction="1.0 0.02 0.002"/>'
                f'\n    <geom name="place_box_wall_px" type="box" pos="{bx + hx - 0.5 * wt:.4f} {by:.4f} {wall_cz:.4f}" '
                f'size="{0.5 * wt:.4f} {hy:.4f} {0.5 * wh:.4f}" rgba="{box_rgba}" friction="0.8 0.01 0.001"/>'
                f'\n    <geom name="place_box_wall_nx" type="box" pos="{bx - hx + 0.5 * wt:.4f} {by:.4f} {wall_cz:.4f}" '
                f'size="{0.5 * wt:.4f} {hy:.4f} {0.5 * wh:.4f}" rgba="{box_rgba}" friction="0.8 0.01 0.001"/>'
                f'\n    <geom name="place_box_wall_py" type="box" pos="{bx:.4f} {by + hy - 0.5 * wt:.4f} {wall_cz:.4f}" '
                f'size="{inner_hx:.4f} {0.5 * wt:.4f} {0.5 * wh:.4f}" rgba="{box_rgba}" friction="0.8 0.01 0.001"/>'
                f'\n    <geom name="place_box_wall_ny" type="box" pos="{bx:.4f} {by - hy + 0.5 * wt:.4f} {wall_cz:.4f}" '
                f'size="{inner_hx:.4f} {0.5 * wt:.4f} {0.5 * wh:.4f}" rgba="{box_rgba}" friction="0.8 0.01 0.001"/>'
                f'\n    <site name="place_target" pos="{bx:.4f} {by:.4f} {bz + 0.03:.4f}" size="0.01" rgba="0.2 0.8 1 0.5" group="4"/>'
            )
        return f"""
<mujoco model="conveyor">
  <compiler angle="radian"/>
  <option timestep="{self.timestep:g}" gravity="{grav_str}" integrator="{self.integrator}" cone="{self.cone}" impratio="{self.impratio:g}"/>
  <visual><global offwidth="{self.offwidth}" offheight="{self.offheight}"/></visual>
  <asset>{''.join(assets)}</asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" pos="0 0 -0.3" size="3 3 0.1" rgba="0.85 0.85 0.85 1"/>
    <geom name="belt" type="box" pos="0 0 -0.02" size="{L/2} {W/2} 0.02" rgba="0.25 0.25 0.28 1"
          friction="1.0 0.01 0.001"/>
    <geom name="rail_l" type="box" pos="0 {W/2 + 0.01} 0.03" size="{L/2} 0.01 0.05" rgba="0.6 0.6 0.6 1"/>
    <geom name="rail_r" type="box" pos="0 {-W/2 - 0.01} 0.03" size="{L/2} 0.01 0.05" rgba="0.6 0.6 0.6 1"/>
    <geom name="pedestal" type="cylinder" pos="{self.arm_base_x} {self.arm_base_y} -0.15" size="0.07 0.15" rgba="0.3 0.3 0.35 1"/>{place_box_xml}
    {''.join(objs)}
  </worldbody>
</mujoco>"""

    # ---------------------------------------------------------- spawn/despawn
    def _deactivate(self, i):
        gs = self.obj_geoms[i]
        self.model.geom_contype[gs] = 0
        self.model.geom_conaffinity[gs] = 0
        self.model.geom_rgba[gs, 3] = 0.0           # tidak terlihat
        q, v = self.qadr[i], self.vadr[i]
        self.data.qpos[q:q + 7] = [0.0, 3.0 + 0.1 * i, -1.0, 1, 0, 0, 0]
        self.data.qvel[v:v + 6] = 0.0
        self.active[i] = False

    def _activate(self, i, pos):
        gs = self.obj_geoms[i]
        self.model.geom_contype[gs] = self.ct0[gs]
        self.model.geom_conaffinity[gs] = self.ca0[gs]
        self.model.geom_rgba[gs] = self.rgba0[gs]
        quat = self.rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        q, v = self.qadr[i], self.vadr[i]
        self.data.qpos[q:q + 7] = np.concatenate([pos, quat])
        self.data.qvel[v:v + 6] = 0.0
        self.active[i] = True
        self._next_spawn_uid += 1
        self.slot_spawn_id[i] = self._next_spawn_uid

    def is_in_place_box(self, x, y, z, margin=0.01):
        """Return True if world point `(x, y, z)` lies inside the open-top placement box."""
        if not self.place_box_enabled:
            return False
        bx, by, bz = self.place_box_pos
        hx, hy, wh = self.place_box_size
        return bool(
            abs(float(x) - bx) <= (hx + margin)
            and abs(float(y) - by) <= (hy + margin)
            and (bz - 0.03) <= float(z) <= (bz + wh + 0.15)
        )

    def get_place_box_pose(self):
        """Return geometry dictionary of the placement box in world coordinates."""
        bx, by, bz = [float(v) for v in self.place_box_pos]
        hx, hy, wh = [float(v) for v in self.place_box_size]
        wt = float(self.place_box_wall_thickness)
        return {
            "enabled": bool(self.place_box_enabled),
            "center": np.array([bx, by, bz], dtype=np.float64),
            "half_size": np.array([hx, hy, wh], dtype=np.float64),
            "inner_half_xy": np.array([max(0.01, hx - wt), max(0.01, hy - wt)], dtype=np.float64),
            "floor_z": bz,
            "top_z": bz + wh,
            "drop_pos": np.array([bx, by, bz + wh + 0.06], dtype=np.float64),
        }

    def _spawn_batch(self):
        free = np.flatnonzero(~self.active)
        if len(free) == 0 and self.place_box_enabled:
            # Recycle the oldest object already settled inside the placement box only when
            # at least 2 objects have accumulated in the box and the pool is completely full
            in_box_slots = [
                i for i in range(self.n_pool)
                if self.active[i] and self.is_in_place_box(*self.data.qpos[self.qadr[i]:self.qadr[i] + 3])
            ]
            if len(in_box_slots) >= 2:
                oldest = min(in_box_slots, key=lambda idx: int(self.slot_spawn_id[idx]))
                self._deactivate(oldest)
                free = np.array([oldest], dtype=np.intp)
        lo, hi = self.batch_size
        n = min(int(self.rng.integers(lo, hi + 1)), len(free))
        for k, i in enumerate(free[:n]):
            # posisi berdekatan + ditumpuk sedikit -> jatuh dan membentuk gerombolan
            pos = np.array([
                self.start_x + self.rng.uniform(-0.05, 0.05),
                self.rng.uniform(-0.12, 0.12),
                0.01 + self.obj_radius[i] + 0.09 * (k // 2),
            ])
            self._activate(i, pos)
            self.n_spawned += 1

    # -------------------------------------------------------------------- API
    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        for i in range(self.n_pool):
            self._deactivate(i)
        self.slot_spawn_id[:] = 0
        self._next_spawn_uid = 0
        self.n_spawned = self.n_despawned = 0
        self.next_spawn = 0.0
        for adr, q in zip(self.arm_qadr, self.arm_home):
            self.data.qpos[adr] = q
        self.set_arm_targets(self.arm_home)
        self.set_gripper(closed=False)
        mujoco.mj_forward(self.model, self.data)
        return self.get_positions()

    def set_arm_targets(self, q):
        """Target posisi 7 sendi lengan Panda (rad)."""
        self.data.ctrl[self.arm_act] = q

    def set_gripper(self, closed):
        """Buka (closed=False) atau tutup (closed=True) gripper sesuai rentang kontrol pada config."""
        self.data.ctrl[self.grip_act] = self.grip_close_ctrl if closed else self.grip_open_ctrl

    def set_gripper_ctrl(self, value):
        """Set nilai kontrol mentah aktuator gripper (mis. 0..255 pada Robotiq 2F-85)."""
        self.data.ctrl[self.grip_act] = float(value)

    def set_gripper_position(self, normalized_closed):
        """Set posisi gripper ternormalisasi [0.0 = buka penuh, 1.0 = tutup penuh]."""
        g = float(np.clip(normalized_closed, 0.0, 1.0))
        ctrl_val = self.grip_open_ctrl + g * (self.grip_close_ctrl - self.grip_open_ctrl)
        self.data.ctrl[self.grip_act] = float(ctrl_val)

    def get_arm_qpos(self):
        """Posisi 7 sendi lengan saat ini (rad) sebagai array float32 (7,)."""
        return np.asarray(self.data.qpos[self.arm_qadr], dtype=np.float32).copy()

    def get_arm_qvel(self):
        """Kecepatan 7 sendi lengan saat ini (rad/s) sebagai array float32 (7,)."""
        return np.asarray(self.data.qvel[self.arm_dadr], dtype=np.float32).copy()

    def get_gripper_position(self):
        """Posisi gripper ternormalisasi dalam [0.0 = buka penuh, 1.0 = tutup penuh]."""
        if self._grip_joint_mode == "robotiq":
            # Robotiq 2F-85 driver joint range [0.0 (open), 0.8 (closed)]
            val = float(np.mean([self.data.qpos[a] for a in self._grip_qadr])) / 0.8
            return float(np.clip(val, 0.0, 1.0))
        if self._grip_joint_mode == "panda":
            # Franka Hand finger slide range [0.0 (closed), 0.04 (open)]
            val = 1.0 - float(np.mean([self.data.qpos[a] for a in self._grip_qadr])) / 0.04
            return float(np.clip(val, 0.0, 1.0))
        span = self.grip_close_ctrl - self.grip_open_ctrl
        if abs(span) < 1e-6:
            return 0.0
        val = (float(self.data.ctrl[self.grip_act]) - self.grip_open_ctrl) / span
        return float(np.clip(val, 0.0, 1.0))

    def _site_pose_world(self, site_id):
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[site_id])
        return self.data.site_xpos[site_id].copy(), quat

    def get_ee_pose_base(self):
        """Pose site 'ee' dalam frame base lengan (link0): (pos (3,), quat wxyz (4,)) float32."""
        bp = self.data.xpos[self.base_body_id].copy()
        bq = self.data.xquat[self.base_body_id].copy()
        pw, qw = self._site_pose_world(self.ee_site)
        inv = np.zeros(4, dtype=np.float64)
        mujoco.mju_negQuat(inv, bq)
        pb = np.zeros(3, dtype=np.float64)
        qb = np.zeros(4, dtype=np.float64)
        mujoco.mju_rotVecQuat(pb, pw - bp, inv)
        mujoco.mju_mulQuat(qb, inv, qw)
        return pb.astype(np.float32), qb.astype(np.float32)

    def get_tcp_jacobian(self):
        """Jacobian 6x7 (posisi + rotasi world frame) pada site 'tcp' untuk 7 sendi lengan."""
        jp = np.zeros((3, self.model.nv), dtype=np.float64)
        jr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jp, jr, self.tcp_site)
        return np.vstack([jp[:, self.arm_dadr], jr[:, self.arm_dadr]])

    def get_observation(
        self,
        cameras=None,
        width=None,
        height=None,
        step_idx=0,
        dt_ctrl=0.0,
        dt_scale=1.0,
    ):
        """Bangun dictionary observasi mentah standar untuk seluruh VLA policy."""
        cam_list = list(self.camera_names if cameras is None else cameras)
        images = {}
        for cam in cam_list:
            # Pertahankan resolusi native per kamera jika didefinisikan di YAML (mis. 640x360 16:9 corner_cam)
            if cam in self.camera_resolutions:
                cam_w, cam_h = self.camera_resolutions[cam]
            else:
                cam_w, cam_h = width, height
            images[cam] = self.render(camera=cam, width=cam_w, height=cam_h, depth=False)
        ee_pos_b, ee_quat_b = self.get_ee_pose_base()
        tcp_pos_w, tcp_quat_w = self._site_pose_world(self.tcp_site)
        return {
            "images": images,
            "state": {
                "joint_pos": self.get_arm_qpos(),
                "joint_vel": self.get_arm_qvel(),
                "gripper_pos": self.get_gripper_position(),
                "gripper_ctrl": float(self.data.ctrl[self.grip_act]),
                "ee_pos": ee_pos_b,
                "ee_quat": ee_quat_b,
                "ee_pos_world": self.ee_pos().astype(np.float32),
                "tcp_pos_world": tcp_pos_w.astype(np.float32),
                "tcp_quat_world": tcp_quat_w.astype(np.float32),
                "base_pos": self.data.xpos[self.base_body_id].astype(np.float32).copy(),
                "base_quat": self.data.xquat[self.base_body_id].astype(np.float32).copy(),
                "jacobian": self.get_tcp_jacobian(),
            },
            "joint_limits": (self.arm_ctrl_lo.copy(), self.arm_ctrl_hi.copy()),
            "sim_time": float(self.data.time),
            "step_idx": int(step_idx),
            "dt_ctrl": float(dt_ctrl),
            "dt_scale": float(dt_scale),
        }

    def apply_action(self, action):
        """Terapkan 1 vektor aksi standar (8,) [q1..q7 (rad), gripper (0=open..1=closed)]."""
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        if act.shape[0] != 8:
            raise ValueError(
                f"ConveyorEnv.apply_action mengharapkan vektor aksi 8-D [q1..q7, gripper], "
                f"mendapat shape {act.shape}"
            )
        q_safe = np.clip(act[:7], self.arm_ctrl_lo, self.arm_ctrl_hi)
        self.set_arm_targets(q_safe)
        self.set_gripper_position(float(act[7]))

    def ee_pos(self):
        """Posisi ujung gripper (end-effector) di koordinat dunia."""
        return self.data.site_xpos[self.ee_site].copy()

    def get_positions(self):
        idx = np.flatnonzero(self.active)
        return np.array([self.data.qpos[self.qadr[i]:self.qadr[i] + 3] for i in idx]).reshape(-1, 3)

    def _ensure_renderer(self, width, height):
        if self._renderer is None or self._renderer_size != (width, height):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._renderer_size = (width, height)

    def _resolve_cam_size(self, camera, width, height):
        default_w, default_h = self.camera_resolutions.get(
            str(camera), (self.cam_width, self.cam_height)
        )
        return (
            default_w if width is None else int(width),
            default_h if height is None else int(height),
        )

    def get_camera_intrinsics(self, camera=None, width=None, height=None):
        """Hitung parameter intrinsik pinhole kamera (fx, fy, cx, cy, fovy) untuk proyeksi RGB-D."""
        camera = self.wrist_cam_name if camera is None else camera
        width, height = self._resolve_cam_size(camera, width, height)
        cam_id = (
            int(camera)
            if isinstance(camera, (int, np.integer))
            else mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        )
        if cam_id < 0 or cam_id >= self.model.ncam:
            raise ValueError(f"Kamera tidak ditemukan: {camera!r}")
        fovy = float(self.model.cam_fovy[cam_id])
        fy = 0.5 * height / np.tan(0.5 * np.deg2rad(fovy))
        return {
            "fx": float(fy),
            "fy": float(fy),
            "cx": float(width / 2.0),
            "cy": float(height / 2.0),
            "fovy": fovy,
        }

    def render(self, camera=None, width=None, height=None, depth=None):
        """Render gambar dari kamera (default: wrist_cam).

        - depth=False (atau env.depth=False): kembalikan RGB (H, W, 3) uint8.
        - depth=True (atau env.depth=True): kembalikan tuple (rgb, depth) dengan
          rgb (H, W, 3) uint8 dan depth (H, W) float32 (jarak dalam meter).
        """
        camera = self.wrist_cam_name if camera is None else camera
        width, height = self._resolve_cam_size(camera, width, height)
        use_depth = self.depth if depth is None else bool(depth)
        self._ensure_renderer(width, height)
        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(self.data, camera=camera, scene_option=self._render_opt)
        rgb = self._renderer.render()
        if not use_depth:
            return rgb
        try:
            self._renderer.enable_depth_rendering()
            depth_img = self._renderer.render()
        finally:
            self._renderer.disable_depth_rendering()
        return rgb, depth_img

    def render_depth(self, camera=None, width=None, height=None):
        """Render depth map (H, W) float32 (jarak dalam meter) dari kamera."""
        camera = self.wrist_cam_name if camera is None else camera
        width, height = self._resolve_cam_size(camera, width, height)
        self._ensure_renderer(width, height)
        self._renderer.update_scene(self.data, camera=camera, scene_option=self._render_opt)
        try:
            self._renderer.enable_depth_rendering()
            return self._renderer.render()
        finally:
            self._renderer.disable_depth_rendering()

    def render_rgbd(self, camera=None, width=None, height=None):
        """Render pasangan RGB-D: (rgb, depth) dengan rgb (H, W, 3) uint8 dan depth (H, W) float32 (meter)."""
        return self.render(camera=camera, width=width, height=height, depth=True)

    def get_wrist_image(self, width=None, height=None, depth=None):
        """Ambil frame dari wrist_cam: RGB (H, W, 3) uint8, atau (rgb, depth) jika depth aktif."""
        return self.render(camera=self.wrist_cam_name, width=width, height=height, depth=depth)

    def get_wrist_depth(self, width=None, height=None):
        """Ambil depth map (H, W) float32 (jarak dalam meter) dari kamera wrist_cam."""
        return self.render_depth(camera=self.wrist_cam_name, width=width, height=height)

    def get_wrist_rgbd(self, width=None, height=None):
        """Ambil pasangan RGB-D (rgb, depth) dari kamera wrist_cam."""
        return self.render_rgbd(camera=self.wrist_cam_name, width=width, height=height)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._renderer_size = None

    def step(self):
        d = self.data
        if d.time >= self.next_spawn:
            self._spawn_batch()
            self.next_spawn += self.spawn_interval

        y_despawn_lim = self.belt_width
        if self.place_box_enabled:
            y_despawn_lim = max(
                y_despawn_lim,
                abs(float(self.place_box_pos[1])) + float(self.place_box_size[1]) + 0.12,
            )

        for i in range(self.n_pool):
            q, v = self.qadr[i], self.vadr[i]
            if not self.active[i]:
                # tahan objek yang sedang "disimpan" agar tidak jatuh terus
                d.qpos[q:q + 3] = [0.0, 3.0 + 0.1 * i, -1.0]
                d.qvel[v:v + 6] = 0.0
                continue
            x, y, z = d.qpos[q:q + 3]
            if self.is_in_place_box(x, y, z):
                # Objek yang sudah ditempatkan di kotak tidak didorong sabuk dan tidak didespawn
                continue
            if x > self.end_x or z < -0.2 or abs(y) > y_despawn_lim:   # sampai ujung / jatuh
                self._deactivate(i)
                self.n_despawned += 1
                continue
            # Terapkan kecepatan sabuk hanya saat objek berada di area sabuk konveyor
            if abs(y) <= self.belt_width / 2 + 0.03 and z <= 0.18:
                d.qvel[v] += self.belt_gain * (self.belt_speed - d.qvel[v])  # efek sabuk

        mujoco.mj_step(self.model, d)
        return {
            "time": d.time,
            "n_active": int(self.active.sum()),
            "n_spawned": self.n_spawned,
            "n_despawned": self.n_despawned,
            "positions": self.get_positions(),
            "ee_pos": self.ee_pos(),
        }


def demo_targets(t, home_qpos=None):
    """Gerakan contoh: lengan menyapu sepanjang sabuk, gripper buka-tutup tiap 2 detik."""
    q = np.array(ARM_HOME if home_qpos is None else home_qpos, dtype=float)
    q[0] += 0.5 * np.sin(2 * np.pi * t / 8.0)    # joint1 (yaw) -> ujung gripper bergeser di sumbu X
    q[1] += 0.12 * np.sin(2 * np.pi * t / 4.0)   # sedikit maju-mundur / naik-turun
    q[3] -= 0.15 * np.sin(2 * np.pi * t / 4.0)
    return q, int(t // 2) % 2 == 1


class WristCamPublisher:
    """Publisher ZeroMQ (PUB) untuk streaming frame wrist_cam (RGB atau RGB-D) sebagai single-part message."""

    def __init__(self, addr="tcp://*:5555", topic="wrist_cam", fps=30.0, width=320, height=240, depth=False):
        import zmq

        self.topic_prefix = f"{topic} ".encode("utf-8")
        self.period = 1.0 / fps if fps > 0 else 0.0
        self.width = width
        self.height = height
        self.depth = bool(depth)
        self.frame_id = 0
        self._last_pub = 0.0

        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.PUB)
        self.sock.bind(addr)

    def publish_frame(self, img, sim_time, depth=None, intrinsics=None):
        """Kirim frame RGB (H, W, 3) uint8 atau RGB-D (+ depth (H, W) float32 meter).

        Format wire:
          - RGB   : [topic ' '][4B len][json][rgb_bytes]
          - RGB-D : [topic ' '][4B len][json][rgb_bytes][depth_bytes]
        """
        if depth is None and isinstance(img, tuple) and len(img) == 2:
            img, depth = img
        rgb_arr = np.ascontiguousarray(img, dtype=np.uint8)
        h, w = rgb_arr.shape[:2]
        rgb_bytes = rgb_arr.tobytes()
        meta_dict = {
            "width": int(w),
            "height": int(h),
            "channels": 3,
            "dtype": "uint8",
            "has_depth": depth is not None,
            "sim_time": float(sim_time),
            "frame": self.frame_id,
        }
        depth_bytes = b""
        if depth is not None:
            depth_arr = np.asarray(depth, dtype=np.float32)
            if depth_arr.ndim == 3 and depth_arr.shape[2] == 1:
                depth_arr = depth_arr[:, :, 0]
            depth_arr = np.ascontiguousarray(depth_arr)
            if depth_arr.shape != (h, w):
                raise ValueError(
                    f"Ukuran depth {depth_arr.shape} tidak cocok dengan RGB {(h, w)}"
                )
            depth_bytes = depth_arr.tobytes()
            meta_dict.update({
                "format": "rgbd",
                "rgb_bytes": len(rgb_bytes),
                "depth_dtype": "float32",
                "depth_channels": 1,
                "depth_unit": "meters",
                "depth_bytes": len(depth_bytes),
            })
            if intrinsics is not None:
                meta_dict["intrinsics"] = intrinsics

        meta = json.dumps(meta_dict).encode("utf-8")
        payload = self.topic_prefix + struct.pack("!I", len(meta)) + meta + rgb_bytes + depth_bytes
        self.sock.send(payload)
        self.frame_id += 1

    def maybe_publish(self, env):
        """Render dan kirim frame jika interval target FPS sudah tercapai."""
        now = time.monotonic()
        if self.period > 0.0 and (now - self._last_pub) < self.period:
            return False
        self._last_pub = now
        if self.depth:
            rgb, depth_img = env.get_wrist_rgbd(width=self.width, height=self.height)
            intrinsics = env.get_camera_intrinsics(env.wrist_cam_name, width=self.width, height=self.height)
            self.publish_frame(rgb, env.data.time, depth=depth_img, intrinsics=intrinsics)
        else:
            img = env.get_wrist_image(width=self.width, height=self.height, depth=False)
            self.publish_frame(img, env.data.time)
        return True

    def close(self):
        self.sock.close(linger=0)


def compute_substeps(control_hz: float, timestep: float) -> int:
    """Hitung jumlah mj_step per aksi policy dari frekuensi kontrol dan timestep MuJoCo."""
    if control_hz <= 0:
        raise ValueError(f"control_hz harus > 0, didapat {control_hz}")
    if timestep <= 0:
        raise ValueError(f"timestep MuJoCo harus > 0, didapat {timestep}")
    return max(1, int(round(1.0 / (float(control_hz) * float(timestep)))))


def _save_debug_frames(frames: dict, output_dir: Path, policy_type: str) -> list[Path]:
    """Simpan frame RGB uint8 yang masuk ke model untuk sanity check orientasi."""
    saved: list[Path] = []
    if not frames:
        return saved
    try:
        from PIL import Image
    except ImportError:
        print("[sim][debug] Pillow tidak terpasang; lewati save_first_frames.")
        return saved

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, img in frames.items():
        safe_name = str(name).replace("/", "_").replace(" ", "_")
        out_path = output_dir / f"{policy_type}_{safe_name}_step0.png"
        Image.fromarray(np.asarray(img, dtype=np.uint8)).save(out_path)
        saved.append(out_path)
    return saved


def save_camera_snapshots(
    env: ConveyorEnv,
    cameras: list[str] | None = None,
    output_dir: str | Path = "debug_frames",
    width: int | None = None,
    height: int | None = None,
    prefix: str = "",
) -> list[Path]:
    """Render dan simpan snapshot PNG dari setiap kamera yang digunakan untuk inspeksi."""
    cam_list = list(env.camera_names if cameras is None else cameras)
    if not cam_list:
        return []
    try:
        from PIL import Image
    except ImportError:
        print("[sim] Pillow tidak terpasang; lewati penyimpanan snapshot kamera.")
        return []

    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = Path.cwd() / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    summary_parts: list[str] = []
    for cam in cam_list:
        if cam in env.camera_resolutions:
            cam_w, cam_h = env.camera_resolutions[cam]
        else:
            cam_w, cam_h = width, height
        rgb = env.render(camera=cam, width=cam_w, height=cam_h, depth=False)
        safe_name = str(cam).replace("/", "_").replace(" ", "_")
        out_path = out_dir / f"{prefix}{safe_name}.png"
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(out_path)
        saved.append(out_path)
        h, w = rgb.shape[:2]
        summary_parts.append(f"{out_path} ({w}x{h})")

    print("[sim] Saved camera snapshots: " + ", ".join(summary_parts))
    return saved


def _log_step_stats(step_idx: int, obs: dict, action: np.ndarray) -> None:
    """Cetak shape & nilai ringkas state dan action untuk sanity check."""
    state = obs.get("state", {})
    q = np.asarray(state.get("joint_pos", []), dtype=np.float32)
    grip = float(state.get("gripper_pos", 0.0))
    ee = np.asarray(state.get("ee_pos", []), dtype=np.float32)
    act = np.asarray(action, dtype=np.float32)
    print(
        f"[debug][step {step_idx:03d} | t={obs.get('sim_time', 0.0):.3f}s] "
        f"state.joint_pos{tuple(q.shape)}={np.round(q, 3).tolist()} "
        f"grip={grip:.3f} ee={np.round(ee, 3).tolist()} | "
        f"action{tuple(act.shape)} min={float(act.min()):+.3f} max={float(act.max()):+.3f} "
        f"q={np.round(act[:7], 3).tolist()} grip_cmd={float(act[7]):.3f}"
    )


def apply_cli_overrides(runtime_cfg: dict, args) -> dict:
    """Terapkan override CLI opsional (--policy, --backend, --prompt, --control-hz, dll)."""
    cfg = copy.deepcopy(runtime_cfg)
    sim_section = cfg.setdefault("sim", {})
    policy_section = cfg.setdefault("policy", {})

    if getattr(args, "policy", None) is not None:
        policy_section["type"] = str(args.policy)
    if getattr(args, "backend", None) is not None:
        p_type = str(policy_section.get("type", "pi05")).strip().lower()
        canonical = "dynamic_vla" if p_type in ("dynamic_vla", "dynamicvla") else (
            "pi05" if p_type in ("pi05", "pi0.5") else p_type
        )
        policy_section.setdefault(canonical, {})["backend"] = str(args.backend)
    if getattr(args, "prompt", None) is not None:
        sim_section["prompt"] = str(args.prompt)
    if getattr(args, "control_hz", None) is not None:
        sim_section["control_hz"] = float(args.control_hz)
    if getattr(args, "max_steps", None) is not None:
        sim_section["max_steps"] = int(args.max_steps)
    if getattr(args, "no_realtime", False):
        sim_section["realtime"] = False

    return cfg


def run_policy_loop(
    env: ConveyorEnv,
    policy,
    runtime_cfg: dict,
    viewer=None,
    publisher=None,
    cfg_dir: Path | None = None,
) -> dict:
    """Jalankan loop simulasi terpadu menggunakan interface seragam policy.reset() / policy.act()."""
    sim_section = runtime_cfg.get("sim") or {}
    policy_section = runtime_cfg.get("policy") or {}
    debug_cfg = sim_section.get("debug") or {}

    policy_type = str(policy_section.get("type", type(policy).__name__))
    control_hz = float(sim_section.get("control_hz", 15.0))
    max_steps = int(sim_section.get("max_steps", 500))
    prompt = str(sim_section.get("prompt", ""))
    img_w = int(sim_section.get("image_width", env.cam_width))
    img_h = int(sim_section.get("image_height", env.cam_height))
    realtime = bool(sim_section.get("realtime", True))

    save_first_frames = bool(debug_cfg.get("save_first_frames", False))
    debug_out_dir = Path(debug_cfg.get("output_dir", "debug_frames"))
    if not debug_out_dir.is_absolute():
        debug_out_dir = Path.cwd() / debug_out_dir
    log_action_stats = bool(debug_cfg.get("log_action_stats", False))
    log_steps = int(debug_cfg.get("log_steps", 5))

    dt = float(env.model.opt.timestep)
    substeps = compute_substeps(control_hz, dt)
    dt_ctrl = substeps * dt
    effective_hz = 1.0 / dt_ctrl

    cameras = policy.required_cameras() or list(env.camera_names)
    print(
        f"[sim] policy={policy_type} | control_hz={control_hz:g} Hz | mj_dt={dt:g}s | "
        f"substeps={substeps} (effective {effective_hz:.2f} Hz) | max_steps={max_steps} | "
        f"cameras={cameras} | prompt={prompt!r}"
    )

    policy.reset()
    saved_first = False
    dt_scale = 1.0
    steps_executed = 0

    for step_idx in range(max_steps):
        if viewer is not None and not viewer.is_running():
            break

        t0 = time.perf_counter()
        obs = env.get_observation(
            cameras=cameras,
            width=img_w,
            height=img_h,
            step_idx=step_idx,
            dt_ctrl=dt_ctrl,
            dt_scale=dt_scale,
        )
        action = policy.act(obs, prompt)

        if save_first_frames and not saved_first:
            frames = policy.get_last_model_images() or obs["images"]
            saved_paths = _save_debug_frames(frames, debug_out_dir, policy_type)
            if saved_paths:
                print(
                    "[sim][debug] Saved first model-input frames: "
                    + ", ".join(str(p) for p in saved_paths)
                )
            saved_first = True

        if log_action_stats and step_idx < log_steps:
            _log_step_stats(step_idx, obs, action)

        if viewer is None:
            env.apply_action(action)
            for _ in range(substeps):
                env.step()
        else:
            with viewer.lock():
                env.apply_action(action)
                for _ in range(substeps):
                    env.step()
            viewer.sync()

        if publisher is not None:
            publisher.maybe_publish(env)

        elapsed = time.perf_counter() - t0
        dt_scale = max(1.0, elapsed / dt_ctrl)
        if realtime and elapsed < dt_ctrl:
            time.sleep(dt_ctrl - elapsed)

        steps_executed += 1

    return {
        "steps": steps_executed,
        "sim_time": float(env.data.time),
        "substeps": substeps,
        "effective_hz": effective_hz,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", "-c", default=None,
                    help=(
                        f"path ke file konfigurasi YAML (.yaml/.yml) untuk simulasi & VLA policy "
                        f"(default env: configs/{DEFAULT_CONFIG_PATH.name})"
                    ))
    ap.add_argument("--policy", default=None,
                    help="override policy.type dari YAML (mis. 'pi05' atau 'dynamic_vla')")
    ap.add_argument("--backend", default=None,
                    help="override backend policy aktif (mis. 'openpi_client', 'lerobot', 'zmq', 'local')")
    ap.add_argument("--prompt", default=None,
                    help="override instruksi bahasa (sim.prompt) untuk VLA policy")
    ap.add_argument("--control-hz", "--control_hz", dest="control_hz", type=float, default=None,
                    help="override frekuensi kontrol policy dalam Hz (sim.control_hz)")
    ap.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=None,
                    help="override jumlah maksimum control step (sim.max_steps)")
    ap.add_argument("--no-realtime", "--no_realtime", dest="no_realtime", action="store_true",
                    help="jalankan loop policy secepat mungkin tanpa sleep wall-clock")
    ap.add_argument("--headless", action="store_true", help="tanpa viewer, cetak statistik")
    ap.add_argument("--demo", action="store_true", help="gerakkan lengan secara otomatis")
    ap.add_argument("--duration", type=float, default=None, help="detik simulasi (headless)")
    ap.add_argument("--speed", type=float, default=None, help="kecepatan sabuk (m/s)")
    ap.add_argument("--interval", type=float, default=None, help="detik antar batch spawn")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--scanned", "--scanned-root", "--scanned_root", dest="scanned", default=None,
                    help="path ke clone mujoco_scanned_objects")
    ap.add_argument("--object", "--objects", dest="objects", nargs="+", default=None,
                    help="pilih objek untuk di-spawn: primitif (box, sphere, cylinder, capsule) atau nama/substring model scan")
    ap.add_argument("--names", default=None, help="alias lama untuk --object (dipisah koma)")
    ap.add_argument("--list-objects", "--list_objects", dest="list_objects", action="store_true",
                    help="cetak daftar objek primitif dan model scan yang tersedia lalu keluar")
    ap.add_argument("--batch-size", "--batch_size", dest="batch_size", default=None,
                    help="jumlah objek per batch: 'N' atau 'MIN,MAX'")
    ap.add_argument("--object-scale", "--object_scale", dest="object_scale", type=float, default=None,
                    help="faktor skala ukuran objek")
    ap.add_argument("--collision", choices=["hull", "submeshes"], default=None)
    ap.add_argument("--max-extent", type=float, default=None, help="ukuran maks objek scan (m)")
    ap.add_argument("--wrist-cam", action=argparse.BooleanOptionalAction, default=None,
                    help="mulai viewer dari sudut pandang wrist_cam")
    ap.add_argument("--depth", action=argparse.BooleanOptionalAction, default=None,
                    help="aktifkan/nonaktifkan data depth / RGB-D pada kamera")
    ap.add_argument("--stream", action=argparse.BooleanOptionalAction, default=None,
                    help="stream wrist_cam lewat ZeroMQ PUB")
    ap.add_argument("--stream-addr", default=None, help="endpoint bind ZMQ PUB")
    ap.add_argument("--stream-topic", default=None, help="nama topik ZMQ PUB")
    ap.add_argument("--stream-fps", type=float, default=None, help="target FPS streaming")
    ap.add_argument("--stream-size", default=None, help="resolusi streaming WxH")
    ap.add_argument("--save-cams", action=argparse.BooleanOptionalAction, default=True,
                    help="simpan gambar PNG dari setiap kamera yang digunakan saat start (default: aktif)")
    ap.add_argument("--save-cams-dir", default=None,
                    help="direktori output gambar inspeksi kamera (default: sim.debug.output_dir / debug_frames)")
    args = ap.parse_args()

    # Tentukan apakah file konfigurasi / argumen mengaktifkan mode VLA policy
    config_source = args.config
    if config_source is None and args.policy is not None:
        config_source = str(DEFAULT_POLICY_CONFIG_PATH)

    runtime_cfg = None
    runtime_cfg_dir = None
    if config_source is not None:
        raw_cfg, runtime_cfg_dir = load_runtime_config(config_source)
        if "policy" in raw_cfg or args.policy is not None:
            runtime_cfg = apply_cli_overrides(raw_cfg, args)

    cfg, cfg_dir = load_config(config_source)
    sim_cfg = cfg["simulation"]
    obj_cfg = cfg["objects"]
    stream_cfg = cfg["stream"]
    viewer_cfg = cfg["viewer"]

    if args.list_objects:
        default_scanned = resolve_path(obj_cfg["default_scanned_root"], cfg_dir) or DEFAULT_SCANNED_ROOT
        scan_root = resolve_path(args.scanned or obj_cfg.get("scanned_root") or default_scanned, cfg_dir)
        print("Primitives:", ", ".join(PRIMITIVE_KINDS))
        scanned = list_scanned_objects(scan_root)
        print(f"Scanned ({scan_root}):")
        for name in scanned:
            print(f"  - {name}")
        return

    duration = float(sim_cfg["duration"] if args.duration is None else args.duration)
    use_stream = bool(stream_cfg["enabled"] if args.stream is None else args.stream)
    stream_addr = str(stream_cfg["addr"] if args.stream_addr is None else args.stream_addr)
    stream_topic = str(stream_cfg["topic"] if args.stream_topic is None else args.stream_topic)
    stream_fps = float(stream_cfg["fps"] if args.stream_fps is None else args.stream_fps)
    if args.stream_size is not None:
        w_str, h_str = args.stream_size.lower().split("x", 1)
        stream_w, stream_h = int(w_str), int(h_str)
    else:
        stream_w, stream_h = int(stream_cfg["width"]), int(stream_cfg["height"])
    use_wrist_cam = bool(viewer_cfg["wrist_cam"] if args.wrist_cam is None else args.wrist_cam)

    env = ConveyorEnv(
        belt_speed=args.speed,
        spawn_interval=args.interval,
        seed=args.seed,
        batch_size=args.batch_size,
        scanned_root=args.scanned,
        scanned_names=args.names,
        objects=args.objects,
        collision=args.collision,
        max_extent=args.max_extent,
        object_scale=args.object_scale,
        depth=args.depth,
        config=config_source,
    )
    env.reset()

    publisher = (
        WristCamPublisher(
            addr=stream_addr,
            topic=stream_topic,
            fps=stream_fps,
            width=stream_w,
            height=stream_h,
            depth=env.depth,
        )
        if use_stream
        else None
    )

    policy = None
    if runtime_cfg is not None and not args.demo:
        from policies.factory import create_policy

        policy = create_policy(runtime_cfg)

    def control():
        if args.demo:
            q, closed = demo_targets(env.data.time, env.arm_home)
            env.set_arm_targets(q)
            env.set_gripper(closed)

    try:
        if args.save_cams:
            sim_section = (runtime_cfg or cfg).get("sim") or {}
            debug_section = sim_section.get("debug") or {}
            cams_out_dir = args.save_cams_dir or debug_section.get("output_dir", "debug_frames")
            snap_w = int(sim_section.get("image_width", env.cam_width))
            snap_h = int(sim_section.get("image_height", env.cam_height))
            used_cameras = (
                policy.required_cameras()
                if policy is not None and policy.required_cameras()
                else list(env.camera_names)
            )
            save_camera_snapshots(
                env,
                cameras=used_cameras,
                output_dir=cams_out_dir,
                width=snap_w,
                height=snap_h,
            )

        if policy is not None:
            if args.headless:
                summary = run_policy_loop(
                    env,
                    policy,
                    runtime_cfg,
                    viewer=None,
                    publisher=publisher,
                    cfg_dir=runtime_cfg_dir,
                )
                print(
                    f"[sim] selesai: steps={summary['steps']} "
                    f"sim_time={summary['sim_time']:.2f}s substeps={summary['substeps']}"
                )
                return

            import mujoco.viewer
            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                if use_wrist_cam:
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    viewer.cam.fixedcamid = env.wrist_cam_id
                else:
                    viewer.cam.lookat[:] = viewer_cfg["lookat"]
                    viewer.cam.distance = float(viewer_cfg["distance"])
                    viewer.cam.azimuth = float(viewer_cfg["azimuth"])
                    viewer.cam.elevation = float(viewer_cfg["elevation"])
                run_policy_loop(
                    env,
                    policy,
                    runtime_cfg,
                    viewer=viewer,
                    publisher=publisher,
                    cfg_dir=runtime_cfg_dir,
                )
            return

        if args.headless:
            next_print = 0.0
            while env.data.time < duration:
                control()
                info = env.step()
                if publisher is not None:
                    publisher.maybe_publish(env)
                if info["time"] >= next_print:
                    ee = info["ee_pos"]
                    depth_str = ""
                    if env.depth:
                        depth_img = env.get_wrist_depth(width=stream_w, height=stream_h)
                        depth_str = f"  depth=[{depth_img.min():.2f}, {depth_img.max():.2f}]m"
                    print(f"t={info['time']:5.1f}s  aktif={info['n_active']:2d}  "
                          f"spawn={info['n_spawned']:3d}  despawn={info['n_despawned']:3d}  "
                          f"ee=({ee[0]:+.2f}, {ee[1]:+.2f}, {ee[2]:+.2f}){depth_str}")
                    next_print += 2.0
            return

        import mujoco.viewer
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            if use_wrist_cam:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = env.wrist_cam_id
            else:
                viewer.cam.lookat[:] = viewer_cfg["lookat"]
                viewer.cam.distance = float(viewer_cfg["distance"])
                viewer.cam.azimuth = float(viewer_cfg["azimuth"])
                viewer.cam.elevation = float(viewer_cfg["elevation"])
            while viewer.is_running():
                t0 = time.time()
                control()
                env.step()
                if publisher is not None:
                    publisher.maybe_publish(env)
                viewer.sync()
                dt = env.model.opt.timestep - (time.time() - t0)
                if dt > 0:
                    time.sleep(dt)
    finally:
        if policy is not None:
            policy.close()
        if publisher is not None:
            publisher.close()
        env.close()


if __name__ == "__main__":
    main()
