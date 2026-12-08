#!/usr/bin/env python3
"""Perekam dataset polarimetrik berpasangan (matte, metal, glass) berformat LeRobot v3 + sidecar lossless.

Menjalankan Tahap T7 (pilot: 10 seed/mesh) dan Tahap T9 (produksi: 100 seed/mesh):
  - Memilih grasp 5/5 terverifikasi fisika sekali per seed pose (`expert.py`).
  - Memutar ulang trajektori & fisika identik 3 kali (`matte`, `metal`, `glass`).
  - Memastikan setiap episode berhasil mengangkat objek >= 10 cm dan menahannya 1 detik.
  - Menyimpan sidecar lossless (`data/pol_sidecar/ep_XXXXXX.npz`: S0, DoLP, AoLP, 4 sudut mentah,
    `depth_clean`, serta `depth_sensor`).
  - Menyimpan dataset LeRobot v3 (`data/lerobot_pol/`) TANPA `depth_clean` dan TANPA kebocoran
    material pada teks tugas (`task = "pick up the object"`).
  - Menyimpan metadata (`data/labels/episodes.jsonl`), split berbasis pose seed
    (`data/labels/splits.json`), laporan statistik expert (`reports/expert_stats.md`), dan
    opsional upload langsung ke Google Drive (`--drive-dest ...`).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import shutil
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from data_collection.drive_uploader import (
    add_drive_upload_args,
    extract_drive_cli_overrides,
    resolve_drive_upload_config,
    upload_to_drive,
    validate_drive_ready,
)
from data_collection.hf_uploader import (
    add_hf_upload_args,
    ensure_hf_dataset_card,
    extract_hf_cli_overrides,
    resolve_hf_upload_config,
    upload_to_hf,
    validate_hf_ready,
)
from depth_corruption import depth_to_policy_rgb
from expert import ExpertConfig, load_validated_mesh, plan_verified_grasp
from pol_env import PolSimEnv

PROJECT_ROOT = Path(__file__).resolve().parent


def _import_lerobot_dataset_cls():
    for mod_name in ("lerobot.datasets", "lerobot.datasets.lerobot_dataset"):
        try:
            mod = __import__(mod_name, fromlist=["LeRobotDataset"])
            if hasattr(mod, "LeRobotDataset"):
                return getattr(mod, "LeRobotDataset")
        except ImportError:
            continue
    raise ImportError(
        "LeRobotDataset tidak ditemukan. Jalankan di environment GPU Python 3.12 hasil "
        "`scripts/setup_remote_gpu.sh` (atau gunakan --sidecar-only untuk uji tanpa LeRobot)."
    )


def build_lerobot_features(height: int, width: int) -> dict[str, dict[str, Any]]:
    """Skema fitur LeRobot v3 sesuai rencana (`depth_clean` TIDAK PERNAH dimasukkan di sini)."""
    img_shape = (int(height), int(width), 3)
    return {
        "observation.images.wrist_rgb": {"dtype": "video", "shape": img_shape, "names": ["height", "width", "channels"]},
        "observation.images.wrist_depth": {"dtype": "video", "shape": img_shape, "names": ["height", "width", "channels"]},
        "observation.images.polar_rgb": {"dtype": "video", "shape": img_shape, "names": ["height", "width", "channels"]},
        "observation.images.polar_pol": {"dtype": "video", "shape": img_shape, "names": ["height", "width", "channels"]},
        "observation.images.polar_depth": {"dtype": "video", "shape": img_shape, "names": ["height", "width", "channels"]},
        "observation.images.global_rgb": {"dtype": "video", "shape": img_shape, "names": ["height", "width", "channels"]},
        "observation.images.global_depth": {"dtype": "video", "shape": img_shape, "names": ["height", "width", "channels"]},
        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "gripper"],
        },
        "observation.ee_pose": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["x", "y", "z", "qw", "qx", "qy", "qz"],
        },
        "action": {
            "dtype": "float32",
            "shape": (8,),
            "names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "gripper"],
        },
    }


def _build_rgb_encoder_config(
    vcodec: str | None,
    pix_fmt: str | None,
    crf: int | None,
) -> Any:
    if not vcodec:
        return None
    try:
        from lerobot.configs.video import RGBEncoderConfig

        norm_vcodec = "h264" if str(vcodec) == "libx264" else ("hevc" if str(vcodec) == "libx265" else str(vcodec))
        enc = RGBEncoderConfig(
            vcodec=norm_vcodec,
            pix_fmt=str(pix_fmt or "yuv444p"),
            g=2,
            crf=int(crf) if crf is not None else 6,
        )
        print(f"[record] Using LeRobot RGBEncoderConfig(vcodec={norm_vcodec}, pix_fmt={pix_fmt}, crf={crf}, g=2)")
        return enc
    except Exception as exc:
        print(f"[record] Warning: gagal membangun RGBEncoderConfig ({exc}); memakai encoder bawaan.")
        return None


def create_lerobot_dataset(
    out_dir: Path,
    *,
    fps: int,
    height: int,
    width: int,
    repo_id: str = "local/polarimetric_grasp",
    vcodec: str | None = "h264",
    pix_fmt: str | None = "yuv444p",
    crf: int | None = 6,
) -> Any:
    """Panggil `LeRobotDataset.create(...)` dengan inspeksi signature dinamis & RGBEncoderConfig (hasil T8)."""
    cls = _import_lerobot_dataset_cls()
    sig = inspect.signature(cls.create)
    features = build_lerobot_features(height, width)

    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "fps": int(fps),
        "features": features,
    }
    if "root" in sig.parameters:
        kwargs["root"] = out_dir
    if "robot_type" in sig.parameters:
        kwargs["robot_type"] = "franka_panda_robotiq_2f85"
    if "use_videos" in sig.parameters:
        kwargs["use_videos"] = True
    if "rgb_encoder" in sig.parameters and vcodec:
        enc = _build_rgb_encoder_config(vcodec, pix_fmt, crf)
        if enc is not None:
            kwargs["rgb_encoder"] = enc
    elif vcodec and "vcodec" in sig.parameters:
        kwargs["vcodec"] = vcodec
    return cls.create(**kwargs)


def resume_lerobot_dataset(
    out_dir: Path,
    *,
    repo_id: str = "local/polarimetric_grasp",
    vcodec: str | None = "h264",
    pix_fmt: str | None = "yuv444p",
    crf: int | None = 6,
) -> Any:
    """Lanjutkan perekaman pada direktori LeRobotDataset v3 yang sudah ada."""
    cls = _import_lerobot_dataset_cls()
    if not hasattr(cls, "resume"):
        raise RuntimeError("Versi LeRobot terpasang tidak menyediakan LeRobotDataset.resume().")
    sig = inspect.signature(cls.resume)
    kwargs: dict[str, Any] = {"repo_id": repo_id, "root": out_dir}
    if "rgb_encoder" in sig.parameters and vcodec:
        enc = _build_rgb_encoder_config(vcodec, pix_fmt, crf)
        if enc is not None:
            kwargs["rgb_encoder"] = enc
    return cls.resume(**kwargs)


def add_frame_compat(dataset: Any, frame: dict[str, Any], task_text: str) -> None:
    """Panggil `dataset.add_frame(...)` sesuai signature versi LeRobot yang terpasang."""
    sig = inspect.signature(dataset.add_frame)
    if "task" in sig.parameters:
        dataset.add_frame(frame, task=task_text)
    else:
        frame_with_task = dict(frame)
        frame_with_task["task"] = task_text
        dataset.add_frame(frame_with_task)


def make_seed_splits(
    accepted_seeds_by_mesh: dict[str, list[int]],
    *,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    rng_seed: int = 42,
) -> dict[str, Any]:
    """Bagi train/val/test berdasarkan POSE SEED agar 3 material berpasangan tidak pernah bocor."""
    rng = np.random.default_rng(rng_seed)
    splits: dict[str, dict[str, list[int]]] = {"train": {}, "val": {}, "test": {}}
    all_train, all_val, all_test = [], [], []
    for mesh_name, seeds in accepted_seeds_by_mesh.items():
        arr = np.array(sorted(set(int(s) for s in seeds)), dtype=int)
        perm = rng.permutation(arr)
        n = len(perm)
        n_train = max(1, int(round(n * train_ratio))) if n >= 3 else max(1, n - 1)
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        n_train = min(n_train, max(1, n - n_val - (1 if n >= 3 else 0)))
        tr = sorted(int(v) for v in perm[:n_train])
        va = sorted(int(v) for v in perm[n_train : n_train + n_val])
        te = sorted(int(v) for v in perm[n_train + n_val :])
        splits["train"][mesh_name] = tr
        splits["val"][mesh_name] = va
        splits["test"][mesh_name] = te
        all_train.extend(tr)
        all_val.extend(va)
        all_test.extend(te)
    return {
        "split_unit": "pose_seed",
        "ratios": {"train": train_ratio, "val": val_ratio, "test": round(1.0 - train_ratio - val_ratio, 4)},
        "by_mesh": splits,
        "all_seeds": {
            "train": sorted(all_train),
            "val": sorted(all_val),
            "test": sorted(all_test),
        },
    }


def _write_dataset_readme(out_dir: Path, exp_cfg: dict[str, Any]) -> None:
    ensure_hf_dataset_card(
        out_dir,
        license_id="cc-by-nc-sa-4.0",
        task_text=str(exp_cfg.get("task_text", "pick up the object")),
    )


def _compute_dir_checksum(root: Path) -> str:
    h = hashlib.sha256()
    if not root.exists():
        return ""
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode("utf-8"))
            h.update(str(p.stat().st_size).encode("utf-8"))
    return h.hexdigest()[:16]


def _compute_manifest_checksum(manifest: list[tuple[str, int]]) -> str:
    h = hashlib.sha256()
    for rel_name, size in sorted(manifest):
        h.update(rel_name.encode("utf-8"))
        h.update(str(int(size)).encode("utf-8"))
    return h.hexdigest()[:16]


class _AsyncSidecarOffloader:
    """Mengunggah batch sidecar .npz ke Google Drive secara asinkron lalu menghapus salinan lokal.

    Tahan terhadap galat sementara (mis. kuota API 403/jaringan): pada mode non-blocking,
    file tetap aman di `staging_dir` dan otomatis dicoba ulang pada batch berikutnya tanpa
    menghentikan perekaman simulasi selama ruang disk masih cukup.
    """

    def __init__(self, sidecar_dir: Path, labels_file: Path, drive_cfg: Any) -> None:
        self.sidecar_dir = sidecar_dir
        self.staging_dir = sidecar_dir.parent / f"{sidecar_dir.name}_staging"
        self.labels_file = labels_file
        self.drive_cfg = drive_cfg
        self._thread: threading.Thread | None = None
        self._last_error: BaseException | None = None
        self.total_offloaded_files = 0
        self.total_offloaded_bytes = 0

    def wait(self, *, raise_on_error: bool = False) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if raise_on_error and self._last_error is not None:
            err = self._last_error
            raise RuntimeError(f"Background sidecar offload gagal: {err}") from err

    def is_busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def has_pending(self) -> bool:
        return any(self.sidecar_dir.glob("ep_*.npz")) or (
            self.staging_dir.exists() and any(self.staging_dir.glob("ep_*.npz"))
        )

    def submit_current(self, *, reason: str, blocking: bool = False, max_attempts: int = 1) -> bool:
        # Pastikan tidak ada dua proses rclone berjalan bersamaan; jangan gagalkan run di mode non-blocking
        if self._thread is not None:
            self.wait(raise_on_error=False)

        self.staging_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(self.sidecar_dir.glob("ep_*.npz")):
            dst = self.staging_dir / src.name
            src.rename(dst)

        staged = sorted(self.staging_dir.glob("ep_*.npz"))
        if not staged:
            return False

        batch_bytes = sum(p.stat().st_size for p in staged)

        # Snapshot labels file agar aman diunggah paralel sementara main thread menulis episode berikutnya
        labels_snap_dir = self.sidecar_dir.parent / "_labels_staging"
        labels_snap_dir.mkdir(parents=True, exist_ok=True)
        if self.labels_file.exists():
            shutil.copy2(self.labels_file, labels_snap_dir / self.labels_file.name)

        free_before_gb = shutil.disk_usage(self.sidecar_dir).free / (1024**3)
        print(
            f"[record] Queued {len(staged)} sidecar file(s) ({batch_bytes / (1024**2):.1f} MB) "
            f"for Drive offload ({reason}, free={free_before_gb:.2f} GB, blocking={blocking}) ...",
            flush=True,
        )

        attempts = max(1, int(max_attempts))

        def _worker() -> None:
            self._last_error = None
            for attempt in range(1, attempts + 1):
                try:
                    upload_to_drive(
                        self.staging_dir,
                        self.drive_cfg,
                        subdir="pol_sidecar",
                        allow_delete_local=False,
                        use_archive=False,
                    )
                    n_removed = 0
                    for p in staged:
                        if p.exists():
                            p.unlink()
                            n_removed += 1
                    self.total_offloaded_files += n_removed
                    self.total_offloaded_bytes += batch_bytes
                    if (labels_snap_dir / self.labels_file.name).exists():
                        upload_to_drive(
                            labels_snap_dir,
                            self.drive_cfg,
                            subdir="labels",
                            allow_delete_local=False,
                            use_archive=False,
                        )
                    free_after_gb = shutil.disk_usage(self.sidecar_dir).free / (1024**3)
                    print(
                        f"[record] Offloaded & deleted {n_removed} local sidecar file(s) "
                        f"(cumulative={self.total_offloaded_files} files, "
                        f"{self.total_offloaded_bytes / (1024**3):.2f} GB); "
                        f"free disk: {free_before_gb:.2f} GB -> {free_after_gb:.2f} GB.",
                        flush=True,
                    )
                    self._last_error = None
                    return
                except BaseException as exc:  # noqa: BLE001
                    self._last_error = exc
                    if attempt < attempts:
                        sleep_s = 30 * attempt
                        print(
                            f"[record] WARNING: sidecar offload gagal (attempt {attempt}/{attempts}): {exc}. "
                            f"Menunggu {sleep_s}s sebelum coba ulang ...",
                            file=sys.stderr,
                            flush=True,
                        )
                        time.sleep(sleep_s)
                    else:
                        print(
                            f"[record] WARNING: sidecar offload tertunda sementara ({exc}); "
                            f"{len(staged)} file tetap aman di {self.staging_dir} untuk dicoba ulang.",
                            file=sys.stderr,
                            flush=True,
                        )

        if blocking:
            _worker()
            if self._last_error is not None:
                raise RuntimeError(f"Sidecar offload blocking gagal setelah {attempts} percobaan: {self._last_error}") from self._last_error
        else:
            self._thread = threading.Thread(target=_worker, name="sidecar-offload", daemon=False)
            self._thread.start()
        return True

    def cleanup_staging_dirs(self) -> None:
        self.wait(raise_on_error=False)
        if self.staging_dir.exists() and not any(self.staging_dir.iterdir()):
            self.staging_dir.rmdir()
        labels_snap_dir = self.sidecar_dir.parent / "_labels_staging"
        if labels_snap_dir.exists():
            shutil.rmtree(labels_snap_dir, ignore_errors=True)


def record_paired_dataset(
    *,
    experiment_config: Path = PROJECT_ROOT / "config" / "experiment.yaml",
    camera_config: Path = PROJECT_ROOT / "config" / "camera.yaml",
    materials_config: Path = PROJECT_ROOT / "config" / "materials.yaml",
    depth_config: Path = PROJECT_ROOT / "config" / "depth_corruption.yaml",
    mode: str = "pilot",
    seeds_per_mesh: int | None = None,
    mesh_override: list[str] | None = None,
    sidecar_only: bool = False,
    require_watertight: bool = True,
    max_seed_attempts_factor: int = 5,
    sidecar_dtype: str | None = None,
    offload_sidecar_batch: int = 0,
    min_free_gb: float = 4.0,
    resume: bool = False,
    export_sample_videos: int = 6,
    drive_upload_overrides: dict[str, Any] | None = None,
    hf_upload_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    exp_cfg = yaml.safe_load(experiment_config.read_text(encoding="utf-8")) or {}
    cam_cfg = yaml.safe_load(camera_config.read_text(encoding="utf-8")) or {}
    expert_cfg = ExpertConfig.from_experiment_yaml(exp_cfg)
    expert_cfg.require_watertight = bool(require_watertight)

    drive_cfg = resolve_drive_upload_config(cli_overrides=drive_upload_overrides)
    if drive_cfg.enabled:
        validate_drive_ready(drive_cfg)
    hf_cfg = resolve_hf_upload_config(cli_overrides=hf_upload_overrides)
    if hf_cfg.enabled:
        validate_hf_ready(hf_cfg)

    target_seeds = int(
        seeds_per_mesh
        if seeds_per_mesh is not None
        else (
            exp_cfg.get("pilot_seeds_per_mesh", 10)
            if mode == "pilot"
            else exp_cfg.get("production_seeds_per_mesh", 100)
        )
    )
    materials = list(exp_cfg.get("materials", ["matte", "metal", "glass"]))
    task_text = str(exp_cfg.get("task_text", "pick up the object"))
    base_seed = int(exp_cfg.get("base_seed", 1000))

    out_cfg = exp_cfg.get("output") or {}
    lerobot_dir = PROJECT_ROOT / str(out_cfg.get("lerobot_dir", "data/lerobot_pol"))
    sidecar_dir = PROJECT_ROOT / str(out_cfg.get("sidecar_dir", "data/pol_sidecar"))
    labels_file = PROJECT_ROOT / str(out_cfg.get("labels_file", "data/labels/episodes.jsonl"))
    splits_file = PROJECT_ROOT / str(out_cfg.get("splits_file", "data/labels/splits.json"))
    depth_max_m = float(out_cfg.get("depth_max_m", 2.0))
    sc_dtype_name = str(sidecar_dtype or out_cfg.get("sidecar_dtype", "float16")).strip().lower()
    sc_np_dtype = np.float16 if sc_dtype_name == "float16" else np.float32
    enc_vcodec = str(out_cfg.get("pol_vcodec", "h264"))
    enc_pix_fmt = str(out_cfg.get("pol_pix_fmt", "yuv444p"))
    enc_crf = int(out_cfg.get("pol_crf", 6))

    sidecar_dir.mkdir(parents=True, exist_ok=True)
    labels_file.parent.mkdir(parents=True, exist_ok=True)

    height = int(cam_cfg.get("height", 240))
    width = int(cam_cfg.get("width", 320))
    fps = int(round(float(cam_cfg.get("fps", 20))))

    if mesh_override:
        mesh_entries = [{"name": Path(m).name, "dir": m} for m in mesh_override]
    else:
        mesh_entries = list(exp_cfg.get("meshes") or [])
    if not mesh_entries:
        raise ValueError("Tidak ada mesh terkonfigurasi di config/experiment.yaml atau --meshes.")

    existing_records: list[dict[str, Any]] = []
    resuming_active = bool(resume and labels_file.exists() and (sidecar_only or (lerobot_dir / "meta" / "info.json").exists()))
    if resuming_active:
        for ln in labels_file.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln:
                existing_records.append(json.loads(ln))
        print(f"[record] RESUME aktif: memuat {len(existing_records)} episode dari {labels_file}", flush=True)

    dataset = None
    if not sidecar_only:
        if resuming_active:
            dataset = resume_lerobot_dataset(
                lerobot_dir,
                vcodec=enc_vcodec,
                pix_fmt=enc_pix_fmt,
                crf=enc_crf,
            )
            if int(dataset.meta.total_episodes) != len(existing_records):
                raise RuntimeError(
                    f"Ketidakcocokan resume: LeRobotDataset memiliki {dataset.meta.total_episodes} episode, "
                    f"tetapi {labels_file} berisi {len(existing_records)} baris."
                )
        else:
            dataset = create_lerobot_dataset(
                lerobot_dir,
                fps=fps,
                height=height,
                width=width,
                vcodec=enc_vcodec,
                pix_fmt=enc_pix_fmt,
                crf=enc_crf,
            )

    episode_id = len(existing_records)
    accepted_seeds_by_mesh: dict[str, list[int]] = {}
    resumed_seeds_by_mesh: dict[str, list[int]] = {}
    if resuming_active:
        mesh_seed_mats: dict[tuple[str, int], set[str]] = {}
        for rec in existing_records:
            key = (str(rec["mesh"]), int(rec["seed"]))
            mesh_seed_mats.setdefault(key, set()).add(str(rec["material"]))
        expected_mats = set(materials)
        for (m_name, s_val), mats in sorted(mesh_seed_mats.items()):
            if mats != expected_mats:
                raise RuntimeError(
                    f"Seed resume tidak utuh untuk mesh={m_name} seed={s_val}: material={sorted(mats)}"
                )
            resumed_seeds_by_mesh.setdefault(m_name, []).append(s_val)

    rejection_counts: dict[str, Counter] = {}
    sidecar_manifest: list[tuple[str, int]] = [
        (str(rec.get("sidecar_file", f"ep_{int(rec['episode_id']):06d}.npz")), -1)
        for rec in existing_records
    ]
    offloader = (
        _AsyncSidecarOffloader(sidecar_dir, labels_file, drive_cfg)
        if drive_cfg.enabled and (offload_sidecar_batch > 0 or min_free_gb > 0.0)
        else None
    )
    if resuming_active and offloader is not None and offloader.has_pending():
        offloader.submit_current(reason="resume_flush", blocking=False)
    t_start = time.perf_counter()

    lbl_mode = "a" if resuming_active else "w"
    with labels_file.open(lbl_mode, encoding="utf-8") as lbl_fh:
        for mesh_idx, m_entry in enumerate(mesh_entries):
            m_name = str(m_entry["name"])
            m_dir = Path(m_entry["dir"])
            if not m_dir.is_absolute():
                m_dir = (PROJECT_ROOT / m_dir).resolve()
            scale = float(m_entry.get("scale", 1.0))

            accepted_seeds: list[int] = list(resumed_seeds_by_mesh.get(m_name, []))
            rej_counter: Counter = Counter()
            if len(accepted_seeds) >= target_seeds:
                print(f"\n[record] === Mesh '{m_name}' sudah selesai ({len(accepted_seeds)}/{target_seeds} seeds), dilewati ===")
                accepted_seeds_by_mesh[m_name] = accepted_seeds
                rejection_counts[m_name] = rej_counter
                continue

            print(
                f"\n[record] === Mesh '{m_name}' ({m_dir}) | target {target_seeds} seeds x {len(materials)} materials "
                f"(resumed={len(accepted_seeds)}) ===",
                flush=True,
            )
            mesh, com_obj, _, _ = load_validated_mesh(m_dir, scale=scale, require_watertight=require_watertight)
            env = PolSimEnv(
                mesh_dir=m_dir,
                material="matte",
                materials_config=materials_config,
                depth_config=depth_config,
                camera_config=camera_config,
                experiment_config=experiment_config,
                object_scale=scale,
                seed=base_seed + mesh_idx * 10000,
            )

            max_trials = max(target_seeds * max_seed_attempts_factor, target_seeds + 10)
            default_start_seed = base_seed + mesh_idx * 10000
            seed_cursor = (max(accepted_seeds) + 1) if accepted_seeds else default_start_seed

            try:
                for _attempt in range(max_trials):
                    if len(accepted_seeds) >= target_seeds:
                        break
                    cur_seed = seed_cursor
                    seed_cursor += 1

                    reset_meta = env.reset_seed(cur_seed, material="matte", settle=True)
                    init_snap = env.snapshot()
                    init_z = float(env.get_object_pose()[0][2])

                    plan = plan_verified_grasp(env, mesh, com_obj, cur_seed, expert_cfg)
                    if not plan.success or plan.actions is None or plan.grasp is None:
                        rej_counter[plan.reason] += 1
                        print(f"[record]   seed={cur_seed} REJECTED ({plan.reason})")
                        continue

                    # Rekam 3 episode berpasangan (matte, metal, glass) dengan fisika & aksi IDENTIK
                    paired_ok = True
                    ep_buffers: list[tuple[str, list[dict[str, Any]], dict[str, Any], float]] = []

                    for mat in materials:
                        env.restore_nominal_physics()
                        env.restore(init_snap)
                        env.set_material(mat)
                        env.set_lighting_from_seed(cur_seed)

                        frames_lr: list[dict[str, Any]] = []
                        sc_S0, sc_DoLP, sc_AoLP, sc_raw = [], [], [], []
                        sc_depth_clean = []
                        sc_w_ds, sc_p_ds, sc_g_ds = [], [], []

                        for step_i, act in enumerate(plan.actions):
                            obs = env.get_pol_observation(
                                sensor_seed=cur_seed * 1000 + step_i,
                                include_polar=True,
                                step_idx=step_i,
                            )
                            c_w = obs["cameras"]["wrist"]
                            c_p = obs["cameras"]["polar"]
                            c_g = obs["cameras"]["global"]

                            frames_lr.append(
                                {
                                    "observation.images.wrist_rgb": c_w["rgb"],
                                    "observation.images.wrist_depth": depth_to_policy_rgb(c_w["depth_sensor"], depth_max_m),
                                    "observation.images.polar_rgb": c_p["rgb"],
                                    "observation.images.polar_pol": c_p["pol_img"],
                                    "observation.images.polar_depth": depth_to_policy_rgb(c_p["depth_sensor"], depth_max_m),
                                    "observation.images.global_rgb": c_g["rgb"],
                                    "observation.images.global_depth": depth_to_policy_rgb(c_g["depth_sensor"], depth_max_m),
                                    "observation.state": obs["observation.state"],
                                    "observation.ee_pose": obs["observation.ee_pose"],
                                    "action": act.astype(np.float32),
                                }
                            )
                            sc_S0.append(c_p["S0"])
                            sc_DoLP.append(c_p["DoLP"])
                            sc_AoLP.append(c_p["AoLP"])
                            sc_raw.append(c_p["raw_angles"])
                            sc_depth_clean.append(c_p["depth_clean"])
                            sc_w_ds.append(c_w["depth_sensor"])
                            sc_p_ds.append(c_p["depth_sensor"])
                            sc_g_ds.append(c_g["depth_sensor"])

                            env.step_control(act)

                        end_z = float(env.get_object_pose()[0][2])
                        lifted_m = end_z - init_z
                        if lifted_m < expert_cfg.min_success_lift_m:
                            paired_ok = False
                            rej_counter[f"replay_lift_failed_{mat}"] += 1
                            print(f"[record]   seed={cur_seed} mat={mat} FAILED lift={lifted_m:.3f}m (<{expert_cfg.min_success_lift_m}m)")
                            break

                        sidecar_dict = {
                            "S0": np.stack(sc_S0, axis=0).astype(sc_np_dtype),
                            "DoLP": np.stack(sc_DoLP, axis=0).astype(sc_np_dtype),
                            "AoLP": np.stack(sc_AoLP, axis=0).astype(sc_np_dtype),
                            "raw_angles": np.stack(sc_raw, axis=0).astype(sc_np_dtype),
                            "depth_clean": np.stack(sc_depth_clean, axis=0).astype(sc_np_dtype),
                            "wrist_depth_sensor": np.stack(sc_w_ds, axis=0).astype(sc_np_dtype),
                            "polar_depth_sensor": np.stack(sc_p_ds, axis=0).astype(sc_np_dtype),
                            "global_depth_sensor": np.stack(sc_g_ds, axis=0).astype(sc_np_dtype),
                        }
                        ep_buffers.append((mat, frames_lr, sidecar_dict, lifted_m))

                    if not paired_ok:
                        continue

                    # Simpan ketiga episode berpasangan secara atomik
                    for mat, frames_lr, sidecar_dict, lifted_m in ep_buffers:
                        ep_tag = f"ep_{episode_id:06d}"
                        sc_path = sidecar_dir / f"{ep_tag}.npz"
                        np.savez_compressed(sc_path, **sidecar_dict)
                        sidecar_manifest.append((sc_path.name, sc_path.stat().st_size))

                        if dataset is not None:
                            for fr in frames_lr:
                                add_frame_compat(dataset, fr, task_text)
                            dataset.save_episode()

                        label_rec = {
                            "episode_id": episode_id,
                            "seed": int(cur_seed),
                            "mesh": m_name,
                            "material": mat,
                            "object_pose": reset_meta["object_pose"],
                            "grasp_pose": [
                                *[float(v) for v in plan.grasp.pos_world],
                                *[float(v) for v in plan.grasp.quat_world],
                            ],
                            "verification_score": f"{plan.grasp.verification_successes}/{plan.grasp.verification_trials}",
                            "robustness_score": float(plan.grasp.robustness_score),
                            "lighting_params": reset_meta["lighting_params"],
                            "lifted_m": float(lifted_m),
                            "n_frames": len(frames_lr),
                            "sidecar_file": f"{ep_tag}.npz",
                        }
                        lbl_fh.write(json.dumps(label_rec) + "\n")
                        lbl_fh.flush()
                        episode_id += 1

                    accepted_seeds.append(cur_seed)
                    print(
                        f"[record]   seed={cur_seed} ACCEPTED ({len(accepted_seeds)}/{target_seeds}) | "
                        f"5/5 verified | {len(plan.actions)} steps | saved 3 paired materials (total eps={episode_id})"
                    )

                    free_gb = shutil.disk_usage(sidecar_dir).free / (1024**3)
                    need_batch_offload = (
                        offloader is not None
                        and offload_sidecar_batch > 0
                        and (len(accepted_seeds) % offload_sidecar_batch == 0)
                    )
                    need_low_disk_offload = (
                        offloader is not None
                        and min_free_gb > 0.0
                        and free_gb < min_free_gb
                    )
                    if need_low_disk_offload:
                        # Tunggu upload sebelumnya lalu offload sisa sidecar secara blocking dengan retry agar disk segera lega
                        offloader.wait(raise_on_error=False)
                        offloader.submit_current(reason="low_disk", blocking=True, max_attempts=3)
                    elif need_batch_offload:
                        # Mulai upload batch di latar belakang paralel dengan simulasi batch berikutnya
                        offloader.submit_current(reason="batch", blocking=False, max_attempts=1)
                    elif drive_cfg.enabled and drive_cfg.per_episode:
                        upload_to_drive(PROJECT_ROOT / "data", drive_cfg, allow_delete_local=False, use_archive=False)
            finally:
                env.close()

            accepted_seeds_by_mesh[m_name] = accepted_seeds
            rejection_counts[m_name] = rej_counter

    # Pastikan seluruh sisa sidecar terunggah & dibersihkan sebelum final upload
    if offloader is not None:
        offloader.wait(raise_on_error=False)
        if offloader.has_pending() and (
            offload_sidecar_batch > 0
            or (min_free_gb > 0.0 and (shutil.disk_usage(sidecar_dir).free / (1024**3)) < min_free_gb)
        ):
            offloader.submit_current(reason="final_flush", blocking=True, max_attempts=3)
        offloader.cleanup_staging_dirs()

    if dataset is not None and hasattr(dataset, "finalize"):
        dataset.finalize()
    _write_dataset_readme(lerobot_dir, exp_cfg)

    split_cfg = exp_cfg.get("splits") or {}
    splits = make_seed_splits(
        accepted_seeds_by_mesh,
        train_ratio=float(split_cfg.get("train_ratio", 0.80)),
        val_ratio=float(split_cfg.get("val_ratio", 0.10)),
    )
    splits_file.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")

    # Tulis laporan statistik expert (reports/expert_stats.md)
    elapsed_s = time.perf_counter() - t_start
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    sidecar_checksum = _compute_manifest_checksum(sidecar_manifest) if sidecar_manifest else _compute_dir_checksum(sidecar_dir)
    lines = [
        f"# Statistik Expert & Perekaman ({mode})",
        "",
        f"- Total episode tersimpan: **{episode_id}**",
        f"- Waktu perekaman: **{elapsed_s:.1f} s**",
        f"- Checksum sidecar ({len(sidecar_manifest)} files): `{sidecar_checksum}`",
        f"- Checksum LeRobot: `{_compute_dir_checksum(lerobot_dir)}`",
        "",
        "| Mesh | Seed diterima | Seed ditolak | Rincian alasan penolakan |",
        "| --- | --- | --- | --- |",
    ]
    for m_name, acc in accepted_seeds_by_mesh.items():
        rc = rejection_counts[m_name]
        lines.append(f"| `{m_name}` | {len(acc)} / {target_seeds} | {sum(rc.values())} | `{dict(rc)}` |")
    (reports_dir / "expert_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Ekspor beberapa video sampel validasi (default 6 MP4: 2 mesh x 3 material, bukan semua episode)
    exported_videos: list[str] = []
    if not sidecar_only and int(export_sample_videos) > 0:
        try:
            from tools.export_val_videos import export_dataset_sample_videos

            exported_videos = export_dataset_sample_videos(
                lerobot_dir=lerobot_dir,
                labels_file=labels_file,
                splits_file=splits_file,
                split_name="val",
                out_dir=reports_dir / "sample_videos",
                max_videos=int(export_sample_videos),
            )
        except Exception as exc:
            print(f"[record] Warning: gagal mengekspor video sampel ({exc})", file=sys.stderr, flush=True)

    drive_res = None
    if drive_cfg.enabled:
        # Unggah lerobot_pol, labels, dan reports secara terpisah (mode copy aman tidak menghapus sidecar di Drive)
        drive_res = {}
        if lerobot_dir.exists():
            drive_res["lerobot_pol"] = upload_to_drive(
                lerobot_dir, drive_cfg, subdir="lerobot_pol", allow_delete_local=False, use_archive=False
            )
        if any(sidecar_dir.glob("ep_*.npz")):
            drive_res["pol_sidecar"] = upload_to_drive(
                sidecar_dir, drive_cfg, subdir="pol_sidecar", allow_delete_local=False, use_archive=False
            )
        if labels_file.parent.exists():
            drive_res["labels"] = upload_to_drive(
                labels_file.parent, drive_cfg, subdir="labels", allow_delete_local=False, use_archive=False
            )
        if reports_dir.exists():
            drive_res["reports"] = upload_to_drive(
                reports_dir, drive_cfg, subdir="reports", allow_delete_local=False, use_archive=False
            )

    hf_res = None
    if hf_cfg.enabled:
        hf_res = upload_to_hf(
            lerobot_dir,
            hf_cfg,
            labels_dir=labels_file.parent,
            reports_dir=reports_dir,
            sidecar_dir=sidecar_dir,
            task_text=task_text,
        )

    return {
        "mode": mode,
        "total_episodes": episode_id,
        "accepted_seeds_by_mesh": accepted_seeds_by_mesh,
        "rejections": {k: dict(v) for k, v in rejection_counts.items()},
        "drive_upload": drive_res,
        "hf_upload": hf_res,
        "elapsed_seconds": elapsed_s,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Perekam dataset polarimetrik berpasangan LeRobot v3 + sidecar lossless.")
    ap.add_argument("--mode", choices=["pilot", "production"], default="pilot")
    ap.add_argument("--seeds-per-mesh", type=int, default=None)
    ap.add_argument("--meshes", nargs="+", default=None, help="Override path folder mesh (berisi model.obj)")
    ap.add_argument("--sidecar-only", action="store_true", help="Hanya tulis sidecar & labels tanpa LeRobotDataset")
    ap.add_argument("--sidecar-dtype", choices=["float16", "float32"], default=None, help="Tipe data array sidecar (default dari config/experiment.yaml)")
    ap.add_argument(
        "--offload-sidecar-batch",
        type=int,
        default=0,
        help="Jika >0 dan --drive-dest aktif, unggah pol_sidecar ke Drive lalu bersihkan lokal tiap N seed diterima (hemat disk 32 GB)",
    )
    ap.add_argument(
        "--min-free-gb",
        type=float,
        default=4.0,
        help="Ambang ruang disk bebas (GB) yang memicu offload & pembersihan sidecar lokal otomatis ke Drive",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Lanjutkan perekaman dari episode terakhir di data/lerobot_pol & data/labels/episodes.jsonl",
    )
    ap.add_argument(
        "--export-sample-videos",
        type=int,
        default=6,
        help="Jumlah video MP4 sampel validasi yang diekspor ke reports/sample_videos/ (0 = nonaktif)",
    )
    ap.add_argument("--allow-non-watertight", action="store_true", help="Izinkan mesh non-watertight (hanya untuk uji lokal)")
    add_drive_upload_args(ap)
    add_hf_upload_args(ap)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    summary = record_paired_dataset(
        mode=args.mode,
        seeds_per_mesh=args.seeds_per_mesh,
        mesh_override=args.meshes,
        sidecar_only=bool(args.sidecar_only),
        sidecar_dtype=args.sidecar_dtype,
        offload_sidecar_batch=int(args.offload_sidecar_batch),
        min_free_gb=float(args.min_free_gb),
        resume=bool(args.resume),
        export_sample_videos=int(args.export_sample_videos),
        require_watertight=not bool(args.allow_non_watertight),
        drive_upload_overrides=extract_drive_cli_overrides(args),
        hf_upload_overrides=extract_hf_cli_overrides(args),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
