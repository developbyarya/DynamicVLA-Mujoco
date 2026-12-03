"""Unit and integration tests for LeRobot v2.1 data collection pipeline.

Covers:
  - Raw object mesh extraction (Wavefront `.obj` + primitive analytical meshes)
  - Stage 1: Unified offline antipodal sampling on raw meshes
  - Stage 2: Floating Robotiq 2F-85 sim-in-the-loop verification + caching
  - Stage 3: Visual Domain Randomization + Privileged Conveyor Rollout on `sim.ConveyorEnv`
  - Apache Parquet v1 writer/reader round-trip
  - LeRobot v2.1 dataset structure, customizable FPS video/state alignment, and `--preview` mode
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_collection.antipodal_sampler import AntipodalSamplerConfig, sample_antipodal_grasps
from data_collection.collect_lerobot import resolve_target_objects
from data_collection.lerobot_writer import LeRobotDatasetWriter, encode_rgb_video, probe_video_info
from data_collection.mesh_utils import (
    load_obj_mesh,
    primitive_to_mesh,
    ray_mesh_intersections,
    sample_mesh_surface,
)
from data_collection.parquet_writer import read_parquet_columns, write_parquet

SCANNED_MODELS_DIR = PROJECT_ROOT / "scanned_objects_mini" / "models"


class TestRawMeshAndAntipodal(unittest.TestCase):
    def test_primitive_meshes_and_ray_intersection(self) -> None:
        box = primitive_to_mesh("box", (0.025, 0.030, 0.020))
        self.assertEqual(len(box.vertices), 8)
        self.assertEqual(len(box.faces), 12)
        np.testing.assert_allclose(box.extents, [0.050, 0.060, 0.040], atol=1e-6)

        # Ray from -X face center inward along +X should hit +X face at t = 0.050
        t_hits, f_hits = ray_mesh_intersections(
            box,
            origin=np.array([-0.0249, 0.0, 0.0]),
            direction=np.array([1.0, 0.0, 0.0]),
            t_min=1e-4,
            t_max=0.2,
        )
        self.assertGreaterEqual(len(t_hits), 1)
        self.assertAlmostEqual(float(t_hits[0]), 0.0499, places=3)

        for kind, sz in (
            ("sphere", (0.025,)),
            ("cylinder", (0.022, 0.035)),
            ("capsule", (0.020, 0.025)),
        ):
            m = primitive_to_mesh(kind, sz)
            pts, nrms, _ = sample_mesh_surface(m, 64, np.random.default_rng(0))
            self.assertEqual(pts.shape, (64, 3))
            np.testing.assert_allclose(np.linalg.norm(nrms, axis=1), 1.0, atol=1e-6)

    def test_antipodal_sampling_on_raw_obj_and_primitives(self) -> None:
        cyl = primitive_to_mesh("cylinder", (0.024, 0.040))
        cands = sample_antipodal_grasps(
            cyl, AntipodalSamplerConfig(n_surface_seeds=120, max_candidates=16), seed=0
        )
        self.assertGreater(len(cands), 0)
        for c in cands:
            self.assertGreaterEqual(c.width, 0.0015)
            self.assertLessEqual(c.width, 0.078)
            self.assertAlmostEqual(float(np.linalg.norm(c.quaternion)), 1.0, places=5)

        jar_obj = SCANNED_MODELS_DIR / "AllergenFree_JarroDophilus" / "model.obj"
        if jar_obj.is_file():
            mesh = load_obj_mesh(jar_obj, scale=0.85)
            self.assertGreater(len(mesh.vertices), 1000)
            self.assertGreater(len(mesh.faces), 1000)
            jar_cands = sample_antipodal_grasps(
                mesh, AntipodalSamplerConfig(n_surface_seeds=140, max_candidates=12), seed=1
            )
            self.assertGreater(len(jar_cands), 0)


class TestParquetAndLeRobotWriter(unittest.TestCase):
    def test_parquet_roundtrip_scalar_and_list_columns(self) -> None:
        n = 45
        cols = {
            "observation.state": np.random.default_rng(0).normal(size=(n, 8)).astype(np.float32),
            "action": np.random.default_rng(1).normal(size=(n, 8)).astype(np.float32),
            "observation.environment_state": np.random.default_rng(2).normal(size=(n, 10)).astype(np.float32),
            "timestamp": (np.arange(n, dtype=np.float32) / 30.0),
            "frame_index": np.arange(n, dtype=np.int64),
            "episode_index": np.zeros(n, dtype=np.int64),
            "index": np.arange(n, dtype=np.int64),
            "task_index": np.zeros(n, dtype=np.int64),
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "episode_000000.parquet"
            write_parquet(cols, p)
            raw = p.read_bytes()
            self.assertEqual(raw[:4], b"PAR1")
            self.assertEqual(raw[-4:], b"PAR1")

            loaded = read_parquet_columns(p)
            self.assertEqual(set(loaded.keys()), set(cols.keys()))
            for k, expected in cols.items():
                self.assertEqual(loaded[k].shape, expected.shape)
                np.testing.assert_allclose(loaded[k], expected, rtol=1e-5, atol=1e-6)

    def test_video_encoding_respects_custom_fps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frames = [
                np.full((64, 96, 3), fill_value=(i * 10) % 255, dtype=np.uint8)
                for i in range(25)
            ]
            for target_fps in (20.0, 30.0):
                out_mp4 = Path(tmp) / f"vid_{int(target_fps)}.mp4"
                encode_rgb_video(frames, out_mp4, fps=target_fps, video_codec="h264")
                self.assertTrue(out_mp4.is_file())
                info = probe_video_info(out_mp4)
                if info is not None:
                    self.assertEqual(info["nb_frames"], len(frames))
                    self.assertAlmostEqual(info["fps"], target_fps, places=2)
                    self.assertEqual(info["width"], 96)
                    self.assertEqual(info["height"], 64)

    def test_lerobot_dataset_structure_and_sync(self) -> None:
        from data_collection.conveyor_rollout import EpisodeRolloutResult

        fps = 25.0
        n_frames = 20
        frames_meta = []
        for k in range(n_frames):
            frames_meta.append(
                {
                    "observation.state": np.zeros(8, dtype=np.float32) + k * 0.01,
                    "observation.state.ee_pose": np.array([0.4, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    "observation.state.joint_vel": np.zeros(7, dtype=np.float32),
                    "observation.environment_state": np.array([0.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0], dtype=np.float32),
                    "action": np.zeros(8, dtype=np.float32) + k * 0.02,
                    "sim_time": k / fps,
                    "phase": "LIFT",
                    "frame_index": k,
                    "timestamp": k / fps,
                }
            )
        images = {
            "wrist_cam": [np.full((64, 96, 3), k * 8, dtype=np.uint8) for k in range(n_frames)],
            "corner_cam": [np.full((72, 128, 3), 255 - k * 8, dtype=np.uint8) for k in range(n_frames)],
        }
        ep_res = EpisodeRolloutResult(
            success=True,
            reason="unit_test",
            fps=fps,
            task_prompt="pick up the test object from the moving conveyor belt",
            target_slot=0,
            target_object_name="test_object",
            frames=frames_meta,
            images=images,
            chosen_grasp=None,
            vdr_metadata={"enabled": False},
            camera_metadata={},
            metrics={"duration_s": n_frames / fps},
        )

        with tempfile.TemporaryDirectory() as tmp:
            writer = LeRobotDatasetWriter(tmp, fps=fps, video_codec="h264", overwrite=True)
            rec = writer.add_episode(ep_res)
            info = writer.finalize()

            root = Path(tmp)
            self.assertEqual(info["codebase_version"], "v2.1")
            self.assertEqual(info["fps"], 25)
            self.assertEqual(info["total_episodes"], 1)
            self.assertEqual(info["total_frames"], n_frames)
            self.assertEqual(info["total_videos"], 2)

            self.assertTrue((root / "meta" / "info.json").is_file())
            self.assertTrue((root / "meta" / "tasks.jsonl").is_file())
            self.assertTrue((root / "meta" / "episodes.jsonl").is_file())
            self.assertTrue((root / "meta" / "episodes_stats.jsonl").is_file())
            pq_path = Path(rec["parquet_path"])
            self.assertTrue(pq_path.is_file())

            cols = read_parquet_columns(pq_path)
            self.assertEqual(len(cols["frame_index"]), n_frames)
            np.testing.assert_allclose(cols["timestamp"], np.arange(n_frames) / fps, atol=1e-5)

            for vpath in rec["video_paths"].values():
                self.assertTrue(Path(vpath).is_file())
                pinfo = probe_video_info(vpath)
                if pinfo is not None:
                    self.assertEqual(pinfo["nb_frames"], n_frames)
                    self.assertAlmostEqual(pinfo["fps"], fps, places=2)


class TestMuJoCoIntegration(unittest.TestCase):
    def test_vdr_randomize_and_restore(self) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        from data_collection.domain_randomization import VisualDomainRandomizer
        from sim import ConveyorEnv

        env = ConveyorEnv(n_pool=1, objects=["box"], depth=False)
        try:
            belt_id = env.model.geom("belt").id
            rgba_orig = env.model.geom_rgba[belt_id].copy()
            vdr = VisualDomainRandomizer(env)
            meta = vdr.randomize(np.random.default_rng(7))
            self.assertTrue(meta["enabled"])
            vdr.restore()
            np.testing.assert_allclose(env.model.geom_rgba[belt_id], rgba_orig, atol=1e-6)
        finally:
            env.close()

    def test_floating_gripper_verification_on_primitive_box(self) -> None:
        from data_collection.floating_gripper_verifier import (
            FloatingGripperVerifier,
            VerifierConfig,
        )

        box = primitive_to_mesh("box", (0.022, 0.026, 0.024))
        cands = sample_antipodal_grasps(
            box, AntipodalSamplerConfig(n_surface_seeds=90, max_candidates=6), seed=0
        )
        self.assertGreater(len(cands), 0)
        verifier = FloatingGripperVerifier(box, mass=0.05, cfg=VerifierConfig())
        passed = [verifier.verify_candidate(c)[0] for c in cands]
        self.assertTrue(any(passed), "Expected at least one antipodal grasp on box to pass floating-gripper verification.")

    def test_resolve_target_objects_specific_and_default_all(self) -> None:
        scanned_root = PROJECT_ROOT / "scanned_objects_mini"
        # Default (None or 'all') returns ALL available scanned objects
        targets_all, avail_all, is_scanned = resolve_target_objects(None, scanned_root)
        self.assertTrue(is_scanned)
        self.assertEqual(targets_all, avail_all)
        self.assertGreaterEqual(len(targets_all), 5)

        targets_kw, _, _ = resolve_target_objects(["all"], scanned_root)
        self.assertEqual(targets_kw, targets_all)

        # Specific substring match
        targets_dino, avail_dino, is_sc_dino = resolve_target_objects(["Triceratops"], scanned_root)
        self.assertTrue(is_sc_dino)
        self.assertEqual(targets_dino, ["Great_Dinos_Triceratops_Toy"])
        self.assertEqual(avail_dino, avail_all)

        # Exact scanned object match
        targets_cup, _, _ = resolve_target_objects(["Ecoforms_Cup_B4_SAN"], scanned_root)
        self.assertEqual(targets_cup, ["Ecoforms_Cup_B4_SAN"])

        # Primitives
        targets_prim, avail_prim, is_sc_prim = resolve_target_objects(["box"], scanned_root)
        self.assertFalse(is_sc_prim)
        self.assertEqual(targets_prim, ["box"])
        self.assertEqual(avail_prim, ["box", "sphere", "cylinder", "capsule"])

        # Unknown object raises ValueError
        with self.assertRaises(ValueError):
            resolve_target_objects(["nonexistent_object_xyz"], scanned_root)

    def test_selective_target_rollout_ignores_distractors(self) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        from data_collection.collect_lerobot import collect_lerobot_dataset

        with tempfile.TemporaryDirectory() as tmp:
            summary = collect_lerobot_dataset(
                output_dir=tmp,
                objects=["Triceratops"],
                include_distractors=True,
                fps=20.0,
                cameras=["wrist_cam"],
                preview=True,
                gl_backend="egl",
                seed=0,
            )
            self.assertEqual(summary["target_objects"], ["Great_Dinos_Triceratops_Toy"])
            self.assertGreater(len(summary["scene_objects"]), 1)
            self.assertEqual(summary["info"]["total_episodes"], 1)
            self.assertEqual(summary["info"]["fps"], 20)
            ep_rec = summary["episodes"][0]
            self.assertIn("Great Dinos Triceratops Toy", ep_rec["task"])
            # Confirm camera.jsonl records that ONLY the target object was picked & lifted
            cam_line = json.loads(
                (Path(tmp) / "meta" / "camera.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(cam_line["target_object"], "Great_Dinos_Triceratops_Toy")
            self.assertEqual(
                cam_line["metrics"]["target_object_requested"], "Great_Dinos_Triceratops_Toy"
            )
            self.assertGreaterEqual(len(cam_line["metrics"]["distractor_objects"]), 1)
            self.assertGreaterEqual(cam_line["metrics"]["lift_gain_m"], 0.09)

    def test_place_box_physics_in_sim_env(self) -> None:
        from sim import ConveyorEnv

        env = ConveyorEnv(n_pool=2, objects=["box"], place_box=True, depth=False)
        try:
            env.reset()
            box = env.get_place_box_pose()
            self.assertTrue(box["enabled"])
            # Drop object directly inside the blue box and step 1.0 s: must stay inside & not despawn
            drop_pos = np.array([box["center"][0], box["center"][1], box["floor_z"] + 0.05])
            env._activate(0, drop_pos)
            for _ in range(500):
                env.step()
            self.assertTrue(env.active[0])
            p_end = env.data.qpos[env.qadr[0]:env.qadr[0] + 3]
            self.assertTrue(env.is_in_place_box(*p_end))
            # Belt must not push an object sitting in the placement box
            vx_end = abs(float(env.data.qvel[env.vadr[0]]))
            self.assertLess(vx_end, 0.02)
        finally:
            env.close()

    def test_pick_and_place_single_and_multi_object(self) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        from data_collection.collect_lerobot import collect_lerobot_dataset

        with tempfile.TemporaryDirectory() as tmp:
            summary = collect_lerobot_dataset(
                output_dir=tmp,
                objects=["AllergenFree_JarroDophilus"],
                include_distractors=False,
                place=True,
                object_count=2,
                fps=20.0,
                cameras=["wrist_cam"],
                preview=True,
                gl_backend="egl",
                seed=0,
            )
            self.assertEqual(summary["info"]["total_episodes"], 1)
            cam_line = json.loads(
                (Path(tmp) / "meta" / "camera.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            m = cam_line["metrics"]
            self.assertTrue(m["place_mode"])
            self.assertTrue(m["multi_object_mode"])
            self.assertGreaterEqual(m["n_placements_succeeded"], 1)
            self.assertGreaterEqual(m["n_objects_passed"], 2)


if __name__ == "__main__":
    unittest.main()
