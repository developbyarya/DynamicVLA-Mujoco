"""Unit & integration tests for the polarimetric MuJoCo data-collection and training modules.

Tests everything runnable without LeRobot/CUDA GPU:
  - pol_proxy synthetic glass Brewster sphere test & DoLP/AoLP encoding round-trip
  - depth_corruption glass Type-I/II & metal specular corruption + 3-ch policy encoding
  - PolSimEnv wrapper (3 cameras, 3 materials, segmentation, snapshot/restore)
  - DampedLeastSquaresIK non-destructive accuracy
  - expert.py antipodal sampling & 5/5 MuJoCo physics verification
  - record.py seed-based zero-leakage splits
  - train/condition_views.py anti-leakage & C5 shuffled polarization
  - train/analyze_results.py paired bootstrap CI computation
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

os.environ.setdefault("MUJOCO_GL", "egl")

from depth_corruption import corrupt_depth, depth_to_policy_rgb, load_depth_corruption_config
from expert import ExpertConfig, load_validated_mesh, plan_verified_grasp
from pol_env import MAT_GLASS, PolSimEnv
from pol_proxy import run_synthetic_sphere_test
from record import make_seed_splits
from train.analyze_results import analyze_outputs
from train.condition_views import ConditionDatasetView

JAR_DIR = PROJECT_ROOT / "scanned_objects_mini" / "models" / "AllergenFree_JarroDophilus"


class TestPolarizationAndDepth(unittest.TestCase):
    def test_synthetic_brewster_sphere(self) -> None:
        res = run_synthetic_sphere_test()
        self.assertLess(res["center_dolp"], 0.01)
        self.assertGreater(res["brewster_dolp"], 0.99)
        self.assertLess(res["encode_decode_dolp_mae"], 0.005)
        self.assertLess(res["encode_decode_aolp_mae_deg"], 0.5)

    def test_glass_depth_corruption_proportions(self) -> None:
        cfg = load_depth_corruption_config(PROJECT_ROOT / "config" / "depth_corruption.yaml")
        d_clean = np.full((240, 320), 0.70, dtype=np.float32)
        bg_depth = np.full((240, 320), 0.95, dtype=np.float32)
        mask = np.zeros((240, 320), dtype=np.int32)
        mask[60:180, 100:220] = MAT_GLASS
        d_clean[mask == MAT_GLASS] = 0.52

        d_sens = corrupt_depth(d_clean, mask, bg_depth=bg_depth, cfg=cfg, rng=np.random.default_rng(7))
        g_vals = d_sens[mask == MAT_GLASS]
        type1_frac = float(np.mean(np.abs(g_vals - 0.95) < 0.03))
        type2_frac = float(np.mean(g_vals == 0.0))
        self.assertAlmostEqual(type1_frac, cfg.glass_type1_bg_replace_prob, delta=0.06)
        self.assertAlmostEqual(type2_frac, cfg.glass_type2_invalid_zero_prob, delta=0.06)

        rgb_d = depth_to_policy_rgb(d_sens, max_depth_m=2.0)
        self.assertEqual(rgb_d.shape, (240, 320, 3))
        self.assertEqual(rgb_d.dtype, np.uint8)
        # Invalid pixels must have validity mask channel (ch 1) == 0
        self.assertTrue(np.all(rgb_d[d_sens == 0.0, 1] == 0))


class TestPolSimEnvAndIK(unittest.TestCase):
    def test_env_cameras_materials_snapshot_and_ik(self) -> None:
        if not JAR_DIR.is_dir():
            self.skipTest("scanned_objects_mini jar model not found")

        env = PolSimEnv(mesh_dir=JAR_DIR, material="matte", object_scale=0.75, seed=0)
        try:
            # Verify all 3 logical cameras exist
            for key in ("wrist", "polar", "global"):
                self.assertIn(env.pol_cam_names[key], env.camera_names)

            env.reset_seed(42, material="matte", settle=True)
            snap = env.snapshot()

            # Test non-destructive DLS IK
            p0, q0 = env.ik.forward_kinematics(env.arm_home)
            target_p = p0 + np.array([0.04, 0.02, -0.05])
            qpos_before = env.data.qpos.copy()
            ik_res = env.ik.solve(target_p, q0, q_init=env.arm_home)
            self.assertTrue(ik_res.success, f"IK failed: pos_err={ik_res.pos_err_m}, rot_err={ik_res.rot_err_rad}")
            self.assertLess(ik_res.pos_err_m, 0.003)
            np.testing.assert_array_equal(env.data.qpos, qpos_before)

            # Render all 3 materials from identical physics snapshot
            dolp_means = {}
            for mat in ("matte", "metal", "glass"):
                env.restore(snap)
                env.set_material(mat)
                obs = env.get_pol_observation(sensor_seed=100, include_polar=True)
                self.assertEqual(obs["observation.state"].shape, (8,))
                self.assertEqual(obs["observation.ee_pose"].shape, (7,))
                for cam_k in ("wrist", "polar", "global"):
                    self.assertEqual(obs["cameras"][cam_k]["rgb"].shape, (240, 320, 3))
                    self.assertEqual(obs["cameras"][cam_k]["depth_sensor"].shape, (240, 320))
                p = obs["cameras"]["polar"]
                self.assertEqual(p["pol_img"].shape, (240, 320, 3))
                self.assertEqual(p["raw_angles"].shape, (4, 240, 320))
                obj_mask = p["mask_mat"] == {"matte": 1, "metal": 2, "glass": 3}[mat]
                self.assertGreater(int(obj_mask.sum()), 50, f"Object not visible in polar_cam for {mat}")
                dolp_means[mat] = float(p["DoLP_clean"][obj_mask].mean())

            # Glass exhibits strong Brewster specular polarization; metal has nonzero conductor polarization
            # (Aluminium N=0.96+6.7j has small specular DoLP ~0.03-0.06 at 55 deg, peaking near grazing)
            self.assertGreater(dolp_means["glass"], dolp_means["matte"] * 2.0)
            self.assertGreater(dolp_means["metal"], 0.01)

            # Verify snapshot/restore exactness after stepping
            for _ in range(10):
                env.step_physics_only()
            env.restore(snap)
            np.testing.assert_allclose(env.data.qpos, snap.qpos, atol=0.0)
            np.testing.assert_allclose(env.data.qvel, snap.qvel, atol=0.0)
        finally:
            env.close()


class TestExpertAndTrainingHelpers(unittest.TestCase):
    def test_seed_splits_zero_leakage(self) -> None:
        splits = make_seed_splits({"bottle": list(range(100, 120)), "cup": list(range(200, 220))})
        tr = set(splits["all_seeds"]["train"])
        va = set(splits["all_seeds"]["val"])
        te = set(splits["all_seeds"]["test"])
        self.assertEqual(len(tr & va), 0)
        self.assertEqual(len(tr & te), 0)
        self.assertEqual(len(va & te), 0)
        self.assertEqual(len(tr | va | te), 40)

    def test_condition_views_anti_leakage_and_c5_shuffle(self) -> None:
        rng = np.random.default_rng(0)
        fake_ds = []
        ep_meta = {}
        for ep_id in range(6):
            pose_seed = 1000 + (ep_id // 3)
            ep_meta[ep_id] = {"episode_id": ep_id, "seed": pose_seed, "object_pose": [0.0, 0.0, 0.05, 1, 0, 0, 0]}
            # Distinct polar_pol image per pose_seed so C5 shuffle is clearly detectable
            pol = np.full((24, 32, 3), fill_value=40 + (pose_seed - 1000) * 80, dtype=np.uint8)
            fake_ds.append(
                {
                    "episode_index": ep_id,
                    "frame_index": 0,
                    "action": rng.normal(size=8).astype(np.float32),
                    "observation.state": rng.normal(size=8).astype(np.float32),
                    "depth_clean": np.ones((24, 32), dtype=np.float32),
                    "observation.images.wrist_rgb": rng.integers(0, 255, (24, 32, 3), dtype=np.uint8),
                    "observation.images.polar_rgb": rng.integers(0, 255, (24, 32, 3), dtype=np.uint8),
                    "observation.images.global_rgb": rng.integers(0, 255, (24, 32, 3), dtype=np.uint8),
                    "observation.images.wrist_depth": rng.integers(0, 255, (24, 32, 3), dtype=np.uint8),
                    "observation.images.polar_depth": rng.integers(0, 255, (24, 32, 3), dtype=np.uint8),
                    "observation.images.global_depth": rng.integers(0, 255, (24, 32, 3), dtype=np.uint8),
                    "observation.images.polar_pol": pol,
                }
            )

        v_s = ConditionDatasetView(fake_ds, "S", episode_metadata=ep_meta)
        self.assertIn("observation.object_pose", v_s[0])
        self.assertNotIn("depth_clean", v_s[0])

        v_c1 = ConditionDatasetView(fake_ds, "C1", episode_metadata=ep_meta)
        self.assertNotIn("observation.object_pose", v_c1[0])
        self.assertNotIn("observation.images.polar_pol", v_c1[0])
        self.assertNotIn("depth_clean", v_c1[0])

        v_c3 = ConditionDatasetView(fake_ds, "C3", episode_metadata=ep_meta)
        v_c5 = ConditionDatasetView(fake_ds, "C5", episode_metadata=ep_meta)
        self.assertFalse(np.array_equal(v_c3[0]["observation.images.polar_pol"], v_c5[0]["observation.images.polar_pol"]))

    def test_analyze_results_paired_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            report = Path(tmp) / "analysis.md"
            for cond, p_glass in (("C1", 0.3), ("C3", 0.8)):
                for seed in (0, 1, 2):
                    d = root / "act" / cond / f"seed{seed}"
                    d.mkdir(parents=True)
                    recs = []
                    for pose_i in range(20):
                        for mat, prob in (("matte", 0.9), ("metal", 0.7), ("glass", p_glass)):
                            succ = (pose_i / 20.0) < prob
                            recs.append(
                                {
                                    "mesh": "bottle",
                                    "pose_seed": 90000 + pose_i,
                                    "material": mat,
                                    "success": succ,
                                    "failure_type": "success" if succ else "miss",
                                }
                            )
                    (d / "eval_results.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

            res = analyze_outputs(root, report, n_resamples=300)
            self.assertIn("act", res["policies"])
            text = report.read_text(encoding="utf-8")
            self.assertIn("C3 - C1", text)
            self.assertIn("+50.0pp", text)

    def test_expert_antipodal_and_physics_verify_local(self) -> None:
        if not JAR_DIR.is_dir():
            self.skipTest("scanned_objects_mini jar model not found")

        mesh, com_obj, _, _ = load_validated_mesh(JAR_DIR, scale=0.75, require_watertight=False)
        env = PolSimEnv(mesh_dir=JAR_DIR, material="matte", object_scale=0.75, seed=0)
        try:
            # Place upright jar right in center of workspace
            env.reset_seed(7, material="matte", object_pose=(np.array([0.0, 0.0, 0.005]), np.array([1, 0, 0, 0])), settle=True)
            cfg = ExpertConfig(
                n_surface_points=6000,
                top_k_verify=6,
                n_perturb_trials=5,
                required_successes=5,
                require_watertight=False,
            )
            plan = plan_verified_grasp(env, mesh, com_obj, seed=7, cfg=cfg)
            self.assertTrue(plan.success, f"Expert failed on upright jar: {plan.reason}, stats={plan.stats}")
            self.assertIsNotNone(plan.actions)
            self.assertEqual(plan.grasp.verification_successes, 5)
            self.assertGreaterEqual(plan.stats["nominal_lift_m"], 0.10)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
