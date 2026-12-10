"""CPU-only unit tests for Plan C (SmolVLA) condition views, HSV encoding, manifest, and guards."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from polgrasp.manifest import Manifest, create_planc_manifest
from polgrasp.vla_data import (
    VLA_CONDITION_SPECS,
    _build_v5_donor_map,
    assert_safe_vla_augmentations,
    build_vla_rename_map,
    encode_pol_hsv_rgb,
)
from polgrasp.vla_eval import build_vla_obs_from_pol_env
from polgrasp.vla_train import build_smolvla_train_cmd


class TestPlanCVLA(unittest.TestCase):
    def test_camera_rename_maps_fixed_slots(self) -> None:
        expected_polar = {
            "V1": "observation.images.polar_rgb",
            "V3a": "observation.images.polar_pol",
            "V3b": "observation.images.polar_pol_hsv",
            "V5": "observation.images.polar_pol",
        }
        for cond, pkey in expected_polar.items():
            rm = build_vla_rename_map(cond)
            self.assertEqual(rm["observation.images.wrist_rgb"], "observation.images.camera1")
            self.assertEqual(rm[pkey], "observation.images.camera2")
            self.assertEqual(rm["observation.images.global_rgb"], "observation.images.camera3")
            self.assertEqual(len(rm), 3)

    def test_v3b_hsv_encoding_continuity_and_intensity(self) -> None:
        # Test AoLP wrap-around continuity: theta=0 deg vs theta=179.5 deg -> 2*theta=0 vs 359 deg
        def make_pol(dolp: float, theta_deg: float) -> np.ndarray:
            rad = np.deg2rad(2.0 * theta_deg)
            ch0 = int(round(dolp * 255))
            ch1 = int(round((0.5 * np.sin(rad) + 0.5) * 255))
            ch2 = int(round((0.5 * np.cos(rad) + 0.5) * 255))
            return np.full((8, 8, 3), [ch0, ch1, ch2], dtype=np.uint8)

        rgb_bright = np.full((8, 8, 3), 200, dtype=np.uint8)
        rgb_dark = np.full((8, 8, 3), 40, dtype=np.uint8)

        hsv_0 = encode_pol_hsv_rgb(make_pol(1.0, 0.0), rgb_bright)
        hsv_1795 = encode_pol_hsv_rgb(make_pol(1.0, 179.5), rgb_bright)
        # No color-wheel jump across 180-deg AoLP wrap-around
        diff_wrap = np.abs(hsv_0.astype(np.int32) - hsv_1795.astype(np.int32)).max()
        self.assertLessEqual(diff_wrap, 8)

        # DoLP = 0 -> grayscale matching luminance V
        hsv_unpol = encode_pol_hsv_rgb(make_pol(0.0, 45.0), rgb_bright)
        self.assertTrue(np.allclose(hsv_unpol[..., 0], hsv_unpol[..., 1], atol=1))
        self.assertTrue(np.allclose(hsv_unpol[..., 1], hsv_unpol[..., 2], atol=1))
        self.assertAlmostEqual(float(hsv_unpol.mean()), 200.0, delta=2.0)

        # Intensity V (= max channel in HSV->RGB) scales proportionally with polar_rgb luminance
        hsv_dark = encode_pol_hsv_rgb(make_pol(0.8, 30.0), rgb_dark)
        self.assertAlmostEqual(float(hsv_0.max()), 200.0, delta=2.0)
        self.assertAlmostEqual(float(hsv_dark.max()), 40.0, delta=2.0)
        self.assertGreater(float(hsv_0.max()), float(hsv_dark.max()) * 4.0)

    def test_v5_donor_map_strictly_different_pose_seeds(self) -> None:
        ep_meta = {}
        eid = 0
        for mesh in ("2-bottle3", "38-glass5"):
            for seed in range(100, 120):
                for mat in ("matte", "metal", "glass"):
                    ep_meta[eid] = {"mesh": mesh, "seed": seed, "material": mat}
                    eid += 1
        dmap = _build_v5_donor_map(ep_meta, shuffle_seed=2026)
        self.assertEqual(len(dmap), len(ep_meta))
        for src_e, dst_e in dmap.items():
            self.assertNotEqual(ep_meta[src_e]["seed"], ep_meta[dst_e]["seed"])
            self.assertEqual(ep_meta[src_e]["mesh"], ep_meta[dst_e]["mesh"])
            self.assertEqual(ep_meta[src_e]["material"], ep_meta[dst_e]["material"])

    def test_augmentation_guard_blocks_polar_color_jitter(self) -> None:
        assert_safe_vla_augmentations({"augmentation": {"enable": False}})
        with self.assertRaises(ValueError):
            assert_safe_vla_augmentations(
                {"image_transforms": {"enable": True, "tfs": {"brightness": {"type": "ColorJitter"}}}}
            )
        # Allowed ONLY when polar slot is explicitly excluded
        assert_safe_vla_augmentations(
            {
                "image_transforms": {
                    "enable": True,
                    "tfs": {"brightness": {"type": "ColorJitter"}},
                    "exclude_keys": ["observation.images.camera2"],
                }
            }
        )

    def test_vla_obs_builder_and_no_privileged_state(self) -> None:
        obs = {
            "observation.state": np.arange(8, dtype=np.float32),
            "object_pose": np.ones(7, dtype=np.float32),
            "cameras": {
                "wrist": {"rgb": np.full((16, 16, 3), 10, dtype=np.uint8)},
                "polar": {
                    "rgb": np.full((16, 16, 3), 100, dtype=np.uint8),
                    "pol_img": np.full((16, 16, 3), [180, 200, 128], dtype=np.uint8),
                },
                "global": {"rgb": np.full((16, 16, 3), 20, dtype=np.uint8)},
            },
        }
        donor = np.full((16, 16, 3), [50, 90, 210], dtype=np.uint8)
        for cond in VLA_CONDITION_SPECS:
            out = build_vla_obs_from_pol_env(obs, cond, donor_polar_pol=donor if cond == "V5" else None)
            self.assertNotIn("object_pose", out)
            self.assertNotIn("observation.object_pose", out)
            self.assertEqual(out["observation.state"].shape, (8,))
            self.assertEqual(out["task"], "pick up the object")
            if cond == "V1":
                self.assertTrue(np.array_equal(out["observation.images.camera2"], obs["cameras"]["polar"]["rgb"]))
            elif cond == "V3a":
                self.assertTrue(np.array_equal(out["observation.images.camera2"], obs["cameras"]["polar"]["pol_img"]))
            elif cond == "V5":
                self.assertTrue(np.array_equal(out["observation.images.camera2"], donor))
        with self.assertRaises(ValueError):
            build_vla_obs_from_pol_env(obs, "V5", donor_polar_pol=None)

    def test_planc_manifest_and_train_cmd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "vla_manifest.json"
            m = create_planc_manifest(mpath, seeds=(0,), include_encoder_factor=True, better_v3_condition="V3b")
            reloaded = Manifest.load(mpath)
            ids = [r.run_id for r in reloaded.runs]
            self.assertEqual(
                ids,
                [
                    "smolvla_V1_frozen_s0",
                    "smolvla_V3a_frozen_s0",
                    "smolvla_V3b_frozen_s0",
                    "smolvla_V5_frozen_s0",
                    "smolvla_V1_trainable_s0",
                    "smolvla_V3b_trainable_s0",
                ],
            )
            self.assertEqual(reloaded.get("smolvla_V1_frozen_s0").encoder, "frozen")
            self.assertEqual(reloaded.get("smolvla_V3b_trainable_s0").encoder, "trainable")

            cmd = build_smolvla_train_cmd(
                dataset_root=Path(td) / "view_V3b",
                output_dir=Path(td) / "out",
                condition="V3b",
                vla_cfg={
                    "policies": {
                        "smolvla": {
                            "batch_size": 32,
                            "steps": 20000,
                            "save_freq": 2500,
                            "freeze_vision_flag": "policy.freeze_vision_encoder",
                        }
                    }
                },
                seed=0,
                encoder="trainable",
            )
            joined = " ".join(cmd)
            self.assertIn("--policy.path=lerobot/smolvla_base", joined)
            self.assertIn("observation.images.polar_pol_hsv", joined)
            self.assertIn("observation.images.camera2", joined)
            self.assertIn("--policy.freeze_vision_encoder=false", joined)


if __name__ == "__main__":
    unittest.main()
