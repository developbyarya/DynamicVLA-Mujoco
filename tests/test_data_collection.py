"""Unit and integration tests for `data_collection` (wrist_cam RGB-D + segmentation).

Compatible with both `python -m unittest` and `pytest`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_collection.collect_rgbd import (
    DEFAULT_COLLECTION_CONFIG_PATH,
    build_collection_plan,
    collect_dataset,
    parse_batch_size_opt,
    parse_max_objects_args,
)
from data_collection.io_utils import (
    RGBDEpisodeWriter,
    SEG_BACKGROUND,
    SEG_CONVEYOR,
    SEG_OBJECT_OFFSET,
    SEG_ROBOT,
    SEG_STATIC,
    colorize_depth,
    colorize_segmentation,
    depth_meters_to_uint16,
    has_ffmpeg,
    load_depth_mkv,
    load_episode,
    load_rgb_mp4,
    load_seg_mkv,
    rgbd_to_pointcloud,
    strip_gripper_depth,
    uint16_to_depth_meters,
)
from sim_config import DEFAULT_CONFIG_PATH, load_config


class TestCollectionConfigAndPlan(unittest.TestCase):
    def test_default_plan_keeps_conveyor_dimensions_untouched(self) -> None:
        base_cfg, _ = load_config(str(DEFAULT_CONFIG_PATH))
        plan = build_collection_plan(DEFAULT_COLLECTION_CONFIG_PATH)

        self.assertAlmostEqual(plan.locked_belt_length, float(base_cfg["conveyor"]["length"]))
        self.assertAlmostEqual(plan.locked_belt_width, float(base_cfg["conveyor"]["width"]))
        self.assertEqual([sc.max_objects for sc in plan.scenarios], [1, 3, 5, 10])
        self.assertTrue(plan.save_segmentation)
        self.assertTrue(plan.strip_gripper_from_depth)

    def test_cli_overrides_max_objects_and_timing(self) -> None:
        plan = build_collection_plan(
            DEFAULT_COLLECTION_CONFIG_PATH,
            cli_overrides={
                "max_objects": ["0,2", "7"],
                "episodes": 3,
                "duration": 5.0,
                "fps": 15.0,
                "motion": "sweep",
                "save_segmentation": False,
                "strip_gripper_from_depth": False,
            },
        )
        self.assertEqual([sc.max_objects for sc in plan.scenarios], [0, 2, 7])
        self.assertTrue(all(sc.episodes == 3 for sc in plan.scenarios))
        self.assertTrue(all(sc.duration == 5.0 for sc in plan.scenarios))
        self.assertEqual(plan.fps, 15.0)
        self.assertEqual(plan.motion, "sweep")
        self.assertFalse(plan.save_segmentation)
        self.assertFalse(plan.strip_gripper_from_depth)

    def test_rejects_conveyor_length_or_width_override_in_yaml(self) -> None:
        bad_configs = [
            "env_overrides:\n  belt_length: 2.0\n",
            "env_overrides:\n  belt_width: 0.8\n",
            "conveyor:\n  length: 2.0\n",
            "object_counts:\n  - max_objects: 3\n    belt_width: 0.9\n",
        ]
        for body in bad_configs:
            with tempfile.TemporaryDirectory() as tmp:
                cfg_path = Path(tmp) / "bad.yaml"
                cfg_path.write_text(body, encoding="utf-8")
                with self.assertRaises(ValueError):
                    build_collection_plan(cfg_path)

    def test_parsers(self) -> None:
        self.assertEqual(parse_max_objects_args(["1", "3,5", "10"]), [1, 3, 5, 10])
        self.assertEqual(parse_batch_size_opt("2"), (2, 2))
        self.assertEqual(parse_batch_size_opt("2,5"), (2, 5))
        self.assertEqual(parse_batch_size_opt([1, 4]), (1, 4))
        self.assertIsNone(parse_batch_size_opt(None))
        with self.assertRaises(ValueError):
            parse_max_objects_args(["-1"])
        with self.assertRaises(ValueError):
            parse_batch_size_opt("5,2")


class TestRGBDIOUtils(unittest.TestCase):
    def test_depth_quantization_roundtrip(self) -> None:
        depth_m = np.array([[0.1234, 0.5002, np.nan], [-0.5, 1.2500, np.inf]], dtype=np.float32)
        u16 = depth_meters_to_uint16(depth_m, depth_scale=0.001)
        self.assertEqual(u16.dtype, np.dtype("<u2"))
        self.assertEqual(int(u16[0, 0]), 123)
        self.assertEqual(int(u16[0, 1]), 500)
        self.assertEqual(int(u16[0, 2]), 0)
        self.assertEqual(int(u16[1, 0]), 0)
        self.assertEqual(int(u16[1, 1]), 1250)
        self.assertEqual(int(u16[1, 2]), 0)

        recovered = uint16_to_depth_meters(u16, depth_scale=0.001)
        self.assertAlmostEqual(float(recovered[1, 1]), 1.250, places=5)

    def test_strip_gripper_depth_and_seg_vis(self) -> None:
        depth = np.array([[0.10, 0.40], [0.45, 0.50]], dtype=np.float32)
        seg = np.array(
            [[SEG_ROBOT, SEG_CONVEYOR], [SEG_OBJECT_OFFSET, SEG_OBJECT_OFFSET + 1]],
            dtype=np.uint16,
        )
        stripped = strip_gripper_depth(depth, seg)
        self.assertEqual(float(stripped[0, 0]), 0.0)
        self.assertAlmostEqual(float(stripped[0, 1]), 0.40, places=6)
        self.assertAlmostEqual(float(stripped[1, 0]), 0.45, places=6)
        self.assertAlmostEqual(float(stripped[1, 1]), 0.50, places=6)

        vis = colorize_segmentation(seg)
        self.assertEqual(vis.shape, (2, 2, 3))
        self.assertEqual(vis.dtype, np.uint8)
        # Distinct colors for robot, conveyor, obj0, obj1
        self.assertFalse(np.array_equal(vis[0, 0], vis[0, 1]))
        self.assertFalse(np.array_equal(vis[1, 0], vis[1, 1]))

    def test_colorize_depth_gray(self) -> None:
        depth = np.array([[0.05, 0.775, 1.50, 0.0, np.nan]], dtype=np.float32)
        vis = colorize_depth(depth, depth_min_m=0.05, depth_max_m=1.50, colormap="gray")
        self.assertEqual(vis.shape, (1, 5, 3))
        self.assertEqual(vis.dtype, np.uint8)
        # Closer pixel is brighter when invert=True; zeroed/NaN pixels are black
        self.assertEqual(int(vis[0, 0, 0]), 255)
        self.assertEqual(int(vis[0, 2, 0]), 0)
        self.assertEqual(int(vis[0, 3, 0]), 0)
        self.assertEqual(int(vis[0, 4, 0]), 0)

    def test_rgbd_to_pointcloud_excludes_robot_and_filters_objects(self) -> None:
        h, w = 8, 8
        depth = np.full((h, w), 0.5, dtype=np.float32)
        rgb = np.full((h, w, 3), 255, dtype=np.uint8)
        seg = np.full((h, w), SEG_CONVEYOR, dtype=np.uint16)
        seg[0:2, :] = SEG_ROBOT          # 16 robot pixels
        seg[3:5, 3:5] = SEG_OBJECT_OFFSET  # 4 object pixels
        seg[7, 7] = SEG_BACKGROUND       # 1 background pixel
        intr = {"fx": 100.0, "fy": 100.0, "cx": 4.0, "cy": 4.0}

        pc_scene = rgbd_to_pointcloud(depth, intr, rgb=rgb, seg=seg, exclude_robot=True)
        # 64 - 16 robot - 1 background = 47 valid scene points
        self.assertEqual(pc_scene["xyz"].shape, (47, 3))
        self.assertEqual(pc_scene["points"].shape, (47, 6))
        self.assertFalse(np.any(pc_scene["seg"] == SEG_ROBOT))
        self.assertFalse(np.any(pc_scene["seg"] == SEG_BACKGROUND))

        pc_objs = rgbd_to_pointcloud(depth, intr, rgb=rgb, seg=seg, objects_only=True, num_points=16, rng=0)
        self.assertEqual(pc_objs["points"].shape, (16, 6))
        self.assertTrue(np.all(pc_objs["seg"] == SEG_OBJECT_OFFSET))

    @unittest.skipUnless(has_ffmpeg(), "ffmpeg required for lossless 16-bit video test")
    def test_episode_writer_and_reader_roundtrip_with_seg_and_stripping(self) -> None:
        w, h, t = 64, 48, 5
        rng = np.random.default_rng(42)
        rgb_frames = rng.integers(0, 256, size=(t, h, w, 3), dtype=np.uint8)
        depth_mm = rng.integers(100, 1800, size=(t, h, w), dtype=np.uint16)
        depth_frames = depth_mm.astype(np.float32) * 0.001

        seg_frames = np.full((t, h, w), SEG_CONVEYOR, dtype=np.uint16)
        seg_frames[:, 36:, :] = SEG_ROBOT
        seg_frames[:, 10:20, 10:20] = SEG_OBJECT_OFFSET
        seg_frames[:, 10:20, 30:40] = SEG_OBJECT_OFFSET + 3
        seg_frames[:, 0:4, :] = SEG_STATIC

        expected_stripped = depth_frames.copy()
        expected_stripped[seg_frames == SEG_ROBOT] = 0.0

        for fmt in ("mkv", "npz", "png", "both"):
            with tempfile.TemporaryDirectory() as tmp:
                ep_dir = Path(tmp) / f"ep_{fmt}"
                with RGBDEpisodeWriter(
                    episode_dir=ep_dir,
                    width=w,
                    height=h,
                    fps=10.0,
                    depth_format=fmt,
                    depth_scale=0.001,
                    save_depth_vis=True,
                    save_segmentation=True,
                    save_seg_vis=True,
                    strip_gripper_from_depth=True,
                    save_side_by_side=(fmt == "mkv"),
                ) as writer:
                    for k in range(t):
                        writer.write_frame(rgb_frames[k], depth_frames[k], seg=seg_frames[k])
                    files = dict(writer.files)

                meta = {
                    "camera": {"name": "wrist_cam", "width": w, "height": h, "fps": 10.0},
                    "depth": {"format": fmt, "scale_m_per_unit": 0.001},
                    "files": files,
                }
                (ep_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

                loaded = load_episode(ep_dir)
                self.assertEqual(loaded["rgb"].shape, (t, h, w, 3))
                self.assertEqual(loaded["depth_m"].shape, (t, h, w))
                self.assertIsNotNone(loaded["seg"])
                np.testing.assert_array_equal(loaded["seg"], seg_frames)
                np.testing.assert_allclose(loaded["depth_m"], expected_stripped, atol=1e-6)
                self.assertTrue(np.all(loaded["depth_m"][loaded["seg"] == SEG_ROBOT] == 0.0))

                rgb_direct = load_rgb_mp4(ep_dir / "rgb.mp4")
                self.assertEqual(rgb_direct.shape, (t, h, w, 3))
                if fmt in ("mkv", "both"):
                    depth_direct = load_depth_mkv(ep_dir / "depth.mkv", depth_scale=0.001)
                    seg_direct = load_seg_mkv(ep_dir / "seg.mkv")
                    np.testing.assert_allclose(depth_direct, expected_stripped, atol=1e-6)
                    np.testing.assert_array_equal(seg_direct, seg_frames)
                if fmt == "mkv":
                    # 3-panel preview: [RGB | Depth Vis | Seg Vis]
                    sbs = load_rgb_mp4(ep_dir / "rgbd_preview.mp4")
                    self.assertEqual(sbs.shape, (t, h, w * 3, 3))


class TestMuJoCoEndToEndCollection(unittest.TestCase):
    def test_collect_dataset_strips_gripper_and_backprojects_world_cloud(self) -> None:
        try:
            import mujoco  # noqa: F401
        except ImportError:
            self.skipTest("mujoco is not installed in this Python interpreter")

        base_cfg, _ = load_config(str(DEFAULT_CONFIG_PATH))
        expected_len = float(base_cfg["conveyor"]["length"])
        expected_wid = float(base_cfg["conveyor"]["width"])

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "dataset"
            plan = build_collection_plan(
                DEFAULT_COLLECTION_CONFIG_PATH,
                cli_overrides={
                    "output_dir": str(out_dir),
                    "max_objects": ["1", "4"],
                    "episodes": 1,
                    "warmup_seconds": 6.0,
                    "duration": 0.4,
                    "fps": 10.0,
                    "width": 160,
                    "height": 120,
                    "motion": "home",
                    "batch_size": "2,3",
                    "spawn_interval": 2.0,
                    "depth_format": "both" if has_ffmpeg() else "npz",
                    "save_depth_vis": True,
                    "save_segmentation": True,
                    "save_seg_vis": True,
                    "strip_gripper_from_depth": True,
                },
            )
            manifest_path = collect_dataset(plan)
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            self.assertEqual(manifest["total_episodes"], 2)
            self.assertAlmostEqual(manifest["conveyor"]["length"], expected_len)
            self.assertAlmostEqual(manifest["conveyor"]["width"], expected_wid)
            self.assertTrue(manifest["conveyor"]["untouched_dimensions"])
            self.assertTrue(manifest["camera"]["strip_gripper_from_depth"])

            for expected_max_obj, sc_name in ((1, "max_obj_01"), (4, "max_obj_04")):
                ep_dir = out_dir / sc_name / "ep_000"
                loaded = load_episode(ep_dir)
                meta = loaded["metadata"]
                seg = loaded["seg"]
                depth_m = loaded["depth_m"]
                tele = loaded["telemetry"]

                self.assertEqual(meta["objects"]["max_objects"], expected_max_obj)
                self.assertEqual(meta["objects"]["n_pool"], expected_max_obj)
                self.assertAlmostEqual(meta["conveyor"]["length"], expected_len)
                self.assertAlmostEqual(meta["conveyor"]["width"], expected_wid)
                self.assertEqual(loaded["rgb"].shape, (4, 120, 160, 3))
                self.assertEqual(depth_m.shape, (4, 120, 160))
                self.assertIsNotNone(seg)
                self.assertEqual(seg.shape, (4, 120, 160))
                self.assertLessEqual(int(tele["n_active"].max()), expected_max_obj)

                # Gripper is visible in wrist_cam segmentation AND completely zeroed in depth
                robot_mask = seg == SEG_ROBOT
                self.assertGreater(int(robot_mask.sum()), 0)
                self.assertTrue(np.all(depth_m[robot_mask] == 0.0))

                # Conveyor belt is visible and remains valid in stripped depth
                belt_mask = seg == SEG_CONVEYOR
                self.assertGreater(int(belt_mask.sum()), 0)
                self.assertTrue(np.all(depth_m[belt_mask] > 0.20))

                # Verify world-frame pointcloud geometry aligns with the actual conveyor belt
                pc = rgbd_to_pointcloud(
                    depth_m=depth_m[0],
                    intrinsics=meta["camera"]["intrinsics"],
                    rgb=loaded["rgb"][0],
                    seg=seg[0],
                    exclude_robot=True,
                    cam_xpos=tele["cam_xpos"][0],
                    cam_xmat=tele["cam_xmat"][0],
                )
                self.assertFalse(np.any(pc["seg"] == SEG_ROBOT))
                belt_pts = pc["xyz"][pc["seg"] == SEG_CONVEYOR]
                self.assertGreater(belt_pts.shape[0], 100)
                # Belt top surface is at z=0.0, side rails reach z=0.08
                self.assertGreater(float(belt_pts[:, 2].min()), -0.05)
                self.assertLess(float(belt_pts[:, 2].max()), 0.12)
                self.assertLess(float(np.abs(belt_pts[:, 0]).max()), expected_len / 2 + 0.05)
                self.assertLess(float(np.abs(belt_pts[:, 1]).max()), expected_wid / 2 + 0.05)


if __name__ == "__main__":
    unittest.main()
