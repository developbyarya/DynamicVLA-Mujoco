"""Lightweight unit tests for YAML config loading, policy factory, DynamicVLAPolicy, and Pi05Policy.

Runs with mock backends (no GPU, no checkpoint downloads, no policy server required).
Compatible with both ``python -m unittest`` and ``pytest``.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from policies.base import BaseVLAPolicy
from policies.dynamic_vla_policy import DynamicVLAPolicy
from policies.factory import create_policy
from policies.pi05_policy import Pi05Policy
from sim_config import DEFAULT_CONFIG_PATH, load_config, load_runtime_config

DEFAULT_YAML = PROJECT_ROOT / "configs" / "default.yaml"
DYNAMIC_VLA_YAML = PROJECT_ROOT / "configs" / "dynamic_vla.yaml"
PI05_DROID_YAML = PROJECT_ROOT / "configs" / "pi05_droid.yaml"


def _make_mock_obs(
    joint_pos: np.ndarray | None = None,
    gripper_pos: float = 0.0,
    width: int = 320,
    height: int = 240,
    dt_ctrl: float = 1.0 / 15.0,
) -> dict:
    """Create a synthetic observation matching ``ConveyorEnv.get_observation``."""
    # Gradient images so vertical flips are trivially detectable
    grad_row = np.linspace(0, 255, height, dtype=np.uint8)[:, None, None]
    wrist = np.broadcast_to(grad_row, (height, width, 3)).copy()
    opst = np.broadcast_to(255 - grad_row, (height, width, 3)).copy()
    grad_corner = np.linspace(0, 255, 360, dtype=np.uint8)[:, None, None]
    corner = np.broadcast_to(255 - grad_corner, (360, 640, 3)).copy()

    q = (
        np.array([0.0, -0.05, 0.0, -2.25, 0.0, 2.20, np.pi / 4], dtype=np.float32)
        if joint_pos is None
        else np.asarray(joint_pos, dtype=np.float32)
    )
    # Well-conditioned mock 6x7 Jacobian
    jac = np.zeros((6, 7), dtype=np.float64)
    for i in range(6):
        jac[i, i] = 0.5
    jac[0, 6] = 0.1

    return {
        "images": {
            "wrist_cam": wrist,
            "opst_cam": opst,
            "corner_cam": corner,
        },
        "state": {
            "joint_pos": q,
            "joint_vel": np.zeros(7, dtype=np.float32),
            "gripper_pos": float(gripper_pos),
            "gripper_ctrl": 0.0,
            "ee_pos": np.array([0.46, 0.0, 0.38], dtype=np.float32),
            "ee_quat": np.array([0.008583, 0.921765, 0.020404, 0.387116], dtype=np.float32),
            "ee_pos_world": np.array([0.0, 0.01, 0.38], dtype=np.float32),
            "tcp_pos_world": np.array([0.0, 0.01, 0.376], dtype=np.float32),
            "tcp_quat_world": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "base_pos": np.array([0.0, -0.45, 0.0], dtype=np.float32),
            "base_quat": np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], dtype=np.float32),
            "jacobian": jac,
        },
        "joint_limits": (
            np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float32),
            np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float32),
        ),
        "sim_time": 0.0,
        "step_idx": 0,
        "dt_ctrl": float(dt_ctrl),
        "dt_scale": 1.0,
    }


class MockOpenPIClient:
    """Mock OpenPI WebSocket client that records inputs and returns deterministic chunks."""

    def __init__(self, chunk: np.ndarray) -> None:
        self.chunk = np.asarray(chunk, dtype=np.float32)
        self.calls: list[dict] = []

    def infer(self, obs: dict) -> dict:
        self.calls.append(obs)
        return {"actions": self.chunk.copy()}


class TestPolicyFactoryAndYAML(unittest.TestCase):
    def test_load_default_yaml_pi05(self) -> None:
        self.assertEqual(DEFAULT_CONFIG_PATH, DEFAULT_YAML)
        self.assertFalse((PROJECT_ROOT / "sim_config.toml").exists())

        env_cfg, _ = load_config(None)
        self.assertEqual(env_cfg["simulation"]["timestep"], 0.002)
        self.assertEqual(env_cfg["robot"]["gripper"]["type"], "robotiq_2f85")
        self.assertEqual(env_cfg["policy"]["type"], "pi05")

        cfg, _ = load_runtime_config(DEFAULT_YAML)
        self.assertEqual(cfg["policy"]["type"], "pi05")
        self.assertEqual(cfg["sim"]["control_hz"], 15)
        self.assertEqual(cfg["policy"]["pi05"]["backend"], "openpi_client")
        self.assertEqual(cfg["policy"]["pi05"]["checkpoint_profile"], "droid_jointvel")
        self.assertEqual(cfg["policy"]["pi05"]["action_space"], "joint_vel")
        self.assertEqual(cfg["policy"]["pi05"]["replan_steps"], 8)
        self.assertEqual(cfg["policy"]["pi05"]["action_clip"], 1.0)
        self.assertEqual(cfg["policy"]["pi05"]["gripper_binarize_threshold"], 0.5)
        self.assertEqual(cfg["policy"]["pi05"]["cameras"]["exterior"]["sim_key"], "corner_cam")
        self.assertEqual(cfg["policy"]["pi05"]["cameras"]["wrist"]["sim_key"], "wrist_cam")

        policy = create_policy(cfg)
        self.assertIsInstance(policy, BaseVLAPolicy)
        self.assertIsInstance(policy, Pi05Policy)
        self.assertEqual(policy.replan_steps, 8)
        self.assertEqual(policy.action_space, "joint_vel")
        self.assertEqual(policy.required_cameras(), ["corner_cam", "wrist_cam"])

    def test_load_dynamic_vla_yaml_with_extends(self) -> None:
        cfg, _ = load_runtime_config(DYNAMIC_VLA_YAML)
        self.assertEqual(cfg["policy"]["type"], "dynamic_vla")
        self.assertEqual(cfg["sim"]["control_hz"], 25)
        self.assertEqual(cfg["policy"]["dynamic_vla"]["backend"], "zmq")

        policy = create_policy(cfg)
        self.assertIsInstance(policy, BaseVLAPolicy)
        self.assertIsInstance(policy, DynamicVLAPolicy)
        self.assertEqual(policy.required_cameras(), ["wrist_cam", "opst_cam"])

    def test_load_pi05_droid_yaml_and_backend_aliases(self) -> None:
        cfg, _ = load_runtime_config(PI05_DROID_YAML)
        self.assertEqual(cfg["policy"]["type"], "pi05")
        self.assertEqual(cfg["policy"]["pi05"]["backend"], "openpi_client")
        self.assertEqual(cfg["policy"]["pi05"]["policy_config"], "pi05_droid")
        self.assertEqual(cfg["policy"]["pi05"]["checkpoint_profile"], "droid_jointvel")
        self.assertEqual(cfg["policy"]["pi05"]["action_space"], "joint_vel")

        policy = create_policy(cfg)
        self.assertIsInstance(policy, Pi05Policy)
        self.assertEqual(policy.backend, "openpi_client")

        # Verify 'openpi' alias resolves cleanly to 'openpi_client'
        alias_cfg = {"policy": {"type": "pi05", "pi05": {"backend": "openpi"}}}
        p_alias = create_policy(alias_cfg)
        self.assertIsInstance(p_alias, Pi05Policy)
        self.assertEqual(p_alias.backend, "openpi_client")

        # Verify 'lerobot' backend remains supported via config
        lr_cfg = {
            "policy": {
                "type": "pi05",
                "pi05": {"backend": "lerobot", "pretrained_path": "lerobot/pi05_base"},
            }
        }
        p_lr = create_policy(lr_cfg)
        self.assertIsInstance(p_lr, Pi05Policy)
        self.assertEqual(p_lr.backend, "lerobot")

    def test_factory_switches_policy_type_without_code_change(self) -> None:
        cfg, _ = load_runtime_config(DEFAULT_YAML)
        cfg["policy"]["type"] = "dynamic_vla"
        p_dvla = create_policy(cfg)
        self.assertIsInstance(p_dvla, DynamicVLAPolicy)

        cfg["policy"]["type"] = "pi05"
        p_pi05 = create_policy(cfg)
        self.assertIsInstance(p_pi05, Pi05Policy)

    def test_factory_rejects_unknown_policy_type(self) -> None:
        with self.assertRaises(ValueError):
            create_policy({"policy": {"type": "nonexistent_vla"}})


class TestPi05PolicyMockBackend(unittest.TestCase):
    def test_replan_steps_queue_and_reset(self) -> None:
        cfg, _ = load_runtime_config(DEFAULT_YAML)
        cfg["policy"]["pi05"]["replan_steps"] = 5
        cfg["policy"]["pi05"]["max_step_delta"] = 1.0  # avoid clamping small test steps

        obs = _make_mock_obs(dt_ctrl=0.1)
        q0 = obs["state"]["joint_pos"]
        # 12-step pi05_droid joint_vel chunk (vel in [-1, 1] rad/s, gripper in [0, 1])
        chunk = np.zeros((12, 8), dtype=np.float32)
        for i in range(12):
            chunk[i, :7] = 0.1 * (i + 1)
            chunk[i, 7] = 0.2 if i < 4 else 0.8

        mock_client = MockOpenPIClient(chunk)
        policy = create_policy(cfg, client=mock_client)
        policy.reset()

        # First 5 steps should consume from the first chunk (only 1 inference call)
        actions = []
        for step in range(5):
            act = policy.act(obs, "pick up the bottle")
            self.assertEqual(act.shape, (8,))
            self.assertEqual(act.dtype, np.float32)
            self.assertEqual(policy.infer_count, 1)
            self.assertEqual(policy.queue_length, 4 - step)
            actions.append(act)

        # Verify joint_vel integration (q0 + vel * 0.1) and gripper binarization (> 0.5 -> 1.0)
        np.testing.assert_allclose(actions[0][:7], q0 + 0.01, atol=1e-5)
        np.testing.assert_allclose(actions[4][:7], q0 + 0.05, atol=1e-5)
        self.assertAlmostEqual(float(actions[0][7]), 0.0, places=5)
        self.assertAlmostEqual(float(actions[4][7]), 1.0, places=5)

        # 6th step triggers a replan
        act6 = policy.act(obs, "pick up the bottle")
        self.assertEqual(policy.infer_count, 2)
        self.assertEqual(policy.queue_length, 4)
        np.testing.assert_allclose(act6[:7], q0 + 0.01, atol=1e-5)

        # reset() empties queue so next act() immediately replans
        policy.reset()
        self.assertEqual(policy.queue_length, 0)
        policy.act(obs, "pick up the bottle")
        self.assertEqual(policy.infer_count, 3)

    def test_observation_adapter_camera_mapping_flip_and_resize(self) -> None:
        cfg, _ = load_runtime_config(DEFAULT_YAML)
        cfg["policy"]["pi05"]["cameras"]["exterior"]["flip_vertical"] = True
        cfg["policy"]["pi05"]["cameras"]["wrist"]["flip_vertical"] = False
        cfg["policy"]["pi05"]["image_size"] = [224, 224]

        obs = _make_mock_obs(gripper_pos=0.25)
        chunk = np.zeros((5, 8), dtype=np.float32)
        mock_client = MockOpenPIClient(chunk)
        policy = create_policy(cfg, client=mock_client)
        policy.act(obs, "grasp the cup")

        self.assertEqual(len(mock_client.calls), 1)
        sent = mock_client.calls[0]
        self.assertEqual(sent["prompt"], "grasp the cup")
        self.assertIn("observation/exterior_image_1_left", sent)
        self.assertIn("observation/wrist_image_left", sent)
        self.assertEqual(sent["observation/exterior_image_1_left"].shape, (224, 224, 3))
        self.assertEqual(sent["observation/exterior_image_1_left"].dtype, np.uint8)
        self.assertEqual(sent["observation/joint_position"].shape, (7,))
        self.assertEqual(sent["observation/gripper_position"].shape, (1,))
        self.assertAlmostEqual(float(sent["observation/gripper_position"][0]), 0.25, places=5)

        # Check vertical flip actually inverted exterior image top vs bottom
        ext_img = sent["observation/exterior_image_1_left"]
        # Raw corner_cam (640x360) is padded into 224x224 (letterbox height = 126, rows 49..175)
        # Raw gradient goes 255 (top) -> 0 (bottom); after vertical flip, row 60 < row 160
        self.assertLess(int(ext_img[60, 112, 0]), int(ext_img[160, 112, 0]))
        self.assertIn("exterior", policy.get_last_model_images())
        self.assertIn("wrist", policy.get_last_model_images())

    def test_safety_clamping_max_step_delta_and_joint_limits(self) -> None:
        cfg, _ = load_runtime_config(DEFAULT_YAML)
        cfg["policy"]["pi05"]["checkpoint_profile"] = "droid_jointpos"
        cfg["policy"]["pi05"]["action_space"] = "joint_pos"
        cfg["policy"]["pi05"]["max_step_delta"] = 0.15
        cfg["policy"]["pi05"]["invert_gripper"] = True

        obs = _make_mock_obs()
        q0 = obs["state"]["joint_pos"]
        # Extreme jump request (+10 rad on all joints, gripper=0.0 -> inverted to 1.0)
        extreme_chunk = np.full((3, 8), 10.0, dtype=np.float32)
        extreme_chunk[:, 7] = 0.0

        policy = create_policy(cfg, client=MockOpenPIClient(extreme_chunk))
        act = policy.act(obs, "test safety")

        self.assertEqual(act.shape, (8,))
        deltas = np.abs(act[:7] - q0)
        self.assertTrue(np.all(deltas <= 0.15 + 1e-6), f"Deltas exceeded limit: {deltas}")
        lo, hi = obs["joint_limits"]
        self.assertTrue(np.all(act[:7] >= lo - 1e-6) and np.all(act[:7] <= hi + 1e-6))
        self.assertAlmostEqual(float(act[7]), 1.0, places=5)

    def test_droid_velocity_action_clip(self) -> None:
        cfg, _ = load_runtime_config(DEFAULT_YAML)
        obs = _make_mock_obs(dt_ctrl=0.1)
        q0 = obs["state"]["joint_pos"]
        # Raw velocity +5.0 rad/s should be clipped to action_clip=1.0 -> dq = 1.0 * 0.1 = 0.1 rad
        overshoot_chunk = np.array([[5.0, -5.0, 5.0, -5.0, 5.0, 5.0, 5.0, 0.75]], dtype=np.float32)
        policy = create_policy(cfg, client=MockOpenPIClient(overshoot_chunk))
        act = policy.act(obs, "test droid clip")
        expected_q = q0 + np.array([0.1, -0.1, 0.1, -0.1, 0.1, 0.1, 0.1], dtype=np.float32)
        np.testing.assert_allclose(act[:7], expected_q, atol=1e-5)
        self.assertAlmostEqual(float(act[7]), 1.0, places=5)

    def test_joint_vel_and_delta_eef_action_spaces(self) -> None:
        obs = _make_mock_obs(dt_ctrl=0.1)
        q0 = obs["state"]["joint_pos"]

        # 1) joint_vel: dq = 0.5 rad/s * 0.1 s = 0.05 rad
        vel_cfg = {
            "policy": {
                "type": "pi05",
                "pi05": {
                    "backend": "openpi_client",
                    "checkpoint_profile": "droid_jointvel",
                    "action_space": "joint_vel",
                    "replan_steps": 2,
                    "max_step_delta": 0.15,
                },
            }
        }
        vel_chunk = np.array([[0.5, 0.5, 0.5, -0.5, 0.5, 0.5, 0.5, 0.8]], dtype=np.float32)
        p_vel = create_policy(vel_cfg, client=MockOpenPIClient(vel_chunk))
        act_vel = p_vel.act(obs, "move velocity")
        self.assertEqual(act_vel.shape, (8,))
        expected_q = q0 + np.array([0.05, 0.05, 0.05, -0.05, 0.05, 0.05, 0.05], dtype=np.float32)
        np.testing.assert_allclose(act_vel[:7], expected_q, atol=1e-5)
        self.assertAlmostEqual(float(act_vel[7]), 0.8, places=5)

        # 2) delta_eef (LIBERO 7-D action: [dx,dy,dz,drx,dry,drz,grip in [-1,1]])
        eef_cfg = {
            "policy": {
                "type": "pi05",
                "pi05": {
                    "backend": "openpi_client",
                    "checkpoint_profile": "libero",
                    "action_space": "delta_eef",
                    "replan_steps": 2,
                    "max_step_delta": 0.15,
                    "cameras": {
                        "exterior": {"sim_key": "opst_cam", "model_key": "observation/image", "flip_vertical": False},
                        "wrist": {"sim_key": "wrist_cam", "model_key": "observation/wrist_image", "flip_vertical": False},
                    },
                },
            }
        }
        eef_chunk = np.array([[0.02, 0.0, -0.01, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        mock_eef = MockOpenPIClient(eef_chunk)
        p_eef = create_policy(eef_cfg, client=mock_eef)
        act_eef = p_eef.act(obs, "libero task")
        self.assertEqual(act_eef.shape, (8,))
        self.assertIn("observation/state", mock_eef.calls[0])
        self.assertEqual(mock_eef.calls[0]["observation/state"].shape, (8,))
        self.assertAlmostEqual(float(act_eef[7]), 1.0, places=5)
        self.assertFalse(np.allclose(act_eef[:7], q0))


class TestDynamicVLAPolicyBackwardCompat(unittest.TestCase):
    def test_dynamic_vla_payload_and_action_translation(self) -> None:
        cfg, _ = load_runtime_config(DYNAMIC_VLA_YAML)
        obs = _make_mock_obs()
        recorded: list[dict] = []

        def mock_dvla(payload: dict) -> dict:
            recorded.append(payload)
            # Return 2-step EEF pose chunk [x,y,z,qw,qx,qy,qz,grip]
            # step 0: grip=+1.0 (open -> 0.0), step 1: grip=-1.0 (closed -> 1.0)
            return {
                "actions": np.array(
                    [
                        [0.48, 0.02, 0.36, 0.008583, 0.921765, 0.020404, 0.387116, 1.0],
                        [0.48, 0.02, 0.36, 0.008583, 0.921765, 0.020404, 0.387116, -1.0],
                    ],
                    dtype=np.float32,
                )
            }

        policy = create_policy(cfg, client=mock_dvla)
        policy.reset()
        act0 = policy.act(obs, "pick up the apple.")
        act1 = policy.act(obs, "pick up the apple.")

        self.assertEqual(len(recorded), 1)
        payload = recorded[0]
        self.assertEqual(payload["task"], "pick up the apple.")
        self.assertEqual(payload["observation.images.wrist_cam"].shape, (1, 360, 480, 3))
        self.assertEqual(payload["observation.images.opst_cam"].shape, (1, 360, 480, 3))
        self.assertEqual(payload["observation.state"]["end_effector"]["pos"].shape, (1, 3))
        self.assertEqual(payload["observation.state"]["end_effector"]["quat"].shape, (1, 4))

        self.assertEqual(act0.shape, (8,))
        self.assertAlmostEqual(float(act0[7]), 0.0, places=5)  # open
        self.assertAlmostEqual(float(act1[7]), 1.0, places=5)  # closed


class TestCornerCamera(unittest.TestCase):
    def test_corner_cam_droid_sweet_spot_left_and_right(self) -> None:
        from dynamicvla_cams import compute_corner_camera_pose

        cfg, _ = load_config(DEFAULT_YAML)

        # Default left corner (conveyor 1.0m x 0.5m, base_y_offset=-0.2m)
        pos_l, quat_l, fovy_l = compute_corner_camera_pose(cfg)
        np.testing.assert_allclose(pos_l, [0.15, 0.60, 0.55], atol=1e-6)
        self.assertAlmostEqual(fovy_l, 68.0, places=5)

        # Verify zero roll, pitch ~34.1 deg down, yaw ~59.7 deg from +X
        w, x, y, z = quat_l
        R = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        right_axis = R[:, 0]
        up_axis = R[:, 1]
        forward_axis = -R[:, 2]

        # Zero roll: camera +X axis lies strictly in horizontal plane (z == 0) and +Y points up
        self.assertAlmostEqual(float(right_axis[2]), 0.0, places=6)
        self.assertGreater(float(up_axis[2]), 0.0)

        pitch_deg = float(np.rad2deg(np.arcsin(-forward_axis[2])))
        yaw_deg = float(np.rad2deg(np.arctan2(abs(forward_axis[1]), forward_axis[0])))
        self.assertAlmostEqual(pitch_deg, 34.08, delta=0.2)
        self.assertAlmostEqual(yaw_deg, 59.74, delta=0.2)

        # Switch side -> "right" mirrors Y to -0.60
        cfg["camera"]["corner"]["side"] = "right"
        pos_r, quat_r, _ = compute_corner_camera_pose(cfg)
        np.testing.assert_allclose(pos_r, [0.15, -0.60, 0.55], atol=1e-6)
        self.assertEqual(len(quat_r), 4)

        # Adapts dynamically to custom conveyor length & width
        cfg["conveyor"]["length"] = 1.4
        cfg["conveyor"]["width"] = 0.6
        cfg["camera"]["corner"]["side"] = "left"
        pos_scaled, _, _ = compute_corner_camera_pose(cfg)
        np.testing.assert_allclose(pos_scaled, [0.15, 0.80, 0.55], atol=1e-6)

    def test_corner_cam_mujoco_render_16_9_and_fov(self) -> None:
        try:
            import mujoco
        except ImportError:
            self.skipTest("mujoco is not installed in this Python interpreter")

        import sim

        env = sim.ConveyorEnv(config=DEFAULT_YAML)
        try:
            env.reset()
            self.assertIn("corner_cam", env.camera_names)
            cam_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "corner_cam")
            self.assertGreaterEqual(cam_id, 0)
            self.assertAlmostEqual(float(env.model.cam_fovy[cam_id]), 68.0, places=4)

            # Native 16:9 ZED 2i resolution (640x360) -> HFOV ~= 100.35 deg
            rgb = env.render("corner_cam")
            self.assertEqual(rgb.shape, (360, 640, 3))
            self.assertEqual(rgb.dtype, np.uint8)

            intr = env.get_camera_intrinsics("corner_cam")
            hfov_deg = float(np.rad2deg(2.0 * np.arctan((640.0 / 2.0) / intr["fx"])))
            self.assertTrue(100.0 <= hfov_deg <= 110.0, f"Unexpected HFOV: {hfov_deg:.2f} deg")

            # Verify get_observation preserves 16:9 for corner_cam and 4:3 for wrist_cam
            obs = env.get_observation(cameras=["corner_cam", "wrist_cam"], width=480, height=360)
            self.assertEqual(obs["images"]["corner_cam"].shape, (360, 640, 3))
            self.assertEqual(obs["images"]["wrist_cam"].shape, (360, 480, 3))

            # Verify save_camera_snapshots writes every active camera PNG with expected sizes
            from PIL import Image

            with tempfile.TemporaryDirectory() as tmpdir:
                saved = sim.save_camera_snapshots(
                    env,
                    cameras=["corner_cam", "wrist_cam"],
                    output_dir=tmpdir,
                    width=480,
                    height=360,
                )
                self.assertEqual([p.name for p in saved], ["corner_cam.png", "wrist_cam.png"])
                with Image.open(saved[0]) as im_corner:
                    self.assertEqual(im_corner.size, (640, 360))
                with Image.open(saved[1]) as im_wrist:
                    self.assertEqual(im_wrist.size, (480, 360))
        finally:
            env.close()


class TestSimIntegration(unittest.TestCase):
    def test_substeps_and_cli_overrides_and_headless_loop(self) -> None:
        try:
            import mujoco  # noqa: F401
        except ImportError:
            self.skipTest("mujoco is not installed in this Python interpreter")

        import sim

        self.assertEqual(sim.compute_substeps(15, 0.002), 33)
        self.assertEqual(sim.compute_substeps(25, 0.002), 20)

        cfg, _ = load_runtime_config(DEFAULT_YAML)
        fake_args = argparse.Namespace(
            policy="dynamic_vla",
            backend="zmq",
            prompt="grab the cup",
            control_hz=20.0,
            max_steps=6,
            no_realtime=True,
        )
        overridden = sim.apply_cli_overrides(cfg, fake_args)
        self.assertEqual(overridden["policy"]["type"], "dynamic_vla")
        self.assertEqual(overridden["policy"]["dynamic_vla"]["backend"], "zmq")
        self.assertEqual(overridden["sim"]["prompt"], "grab the cup")
        self.assertEqual(overridden["sim"]["control_hz"], 20.0)
        self.assertEqual(overridden["sim"]["max_steps"], 6)
        self.assertFalse(overridden["sim"]["realtime"])

        # Lightweight 10-step end-to-end MuJoCo simulation loop with mocked Pi05Policy (no GPU)
        with tempfile.TemporaryDirectory() as tmpdir:
            loop_cfg, _ = load_runtime_config(DEFAULT_YAML)
            loop_cfg["sim"]["max_steps"] = 10
            loop_cfg["sim"]["realtime"] = False
            loop_cfg["sim"]["debug"]["save_first_frames"] = True
            loop_cfg["sim"]["debug"]["output_dir"] = tmpdir
            loop_cfg["sim"]["debug"]["log_action_stats"] = False

            env = sim.ConveyorEnv(config=DEFAULT_YAML)
            try:
                env.reset()
                # pi05_droid joint_vel chunk (10 steps of gentle velocity + open gripper)
                chunk = np.tile(np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2], dtype=np.float32), (10, 1))
                mock_client = MockOpenPIClient(chunk)
                policy = create_policy(loop_cfg, client=mock_client)

                summary = sim.run_policy_loop(env, policy, loop_cfg, viewer=None)
                self.assertEqual(summary["steps"], 10)
                self.assertEqual(summary["substeps"], 33)
                # 10 steps with replan_steps=8 -> exactly 2 inference calls
                self.assertEqual(policy.infer_count, 2)
                # Verify first debug frames were saved for orientation sanity check
                saved_pngs = sorted(Path(tmpdir).glob("*.png"))
                self.assertEqual(len(saved_pngs), 2)

                # Verify DynamicVLAPolicy runs cleanly through sim.py loop and matches PandaController IK
                from panda_ctrl import PandaController

                env.reset()
                ctrl = PandaController(
                    env.model,
                    env.data,
                    base_body=env.arm_base_body,
                    arm_joints=env.arm_joints,
                    arm_actuators=env.arm_act_names,
                    gripper_actuator=env.grip_act_name,
                    gripper_open_ctrl=env.grip_open_ctrl,
                    gripper_close_ctrl=env.grip_close_ctrl,
                )
                target_eef = np.array(
                    [0.465906, 0.02, 0.382970, 0.008583, 0.921765, 0.020404, 0.387116, -1.0],
                    dtype=np.float32,
                )
                obs_now = env.get_observation(cameras=["wrist_cam", "opst_cam"], width=480, height=360)
                dvla_cfg, _ = load_runtime_config(DYNAMIC_VLA_YAML)
                dvla_cfg["sim"]["max_steps"] = 3
                dvla_cfg["sim"]["realtime"] = False
                dvla_cfg["sim"]["debug"]["save_first_frames"] = False
                dvla_cfg["sim"]["debug"]["log_action_stats"] = False
                dvla_policy = create_policy(dvla_cfg, client=lambda _p: {"actions": target_eef[None]})
                dvla_act = dvla_policy.act(obs_now, "pick up the apple.")

                ctrl.apply(target_eef)
                ctrl_q_target = env.data.ctrl[env.arm_act].astype(np.float32).copy()
                np.testing.assert_allclose(dvla_act[:7], ctrl_q_target, atol=1e-4)
                self.assertAlmostEqual(float(dvla_act[7]), 1.0, places=5)

                dvla_summary = sim.run_policy_loop(env, dvla_policy, dvla_cfg, viewer=None)
                self.assertEqual(dvla_summary["steps"], 3)
                self.assertEqual(dvla_summary["substeps"], 20)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
