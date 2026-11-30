"""Adapter wrapping the existing DynamicVLA policy behind ``BaseVLAPolicy``."""

from __future__ import annotations

import logging
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from policies.base import BaseVLAPolicy
from policies.kinematics import (
    absolute_eef_pose_to_joint_targets,
    clamp_joint_targets,
    ensure_rgb_uint8,
    resize_image,
    resolve_joint_limits,
)

log = logging.getLogger(__name__)

# Franka init pose from DynamicVLA/simulations/configs/sim_cfg.yaml (pos, quat wxyz, grip open=1.0)
DEFAULT_INIT_POSE = np.array(
    [0.465906, 0.0, 0.382970, 0.008583, 0.921765, 0.020404, 0.387116, 1.0],
    dtype=np.float32,
)
DEFAULT_CAMS = ["wrist_cam", "opst_cam"]


class DynamicVLAPolicy(BaseVLAPolicy):
    """Backward-compatible wrapper for DynamicVLA (ZMQ bridge or local PyTorch model).

    Supports two backends configured via ``config["backend"]``:
      - ``"zmq"`` (default): exact same ZeroMQ PUB/PULL protocol as ``bridge.py`` and
        ``DynamicVLA/scripts/inference.py`` (works with local ``inference.py`` or remote
        Kaggle GPU via ``relay.py``).
      - ``"local"``: loads a local DynamicVLA checkpoint directly using
        ``DynamicVLA/scripts/inference.py`` helpers (requires ``torch`` + ``lerobot``).

    An optional ``client`` callable (``client(payload) -> dict | np.ndarray``) may be
    injected for unit testing without ZMQ or GPU.
    """

    VALID_BACKENDS = ("zmq", "local")

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        client: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        super().__init__(config)
        cfg = self.config

        self.backend = str(cfg.get("backend", "zmq")).lower()
        if self.backend not in self.VALID_BACKENDS:
            raise ValueError(
                f"Unsupported dynamic_vla backend {self.backend!r}. "
                f"Expected one of {self.VALID_BACKENDS}."
            )

        # Shared hyperparameters (moved out of hardcoded bridge.py / inference.py)
        self.checkpoint_path = str(cfg.get("checkpoint_path", "") or "")
        self.replan_steps = int(cfg.get("replan_steps", 5))
        if self.replan_steps < 1:
            raise ValueError(f"replan_steps must be >= 1, got {self.replan_steps}")

        self.cameras: list[str] = list(cfg.get("cameras", DEFAULT_CAMS))
        self.camera_flips: dict[str, bool] = {
            str(k): bool(v) for k, v in (cfg.get("camera_flips") or {}).items()
        }
        self.image_width = int(cfg.get("image_width", 480))
        self.image_height = int(cfg.get("image_height", 360))
        self.init_pose = np.asarray(
            cfg.get("init_pose", DEFAULT_INIT_POSE), dtype=np.float32
        ).reshape(8)

        # ZMQ bridge parameters (matching bridge.py defaults)
        self.host = str(cfg.get("host", "127.0.0.1"))
        self.img_port = int(cfg.get("img_port", 3186))
        self.act_port = int(cfg.get("act_port", 3188))
        self.handshake_delay = float(cfg.get("handshake_delay", 1.0))
        self.handshake_timeout_s = cfg.get("handshake_timeout_s", None)
        self.wait_for_action = bool(cfg.get("wait_for_action", False))
        self.action_timeout_ms = int(cfg.get("action_timeout_ms", 5000))

        # Local DynamicVLA checkpoint parameters (matching DynamicVLA/scripts/inference.py)
        self.rotation = str(cfg.get("rotation", "euler"))
        self.use_delta_action = bool(cfg.get("use_delta_action", True))
        self.streaming = bool(cfg.get("streaming", False))

        # Differential IK & safety parameters (matching PandaController defaults)
        self.ik_damping = float(cfg.get("ik_damping", 0.05))
        self.max_dq = float(cfg.get("max_dq", 0.2))
        self.max_step_delta = (
            None if cfg.get("max_step_delta") is None else float(cfg["max_step_delta"])
        )
        self.joint_limits_cfg = cfg.get("joint_limits", None)
        self.invert_gripper = bool(cfg.get("invert_gripper", False))

        # Internal episode state
        self._injected_client = client
        self._zctx = None
        self._obs_sock = None
        self._act_sock = None
        self._zmq_connected = False
        self._task_sent: str | None = None

        self._local_model = None
        self._local_cfg: dict[str, Any] = {}
        self._local_obs_history: list[dict[str, Any]] = []
        self._local_ref_state: np.ndarray | None = None
        self._local_step_count = 0

        self._action_queue: deque[np.ndarray] = deque()
        self._last_eef_action: np.ndarray = self.init_pose.copy()
        self._got_action = False
        self._step_idx = 0

        if bool(cfg.get("eager_init", False)) and self._injected_client is None:
            self._ensure_backend()

    def required_cameras(self) -> list[str]:
        """Return MuJoCo camera names expected by DynamicVLA."""
        return list(self.cameras)

    # -------------------------------------------------------------- lifecycle
    def reset(self) -> None:
        """Reset action queue, observation history, and notify backend of new episode."""
        self._action_queue.clear()
        self._last_eef_action = self.init_pose.copy()
        self._got_action = False
        self._step_idx = 0
        self._task_sent = None
        self._local_obs_history.clear()
        self._local_ref_state = None
        self._local_step_count = 0
        self._last_model_images.clear()

        if self._local_model is not None and hasattr(self._local_model, "reset"):
            self._local_model.reset()

    def close(self) -> None:
        """Cleanly close ZMQ sockets if opened."""
        for attr in ("_obs_sock", "_act_sock"):
            sock = getattr(self, attr, None)
            if sock is not None:
                try:
                    sock.close(linger=0)
                except Exception:
                    pass
                setattr(self, attr, None)
        if self._zctx is not None:
            try:
                self._zctx.term()
            except Exception:
                pass
            self._zctx = None
        self._zmq_connected = False

    # -------------------------------------------------------------- backends
    def _ensure_backend(self) -> None:
        if self._injected_client is not None:
            return
        if self.backend == "zmq":
            self._ensure_zmq()
        elif self.backend == "local":
            self._ensure_local_model()

    def _ensure_zmq(self) -> None:
        if self._zmq_connected:
            return
        try:
            import zmq
        except ImportError as exc:
            raise ImportError(
                "DynamicVLAPolicy (backend='zmq') requires `pyzmq`. Install via `pip install pyzmq`."
            ) from exc

        self._zctx = zmq.Context()
        self._obs_sock = self._zctx.socket(zmq.PUB)
        self._obs_sock.bind(f"tcp://{self.host}:{self.img_port}")
        self._act_sock = self._zctx.socket(zmq.PULL)
        self._act_sock.bind(f"tcp://{self.host}:{self.act_port}")

        log.info(
            "Waiting for DynamicVLA client handshake on %s:%d (PUB) / %d (PULL) ...",
            self.host,
            self.img_port,
            self.act_port,
        )
        t_start = time.monotonic()
        while True:
            if self._act_sock.poll(1000):
                msg = self._act_sock.recv_pyobj()
                if isinstance(msg, dict) and "vla" in msg:
                    log.info("DynamicVLA client connected: %s", msg)
                    break
            if (
                self.handshake_timeout_s is not None
                and (time.monotonic() - t_start) >= float(self.handshake_timeout_s)
            ):
                raise TimeoutError(
                    f"Timed out after {self.handshake_timeout_s}s waiting for DynamicVLA client "
                    f"on {self.host}:{self.img_port}/{self.act_port}."
                )

        if self.handshake_delay > 0:
            time.sleep(self.handshake_delay)
        self._zmq_connected = True

    def _ensure_local_model(self) -> None:
        if self._local_model is not None:
            return
        if not self.checkpoint_path:
            raise ValueError(
                "DynamicVLAPolicy (backend='local') requires `checkpoint_path` to be set."
            )

        dvla_root = Path(__file__).resolve().parent.parent / "DynamicVLA"
        if dvla_root.is_dir() and str(dvla_root) not in sys.path:
            sys.path.insert(0, str(dvla_root))

        try:
            from scripts.inference import get_vla_model
        except ImportError as exc:
            raise ImportError(
                "Failed to import local DynamicVLA inference dependencies (torch/lerobot/DynamicVLA). "
                "Use `backend: 'zmq'` if DynamicVLA runs in a separate environment."
            ) from exc

        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(
                f"DynamicVLA checkpoint_path does not exist: {self.checkpoint_path}"
            )

        self._local_model, self._local_cfg = get_vla_model(
            self.checkpoint_path,
            self.use_delta_action,
            self.streaming,
        )
        self._local_model.reset()

    # ----------------------------------------------------------- observation
    def _build_payload(self, obs: dict[str, Any], prompt: str) -> dict[str, Any]:
        state = obs["state"]
        ee_pos = np.asarray(state["ee_pos"], dtype=np.float32).reshape(3)
        ee_quat = np.asarray(state["ee_quat"], dtype=np.float32).reshape(4)

        payload: dict[str, Any] = {
            "dt_scale": float(obs.get("dt_scale", 1.0)),
            "index": int(obs.get("step_idx", self._step_idx)),
            "task": prompt,
            "observation.state": {
                "end_effector": {
                    "pos": ee_pos[None].astype(np.float32),
                    "quat": ee_quat[None].astype(np.float32),
                }
            },
        }

        images = obs.get("images", {})
        self._last_model_images.clear()
        for cam in self.cameras:
            if cam not in images:
                raise KeyError(
                    f"DynamicVLAPolicy requires camera {cam!r}, available: {list(images.keys())}"
                )
            flip = self.camera_flips.get(cam, False)
            img = ensure_rgb_uint8(images[cam], flip_vertical=flip)
            img = resize_image(img, width=self.image_width, height=self.image_height, pad=False)
            self._last_model_images[cam] = img
            payload[f"observation.images.{cam}"] = img[None]  # uint8 (1, H, W, 3)

        return payload

    # -------------------------------------------------------------- inference
    def _infer_eef_action(self, payload: dict[str, Any], prompt: str) -> np.ndarray:
        if self._injected_client is not None:
            if len(self._action_queue) == 0:
                out = self._injected_client(payload)
                chunk = self._extract_eef_chunk(out)
                for step_act in chunk[: self.replan_steps]:
                    self._action_queue.append(step_act)
            if self._action_queue:
                self._last_eef_action = self._action_queue.popleft()
                self._got_action = True
            return self._last_eef_action

        self._ensure_backend()

        if self.backend == "zmq":
            if self._task_sent != prompt:
                self._obs_sock.send_pyobj({"task": prompt})
                self._task_sent = prompt

            # Keep exact bridge.py payload keys (without inline "task" on every frame)
            zmq_payload = {k: v for k, v in payload.items() if k != "task"}
            self._obs_sock.send_pyobj(zmq_payload)

            if self.wait_for_action and not self._got_action:
                if self._act_sock.poll(self.action_timeout_ms):
                    msg = self._act_sock.recv_pyobj()
                    if isinstance(msg, dict) and "action" in msg:
                        self._last_eef_action = (
                            np.asarray(msg["action"], dtype=np.float32).reshape(-1, 8)[-1]
                        )
                        self._got_action = True

            while self._act_sock.poll(0):
                msg = self._act_sock.recv_pyobj()
                if isinstance(msg, dict) and "action" in msg:
                    self._last_eef_action = (
                        np.asarray(msg["action"], dtype=np.float32).reshape(-1, 8)[-1]
                    )
                    self._got_action = True

            return self._last_eef_action

        # Local PyTorch DynamicVLA inference
        return self._infer_local(payload)

    def _infer_local(self, payload: dict[str, Any]) -> np.ndarray:
        import torch
        import utils.helpers
        from scripts.inference import _get_observations, _get_transformed_observations

        self._local_obs_history.append(payload)
        delta_ts = self._local_cfg.get("delta_timestamps", [0])
        selected = _get_observations(self._local_obs_history, delta_ts)

        device = (
            "cuda"
            if torch.cuda.is_available()
            and (
                not hasattr(self._local_model.config, "enable_streaming")
                or not self._local_model.config.enable_streaming
            )
            else "cpu"
        )
        tr_obs = _get_transformed_observations(
            selected,
            self.rotation,
            self._local_model.config.input_features,
            device=device,
        )

        n_act_steps = getattr(self._local_model.config, "n_action_steps", self.replan_steps)
        if self._local_step_count % max(1, int(n_act_steps)) == 0:
            self._local_ref_state = tr_obs["observation.state"][:, -1, :].cpu().numpy()
        self._local_step_count += 1

        action = self._local_model.select_action(tr_obs)
        if action is None:
            return self._last_eef_action

        action_np = action.detach().cpu().numpy()
        if (
            not hasattr(self._local_model.config, "use_delta_action")
            and self.use_delta_action
            and self._local_ref_state is not None
        ):
            action_dim = action_np.shape[-1] - 1
            action_np[:, :action_dim] += self._local_ref_state[:, :action_dim]

        ee_pos = action_np[:, :3]
        ee_quat = utils.helpers.get_quaternion(action_np[:, 3:-1], self.rotation)
        gripper = action_np[:, -1:]
        eef_action = np.concatenate([ee_pos, ee_quat, gripper], axis=-1).reshape(-1, 8)[-1]
        self._last_eef_action = eef_action.astype(np.float32)
        self._got_action = True
        return self._last_eef_action

    @staticmethod
    def _extract_eef_chunk(out: Any) -> np.ndarray:
        if isinstance(out, dict):
            raw = out.get("actions", out.get("action"))
        else:
            raw = out
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] != 8:
            raise ValueError(f"Expected DynamicVLA EEF action shape (H, 8), got {arr.shape}")
        return arr

    # ------------------------------------------------------------- action API
    def _translate_eef_to_sim_action(
        self, eef_action: np.ndarray, obs: dict[str, Any]
    ) -> np.ndarray:
        """Translate DynamicVLA [x,y,z,qw,qx,qy,qz,grip] to [q1..q7, gripper_01]."""
        q_cur = np.asarray(obs["state"]["joint_pos"], dtype=np.float32).reshape(7)
        q_target = absolute_eef_pose_to_joint_targets(
            target_pos_b=eef_action[:3],
            target_quat_b=eef_action[3:7],
            obs=obs,
            damping=self.ik_damping,
            max_dq=self.max_dq,
        )

        limits = resolve_joint_limits(self.joint_limits_cfg, obs)
        q_safe = clamp_joint_targets(
            q_target=q_target,
            q_current=q_cur,
            max_step_delta=self.max_step_delta,
            joint_limits=limits,
        )

        # DynamicVLA convention (bridge.py / panda_ctrl.py): grip >= 0 open, grip < 0 close
        # sim.py normalized gripper convention: 0.0 = open, 1.0 = closed
        grip_closed = 0.0 if float(eef_action[7]) >= 0.0 else 1.0
        if self.invert_gripper:
            grip_closed = 1.0 - grip_closed

        return np.concatenate([q_safe, np.array([grip_closed], dtype=np.float32)])

    def act(self, obs: dict[str, Any], prompt: str) -> np.ndarray:
        """Return one ready-to-execute ``(8,)`` vector ``[q1..q7, gripper_01]``."""
        payload = self._build_payload(obs, prompt)
        eef_action = self._infer_eef_action(payload, prompt)
        self._step_idx += 1
        return self._translate_eef_to_sim_action(eef_action, obs)
