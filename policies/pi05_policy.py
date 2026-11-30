"""Physical Intelligence pi0.5 (pi05) VLA policy adapter supporting OpenPI & LeRobot."""

from __future__ import annotations

import logging
from collections import deque
from typing import Any, Callable

import numpy as np

from policies.base import BaseVLAPolicy
from policies.kinematics import (
    clamp_joint_targets,
    delta_eef_to_joint_targets,
    ensure_rgb_uint8,
    quat_to_rotvec,
    resize_image,
    resolve_joint_limits,
)

log = logging.getLogger(__name__)

DEFAULT_CAMERAS = {
    "exterior": {
        "sim_key": "opst_cam",
        "model_key": "observation/exterior_image_1_left",
        "flip_vertical": False,
    },
    "wrist": {
        "sim_key": "wrist_cam",
        "model_key": "observation/wrist_image_left",
        "flip_vertical": False,
    },
}


class Pi05Policy(BaseVLAPolicy):
    """Adapter for Physical Intelligence ``pi0.5`` with RHC action chunking and safety clamping.

    Supported backends (``config["backend"]``):
      - ``"openpi_client"``: connects to an OpenPI WebSocket policy server
        (``openpi_client.websocket_client_policy.WebsocketClientPolicy``).
      - ``"lerobot"``: runs local PyTorch inference using Hugging Face LeRobot
        (``lerobot/pi05_base`` or a local checkpoint).

    Supported checkpoint profiles (``config["checkpoint_profile"]``):
      - ``"droid_jointpos"``: DROID 7-DoF joint positions + 1-D gripper position.
      - ``"droid_jointvel"``: DROID 7-DoF joint velocities + 1-D gripper position.
      - ``"libero"``: LIBERO 8-D EEF state + 7-D delta EEF & gripper actions.
      - ``"custom"``: custom state key mapping.

    Supported action spaces (``config["action_space"]``):
      - ``"joint_pos"``: 7 target joint positions (rad) + gripper.
      - ``"joint_vel"``: 7 joint velocities (rad/s) integrated over ``dt_ctrl`` + gripper.
      - ``"delta_eef"``: 6-D EEF delta ``[dx,dy,dz,drx,dry,drz]`` via DLS IK + gripper.

    An optional ``client`` (callable or object with ``.infer(obs)``) can be injected for
    unit testing without GPU or a running policy server.
    """

    VALID_BACKENDS = ("openpi_client", "lerobot")
    VALID_PROFILES = ("droid_jointpos", "droid_jointvel", "libero", "custom")
    VALID_ACTION_SPACES = ("joint_pos", "joint_vel", "delta_eef")

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        client: Any = None,
    ) -> None:
        super().__init__(config)
        cfg = self.config

        raw_backend = str(cfg.get("backend", "openpi_client")).strip().lower()
        backend_aliases = {"openpi": "openpi_client"}
        self.backend = backend_aliases.get(raw_backend, raw_backend)
        if self.backend not in self.VALID_BACKENDS:
            raise ValueError(
                f"Unsupported pi05 backend {raw_backend!r}. Expected one of {self.VALID_BACKENDS}."
            )

        self.checkpoint_profile = str(cfg.get("checkpoint_profile", "droid_jointpos")).lower()
        if self.checkpoint_profile not in self.VALID_PROFILES:
            raise ValueError(
                f"Unsupported checkpoint_profile {self.checkpoint_profile!r}. "
                f"Expected one of {self.VALID_PROFILES}."
            )

        self.action_space = str(cfg.get("action_space", "joint_pos")).lower()
        if self.action_space not in self.VALID_ACTION_SPACES:
            raise ValueError(
                f"Unsupported action_space {self.action_space!r}. "
                f"Expected one of {self.VALID_ACTION_SPACES}."
            )

        self.replan_steps = int(cfg.get("replan_steps", 5))
        if self.replan_steps < 1:
            raise ValueError(f"replan_steps must be >= 1, got {self.replan_steps}")

        # OpenPI WebSocket client settings
        self.host = str(cfg.get("host", "localhost"))
        self.port = int(cfg.get("port", 8000))

        # LeRobot local PyTorch settings
        self.pretrained_path = str(cfg.get("pretrained_path", "lerobot/pi05_base"))
        self.device = str(cfg.get("device", "cuda"))
        self.dtype = str(cfg.get("dtype", "bfloat16"))

        # Observation adapter settings
        raw_cams = cfg.get("cameras") or DEFAULT_CAMERAS
        self.cameras: dict[str, dict[str, Any]] = {}
        for cam_alias, cam_cfg in raw_cams.items():
            if not isinstance(cam_cfg, dict) or "sim_key" not in cam_cfg or "model_key" not in cam_cfg:
                raise ValueError(
                    f"Camera entry {cam_alias!r} must define 'sim_key' and 'model_key'."
                )
            self.cameras[str(cam_alias)] = {
                "sim_key": str(cam_cfg["sim_key"]),
                "model_key": str(cam_cfg["model_key"]),
                "lerobot_key": cam_cfg.get("lerobot_key"),
                "flip_vertical": bool(cam_cfg.get("flip_vertical", False)),
            }

        img_size = cfg.get("image_size", None)
        if img_size is not None:
            if isinstance(img_size, int):
                self.image_size: tuple[int, int] | None = (img_size, img_size)
            else:
                self.image_size = (int(img_size[0]), int(img_size[1]))
        else:
            self.image_size = None
        self.pad_images = bool(cfg.get("pad_images", True))
        self.invert_state_gripper = bool(cfg.get("invert_state_gripper", False))
        self.custom_state_key = str(cfg.get("state_key", "observation/state"))

        # Action translator & safety wrapper settings
        self.invert_gripper = bool(cfg.get("invert_gripper", False))
        self.gripper_range = str(cfg.get("gripper_range", "auto")).lower()
        self.gripper_binarize_threshold = (
            None
            if cfg.get("gripper_binarize_threshold") is None
            else float(cfg["gripper_binarize_threshold"])
        )
        self.max_step_delta = (
            None if cfg.get("max_step_delta") is None else float(cfg["max_step_delta"])
        )
        self.joint_limits_cfg = cfg.get("joint_limits", None)
        # Validate joint_limits early if provided
        if self.joint_limits_cfg is not None:
            resolve_joint_limits(self.joint_limits_cfg)

        self.vel_scale = float(cfg.get("vel_scale", 1.0))
        self.action_clip = (
            None if cfg.get("action_clip") is None else abs(float(cfg["action_clip"]))
        )
        self.default_dt = float(cfg.get("default_dt", 1.0 / 15.0))
        self.eef_pos_scale = float(cfg.get("eef_pos_scale", 1.0))
        self.eef_rot_scale = float(cfg.get("eef_rot_scale", 1.0))
        self.eef_frame = str(cfg.get("eef_frame", "base")).lower()
        self.ik_damping = float(cfg.get("ik_damping", 0.05))

        # Internal RHC queue & backend handles
        self._action_queue: deque[np.ndarray] = deque()
        self._client = client
        self._lerobot_policy = None
        self._lerobot_preprocessor = None
        self._lerobot_postprocessor = None
        self._infer_count = 0

        if bool(cfg.get("eager_init", False)) and self._client is None:
            self._ensure_backend()

    def required_cameras(self) -> list[str]:
        """Return unique MuJoCo camera names referenced by the YAML camera mapping."""
        seen: list[str] = []
        for cam_cfg in self.cameras.values():
            sim_key = cam_cfg["sim_key"]
            if sim_key not in seen:
                seen.append(sim_key)
        return seen

    # -------------------------------------------------------------- lifecycle
    def reset(self) -> None:
        """Clear queued action chunk and reset backend state at episode start."""
        self._action_queue.clear()
        self._last_model_images.clear()
        if self._client is not None and hasattr(self._client, "reset"):
            self._client.reset()
        if self._lerobot_policy is not None and hasattr(self._lerobot_policy, "reset"):
            self._lerobot_policy.reset()

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass

    @property
    def infer_count(self) -> int:
        """Number of model inference calls made so far (useful for logging/tests)."""
        return self._infer_count

    @property
    def queue_length(self) -> int:
        """Number of remaining buffered actions before the next replan."""
        return len(self._action_queue)

    # -------------------------------------------------------------- backends
    def _ensure_backend(self) -> None:
        if self._client is not None:
            return
        if self.backend == "openpi_client":
            self._init_openpi_client()
        elif self.backend == "lerobot":
            self._init_lerobot_policy()

    def _init_openpi_client(self) -> None:
        try:
            from openpi_client import websocket_client_policy
        except ImportError as exc:
            raise ImportError(
                "Pi05Policy (backend='openpi_client') requires `openpi-client`. "
                "Install it from Physical-Intelligence/openpi (`pip install -e packages/openpi-client`)."
            ) from exc

        log.info("Connecting Pi05Policy to OpenPI WebSocket server at %s:%d ...", self.host, self.port)
        self._client = websocket_client_policy.WebsocketClientPolicy(
            host=self.host,
            port=self.port,
        )

    def _init_lerobot_policy(self) -> None:
        if self._lerobot_policy is not None:
            return
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "Pi05Policy (backend='lerobot') requires `torch` and `lerobot`."
            ) from exc

        policy_cls = None
        for import_path in (
            ("lerobot.policies.pi05.modeling_pi05", "PI05Policy"),
            ("lerobot.policies.pi0.modeling_pi0", "PI0Policy"),
        ):
            try:
                mod = __import__(import_path[0], fromlist=[import_path[1]])
                policy_cls = getattr(mod, import_path[1])
                break
            except (ImportError, AttributeError):
                continue

        if policy_cls is None:
            try:
                from lerobot.policies.factory import get_policy_class

                policy_cls = get_policy_class("pi05")
            except Exception as exc:
                raise ImportError(
                    "Pi05Policy (backend='lerobot') requires `lerobot` with PI05Policy support "
                    "(e.g. `pip install 'lerobot[pi]'`)."
                ) from exc

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.dtype.lower(), torch.bfloat16)
        device = self.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            log.warning("CUDA requested for pi05 lerobot backend, falling back to CPU.")
            device = "cpu"
            if torch_dtype == torch.float16:
                torch_dtype = torch.float32

        log.info(
            "Loading local LeRobot pi0.5 policy from %s (device=%s, dtype=%s) ...",
            self.pretrained_path,
            device,
            torch_dtype,
        )
        policy = policy_cls.from_pretrained(self.pretrained_path)
        policy.eval()
        policy.to(device=device, dtype=torch_dtype)
        self._lerobot_policy = policy
        self._lerobot_device = device
        self._lerobot_dtype = torch_dtype

        # Optional LeRobot >= 0.4 pre/post processors
        try:
            from lerobot.policies.factory import make_pre_post_processors

            self._lerobot_preprocessor, self._lerobot_postprocessor = make_pre_post_processors(
                policy.config,
                pretrained_path=self.pretrained_path,
            )
        except Exception:
            self._lerobot_preprocessor = None
            self._lerobot_postprocessor = None

    # ---------------------------------------------------- observation adapter
    def _extract_images(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        sim_images = obs.get("images", {})
        processed: dict[str, np.ndarray] = {}
        self._last_model_images.clear()

        for cam_alias, cam_cfg in self.cameras.items():
            sim_key = cam_cfg["sim_key"]
            if sim_key not in sim_images:
                raise KeyError(
                    f"Camera {sim_key!r} (mapped from {cam_alias!r}) missing from obs['images']. "
                    f"Available: {list(sim_images.keys())}"
                )
            img = ensure_rgb_uint8(
                sim_images[sim_key],
                flip_vertical=cam_cfg["flip_vertical"],
            )
            if self.image_size is not None:
                img = resize_image(
                    img,
                    width=self.image_size[0],
                    height=self.image_size[1],
                    pad=self.pad_images,
                )
            self._last_model_images[cam_alias] = img
            processed[cam_alias] = img

        return processed

    def _build_state_components(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        state = obs["state"]
        joint_pos = np.asarray(state["joint_pos"], dtype=np.float32).reshape(7)
        grip_pos = float(state.get("gripper_pos", 0.0))
        if self.invert_state_gripper:
            grip_pos = 1.0 - grip_pos
        grip_arr = np.array([grip_pos], dtype=np.float32)

        if self.checkpoint_profile in ("droid_jointpos", "droid_jointvel"):
            return {
                "observation/joint_position": joint_pos,
                "observation/gripper_position": grip_arr,
                "state_vec": np.concatenate([joint_pos, grip_arr], axis=0).astype(np.float32),
            }

        if self.checkpoint_profile == "libero":
            ee_pos = np.asarray(state["ee_pos"], dtype=np.float32).reshape(3)
            if "ee_rotvec" in state:
                ee_rotvec = np.asarray(state["ee_rotvec"], dtype=np.float32).reshape(3)
            else:
                ee_rotvec = quat_to_rotvec(state["ee_quat"]).astype(np.float32)
            if "gripper_qpos" in state:
                grip_qpos = np.asarray(state["gripper_qpos"], dtype=np.float32).reshape(2)
            else:
                # Approximate 2-finger Panda width in meters from normalized [0=open, 1=closed]
                finger_opening = 0.04 * (1.0 - np.clip(grip_pos, 0.0, 1.0))
                grip_qpos = np.array([finger_opening, -finger_opening], dtype=np.float32)
            libero_state = np.concatenate([ee_pos, ee_rotvec, grip_qpos], axis=0).astype(np.float32)
            return {
                "observation/state": libero_state,
                "state_vec": libero_state,
            }

        # Custom profile
        custom_vec = np.concatenate([joint_pos, grip_arr], axis=0).astype(np.float32)
        return {
            self.custom_state_key: custom_vec,
            "state_vec": custom_vec,
        }

    def build_model_observation(self, obs: dict[str, Any], prompt: str) -> dict[str, Any]:
        """Build the model-specific observation dictionary for the configured backend."""
        images = self._extract_images(obs)
        state_parts = self._build_state_components(obs)

        if self.backend == "openpi_client" or self._client is not None:
            model_obs: dict[str, Any] = {"prompt": str(prompt)}
            for cam_alias, img in images.items():
                model_key = self.cameras[cam_alias]["model_key"]
                model_obs[model_key] = img
            for k, v in state_parts.items():
                if k != "state_vec":
                    model_obs[k] = v
            return model_obs

        # LeRobot observation format (numpy arrays prior to tensor conversion)
        lerobot_obs: dict[str, Any] = {
            "observation.state": state_parts["state_vec"],
            "task": str(prompt),
        }
        for cam_alias, img in images.items():
            cam_cfg = self.cameras[cam_alias]
            key = cam_cfg.get("lerobot_key") or cam_cfg["model_key"]
            if "/" in key and not cam_cfg.get("lerobot_key"):
                # Convert OpenPI "observation/foo" -> LeRobot "observation.images.foo"
                suffix = key.split("/", 1)[1]
                key = f"observation.images.{suffix}"
            lerobot_obs[key] = img
        return lerobot_obs

    # -------------------------------------------------------------- inference
    def _infer_chunk(self, obs: dict[str, Any], prompt: str) -> np.ndarray:
        model_obs = self.build_model_observation(obs, prompt)
        self._infer_count += 1

        if self._client is not None:
            raw = self._client.infer(model_obs) if hasattr(self._client, "infer") else self._client(model_obs)
            return self._normalize_chunk(raw)

        self._ensure_backend()

        if self.backend == "openpi_client":
            raw = self._client.infer(model_obs)
            return self._normalize_chunk(raw)

        return self._infer_lerobot(model_obs)

    def _infer_lerobot(self, lerobot_obs: dict[str, Any]) -> np.ndarray:
        import torch

        batch: dict[str, Any] = {}
        for k, v in lerobot_obs.items():
            if k == "task":
                batch[k] = [v]
            elif isinstance(v, np.ndarray) and v.ndim == 3 and v.dtype == np.uint8:
                # (H, W, 3) uint8 -> (1, 3, H, W) float32 in [0, 1]
                tensor = torch.from_numpy(v).permute(2, 0, 1).unsqueeze(0).to(
                    device=self._lerobot_device, dtype=torch.float32
                ) / 255.0
                batch[k] = tensor
            elif isinstance(v, np.ndarray):
                batch[k] = torch.from_numpy(v).unsqueeze(0).to(
                    device=self._lerobot_device, dtype=torch.float32
                )
            else:
                batch[k] = v

        if self._lerobot_preprocessor is not None:
            batch = self._lerobot_preprocessor(batch)

        with torch.no_grad():
            if hasattr(self._lerobot_policy, "predict_action_chunk"):
                actions = self._lerobot_policy.predict_action_chunk(batch)
            else:
                actions = self._lerobot_policy.select_action(batch)

        if self._lerobot_postprocessor is not None:
            actions = self._lerobot_postprocessor(actions)

        if hasattr(actions, "detach"):
            actions = actions.detach().float().cpu().numpy()
        return self._normalize_chunk(actions)

    @staticmethod
    def _normalize_chunk(raw: Any) -> np.ndarray:
        if isinstance(raw, dict):
            if "actions" in raw:
                raw = raw["actions"]
            elif "action" in raw:
                raw = raw["action"]
            else:
                raise KeyError(
                    f"Model response dict missing 'actions'/'action' key. Got keys: {list(raw.keys())}"
                )
        if hasattr(raw, "detach"):
            raw = raw.detach().float().cpu().numpy()

        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected action chunk shape (H, D) with H >= 1, got {arr.shape}")
        return arr

    # -------------------------------------------- action translator & safety
    def _normalize_gripper(self, raw_grip: float) -> float:
        g = float(raw_grip)
        if not np.isfinite(g):
            g = 0.0

        mode = self.gripper_range
        if mode == "auto":
            mode = "signed" if (self.checkpoint_profile == "libero" or self.action_space == "delta_eef") else "unit"

        if mode == "signed":
            g = 0.5 * (g + 1.0)
        g = float(np.clip(g, 0.0, 1.0))

        if self.gripper_binarize_threshold is not None:
            g = 1.0 if g > self.gripper_binarize_threshold else 0.0

        if self.invert_gripper:
            g = 1.0 - g

        return float(np.clip(g, 0.0, 1.0))

    def _translate_action(self, raw_action: np.ndarray, obs: dict[str, Any]) -> np.ndarray:
        raw = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        state = obs["state"]
        q_cur = np.asarray(state["joint_pos"], dtype=np.float32).reshape(7)

        if self.action_space == "joint_pos":
            if raw.shape[0] < 8:
                raise ValueError(
                    f"action_space='joint_pos' expects >= 8 dims (7 joints + gripper), got {raw.shape[0]}"
                )
            q_target = raw[:7]
            raw_grip = raw[7]

        elif self.action_space == "joint_vel":
            if raw.shape[0] < 8:
                raise ValueError(
                    f"action_space='joint_vel' expects >= 8 dims (7 joint vels + gripper), got {raw.shape[0]}"
                )
            raw_vel = raw[:7]
            if self.action_clip is not None:
                raw_vel = np.clip(raw_vel, -self.action_clip, self.action_clip)
            dt = float(obs.get("dt_ctrl", self.default_dt))
            q_target = q_cur + raw_vel * (self.vel_scale * dt)
            raw_grip = raw[7]

        elif self.action_space == "delta_eef":
            if raw.shape[0] < 7:
                raise ValueError(
                    f"action_space='delta_eef' expects >= 7 dims (6 EEF deltas + gripper), got {raw.shape[0]}"
                )
            delta_pos = raw[:3] * self.eef_pos_scale
            delta_rot = raw[3:6] * self.eef_rot_scale
            q_target = delta_eef_to_joint_targets(
                delta_pos=delta_pos,
                delta_rot=delta_rot,
                obs=obs,
                frame=self.eef_frame,
                damping=self.ik_damping,
                max_dq=self.max_step_delta,
            )
            raw_grip = raw[6]
        else:
            raise ValueError(f"Unsupported action_space: {self.action_space!r}")

        limits = resolve_joint_limits(self.joint_limits_cfg, obs)
        q_safe = clamp_joint_targets(
            q_target=q_target,
            q_current=q_cur,
            max_step_delta=self.max_step_delta,
            joint_limits=limits,
        )
        grip = self._normalize_gripper(raw_grip)
        return np.concatenate([q_safe, np.array([grip], dtype=np.float32)])

    # -------------------------------------------------------------- act loop
    def act(self, obs: dict[str, Any], prompt: str) -> np.ndarray:
        """Execute Receding Horizon Control and return one ``(8,)`` joint+gripper action."""
        if len(self._action_queue) == 0:
            chunk = self._infer_chunk(obs, prompt)
            steps_to_queue = min(self.replan_steps, chunk.shape[0])
            for idx in range(steps_to_queue):
                self._action_queue.append(chunk[idx].copy())

        raw_action = self._action_queue.popleft()
        return self._translate_action(raw_action, obs)
