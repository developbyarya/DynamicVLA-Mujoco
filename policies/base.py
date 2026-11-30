"""Uniform abstract interface for Vision-Language-Action (VLA) policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseVLAPolicy(ABC):
    """Abstract base class for all VLA policy adapters used by ``sim.py``.

    Standardized observation contract (``obs`` dict produced by ``ConveyorEnv.get_observation``):
        - ``obs["images"]``: ``dict[str, np.ndarray]`` mapping MuJoCo camera names
          (e.g. ``"wrist_cam"``, ``"opst_cam"``, ``"side_cam"``) to upright RGB ``uint8``
          arrays of shape ``(H, W, 3)``.
        - ``obs["state"]``: ``dict[str, Any]`` containing:
            * ``"joint_pos"``: ``(7,)`` float32 arm joint positions in radians.
            * ``"joint_vel"``: ``(7,)`` float32 arm joint velocities in rad/s.
            * ``"gripper_pos"``: float in ``[0.0, 1.0]`` (``0.0`` = open, ``1.0`` = closed).
            * ``"ee_pos"``: ``(3,)`` float32 end-effector position in robot-base frame (m).
            * ``"ee_quat"``: ``(4,)`` float32 end-effector quaternion ``[w, x, y, z]`` in base frame.
            * ``"tcp_pos_world"`` / ``"tcp_quat_world"`` / ``"base_pos"`` / ``"base_quat"`` /
              ``"jacobian"`` ``(6, 7)``: optional kinematics fields used for EEF -> joint IK.
        - ``obs["joint_limits"]``: optional ``(low (7,), high (7,))`` tuple of actuator limits.
        - ``obs["dt_ctrl"]``: float control period in seconds (``substeps * timestep``).
        - ``obs["dt_scale"]``: float wall-clock scaling factor (``>= 1.0``).
        - ``obs["step_idx"]``: int control step counter.

    Standardized action contract returned by :meth:`act`:
        - 1-D ``np.ndarray`` of shape ``(8,)`` and dtype ``float32``:
          ``[q1, q2, q3, q4, q5, q6, q7, gripper]`` where ``q1..q7`` are target arm joint
          positions (rad) and ``gripper`` is normalized to ``[0.0, 1.0]``
          (``0.0`` = fully open, ``1.0`` = fully closed).
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = dict(config or {})
        self._last_model_images: dict[str, np.ndarray] = {}

    @abstractmethod
    def reset(self) -> None:
        """Clear action chunk queues and internal episode state."""

    @abstractmethod
    def act(self, obs: dict[str, Any], prompt: str) -> np.ndarray:
        """Compute one ready-to-execute action vector in ``sim.py``'s action space.

        Implementations handle observation preprocessing, action chunking
        (Receding Horizon Control), action-space translation, and safety clamping
        internally.
        """

    def required_cameras(self) -> list[str] | None:
        """Return MuJoCo camera names required by this policy, or ``None`` for all."""
        return None

    def get_last_model_images(self) -> dict[str, np.ndarray]:
        """Return the most recent RGB ``uint8`` ``(H, W, 3)`` images fed into the model.

        Used by ``sim.py`` when ``sim.debug.save_first_frames`` is enabled so users can
        visually verify camera mapping and upright orientation.
        """
        return dict(self._last_model_images)

    def close(self) -> None:
        """Release external resources (sockets, background workers, etc.)."""
        return None
