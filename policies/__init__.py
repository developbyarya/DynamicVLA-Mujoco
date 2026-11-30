"""Pluggable VLA policy adapters for the MuJoCo conveyor simulation."""

from pathlib import Path

# Allow `DynamicVLA/utils/helpers.py` (which imports `policies.dynamicvla.*`)
# to coexist peacefully when `backend="local"` is used from the project root.
_DYNAMICVLA_POLICIES_DIR = Path(__file__).resolve().parent.parent / "DynamicVLA" / "policies"
if _DYNAMICVLA_POLICIES_DIR.is_dir():
    _dir_str = str(_DYNAMICVLA_POLICIES_DIR)
    if _dir_str not in __path__:
        __path__.append(_dir_str)

from policies.base import BaseVLAPolicy
from policies.dynamic_vla_policy import DynamicVLAPolicy
from policies.factory import POLICY_REGISTRY, create_policy, register_policy
from policies.pi05_policy import Pi05Policy

__all__ = [
    "BaseVLAPolicy",
    "DynamicVLAPolicy",
    "Pi05Policy",
    "POLICY_REGISTRY",
    "create_policy",
    "register_policy",
]
