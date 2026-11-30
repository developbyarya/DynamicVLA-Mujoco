"""Policy registry and factory for instantiating VLA policies from YAML config."""

from __future__ import annotations

from typing import Any, Type

from policies.base import BaseVLAPolicy
from policies.dynamic_vla_policy import DynamicVLAPolicy
from policies.pi05_policy import Pi05Policy

POLICY_REGISTRY: dict[str, Type[BaseVLAPolicy]] = {
    "dynamic_vla": DynamicVLAPolicy,
    "dynamicvla": DynamicVLAPolicy,
    "pi05": Pi05Policy,
    "pi0.5": Pi05Policy,
}


def register_policy(name: str, cls: Type[BaseVLAPolicy]) -> None:
    """Register a custom ``BaseVLAPolicy`` implementation by name."""
    if not issubclass(cls, BaseVLAPolicy):
        raise TypeError(f"{cls!r} must subclass BaseVLAPolicy")
    POLICY_REGISTRY[str(name).strip().lower()] = cls


def _canonical_policy_key(policy_type: str) -> str:
    key = str(policy_type).strip().lower()
    aliases = {
        "dynamicvla": "dynamic_vla",
        "pi0.5": "pi05",
    }
    return aliases.get(key, key)


def create_policy(config: dict[str, Any], **kwargs: Any) -> BaseVLAPolicy:
    """Instantiate the selected VLA policy based on ``config["policy"]["type"]``.

    Args:
        config: Full parsed YAML configuration dict (containing ``"policy"``) or
            directly the ``"policy"`` sub-dict.
        **kwargs: Optional extra constructor keyword arguments (e.g. ``client=...``
            for dependency injection in tests).

    Returns:
        Configured ``BaseVLAPolicy`` instance.
    """
    if not isinstance(config, dict):
        raise TypeError(f"Expected config dict, got {type(config).__name__}")

    policy_section = config.get("policy", config)
    if not isinstance(policy_section, dict) or "type" not in policy_section:
        raise ValueError("Configuration must contain `policy.type` (e.g. 'dynamic_vla' or 'pi05').")

    raw_type = str(policy_section["type"]).strip().lower()
    if raw_type not in POLICY_REGISTRY:
        supported = sorted({"dynamic_vla", "pi05", *POLICY_REGISTRY.keys()})
        raise ValueError(
            f"Unknown policy type {raw_type!r}. Supported types: {supported}"
        )

    canonical_key = _canonical_policy_key(raw_type)
    policy_cls = POLICY_REGISTRY[raw_type]
    sub_cfg = policy_section.get(raw_type)
    if sub_cfg is None:
        sub_cfg = policy_section.get(canonical_key, {})
    if not isinstance(sub_cfg, dict):
        raise ValueError(f"Expected dict for policy.{canonical_key}, got {type(sub_cfg).__name__}")

    # Inject control_hz -> default_dt if not explicitly set on the sub-policy config
    merged_cfg = dict(sub_cfg)
    sim_section = config.get("sim")
    if isinstance(sim_section, dict) and "control_hz" in sim_section and "default_dt" not in merged_cfg:
        control_hz = float(sim_section["control_hz"])
        if control_hz > 0:
            merged_cfg["default_dt"] = 1.0 / control_hz

    return policy_cls(config=merged_cfg, **kwargs)
