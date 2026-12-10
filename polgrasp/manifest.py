"""Atomic run manifest and state machine for Plan B (Colab-resumable ACT grid).

Design rules enforced here:
  - One run = one manifest entry with explicit status.
  - Every write is atomic: write to a temporary file in the same directory, flush +
    fsync, then `os.replace` onto `manifest.json`.
  - Allowed transitions:
      pending -> training -> trained -> evaluating -> done
      any state -> failed (with explicit reason)
      interrupted-session recovery on startup:
        training -> pending   (retaining `steps_done`, `last_ckpt`, `log`)
        evaluating -> trained (retaining `rollouts_done`, `result_file`)
  - A run can move to `done` ONLY after verifying that its config, seed, split file,
    environment record, loss log, final checkpoint, and complete evaluation JSONL
    all exist on durable storage (Drive).
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_STATUSES: tuple[str, ...] = (
    "pending",
    "training",
    "trained",
    "evaluating",
    "done",
    "failed",
)

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"training", "failed"}),
    "training": frozenset({"trained", "pending", "failed"}),  # training->pending = disconnect recovery
    "trained": frozenset({"evaluating", "failed"}),
    "evaluating": frozenset({"done", "trained", "failed"}),   # evaluating->trained = disconnect recovery
    "done": frozenset({"failed"}),
    "failed": frozenset({"pending"}),                         # explicit manual retry only
}

MAIN_CONDITIONS: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5")
ALL_CONDITIONS: tuple[str, ...] = ("S", "C1", "C2", "C3", "C4", "C5")
VLA_CONDITIONS: tuple[str, ...] = ("V1", "V3a", "V3b", "V5")


def _utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON to `path` via a sibling temp file + `os.replace`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@dataclass
class RunEntry:
    """Single experiment run tracked in `manifest.json`."""

    run_id: str
    policy: str
    condition: str
    seed: int
    phase: str = "main"  # "gate" | "pilot" | "main"
    status: str = "pending"
    train: dict[str, Any] = field(
        default_factory=lambda: {
            "steps_done": 0,
            "last_ckpt": None,
            "final_ckpt": None,
            "log": None,
            "gpu": None,
            "hours": None,
            "config_file": None,
        }
    )
    eval: dict[str, Any] = field(
        default_factory=lambda: {
            "rollouts_done": 0,
            "rollouts_expected": 300,
            "result_file": None,
            "eval_split": "test",
        }
    )
    env: str | None = None
    split_file: str | None = None
    encoder: str | None = None  # Plan C VLA only: "frozen" | "trainable"
    # Update 1 dual-worker coordinator fields (only local coordinator writes manifest.json)
    worker: str | None = None  # "colab-l4" | "vast-4090"
    gpu: str | None = None
    assigned_at: str | None = None
    gpu_hours: float | None = None
    cost: dict[str, Any] | None = None  # {"unit": "colab_units" | "usd", "amount": float}
    dataset_sha256: str | None = None
    artifacts_pulled: bool = False
    failure_reason: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    updated_at: str = field(default_factory=_utc_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "policy": self.policy,
            "condition": self.condition,
            "seed": int(self.seed),
            "phase": self.phase,
            "status": self.status,
            "train": copy.deepcopy(self.train),
            "eval": copy.deepcopy(self.eval),
            "env": self.env,
            "split_file": self.split_file,
            "encoder": self.encoder,
            "worker": self.worker,
            "gpu": self.gpu,
            "assigned_at": self.assigned_at,
            "gpu_hours": self.gpu_hours,
            "cost": copy.deepcopy(self.cost),
            "dataset_sha256": self.dataset_sha256,
            "artifacts_pulled": bool(self.artifacts_pulled),
            "failure_reason": self.failure_reason,
            "overrides": copy.deepcopy(self.overrides),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunEntry":
        status = str(data.get("status", "pending"))
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid manifest status {status!r} for run {data.get('run_id')!r}")
        train_defaults = {
            "steps_done": 0,
            "last_ckpt": None,
            "final_ckpt": None,
            "log": None,
            "gpu": None,
            "hours": None,
            "config_file": None,
        }
        train_defaults.update(data.get("train") or {})
        eval_defaults = {
            "rollouts_done": 0,
            "rollouts_expected": 300,
            "result_file": None,
            "eval_split": "test",
        }
        eval_defaults.update(data.get("eval") or {})
        return cls(
            run_id=str(data["run_id"]),
            policy=str(data.get("policy", "act")),
            condition=str(data["condition"]),
            seed=int(data["seed"]),
            phase=str(data.get("phase", "main")),
            status=status,
            train=train_defaults,
            eval=eval_defaults,
            env=data.get("env"),
            split_file=data.get("split_file"),
            encoder=data.get("encoder"),
            worker=data.get("worker"),
            gpu=data.get("gpu"),
            assigned_at=data.get("assigned_at"),
            gpu_hours=data.get("gpu_hours"),
            cost=copy.deepcopy(data.get("cost")),
            dataset_sha256=data.get("dataset_sha256"),
            artifacts_pulled=bool(data.get("artifacts_pulled", False)),
            failure_reason=data.get("failure_reason"),
            overrides=dict(data.get("overrides") or {}),
            updated_at=str(data.get("updated_at") or _utc_iso()),
        )


class Manifest:
    """Durable, atomically-saved manifest for Plan B runs."""

    def __init__(
        self,
        path: Path,
        runs: list[RunEntry],
        *,
        schema_version: str = "planb-v1",
        frozen_config: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.path = Path(path)
        self.schema_version = schema_version
        self.frozen_config = frozen_config
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.runs: list[RunEntry] = list(runs)
        self._index: dict[str, RunEntry] = {r.run_id: r for r in self.runs}
        if len(self._index) != len(self.runs):
            raise ValueError("Duplicate run_id detected in manifest.")

    def save(self) -> None:
        payload = {
            "schema_version": self.schema_version,
            "frozen_config": self.frozen_config,
            "updated_at": _utc_iso(),
            "metadata": self.metadata,
            "runs": [r.to_dict() for r in self.runs],
        }
        atomic_write_json(self.path, payload)

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        runs = [RunEntry.from_dict(item) for item in data.get("runs") or []]
        return cls(
            path=p,
            runs=runs,
            schema_version=str(data.get("schema_version", "planb-v1")),
            frozen_config=data.get("frozen_config"),
            metadata=dict(data.get("metadata") or {}),
        )

    def get(self, run_id: str) -> RunEntry:
        if run_id not in self._index:
            raise KeyError(f"Unknown run_id in manifest: {run_id!r}")
        return self._index[run_id]

    def add_run(self, entry: RunEntry, *, save: bool = True) -> None:
        if entry.run_id in self._index:
            raise ValueError(f"run_id already exists: {entry.run_id!r}")
        self.runs.append(entry)
        self._index[entry.run_id] = entry
        if save:
            self.save()

    def transition(
        self,
        run_id: str,
        new_status: str,
        *,
        reason: str | None = None,
        base_dir: Path | None = None,
        verify_done_artifacts: bool = True,
        save: bool = True,
    ) -> RunEntry:
        """Move `run_id` to `new_status` enforcing Plan B state machine & done-completeness."""
        if new_status not in VALID_STATUSES:
            raise ValueError(f"Invalid target status: {new_status!r}")
        entry = self.get(run_id)
        allowed = ALLOWED_TRANSITIONS[entry.status]
        if new_status not in allowed:
            raise ValueError(
                f"Illegal state transition for {run_id!r}: {entry.status!r} -> {new_status!r} "
                f"(allowed: {sorted(allowed)})"
            )
        if new_status == "failed" and not (reason and str(reason).strip()):
            raise ValueError(f"Transitioning {run_id!r} to 'failed' requires a non-empty reason.")
        if new_status == "done" and verify_done_artifacts:
            missing = self.check_done_completeness(entry, base_dir=base_dir)
            if missing:
                raise RuntimeError(
                    f"Cannot mark {run_id!r} as 'done'; missing required artifacts: {missing}"
                )

        entry.status = new_status
        entry.updated_at = _utc_iso()
        if new_status == "failed":
            entry.failure_reason = str(reason).strip()
        elif new_status == "pending":
            # Keep previous failure_reason cleared on explicit retry
            if reason is not None:
                entry.failure_reason = None
        if save:
            self.save()
        return entry

    def reset_interrupted_runs(
        self,
        *,
        phases: tuple[str, ...] | None = None,
        save: bool = True,
    ) -> dict[str, list[str]]:
        """Reset any `training` or `evaluating` runs left behind by a Colab disconnect.

        - `training`   -> `pending` (preserves `train.last_ckpt`, `train.steps_done`, `train.log`)
        - `evaluating` -> `trained` (preserves `eval.rollouts_done`, `eval.result_file`)
        """
        reset_training: list[str] = []
        reset_evaluating: list[str] = []
        for entry in self.runs:
            if phases is not None and entry.phase not in phases:
                continue
            if entry.status == "training":
                entry.status = "pending"
                entry.updated_at = _utc_iso()
                reset_training.append(entry.run_id)
            elif entry.status == "evaluating":
                entry.status = "trained"
                entry.updated_at = _utc_iso()
                reset_evaluating.append(entry.run_id)
        if save and (reset_training or reset_evaluating):
            self.save()
        return {"training_to_pending": reset_training, "evaluating_to_trained": reset_evaluating}

    def next_run(
        self,
        *,
        status: str,
        phases: tuple[str, ...] | None = None,
        seeds: tuple[int, ...] | None = None,
    ) -> RunEntry | None:
        for entry in self.runs:
            if entry.status != status:
                continue
            if phases is not None and entry.phase not in phases:
                continue
            if seeds is not None and entry.seed not in seeds:
                continue
            return entry
        return None

    def list_runs(
        self,
        *,
        status: str | None = None,
        phases: tuple[str, ...] | None = None,
        seeds: tuple[int, ...] | None = None,
    ) -> list[RunEntry]:
        out: list[RunEntry] = []
        for entry in self.runs:
            if status is not None and entry.status != status:
                continue
            if phases is not None and entry.phase not in phases:
                continue
            if seeds is not None and entry.seed not in seeds:
                continue
            out.append(entry)
        return out

    def check_done_completeness(
        self,
        entry: RunEntry,
        *,
        base_dir: Path | None = None,
    ) -> list[str]:
        """Verify Plan B rule: a run is `done` ONLY if all required durable records exist."""
        missing: list[str] = []

        def _resolve(p_str: str | None) -> Path | None:
            if not p_str:
                return None
            p = Path(p_str)
            if not p.is_absolute() and base_dir is not None:
                p = base_dir / p
            return p

        cfg_path = _resolve(entry.train.get("config_file") or self.frozen_config)
        if cfg_path is None or not cfg_path.is_file():
            missing.append("config")

        if entry.seed is None:
            missing.append("seed")

        split_path = _resolve(entry.split_file)
        if split_path is None or not split_path.is_file():
            missing.append("split_file")

        env_path = _resolve(entry.env)
        if env_path is None or not env_path.is_file():
            missing.append("env_record")

        log_path = _resolve(entry.train.get("log"))
        if log_path is None or not log_path.is_file():
            missing.append("loss_log")

        ckpt_path = _resolve(entry.train.get("final_ckpt") or entry.train.get("last_ckpt"))
        if ckpt_path is None or not ckpt_path.exists():
            missing.append("final_checkpoint")

        res_path = _resolve(entry.eval.get("result_file"))
        expected = int(entry.eval.get("rollouts_expected", 300))
        if res_path is None or not res_path.is_file():
            missing.append("eval_result_file")
        else:
            n_lines = sum(1 for ln in res_path.read_text(encoding="utf-8").splitlines() if ln.strip())
            if n_lines < expected:
                missing.append(f"eval_incomplete({n_lines}/{expected})")

        return missing

    def summary_counts(self) -> dict[str, int]:
        counts = {s: 0 for s in VALID_STATUSES}
        for r in self.runs:
            counts[r.status] = counts.get(r.status, 0) + 1
        return counts


def create_planb_manifest(
    path: Path,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    include_gate: bool = True,
    pilot_variants: list[dict[str, Any]] | None = None,
    frozen_config: str | None = "config/train.yaml",
    split_file: str | None = "data/labels/splits.json",
    eval_rollouts_expected: int = 300,
    val_rollouts_expected: int = 60,
    save: bool = True,
) -> Manifest:
    """Create the Plan B manifest ordered Gate -> Pilot -> Seed 0 -> Seed 1 -> Seed 2."""
    entries: list[RunEntry] = []

    if include_gate:
        entries.append(
            RunEntry(
                run_id="act_S_s0",
                policy="act",
                condition="S",
                seed=0,
                phase="gate",
                split_file=split_file,
                eval={
                    "rollouts_done": 0,
                    "rollouts_expected": int(val_rollouts_expected),
                    "result_file": None,
                    "eval_split": "val",
                },
            )
        )

    for pv in pilot_variants or []:
        entries.append(
            RunEntry(
                run_id=str(pv["run_id"]),
                policy="act",
                condition=str(pv["condition"]),
                seed=int(pv.get("seed", 0)),
                phase="pilot",
                split_file=split_file,
                overrides=dict(pv.get("overrides") or {}),
                eval={
                    "rollouts_done": 0,
                    "rollouts_expected": int(val_rollouts_expected),
                    "result_file": None,
                    "eval_split": "val",
                },
            )
        )

    # Seed-major order: every completed seed gives a full 5-condition comparison.
    for seed in seeds:
        for cond in MAIN_CONDITIONS:
            entries.append(
                RunEntry(
                    run_id=f"act_{cond}_s{seed}",
                    policy="act",
                    condition=cond,
                    seed=int(seed),
                    phase="main",
                    split_file=split_file,
                    eval={
                        "rollouts_done": 0,
                        "rollouts_expected": int(eval_rollouts_expected),
                        "result_file": None,
                        "eval_split": "test",
                    },
                )
            )

    manifest = Manifest(
        path=Path(path),
        runs=entries,
        frozen_config=frozen_config,
        metadata={"grid_order": "gate -> pilot -> seed-major (C1..C5 per seed)"},
    )
    if save:
        manifest.save()
    return manifest


def create_planc_manifest(
    path: Path,
    *,
    seeds: tuple[int, ...] = (0,),
    include_encoder_factor: bool = True,
    better_v3_condition: str = "V3a",
    frozen_config: str | None = "config/vla_train.yaml",
    split_file: str | None = "labels/splits.json",
    eval_rollouts_expected: int = 300,
    save: bool = True,
) -> Manifest:
    """Create the Plan C SmolVLA manifest (frozen encoder V1/V3a/V3b/V5 + optional trainable factor)."""
    entries: list[RunEntry] = []

    for seed in seeds:
        conds = VLA_CONDITIONS if int(seed) == 0 else ("V1", better_v3_condition)
        for cond in conds:
            entries.append(
                RunEntry(
                    run_id=f"smolvla_{cond}_frozen_s{seed}",
                    policy="smolvla",
                    condition=cond,
                    seed=int(seed),
                    phase="main",
                    encoder="frozen",
                    split_file=split_file,
                    eval={
                        "rollouts_done": 0,
                        "rollouts_expected": int(eval_rollouts_expected),
                        "result_file": None,
                        "eval_split": "test",
                    },
                )
            )

    if include_encoder_factor:
        for cond in ("V1", better_v3_condition):
            entries.append(
                RunEntry(
                    run_id=f"smolvla_{cond}_trainable_s0",
                    policy="smolvla",
                    condition=cond,
                    seed=0,
                    phase="encoder_factor",
                    encoder="trainable",
                    split_file=split_file,
                    eval={
                        "rollouts_done": 0,
                        "rollouts_expected": int(eval_rollouts_expected),
                        "result_file": None,
                        "eval_split": "test",
                    },
                )
            )

    manifest = Manifest(
        path=Path(path),
        runs=entries,
        schema_version="planc-v1",
        frozen_config=frozen_config,
        metadata={
            "grid_order": "main (V1, V3a, V3b, V5 frozen s0) -> encoder_factor (trainable) -> conditional seeds",
            "camera_map": {
                "wrist": "observation.images.camera1",
                "polar": "observation.images.camera2",
                "global": "observation.images.camera3",
            },
        },
    )
    if save:
        manifest.save()
    return manifest


def diff_frozen_configs(
    cfg_a: dict[str, Any],
    cfg_b: dict[str, Any],
    *,
    allowed_diff_keys: frozenset[str] = frozenset(
        {
            "run_id",
            "condition",
            "seed",
            "output_dir",
            "dataset_root",
            "image_keys",
            "state_keys",
            "input_features",
            "shuffle_pol",
        }
    ),
) -> dict[str, tuple[Any, Any]]:
    """Return unexpected config differences between two main-grid runs (enforces Rule 4)."""
    diffs: dict[str, tuple[Any, Any]] = {}
    all_keys = sorted(set(cfg_a.keys()) | set(cfg_b.keys()))
    for k in all_keys:
        if k in allowed_diff_keys:
            continue
        va = cfg_a.get(k)
        vb = cfg_b.get(k)
        if va != vb:
            diffs[k] = (va, vb)
    return diffs
