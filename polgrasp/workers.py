"""Update 1 Dual-Worker Single-Coordinator Driver (`colab-l4` + `vast-4090`).

Enforces Update 1 rules for parallel Plan B (ACT) and Plan C (SmolVLA) execution:
  1. Single Coordinator: ONLY the local coordinator writes `manifest.json`. Workers
     NEVER touch `manifest.json`; they only write inside their own run folder and
     `heartbeat.json`.
  2. Parity Guards:
     - Identical package lockfile (`env/requirements.lock`) on both workers.
     - Identical dataset & split SHA-256 (`verify_dataset_sha256`); aborts on mismatch.
     - Same GPU within a seed (`assert_same_gpu_within_seed`): all paired conditions
       of a `(policy, seed)` run on the same GPU; cross-seed GPU differences are recorded.
  3. Artifact Pull & Vast Destroy Guard:
     - `pull_run_artifacts(...)` pulls logs, `results/<run_id>.jsonl`, final checkpoint,
       config, and env record (skipping intermediate checkpoints) to central storage and
       marks `artifacts_pulled=True`.
     - `assert_safe_to_destroy_worker(...)` refuses to destroy `vast-4090` if any run on
       that worker has `artifacts_pulled == False`.
  4. Dual-Meter Cost Guard (`CostGuard`):
     - Tracks Colab compute units AND Vast.ai USD balance + daily spend cap; stops before
       launching a run if balance < 1-run cost or daily cap would be exceeded.
  5. Per-Worker Comparison Table (`format_worker_comparison_table`):
     - Compares success across workers for identical conditions and flags if inter-worker
       spread is as large as inter-seed spread.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from polgrasp.manifest import Manifest, RunEntry, atomic_write_json

VALID_WORKERS: tuple[str, ...] = ("colab-l4", "vast-4090")


def _utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def compute_sha256(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file (or deterministic digest of a directory's metadata)."""
    p = Path(path)
    h = hashlib.sha256()
    if p.is_file():
        with p.open("rb") as fh:
            while True:
                buf = fh.read(chunk_bytes)
                if not buf:
                    break
                h.update(buf)
        return h.hexdigest()
    if p.is_dir():
        for f in sorted(x for x in p.rglob("*") if x.is_file()):
            rel = str(f.relative_to(p)).encode("utf-8")
            h.update(rel + b"\0")
            with f.open("rb") as fh:
                while True:
                    buf = fh.read(chunk_bytes)
                    if not buf:
                        break
                    h.update(buf)
        return h.hexdigest()
    raise FileNotFoundError(f"Cannot compute SHA-256 for missing path: {p}")


def verify_dataset_sha256(expected_sha256: str, actual_sha256: str, *, worker: str) -> None:
    """Abort run launch if worker dataset or split SHA-256 differs from central record."""
    exp = str(expected_sha256).strip().lower()
    act = str(actual_sha256).strip().lower()
    if not exp or not act or exp != act:
        raise RuntimeError(
            f"Dataset SHA-256 mismatch on worker {worker!r}: expected={exp!r}, actual={act!r}. "
            "Aborting run per Update 1 Rule 2."
        )


def write_worker_heartbeat(
    run_dir: Path,
    *,
    run_id: str,
    worker: str,
    gpu: str,
    status: str,
    step: int = 0,
    total_steps: int = 0,
    rollouts_done: int = 0,
    last_ckpt: str | None = None,
    pid: int | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write worker-local `heartbeat.json` inside `run_dir` (workers NEVER write `manifest.json`)."""
    hb_path = Path(run_dir) / "heartbeat.json"
    payload: dict[str, Any] = {
        "run_id": str(run_id),
        "worker": str(worker),
        "gpu": str(gpu),
        "status": str(status),
        "step": int(step),
        "total_steps": int(total_steps),
        "rollouts_done": int(rollouts_done),
        "last_ckpt": last_ckpt,
        "pid": int(pid) if pid is not None else os.getpid(),
        "updated_at": _utc_iso(),
    }
    if extra:
        payload["extra"] = dict(extra)
    atomic_write_json(hb_path, payload)
    return hb_path


def read_worker_heartbeat(hb_path: Path) -> dict[str, Any] | None:
    p = Path(hb_path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def assert_same_gpu_within_seed(
    manifest: Manifest,
    *,
    policy: str,
    seed: int,
    target_worker: str,
    target_gpu: str,
    allow_mixed: bool = False,
) -> list[str]:
    """Enforce Update 1 Rule 4: all conditions of a `(policy, seed)` run on the same GPU."""
    conflicts: list[str] = []
    for r in manifest.runs:
        if r.policy != policy or int(r.seed) != int(seed):
            continue
        if r.phase not in ("main", "encoder_factor"):
            continue
        if r.gpu and r.gpu != target_gpu:
            conflicts.append(f"{r.run_id} uses gpu={r.gpu!r} (worker={r.worker!r}), target={target_gpu!r}")
        elif r.worker and r.worker != target_worker:
            conflicts.append(f"{r.run_id} uses worker={r.worker!r}, target={target_worker!r}")
    if conflicts and not allow_mixed:
        raise ValueError(
            f"Update 1 Rule 4 violation for ({policy}, seed={seed}): "
            + "; ".join(conflicts)
            + ". Assign all paired conditions of a seed to the same GPU."
        )
    return conflicts


def assert_safe_to_destroy_worker(manifest: Manifest, worker: str) -> None:
    """Block destroying a Vast.ai instance until `artifacts_pulled=True` for all runs on it."""
    unpulled: list[str] = []
    for r in manifest.runs:
        if r.worker != worker:
            continue
        if r.status in ("training", "trained", "evaluating", "done") and not r.artifacts_pulled:
            unpulled.append(f"{r.run_id} (status={r.status})")
    if unpulled:
        raise RuntimeError(
            f"Refusing to destroy worker {worker!r}: unpulled artifacts remain for: {', '.join(unpulled)}. "
            "Pull logs, results, final checkpoint, config, and env records first!"
        )


def coordinator_assign_run(
    manifest: Manifest,
    run_id: str,
    *,
    worker: str,
    gpu: str,
    dataset_sha256: str,
    expected_dataset_sha256: str | None = None,
    allow_mixed_seed_gpu: bool = False,
) -> RunEntry:
    """Single-coordinator assignment of a pending run to `colab-l4` or `vast-4090`."""
    if worker not in VALID_WORKERS:
        raise ValueError(f"Unknown worker {worker!r}; expected one of {VALID_WORKERS}")
    if expected_dataset_sha256 is not None:
        verify_dataset_sha256(expected_dataset_sha256, dataset_sha256, worker=worker)

    entry = manifest.get(run_id)
    assert_same_gpu_within_seed(
        manifest,
        policy=entry.policy,
        seed=entry.seed,
        target_worker=worker,
        target_gpu=gpu,
        allow_mixed=allow_mixed_seed_gpu,
    )
    entry.worker = worker
    entry.gpu = gpu
    entry.train["gpu"] = gpu
    entry.assigned_at = _utc_iso()
    entry.dataset_sha256 = dataset_sha256
    entry.artifacts_pulled = False
    manifest.save()
    return entry


def coordinator_sync_heartbeat(
    manifest: Manifest,
    heartbeat: dict[str, Any],
    *,
    gpu_hours: float | None = None,
    cost: dict[str, Any] | None = None,
) -> RunEntry:
    """Update local `manifest.json` from a worker's `heartbeat.json` (single-writer rule)."""
    run_id = str(heartbeat["run_id"])
    entry = manifest.get(run_id)
    entry.train["steps_done"] = max(int(entry.train.get("steps_done") or 0), int(heartbeat.get("step") or 0))
    if heartbeat.get("last_ckpt"):
        entry.train["last_ckpt"] = str(heartbeat["last_ckpt"])
    if heartbeat.get("rollouts_done"):
        entry.eval["rollouts_done"] = max(
            int(entry.eval.get("rollouts_done") or 0),
            int(heartbeat["rollouts_done"]),
        )
    if gpu_hours is not None:
        entry.gpu_hours = round(float(gpu_hours), 3)
        entry.train["hours"] = entry.gpu_hours
    if cost is not None:
        entry.cost = dict(cost)
    manifest.save()
    return entry


def pull_run_artifacts_local(
    manifest: Manifest,
    run_id: str,
    *,
    worker_run_root: Path,
    central_root: Path,
    required_files: tuple[str, ...] = ("train.log", "result.jsonl", "final_ckpt", "config.yaml", "env.json"),
) -> dict[str, str]:
    """Pull final artifacts (NEVER intermediate checkpoints) to central storage and mark `artifacts_pulled=True`."""
    src = Path(worker_run_root)
    dst = Path(central_root) / run_id
    dst.mkdir(parents=True, exist_ok=True)
    pulled: dict[str, str] = {}

    for rel in required_files:
        s_item = src / rel
        if not s_item.exists():
            raise FileNotFoundError(f"Missing required artifact {rel!r} for {run_id} in {src}")
        d_item = dst / rel
        if s_item.is_dir():
            if d_item.exists():
                shutil.rmtree(d_item)
            shutil.copytree(s_item, d_item)
        else:
            d_item.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s_item, d_item)
        pulled[rel] = str(d_item)

    entry = manifest.get(run_id)
    entry.artifacts_pulled = True
    manifest.save()
    return pulled


@dataclass
class VastSSHWorker:
    """Thin SSH/SCP helper for the `vast-4090` worker (short polling commands only)."""

    host: str
    port: int
    user: str = "root"
    key_path: str | None = None
    name: str = "vast-4090"

    def _ssh_base(self) -> list[str]:
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-p", str(self.port)]
        if self.key_path:
            cmd.extend(["-i", str(self.key_path)])
        cmd.append(f"{self.user}@{self.host}")
        return cmd

    def run_short(self, remote_cmd: str, *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self._ssh_base() + [remote_cmd],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def pull_path(self, remote_path: str, local_dst: Path, *, timeout: int = 600) -> subprocess.CompletedProcess[str]:
        local_dst = Path(local_dst)
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["scp", "-r", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-P", str(self.port)]
        if self.key_path:
            cmd.extend(["-i", str(self.key_path)])
        cmd.extend([f"{self.user}@{self.host}:{remote_path}", str(local_dst)])
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


@dataclass
class CostGuard:
    """Dual-meter budget & daily cap guard for `colab-l4` (units) and `vast-4090` (USD)."""

    colab_units_balance: float
    vast_usd_balance: float
    daily_colab_units_cap: float | None = None
    daily_vast_usd_cap: float | None = None
    spent_today_colab_units: float = 0.0
    spent_today_vast_usd: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)

    def can_launch(self, worker: str, estimated_cost: float) -> tuple[bool, str]:
        est = float(estimated_cost)
        if worker == "colab-l4":
            if self.colab_units_balance < est:
                return False, f"Insufficient Colab balance ({self.colab_units_balance:.2f} < {est:.2f} units)."
            if self.daily_colab_units_cap is not None and (self.spent_today_colab_units + est) > self.daily_colab_units_cap:
                return (
                    False,
                    f"Colab daily cap exceeded ({self.spent_today_colab_units + est:.2f} > {self.daily_colab_units_cap:.2f} units).",
                )
            return True, "ok"
        if worker == "vast-4090":
            if self.vast_usd_balance < est:
                return False, f"Insufficient Vast balance (${self.vast_usd_balance:.2f} < ${est:.2f})."
            if self.daily_vast_usd_cap is not None and (self.spent_today_vast_usd + est) > self.daily_vast_usd_cap:
                return (
                    False,
                    f"Vast daily cap exceeded (${self.spent_today_vast_usd + est:.2f} > ${self.daily_vast_usd_cap:.2f}).",
                )
            return True, "ok"
        return False, f"Unknown worker {worker!r}"

    def record_spend(self, worker: str, amount: float, *, run_id: str) -> None:
        amt = float(amount)
        if worker == "colab-l4":
            self.colab_units_balance = max(0.0, self.colab_units_balance - amt)
            self.spent_today_colab_units += amt
        elif worker == "vast-4090":
            self.vast_usd_balance = max(0.0, self.vast_usd_balance - amt)
            self.spent_today_vast_usd += amt
        self.events.append({"ts": _utc_iso(), "worker": worker, "run_id": run_id, "amount": amt})


def format_worker_comparison_table(records: Iterable[dict[str, Any]]) -> str:
    """Generate Update 1 Rule 7 markdown table: success per worker for identical conditions.

    Flags explicitly if inter-worker spread is as large as or larger than inter-seed spread.
    `records` items require: `condition`, `worker`, `seed`, `success_rate` (float in [0, 1]).
    """
    by_cond_worker: dict[tuple[str, str], list[float]] = {}
    by_cond_all: dict[str, list[float]] = {}
    for rec in records:
        c = str(rec["condition"])
        w = str(rec.get("worker") or "unknown")
        sr = float(rec["success_rate"])
        by_cond_worker.setdefault((c, w), []).append(sr)
        by_cond_all.setdefault(c, []).append(sr)

    lines = [
        "| Condition | Worker | Seeds (n) | Mean Success | Spread (max-min) | Inter-Worker vs Inter-Seed Note |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for cond in sorted(by_cond_all.keys()):
        workers = sorted(w for (c, w) in by_cond_worker.keys() if c == cond)
        worker_means = {w: sum(by_cond_worker[(cond, w)]) / len(by_cond_worker[(cond, w)]) for w in workers}
        inter_worker_gap = (max(worker_means.values()) - min(worker_means.values())) if len(worker_means) >= 2 else 0.0
        within_worker_spreads = [
            (max(vals) - min(vals)) for (c, _w), vals in by_cond_worker.items() if c == cond and len(vals) >= 2
        ]
        ref_seed_spread = max(within_worker_spreads) if within_worker_spreads else (
            max(by_cond_all[cond]) - min(by_cond_all[cond]) if len(by_cond_all[cond]) >= 2 else 0.0
        )
        flag = (
            f"WARNING: inter-worker gap ({100*inter_worker_gap:.1f} pp) >= seed spread ({100*ref_seed_spread:.1f} pp)"
            if len(workers) >= 2 and inter_worker_gap >= ref_seed_spread and inter_worker_gap > 0
            else "single worker" if len(workers) < 2 else "inter-worker gap < seed spread"
        )
        for w in workers:
            vals = by_cond_worker[(cond, w)]
            mean_v = worker_means[w]
            sp = max(vals) - min(vals) if len(vals) >= 2 else 0.0
            lines.append(
                f"| `{cond}` | `{w}` | {len(vals)} | {100*mean_v:.1f}% | {100*sp:.1f} pp | {flag} |"
            )
    return "\n".join(lines)
