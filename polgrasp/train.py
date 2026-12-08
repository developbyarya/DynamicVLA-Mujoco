"""Subprocess training launcher for Plan B (`02_train` and `01_pilot`).

Enforces Plan B design rules:
  - Always invokes `lerobot-train` via `subprocess.Popen` (never inside the notebook kernel).
  - Tees live stdout/stderr to a durable log file on Drive.
  - Saves checkpoints every `save_freq` steps and prunes older intermediate checkpoints to
    keep the last 2 + final checkpoint (bounding Drive usage).
  - Resumes interrupted runs from `last_ckpt` ONLY if the installed LeRobot version
    restores optimizer & scheduler state; otherwise stops and reports instead of silently
    restarting from step 0.
  - Respects `max_hours` session budget before launching the next run.
  - Updates `manifest.json` atomically before and after each run.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from polgrasp.data import assert_safe_augmentations, materialize_condition_dataset, split_episode_ids
from polgrasp.env_record import inspect_lerobot_cli_and_act, query_gpu_info
from polgrasp.manifest import Manifest, RunEntry, diff_frozen_configs


def _resolve_lerobot_train_cmd() -> list[str]:
    cli = shutil.which("lerobot-train")
    if cli:
        return [cli]
    return [sys.executable, "-m", "lerobot.scripts.lerobot_train"]


def _find_latest_checkpoint(output_dir: Path) -> Path | None:
    ckpt_root = output_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return None
    numbered: list[tuple[int, Path]] = []
    for p in ckpt_root.iterdir():
        if p.is_dir() and p.name.isdigit():
            numbered.append((int(p.name), p))
    if numbered:
        numbered.sort(key=lambda t: t[0])
        return numbered[-1][1]
    last_link = ckpt_root / "last"
    if last_link.exists():
        return last_link.resolve()
    return None


def prune_old_checkpoints(output_dir: Path, *, keep_last_n: int = 2) -> list[str]:
    """Keep only the latest `keep_last_n` numbered checkpoints (+ `last` symlink)."""
    ckpt_root = output_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return []
    numbered = sorted(
        [(int(p.name), p) for p in ckpt_root.iterdir() if p.is_dir() and p.name.isdigit()],
        key=lambda t: t[0],
    )
    removed: list[str] = []
    if len(numbered) > keep_last_n:
        for _step, p in numbered[:-keep_last_n]:
            shutil.rmtree(p, ignore_errors=True)
            removed.append(p.name)
    return removed


def build_lerobot_train_cmd(
    *,
    dataset_root: Path,
    output_dir: Path,
    train_cfg: dict[str, Any],
    seed: int,
    train_episode_ids: list[int] | None = None,
    resume_checkpoint: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> list[str]:
    """Build the exact `lerobot-train` subprocess command from frozen `config/train.yaml`."""
    act_cfg = dict((train_cfg.get("policies") or {}).get("act") or {})
    act_cfg.update(overrides or {})

    steps = int(act_cfg.get("steps", 100000))
    batch_size = int(act_cfg.get("batch_size", 16))
    save_freq = int(act_cfg.get("save_freq", 5000))
    num_workers = int(act_cfg.get("num_workers", min(4, os.cpu_count() or 2)))
    chunk_size = int(act_cfg.get("chunk_size", 40))
    n_action_steps = int(act_cfg.get("n_action_steps", 20))
    lr = float(act_cfg.get("optimizer_lr", 1e-5))
    lr_backbone = float(act_cfg.get("optimizer_lr_backbone", 1e-5))
    vision_backbone = str(act_cfg.get("vision_backbone", "resnet18"))
    mixed_precision = str(act_cfg.get("mixed_precision", "no"))

    cmd = _resolve_lerobot_train_cmd()
    if resume_checkpoint is not None:
        cfg_json = resume_checkpoint / "pretrained_model" / "train_config.json"
        if not cfg_json.is_file():
            cfg_json = resume_checkpoint / "train_config.json"
        cmd.extend(
            [
                f"--config_path={cfg_json}",
                "--resume=true",
            ]
        )
        return cmd

    cmd.extend(
        [
            "--policy.type=act",
            "--policy.push_to_hub=false",
            f"--policy.chunk_size={chunk_size}",
            f"--policy.n_action_steps={n_action_steps}",
            f"--policy.vision_backbone={vision_backbone}",
            f"--policy.optimizer_lr={lr}",
            f"--policy.optimizer_lr_backbone={lr_backbone}",
            "--dataset.repo_id=local/polarimetric_grasp",
            f"--dataset.root={dataset_root}",
            f"--output_dir={output_dir}",
            f"--seed={int(seed)}",
            f"--steps={steps}",
            f"--batch_size={batch_size}",
            f"--num_workers={num_workers}",
            f"--accelerator.mixed_precision={mixed_precision}",
            "--save_checkpoint=true",
            f"--save_freq={save_freq}",
            "--env_eval_freq=0",
            "--log_freq=200",
            "--trackio.enable=false",
        ]
    )
    if train_episode_ids is not None:
        cmd.append(f"--dataset.episodes={json.dumps(list(train_episode_ids))}")
    return cmd


def _parse_steps_from_log(log_path: Path) -> int:
    if not log_path.is_file():
        return 0
    step = 0
    for ln in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.search(r"step[:=]\s*(\d+)", ln)
        if m:
            step = max(step, int(m.group(1)))
    return step


def _run_subprocess_tee(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_fh:
        log_fh.write(f"\n=== LAUNCH {_utc_now()} ===\nCMD: {' '.join(cmd)}\n")
        log_fh.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_fh.write(line)
            log_fh.flush()
        return int(proc.wait())


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _assert_resume_supported(env_dir: Path) -> None:
    info = inspect_lerobot_cli_and_act(out_md=env_dir / "cli_flags.md")
    res = info.get("resume_inspection") or {}
    if not res.get("restores_optimizer_and_scheduler"):
        raise RuntimeError(
            "STOP (Plan B Rule 3): Installed LeRobot version could not be confirmed to restore "
            "optimizer & scheduler state on --resume. Refusing to silently restart from step 0. "
            f"Inspection output: {res}"
        )


def run_single_training(
    manifest: Manifest,
    run_id: str,
    *,
    drive_root: Path,
    local_data_dir: Path,
    train_config_path: Path,
    env_record_path: Path,
    views_cache_dir: Path = Path("/content/work_views"),
) -> RunEntry:
    """Train (or resume) a single manifest entry via `lerobot-train` subprocess."""
    entry = manifest.get(run_id)
    drive_root = Path(drive_root)
    local_data_dir = Path(local_data_dir)
    train_cfg = yaml.safe_load(Path(train_config_path).read_text(encoding="utf-8")) or {}

    # Rule 5: enforce no color jitter on polarization/depth
    aug_cfg = train_cfg.get("augmentation") or {}
    if aug_cfg.get("enable_color_jitter_on_rgb"):
        # Verify forbidden keys are never targeted
        assert_safe_augmentations([], color_jitter_keys=aug_cfg.get("color_jitter_keys") or [])

    lerobot_dir = local_data_dir / "lerobot_pol"
    labels_file = local_data_dir / "labels" / "episodes.jsonl"
    splits_file = local_data_dir / "labels" / "splits.json"
    train_eps = split_episode_ids(labels_file, splits_file, "train")

    view_dir = materialize_condition_dataset(
        lerobot_dir,
        labels_file,
        views_cache_dir / f"view_{entry.condition}",
        entry.condition,
    )

    out_dir = drive_root / "outputs" / entry.policy / entry.condition / f"seed{entry.seed}"
    if entry.phase == "pilot":
        out_dir = drive_root / "pilot" / "outputs" / entry.run_id
    meta_dir = out_dir.parent / f"{out_dir.name}_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    log_path = meta_dir / "train.log"

    # Check if resuming from an existing checkpoint
    latest_ckpt = _find_latest_checkpoint(out_dir)
    if latest_ckpt is not None:
        _assert_resume_supported(drive_root / "env")
        print(f"[train] Resuming {run_id} from checkpoint {latest_ckpt}")
    elif out_dir.exists():
        # Fresh run (no checkpoint yet): remove empty/stale dir so lerobot-train does not raise FileExistsError
        shutil.rmtree(out_dir, ignore_errors=True)

    # Snapshot frozen config for this run & diff against prior main-grid runs (Rule 4)
    run_cfg_path = meta_dir / "run_config.json"
    act_effective = dict((train_cfg.get("policies") or {}).get("act") or {})
    act_effective.update(entry.overrides or {})
    run_cfg_snapshot = {
        "run_id": entry.run_id,
        "condition": entry.condition,
        "seed": entry.seed,
        "output_dir": str(out_dir),
        "dataset_root": str(view_dir),
        **act_effective,
    }
    if entry.phase == "main":
        for other in manifest.list_runs(phases=("main",)):
            other_cfg = other.train.get("config_file")
            if other.run_id != entry.run_id and other_cfg and Path(other_cfg).is_file():
                diffs = diff_frozen_configs(
                    json.loads(Path(other_cfg).read_text(encoding="utf-8")),
                    run_cfg_snapshot,
                )
                if diffs:
                    raise RuntimeError(
                        f"Rule 4 violation: config drift detected between {other.run_id} and {entry.run_id}: {diffs}"
                    )
                break
    run_cfg_path.write_text(json.dumps(run_cfg_snapshot, indent=2) + "\n", encoding="utf-8")

    gpu_info = query_gpu_info()
    entry.env = str(env_record_path)
    entry.train["log"] = str(log_path)
    entry.train["gpu"] = gpu_info.get("gpu_name")
    entry.train["config_file"] = str(run_cfg_path)
    if latest_ckpt is not None:
        entry.train["last_ckpt"] = str(latest_ckpt)
    manifest.transition(run_id, "training", save=True)

    cmd = build_lerobot_train_cmd(
        dataset_root=view_dir,
        output_dir=out_dir,
        train_cfg=train_cfg,
        seed=entry.seed,
        train_episode_ids=train_eps,
        resume_checkpoint=latest_ckpt,
        overrides=entry.overrides,
    )

    t0 = time.perf_counter()
    rc = _run_subprocess_tee(cmd, log_path)
    elapsed_h = (time.perf_counter() - t0) / 3600.0
    prev_h = float(entry.train.get("hours") or 0.0)
    entry.train["hours"] = round(prev_h + elapsed_h, 4)
    entry.train["steps_done"] = _parse_steps_from_log(log_path)

    newest_ckpt = _find_latest_checkpoint(out_dir)
    if newest_ckpt is not None:
        entry.train["last_ckpt"] = str(newest_ckpt)
        prune_old_checkpoints(out_dir, keep_last_n=2)

    if rc != 0:
        manifest.transition(
            run_id,
            "failed",
            reason=f"lerobot-train exited with code {rc} (see {log_path})",
            save=True,
        )
        return entry

    final_ckpt = _find_latest_checkpoint(out_dir)
    entry.train["final_ckpt"] = str(final_ckpt) if final_ckpt else None
    manifest.transition(run_id, "trained", save=True)
    return entry


def run_pending(
    manifest_path: Path,
    *,
    drive_root: Path,
    local_data_dir: Path,
    train_config_path: Path,
    env_record_path: Path,
    max_hours: float = 10.0,
    estimated_hours_per_run: float | None = None,
    phases: tuple[str, ...] = ("main",),
    seeds: tuple[int, ...] | None = None,
) -> list[str]:
    """Main entry point for `02_train.ipynb`: reset interrupted runs, then train pending runs in order."""
    manifest = Manifest.load(manifest_path)
    reset_info = manifest.reset_interrupted_runs(phases=phases, save=True)
    if reset_info["training_to_pending"]:
        print(f"[train] Reset interrupted training runs to pending: {reset_info['training_to_pending']}")

    session_t0 = time.perf_counter()
    completed: list[str] = []

    while True:
        entry = manifest.next_run(status="pending", phases=phases, seeds=seeds)
        if entry is None:
            print("[train] No more pending runs in selected scope.")
            break

        elapsed_h = (time.perf_counter() - session_t0) / 3600.0
        remaining_h = float(max_hours) - elapsed_h
        needed_h = float(estimated_hours_per_run or 0.5)
        if remaining_h < needed_h:
            print(
                f"[train] Stopping cleanly before {entry.run_id}: remaining session budget "
                f"({remaining_h:.2f}h) < estimated run time ({needed_h:.2f}h)."
            )
            break

        print(f"\n[train] === Starting {entry.run_id} (cond={entry.condition}, seed={entry.seed}) ===")
        res = run_single_training(
            manifest,
            entry.run_id,
            drive_root=drive_root,
            local_data_dir=local_data_dir,
            train_config_path=train_config_path,
            env_record_path=env_record_path,
        )
        completed.append(res.run_id)
        if res.status == "failed":
            print(f"[train] Run {res.run_id} failed: {res.failure_reason} (continuing safely to next pending run)")

    return completed
